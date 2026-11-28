"""Trajectory logging, decision attribution, tips, and outcome-aware retrieval.

Agents log execution trajectories (actions + outcomes), which are analyzed
to extract actionable tips
(strategy / recovery / optimization). Memories linked to successful trajectories
get retrieval boosts; those linked to failures get warnings.
"""

import hashlib
import json
import logging
import uuid
from datetime import UTC, datetime

from archivist.core.config import OUTCOME_RETRIEVAL_BOOST, OUTCOME_RETRIEVAL_PENALTY
from archivist.features.llm import llm_query
from archivist.storage.graph import add_fact, schema_guard, upsert_entity
from archivist.utils.text_utils import strip_fences


def compute_task_fingerprint(task_description: str) -> str:
    """Stable hash of the normalized task description for cross-agent grouping.

    Two agents working on "deploy the API service" and "Deploy the API Service"
    produce the same fingerprint, enabling contrastive consolidation across
    agents that tackled similar tasks.
    """
    normalized = " ".join(task_description.lower().split())
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]


logger = logging.getLogger("archivist.trajectory")

_ATTRIBUTION_SYSTEM = (
    "You are a post-mortem analyst. Given an agent's execution trajectory "
    "(actions taken and final outcome), identify which specific memories were "
    "most influential in the decisions made. Return a JSON array of objects: "
    '[{"memory_id": "...", "influence": "high|medium|low", "reasoning": "..."}]. '
    "Return ONLY the JSON array, no wrapping."
)

_TIP_SYSTEM = (
    "You are a meta-learning assistant. Given an agent's execution trajectory and outcome, "
    "extract 1-3 actionable tips that could help in similar future situations. "
    "Categorize each tip as: strategy (general approach), recovery (error handling), "
    "or optimization (efficiency improvement). Return a JSON array of objects: "
    '[{"category": "strategy|recovery|optimization", "tip": "...", "context": "..."}]. '
    "Return ONLY the JSON array, no wrapping."
)

_SESSION_SYSTEM = (
    "You are a session summarizer for an AI agent's memory system. "
    "Given a list of actions and memories from a work session, produce a concise "
    "durable summary (3-6 sentences) capturing: key decisions made, outcomes, "
    "new information learned, and any unresolved issues. Be factual and specific."
)


_ensure_trajectory_schema = schema_guard("""
    CREATE TABLE IF NOT EXISTS trajectories (
        id TEXT PRIMARY KEY,
        agent_id TEXT NOT NULL,
        session_id TEXT,
        task_description TEXT NOT NULL,
        task_fingerprint TEXT DEFAULT '',
        actions TEXT NOT NULL DEFAULT '[]',
        outcome TEXT NOT NULL DEFAULT 'unknown',
        outcome_score REAL,
        memory_ids_used TEXT DEFAULT '[]',
        created_at TEXT NOT NULL,
        metadata TEXT DEFAULT '{}'
    );
    CREATE INDEX IF NOT EXISTS idx_traj_agent ON trajectories(agent_id);
    CREATE INDEX IF NOT EXISTS idx_traj_session ON trajectories(session_id);
    CREATE INDEX IF NOT EXISTS idx_traj_outcome ON trajectories(outcome);
    CREATE INDEX IF NOT EXISTS idx_traj_fingerprint ON trajectories(task_fingerprint);

    CREATE TABLE IF NOT EXISTS tips (
        id TEXT PRIMARY KEY,
        trajectory_id TEXT NOT NULL REFERENCES trajectories(id),
        agent_id TEXT NOT NULL,
        category TEXT NOT NULL,
        tip_text TEXT NOT NULL,
        context TEXT,
        negative_example TEXT,
        archived INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        usage_count INTEGER NOT NULL DEFAULT 0,
        last_used_at TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_tips_agent ON tips(agent_id);
    CREATE INDEX IF NOT EXISTS idx_tips_category ON tips(category);
    CREATE INDEX IF NOT EXISTS idx_tips_archived ON tips(archived);

    CREATE TABLE IF NOT EXISTS annotations (
        id TEXT PRIMARY KEY,
        memory_id TEXT NOT NULL,
        agent_id TEXT NOT NULL,
        annotation_type TEXT NOT NULL DEFAULT 'note',
        content TEXT NOT NULL,
        quality_score REAL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_ann_memory ON annotations(memory_id);
    CREATE INDEX IF NOT EXISTS idx_ann_agent ON annotations(agent_id);

    CREATE TABLE IF NOT EXISTS ratings (
        id TEXT PRIMARY KEY,
        memory_id TEXT NOT NULL,
        agent_id TEXT NOT NULL,
        rating INTEGER NOT NULL,
        context TEXT,
        created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_ratings_memory ON ratings(memory_id);
    CREATE INDEX IF NOT EXISTS idx_ratings_agent ON ratings(agent_id);

    CREATE TABLE IF NOT EXISTS memory_outcomes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        memory_id TEXT NOT NULL,
        trajectory_id TEXT NOT NULL REFERENCES trajectories(id),
        influence TEXT NOT NULL DEFAULT 'medium',
        outcome TEXT NOT NULL,
        outcome_score REAL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_mo_memory ON memory_outcomes(memory_id);
""")


async def log_trajectory(
    agent_id: str,
    task_description: str,
    actions: list[dict],
    outcome: str,
    outcome_score: float | None = None,
    memory_ids_used: list[str] | None = None,
    session_id: str = "",
    metadata: dict | None = None,
    task_fingerprint: str = "",
) -> dict:
    """Log an execution trajectory and auto-extract tips via LLM."""
    from archivist.storage.sqlite_pool import pool

    _ensure_trajectory_schema()

    traj_id = str(uuid.uuid4())
    now = datetime.now(UTC).isoformat()
    fp = task_fingerprint or compute_task_fingerprint(task_description)

    async with pool.write() as conn:
        await conn.execute(
            """INSERT INTO trajectories
               (id, agent_id, session_id, task_description, task_fingerprint,
                actions, outcome, outcome_score,
                memory_ids_used, created_at, metadata)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                traj_id,
                agent_id,
                session_id,
                task_description,
                fp,
                json.dumps(actions),
                outcome,
                outcome_score,
                json.dumps(memory_ids_used or []),
                now,
                json.dumps(metadata or {}),
            ),
        )

    from archivist.core.rbac import get_namespace_for_agent

    _ns = get_namespace_for_agent(agent_id) if agent_id else "user:global"
    eid = await upsert_entity(agent_id, "agent", namespace=_ns)
    await add_fact(
        eid,
        f"Trajectory [{outcome}]: {task_description[:200]}",
        f"trajectory/{traj_id}",
        agent_id,
        namespace=_ns,
    )

    return {"trajectory_id": traj_id, "agent_id": agent_id, "outcome": outcome}


async def attribute_decisions(trajectory_id: str) -> list[dict]:
    """Use LLM to identify which memories most influenced decisions in a trajectory."""
    from archivist.storage.sqlite_pool import pool

    _ensure_trajectory_schema()

    async with pool.read() as conn:
        row = await conn.fetchone("SELECT * FROM trajectories WHERE id=?", (trajectory_id,))

    if not row:
        return []

    traj = dict(row)
    mem_ids = json.loads(traj.get("memory_ids_used", "[]"))
    if not mem_ids:
        return []

    prompt = (
        f"Task: {traj['task_description']}\n"
        f"Outcome: {traj['outcome']} (score: {traj.get('outcome_score', 'N/A')})\n"
        f"Actions: {traj['actions']}\n"
        f"Memory IDs consulted: {json.dumps(mem_ids)}\n\n"
        "Which memories were most influential?"
    )

    try:
        raw = await llm_query(prompt, system=_ATTRIBUTION_SYSTEM, max_tokens=512)
        attributions = json.loads(raw.strip())
    except Exception as e:
        logger.warning("Decision attribution LLM failed: %s", e)
        attributions = [
            {"memory_id": mid, "influence": "unknown", "reasoning": "LLM unavailable"}
            for mid in mem_ids
        ]

    now = datetime.now(UTC).isoformat()
    async with pool.write() as conn:
        for a in attributions:
            await conn.execute(
                """INSERT INTO memory_outcomes (memory_id, trajectory_id, influence, outcome, outcome_score, created_at)
                   VALUES (?,?,?,?,?,?)""",
                (
                    a.get("memory_id", ""),
                    trajectory_id,
                    a.get("influence", "medium"),
                    traj["outcome"],
                    traj.get("outcome_score"),
                    now,
                ),
            )

    return attributions


async def extract_tips(trajectory_id: str) -> list[dict]:
    """Extract actionable tips from a trajectory via LLM analysis."""
    from archivist.storage.sqlite_pool import pool

    _ensure_trajectory_schema()

    async with pool.read() as conn:
        row = await conn.fetchone("SELECT * FROM trajectories WHERE id=?", (trajectory_id,))

    if not row:
        return []

    traj = dict(row)
    prompt = (
        f"Task: {traj['task_description']}\n"
        f"Outcome: {traj['outcome']} (score: {traj.get('outcome_score', 'N/A')})\n"
        f"Actions taken: {traj['actions']}\n"
    )

    try:
        raw = await llm_query(prompt, system=_TIP_SYSTEM, max_tokens=512)
        tips_data = json.loads(raw.strip())
    except Exception as e:
        logger.warning("Tip extraction LLM failed: %s", e)
        return []

    now = datetime.now(UTC).isoformat()
    stored_tips = []
    async with pool.write() as conn:
        for t in tips_data:
            tip_id = str(uuid.uuid4())
            await conn.execute(
                """INSERT INTO tips (id, trajectory_id, agent_id, category, tip_text, context, created_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (
                    tip_id,
                    trajectory_id,
                    traj["agent_id"],
                    t.get("category", "strategy"),
                    t.get("tip", ""),
                    t.get("context", ""),
                    now,
                ),
            )
            stored_tips.append({"tip_id": tip_id, **t})

    return stored_tips


async def get_outcome_adjustments(memory_ids: list[str]) -> dict[str, float]:
    """Return score adjustments for memories based on their outcome history.

    Memories linked to successful trajectories get a positive boost;
    those linked to failures get a negative penalty.
    """
    from archivist.storage.sqlite_pool import pool

    _ensure_trajectory_schema()
    if not memory_ids:
        return {}

    placeholders = ",".join("?" for _ in memory_ids)
    async with pool.read() as conn:
        rows = [
            dict(r)
            for r in await conn.fetchall(
                f"""SELECT memory_id, outcome, outcome_score, influence
                    FROM memory_outcomes
                    WHERE memory_id IN ({placeholders})""",
                memory_ids,
            )
        ]

    adjustments: dict[str, float] = {}
    for r in rows:
        mid = r["memory_id"]
        adj = adjustments.get(mid, 0.0)
        influence_mult = {"high": 1.0, "medium": 0.6, "low": 0.3}.get(r["influence"], 0.5)
        if r["outcome"] == "success":
            adj += OUTCOME_RETRIEVAL_BOOST * influence_mult
        elif r["outcome"] == "failure":
            adj -= OUTCOME_RETRIEVAL_PENALTY * influence_mult
        adjustments[mid] = adj

    return adjustments


def tip_row_text(row: dict | None) -> str:
    """Extract display text from a tips-table row (or legacy mock keys).

    INIT-007/SPEC-002: SQLite ``tips`` rows use ``tip_text``. Older callers and
    unit mocks sometimes used ``content`` / ``tip`` — accept those as fallbacks
    so get_context / handoff never silently drop real tips.
    """
    if not row:
        return ""
    raw = row.get("tip_text") or row.get("content") or row.get("tip") or ""
    text = str(raw).strip()
    return text


def tip_rows_to_strings(rows: list[dict] | None) -> list[str]:
    """Map tip rows to non-empty tip strings (preserves order)."""
    if not rows:
        return []
    return [text for row in rows if (text := tip_row_text(row))]


# INIT-007/SPEC-003 — deterministic tip ranking (no embed dependency)
_TIP_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "to",
        "of",
        "in",
        "on",
        "for",
        "is",
        "are",
        "be",
        "with",
        "at",
        "by",
        "from",
        "as",
        "it",
        "this",
        "that",
        "when",
        "how",
        "what",
        "use",
        "using",
        "call",
        "always",
        "never",
        "do",
        "not",
        "if",
        "then",
    }
)


def tokenize_tip_query(text: str) -> list[str]:
    """Lowercase alphanumeric tokens (≥2 chars), stopwords removed."""
    import re

    raw = re.findall(r"[a-z0-9_]{2,}", (text or "").lower())
    return [t for t in raw if t not in _TIP_STOPWORDS]


def score_tip_relevance(row: dict, query: str) -> float:
    """Keyword overlap score over tip_text + context + category.

    Empty / stopword-only query → 0.0 (caller keeps recency order).
    Bonus when task fingerprint appears in tip ``context``.
    """
    tokens = tokenize_tip_query(query)
    if not tokens:
        return 0.0
    hay = " ".join(
        [
            tip_row_text(row).lower(),
            str(row.get("context") or "").lower(),
            str(row.get("category") or "").lower(),
        ]
    )
    score = float(sum(1 for t in tokens if t in hay))
    q = (query or "").strip()
    if q:
        fp = compute_task_fingerprint(q)
        if fp and fp in str(row.get("context") or ""):
            score += 2.0
    return score


def rank_tip_rows(rows: list[dict], query: str, limit: int) -> list[dict]:
    """Rank tips by relevance desc, then created_at desc.

    Empty query / no tokens → preserve input order (recency if caller sorted)
    and truncate to *limit*.
    """
    if not rows:
        return []
    lim = max(0, int(limit))
    tokens = tokenize_tip_query(query)
    if not tokens:
        return list(rows)[:lim]
    scored: list[tuple[float, str, dict]] = [
        (score_tip_relevance(r, query), str(r.get("created_at") or ""), r) for r in rows
    ]
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [r for _, __, r in scored[:lim]]


async def _bump_tip_usage(tip_ids: list[str], *, agent_id: str) -> None:
    """Increment usage_count and set last_used_at for returned tip ids.

    INIT-007/SPEC-006: also scope UPDATE by ``agent_id`` (defense in depth —
    usage bumps stay tied to the search scope).
    """
    if not tip_ids or not agent_id:
        return
    from archivist.storage.sqlite_pool import pool

    now = datetime.now(UTC).isoformat()
    async with pool.write() as conn:
        for tip_id in tip_ids:
            await conn.execute(
                "UPDATE tips SET usage_count = COALESCE(usage_count, 0) + 1, "
                "last_used_at = ? WHERE id = ? AND agent_id = ?",
                (now, tip_id, agent_id),
            )


async def search_tips(
    agent_id: str,
    category: str = "",
    limit: int = 10,
    query: str = "",
    *,
    record_usage: bool = False,
) -> list[dict]:
    """Retrieve non-archived tips for an agent, optionally filtered by category.

    INIT-007/SPEC-003:
    - Non-empty *query*: over-fetch then rank by keyword/fingerprint relevance
      (deterministic; no embed). Relevant tips beat newer-but-irrelevant ones.
    - Empty *query*: recency-only (``ORDER BY created_at DESC``) — documented
      fallback for handoff / ops tools without a task string.
    - *record_usage*: bump ``usage_count`` / ``last_used_at`` for returned rows.
    """
    from archivist.storage.sqlite_pool import pool

    _ensure_trajectory_schema()
    lim = max(0, int(limit))
    if lim == 0:
        return []

    q = (query or "").strip()
    # Over-fetch when ranking so older relevant tips are not clipped by recency LIMIT
    fetch_limit = lim if not q else max(lim * 10, 50)

    async with pool.read() as conn:
        if category:
            rows = await conn.fetchall(
                "SELECT * FROM tips WHERE agent_id=? AND category=? AND archived=0 "
                "ORDER BY created_at DESC LIMIT ?",
                (agent_id, category, fetch_limit),
            )
        else:
            rows = await conn.fetchall(
                "SELECT * FROM tips WHERE agent_id=? AND archived=0 "
                "ORDER BY created_at DESC LIMIT ?",
                (agent_id, fetch_limit),
            )
    tip_rows = [dict(r) for r in rows]
    tip_rows = rank_tip_rows(tip_rows, q, lim) if q else tip_rows[:lim]

    if record_usage:
        await _bump_tip_usage(
            [str(r["id"]) for r in tip_rows if r.get("id")],
            agent_id=agent_id,
        )

    return tip_rows


async def add_annotation(
    memory_id: str,
    agent_id: str,
    content: str,
    annotation_type: str = "note",
    quality_score: float | None = None,
) -> str:
    """Add an annotation to a memory point."""
    from archivist.storage.sqlite_pool import pool

    _ensure_trajectory_schema()
    ann_id = str(uuid.uuid4())
    now = datetime.now(UTC).isoformat()
    async with pool.write() as conn:
        await conn.execute(
            """INSERT INTO annotations (id, memory_id, agent_id, annotation_type, content, quality_score, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (ann_id, memory_id, agent_id, annotation_type, content, quality_score, now),
        )
    return ann_id


async def get_annotations(memory_id: str) -> list[dict]:
    """Get all annotations for a memory point."""
    from archivist.storage.sqlite_pool import pool

    _ensure_trajectory_schema()
    async with pool.read() as conn:
        rows = await conn.fetchall(
            "SELECT * FROM annotations WHERE memory_id=? ORDER BY created_at DESC",
            (memory_id,),
        )
    return [dict(r) for r in rows]


async def add_rating(memory_id: str, agent_id: str, rating: int, context: str = "") -> str:
    """Rate a memory (positive = +1, negative = -1)."""
    from archivist.storage.sqlite_pool import pool

    _ensure_trajectory_schema()
    rating_id = str(uuid.uuid4())
    now = datetime.now(UTC).isoformat()
    async with pool.write() as conn:
        await conn.execute(
            "INSERT INTO ratings (id, memory_id, agent_id, rating, context, created_at) VALUES (?,?,?,?,?,?)",
            (rating_id, memory_id, agent_id, max(-1, min(1, rating)), context, now),
        )
    return rating_id


async def get_rating_summary(memory_id: str) -> dict:
    """Get aggregate rating stats for a memory point."""
    from archivist.storage.sqlite_pool import pool

    _ensure_trajectory_schema()
    async with pool.read() as conn:
        row = await conn.fetchone(
            "SELECT COUNT(*) as total, SUM(CASE WHEN rating > 0 THEN 1 ELSE 0 END) as up, "
            "SUM(CASE WHEN rating < 0 THEN 1 ELSE 0 END) as down FROM ratings WHERE memory_id=?",
            (memory_id,),
        )
    r = dict(row) if row else {}
    return {
        "memory_id": memory_id,
        "total": r.get("total") or 0,
        "up": r.get("up") or 0,
        "down": r.get("down") or 0,
    }


async def session_end_summary(agent_id: str, session_id: str) -> dict:
    """Generate a durable summary from a session's trajectories and store it as a memory."""
    from archivist.storage.sqlite_pool import pool

    _ensure_trajectory_schema()

    async with pool.read() as conn:
        rows = [
            dict(r)
            for r in await conn.fetchall(
                "SELECT * FROM trajectories WHERE agent_id=? AND session_id=? ORDER BY created_at ASC",
                (agent_id, session_id),
            )
        ]

    if not rows:
        return {"error": "no_trajectories", "session_id": session_id}

    actions_text = "\n".join(f"- [{t['outcome']}] {t['task_description'][:200]}" for t in rows)

    prompt = f"Agent: {agent_id}\nSession: {session_id}\n\nActivities:\n{actions_text}"

    try:
        summary = await llm_query(prompt, system=_SESSION_SYSTEM, max_tokens=400)
        summary = summary.strip()
    except Exception as e:
        logger.warning("Session summary LLM failed: %s", e)
        summary = f"Session {session_id}: {len(rows)} tasks completed."

    return {
        "session_id": session_id,
        "agent_id": agent_id,
        "trajectory_count": len(rows),
        "summary": summary,
    }


# ── Tip consolidation (v1.0) ────────────────────────────────────────────────

_CONSOLIDATION_SYSTEM = (
    "You are a tip consolidation assistant. Given a cluster of similar operational tips, "
    "merge them into ONE canonical tip that captures all the useful information. "
    "Include a 'negative_example' field with an explicit anti-pattern — what NOT to do. "
    "Resolve conflicts: tips from successful trajectories take priority over failure-linked ones.\n\n"
    "Return a JSON object: "
    '{"category": "strategy|recovery|optimization", '
    '"tip": "the consolidated tip text", '
    '"context": "when this applies", '
    '"negative_example": "what NOT to do and why"}. '
    "Return ONLY the JSON object."
)

_CONTRASTIVE_CONSOLIDATION_SYSTEM = (
    "You consolidate operational tips that came from DIFFERENT agents working on related topics. "
    "Extract invariant guidance that all agents' experience supports. "
    "Identify violation patterns that distinguish success from failure across agents. "
    "Discard agent-specific tool preferences, phrasing style, or architectural assumptions "
    "unless all agents agree they matter.\n\n"
    "Return a JSON object: "
    '{"category": "strategy|recovery|optimization", '
    '"tip": "the consolidated tip text", '
    '"context": "when this applies", '
    '"negative_example": "what NOT to do and why", '
    '"invariant_source": "cross-agent"}. '
    "Return ONLY the JSON object."
)


async def consolidate_tips(budget: int = 20) -> dict:
    """Cluster similar tips and merge clusters via LLM. Budget-capped.

    Returns summary of consolidation: clusters found, merged, budget used.
    """
    import archivist.core.metrics as m
    import archivist.lifecycle.curator_queue as curator_queue
    from archivist.core.config import CURATOR_TIP_BUDGET
    from archivist.features.embeddings import embed_batch
    from archivist.storage.sqlite_pool import pool

    _ensure_trajectory_schema()
    budget = budget or CURATOR_TIP_BUDGET

    async with pool.read() as conn:
        all_tips = [
            dict(r)
            for r in await conn.fetchall(
                "SELECT id, trajectory_id, agent_id, category, tip_text, context "
                "FROM tips WHERE archived=0"
            )
        ]

    if len(all_tips) < 3:
        return {"clusters_found": 0, "consolidated": 0, "budget_used": 0}

    # INIT-022/SPEC-006 (M5): single batched embed_batch() call instead of one
    # embed_text() round-trip per tip — embed_batch preserves the same
    # in-process embedding cache (falls back to embed_text under the hood for
    # cache hits/misses), so no caching behavior is lost.
    embeddings = await embed_batch([tip["tip_text"] for tip in all_tips])

    clusters = _cluster_tips(all_tips, embeddings, threshold=0.85)
    mergeable = [c for c in clusters if len(c) >= 3]

    consolidated_count = 0
    budget_used = 0

    for cluster in mergeable:
        if budget_used >= budget:
            break

        agent_ids = {t.get("agent_id") or "" for t in cluster}
        agent_ids.discard("")
        contrastive = len(agent_ids) >= 2
        tips_text = "\n\n".join(
            f"[agent={t.get('agent_id', '')}] [{t['category']}] {t['tip_text']}\nContext: {t.get('context', '')}"
            for t in cluster
        )
        prompt = f"TIPS TO CONSOLIDATE ({len(cluster)} tips):\n\n{tips_text}"
        system = _CONTRASTIVE_CONSOLIDATION_SYSTEM if contrastive else _CONSOLIDATION_SYSTEM

        try:
            m.inc(m.CURATOR_LLM_CALLS)
            budget_used += 1
            raw = await llm_query(prompt, system=system, max_tokens=512, json_mode=True)
            merged = json.loads(strip_fences(raw))
        except Exception as e:
            logger.warning("Tip consolidation LLM failed: %s", e)
            continue

        original_ids = [t["id"] for t in cluster]
        fleet_agent = "fleet" if contrastive else cluster[0].get("agent_id", "curator")
        await curator_queue.enqueue(
            "consolidate_tips",
            {
                "consolidated_tip": {
                    "trajectory_id": cluster[0].get("trajectory_id", ""),
                    "agent_id": fleet_agent,
                    "category": merged.get("category", "strategy"),
                    "tip": merged.get("tip", ""),
                    "context": merged.get("context", ""),
                    "negative_example": merged.get("negative_example", ""),
                },
                "original_tip_ids": original_ids,
            },
        )
        m.inc(m.CURATOR_TIP_CONSOLIDATIONS)
        consolidated_count += 1

    return {
        "tips_total": len(all_tips),
        "clusters_found": len(mergeable),
        "consolidated": consolidated_count,
        "budget_used": budget_used,
        "budget_limit": budget,
    }


def _cluster_tips(
    tips: list[dict], embeddings: list[list[float]], threshold: float = 0.85
) -> list[list[dict]]:
    """Simple greedy clustering by cosine similarity."""
    import math

    def cosine_sim(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    n = len(tips)
    assigned = [False] * n
    clusters = []

    for i in range(n):
        if assigned[i]:
            continue
        cluster = [tips[i]]
        assigned[i] = True
        for j in range(i + 1, n):
            if assigned[j]:
                continue
            sim = cosine_sim(embeddings[i], embeddings[j])
            if sim >= threshold:
                cluster.append(tips[j])
                assigned[j] = True
        clusters.append(cluster)

    return clusters


# ── Contrastive consolidation eligibility (v1.9) ─────────────────────────────


async def contrastive_consolidation_candidates(min_agents: int = 2, limit: int = 20) -> list[dict]:
    """Find task fingerprints worked on by multiple agents — eligible for
    cross-agent contrastive consolidation.

    Returns fingerprints with agent counts and outcome distributions so the
    curator can decide which clusters warrant LLM-driven contrastive merging.
    """
    from archivist.core.config import GRAPH_BACKEND
    from archivist.storage.sqlite_pool import pool

    _ensure_trajectory_schema()

    if (GRAPH_BACKEND or "sqlite").lower() == "postgres":
        group_concat_expr = "STRING_AGG(DISTINCT agent_id, ',')"
    else:
        group_concat_expr = "GROUP_CONCAT(DISTINCT agent_id)"

    async with pool.read() as conn:
        rows = [
            dict(r)
            for r in await conn.fetchall(
                f"""SELECT task_fingerprint,
                          COUNT(DISTINCT agent_id) AS agent_count,
                          COUNT(*) AS trajectory_count,
                          SUM(CASE WHEN outcome = 'success' THEN 1 ELSE 0 END) AS successes,
                          SUM(CASE WHEN outcome = 'failure' THEN 1 ELSE 0 END) AS failures,
                          {group_concat_expr} AS agents
                   FROM trajectories
                   WHERE task_fingerprint != ''
                   GROUP BY task_fingerprint
                   HAVING COUNT(DISTINCT agent_id) >= ?
                   ORDER BY trajectory_count DESC
                   LIMIT ?""",
                (min_agents, limit),
            )
        ]

    return [
        {
            "task_fingerprint": r["task_fingerprint"],
            "agent_count": r["agent_count"],
            "trajectory_count": r["trajectory_count"],
            "successes": r["successes"],
            "failures": r["failures"],
            "agents": r["agents"].split(",") if r["agents"] else [],
            "eligible": r["successes"] > 0 and r["failures"] > 0,
        }
        for r in rows
    ]
