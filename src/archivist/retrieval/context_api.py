"""High-level context assembly API for Archivist — Phase 4.

Provides ``get_relevant_context()`` as the canonical single-call entry point
for any agent that needs memory.  Instead of making three separate tool calls
(archivist_search + archivist_tips + archivist_context_check), agents call this
one function and receive a token-budgeted ``RelevantContext`` struct.

Also provides ``create_handoff_packet()`` for structured agent-to-agent transfer.

Public API
----------
    from archivist.retrieval.context_api import get_relevant_context, RelevantContext
    from archivist.retrieval.context_api import create_handoff_packet, HandoffPacket
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime

from archivist.core.trajectory import search_tips, tip_rows_to_strings
from archivist.retrieval.context_packer import pack_context
from archivist.retrieval.rlm_retriever import recursive_retrieve
from archivist.retrieval.session_store import get_session_store
from archivist.utils.tokenizer import count_tokens

logger = logging.getLogger("archivist.context_api")

# INIT-004/SPEC-004 — coach-oriented defaults (explicit caller max_tokens wins)
NORMAL_DEFAULT_MAX_TOKENS = 2000
BOOTSTRAP_DEFAULT_MAX_TOKENS = 400
BOOTSTRAP_MODES = frozenset({"normal", "bootstrap"})


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ContextChunk:
    """A single packed memory chunk in a RelevantContext."""

    memory_id: str
    text: str
    score: float
    tier: str  # 'l0' | 'l1' | 'l2' | 'ephemeral'
    file_path: str
    date: str
    agent_id: str
    # INIT-003/SPEC-005 — optional coach provenance axes (safe fields only)
    namespace: str = ""
    subject: str = ""
    purpose: str = ""
    sensitivity: str = ""
    source: str = ""
    confidence: float | str | None = None
    statement_kind: str = ""


@dataclass
class RelevantContext:
    """Token-budgeted assembled context for an agent query."""

    answer: str
    """LLM synthesis when available; empty string otherwise."""

    sources: list[ContextChunk]
    """Packed, token-budgeted memory chunks."""

    graph_facts: list[str]
    """Entity facts from the knowledge graph relevant to the query."""

    tips: list[str]
    """Procedural tips for the query's agent."""

    total_tokens: int
    """Total tokens consumed by sources (answer not counted)."""

    budget_tokens: int
    """The max_tokens budget that was applied."""

    over_budget: bool
    """True when the full result set would have exceeded the budget."""

    tier_distribution: dict[str, int]
    """Breakdown of how many chunks were packed at each tier level."""

    token_savings_pct: float
    """Estimated savings vs returning all results at L2 (0–100)."""

    provenance: list[str]
    """Memory IDs of all sources used (ids only — never secrets)."""

    pack_policy: str
    """The tier-packing policy that was applied."""

    memories: list[dict] = field(default_factory=list)
    """INIT-003/SPEC-005 canonical recall shape: [{id, text, score, provenance}]."""

    mode: str = "normal"
    """INIT-004/SPEC-004 — ``normal`` (budgeted recall) or ``bootstrap`` (session start)."""


@dataclass
class HandoffPacket:
    """Structured context bundle for agent-to-agent task transfer."""

    from_agent: str
    to_agent: str
    session_summary: str
    """Narrative summary of what the sending agent accomplished."""

    active_goals: list[str]
    """Task descriptions from trajectories with outcome='in_progress'."""

    open_questions: list[str]
    """Tips in category='recovery' that may need follow-up."""

    key_memory_ids: list[str]
    """Top hotness + outcome-adjusted memory IDs to seed the receiving agent."""

    knowledge_snapshot: dict
    """Top entities and facts from the knowledge graph."""

    token_count: int
    created_at: str

    ephemeral_notes: list[dict] = field(default_factory=list)
    """Flushed SessionStore entries from the sending agent's session."""


# ---------------------------------------------------------------------------
# get_relevant_context()
# ---------------------------------------------------------------------------


def resolve_context_max_tokens(
    mode: str = "normal",
    max_tokens: int | None = None,
) -> int:
    """Resolve the effective token budget for get_context.

    Explicit ``max_tokens`` always wins. Otherwise apply coach-oriented defaults:
    ``NORMAL_DEFAULT_MAX_TOKENS`` for normal mode and
    ``BOOTSTRAP_DEFAULT_MAX_TOKENS`` for bootstrap (INIT-004/SPEC-004).
    """
    if max_tokens is not None:
        return max(1, int(max_tokens))
    if (mode or "normal").strip().lower() == "bootstrap":
        return BOOTSTRAP_DEFAULT_MAX_TOKENS
    return NORMAL_DEFAULT_MAX_TOKENS


def _truncate_to_token_budget(text: str, max_tokens: int) -> tuple[str, int]:
    """Return ``(text, token_count)`` clipped to *max_tokens* (char-ratio estimate)."""
    if max_tokens <= 0 or not text:
        return "", 0
    tokens = count_tokens(text)
    if tokens <= max_tokens:
        return text, tokens
    # Approximate clip then refine — avoid importing tiktoken encode/decode here.
    ratio = max_tokens / max(tokens, 1)
    clipped = text[: max(1, int(len(text) * ratio))]
    while clipped and count_tokens(clipped) > max_tokens:
        clipped = clipped[: max(0, len(clipped) - 32)]
    if clipped and not clipped.endswith("…"):
        clipped = clipped.rstrip() + "…"
    return clipped, count_tokens(clipped)


async def _get_bootstrap_context(
    agent_id: str,
    namespace: str,
    max_tokens: int,
) -> RelevantContext:
    """Compact session-start payload (wake_up spirit) without promoting wake_up.

    Uses identity / critical pointers + namespace map slice from the existing
    wake-up builder. Does **not** invent ``memories[]`` rows — empty is success
    (GR-CE-003 / INIT-004/SPEC-004).
    """
    from archivist.storage.compressed_index import (
        build_wake_up_context,
        format_wake_up_text,
    )

    # INIT-004/SPEC-007 M2 — never serve stale wake-up cache on coach bootstrap;
    # live build so suppress/supersede visibility applies immediately.
    wake_ctx = await build_wake_up_context(namespace, agent_id=agent_id)

    # Relabel for core consumers — same spirit, not a novel / evidence dump.
    raw_text = format_wake_up_text(wake_ctx, agent_id=agent_id)
    raw_text = raw_text.replace("## Wake-Up Context", "## Bootstrap Context", 1)
    body, total_tokens = _truncate_to_token_budget(raw_text, max_tokens)

    tips = [t for t in (wake_ctx.get("fleet_tips") or []) if t]
    # Keep tips inside the same budget when they would push over.
    tip_budget_left = max(0, max_tokens - total_tokens)
    kept_tips: list[str] = []
    for tip in tips:
        tip_tokens = count_tokens(tip)
        if tip_tokens <= tip_budget_left:
            kept_tips.append(tip)
            tip_budget_left -= tip_tokens
            total_tokens += tip_tokens

    return RelevantContext(
        answer=body,
        sources=[],
        graph_facts=[],
        tips=kept_tips,
        total_tokens=total_tokens,
        budget_tokens=max_tokens,
        over_budget=count_tokens(raw_text) > max_tokens,
        tier_distribution={},
        token_savings_pct=0.0,
        provenance=[],
        pack_policy="bootstrap",
        memories=[],
        mode="bootstrap",
    )


async def get_relevant_context(
    agent_id: str,
    task_description: str,
    max_tokens: int | None = None,
    namespace: str = "",
    tier_policy: str = "adaptive",
    include_graph: bool = True,
    include_tips: bool = True,
    include_hotness: bool = True,
    extra_memory_ids: list[str] | None = None,
    subject: str = "",
    purpose: str = "",
    sensitivity: str = "",
    mode: str = "normal",
    reference_time: str = "",
    as_of: str = "",
    limit: int | None = None,
) -> RelevantContext:
    """Assemble minimal, token-budgeted context for *agent_id* and *task_description*.

    This is the canonical single-call replacement for:
      ``archivist_search`` + ``archivist_tips`` + ``archivist_context_check``

    The function:
    1. Calls the full retrieval pipeline (vector + BM25 + graph + hotness).
    2. Optionally fetches procedural tips for the agent.
    3. Optionally injects extra memory IDs (e.g. from a handoff packet).
    4. Returns a ``RelevantContext`` struct with packing metadata.

    Args:
        agent_id: The agent requesting context.
        task_description: Free-form description of the current task / query.
        max_tokens: Hard budget for packed sources. When omitted, uses the
            coach-oriented default for *mode* (INIT-004/SPEC-004). Explicit
            values always win.
        namespace: Limit retrieval to this namespace (empty = all).
        tier_policy: One of 'adaptive' (default), 'l0_first', 'l2_first'.
        include_graph: When True, include entity-fact strings from KG.
        include_tips: When True, include relevant procedural tips.
        include_hotness: When True, hotness scoring is applied to results.
        extra_memory_ids: Additional memory IDs to inject as context
            (e.g. from HandoffPacket.key_memory_ids).
        subject: Optional pre-rank subject filter (INIT-003/SPEC-005).
        purpose: Optional pre-rank purpose filter; empty = no restriction.
        sensitivity: Optional pre-rank sensitivity filter.
        mode: ``normal`` (default) or ``bootstrap`` session-start compact
            payload (INIT-004/SPEC-004). Empty ``memories[]`` is success when
            nothing matches (GR-CE-003).

    Returns:
        :class:`RelevantContext` ready to format as a system prompt prefix.
    """
    from archivist.core.config import CONTEXT_L0_BUDGET_SHARE, CONTEXT_MIN_FULL_RESULTS
    from archivist.retrieval.retrieval_filters import build_stable_memories

    mode_norm = (mode or "normal").strip().lower()
    if mode_norm not in BOOTSTRAP_MODES:
        mode_norm = "normal"
    resolved_budget = resolve_context_max_tokens(mode=mode_norm, max_tokens=max_tokens)

    if mode_norm == "bootstrap":
        return await _get_bootstrap_context(
            agent_id=agent_id,
            namespace=namespace or "",
            max_tokens=resolved_budget,
        )

    # --- Step 1: run the full retrieval pipeline ---
    retrieve_kwargs: dict = dict(
        query=task_description,
        agent_id=agent_id,
        namespace=namespace,
        max_tokens=resolved_budget,
        refine=False,
        tier=tier_policy if tier_policy in ("l0", "l1", "l2") else "l2",
        pack_policy=tier_policy,
        include_hotness=include_hotness,
        subject=subject or "",
        purpose=purpose or "",
        sensitivity=sensitivity or "",
    )
    if reference_time:
        retrieve_kwargs["reference_time"] = reference_time
    if as_of:
        retrieve_kwargs["as_of"] = as_of
    if limit is not None:
        retrieve_kwargs["limit"] = limit

    async def _fetch_tips_async() -> list[str]:
        try:
            tip_rows = await search_tips(
                agent_id=agent_id,
                limit=5,
                query=task_description or "",
                record_usage=True,
            )
            return tip_rows_to_strings(tip_rows)
        except Exception as e:
            logger.debug("tips fetch failed: %s", e)
            return []

    # INIT-034/SPEC-004: overlap procedural tips lookup with recursive_retrieve
    # so SQLite tip search never adds serial latency to get_relevant_context().
    if include_tips:
        import asyncio

        retrieval_result, tips = await asyncio.gather(
            recursive_retrieve(**retrieve_kwargs),
            _fetch_tips_async(),
        )
    else:
        retrieval_result = await recursive_retrieve(**retrieve_kwargs)
        tips = []

    raw_sources = retrieval_result.get("sources", [])
    answer = retrieval_result.get("answer", "")
    ctx_status = retrieval_result.get("retrieval_trace", {}).get("context_status", {})
    over_budget = retrieval_result.get("over_budget", False)
    tier_dist = ctx_status.get("tier_distribution", {})
    savings_pct = ctx_status.get("token_savings_pct", 0.0)

    # --- Step 2: inject extra_memory_ids if provided ---
    if extra_memory_ids:
        existing_ids = {str(r.get("id", r.get("qdrant_id", ""))) for r in raw_sources}
        for mid in extra_memory_ids:
            if mid not in existing_ids:
                raw_sources.append(
                    {
                        "id": mid,
                        "qdrant_id": mid,
                        "text": f"[pinned memory: {mid}]",
                        "tier_text": f"[pinned memory: {mid}]",
                        "score": 0.0,
                        "file_path": "",
                        "date": "",
                        "agent_id": agent_id,
                        "_packed_tier": "l2",
                    }
                )

    # --- Step 3: re-pack if we have extra IDs or need a fresh budget pass ---
    if extra_memory_ids and raw_sources:
        packed = pack_context(
            raw_sources,
            max_tokens=resolved_budget,
            tier_policy=tier_policy,
            l0_budget_share=CONTEXT_L0_BUDGET_SHARE,
            min_full_results=CONTEXT_MIN_FULL_RESULTS,
            query=task_description,
            reference_time=reference_time or as_of,
        )
        packed_sources = packed.sources
        total_tokens = packed.total_tokens
        over_budget = packed.over_budget
        tier_dist = packed.tier_distribution
        savings_pct = packed.token_savings_pct
    else:
        packed_sources = raw_sources
        total_tokens = sum(
            count_tokens(r.get("tier_text") or r.get("text", "")) for r in packed_sources
        )

    # --- Step 4: extract graph facts ---
    graph_facts: list[str] = []
    if include_graph:
        try:
            seen_facts: set[str] = set()

            def _add_fact_text(txt: str) -> None:
                cleaned = (txt or "").strip()
                if cleaned and cleaned not in seen_facts:
                    seen_facts.add(cleaned)
                    graph_facts.append(cleaned)

            rt = retrieval_result.get("retrieval_trace", {})
            raw_facts = rt.get("graph_context", [])
            for item in raw_facts:
                if isinstance(item, dict):
                    _add_fact_text(item.get("text") or item.get("fact") or "")
                elif isinstance(item, str):
                    _add_fact_text(item)
                else:
                    _add_fact_text(str(item))

            # Entity facts injected by rlm_retriever live on sources
            # (file_type == "entity_fact") and per-hit graph_context lists.
            for src in raw_sources:
                if not isinstance(src, dict):
                    continue
                if src.get("file_type") == "entity_fact":
                    _add_fact_text(str(src.get("text") or ""))
                gc = src.get("graph_context")
                if isinstance(gc, list):
                    for gitem in gc:
                        if isinstance(gitem, dict):
                            _add_fact_text(str(gitem.get("text") or gitem.get("fact") or ""))
                        elif isinstance(gitem, str):
                            _add_fact_text(gitem)
        except Exception as e:
            logger.debug("graph_facts extraction failed: %s", e)

    # --- Step 4b (INIT-035/SPEC-002): reserve budget for graph_facts & framing ---
    # Downstream clients (e.g. MCP callers assembling `[Memory N | date=...]`)
    # add ~16 tokens of header framing per source and append `[Knowledge Graph Facts]`
    # from the remaining `max_tokens` headroom. When `graph_facts` are present or
    # sources+framing exceed `resolved_budget`, re-pack `raw_sources` into the
    # remaining budget so `graph_facts` are never starved and tail sources are
    # never clipped, while preserving every real `memory_id` in `sources`.
    if raw_sources and resolved_budget >= 800:
        framing_reserve = min(len(packed_sources) * 16, int(resolved_budget * 0.08))
        facts_tokens = 0
        if graph_facts:
            facts_block = "[Knowledge Graph Facts]\n" + "\n".join(f"- {f}" for f in graph_facts)
            facts_tokens = min(
                count_tokens(facts_block) + 8,
                max(120, int(resolved_budget * 0.25)),
            )
            # If graph_facts alone exceed the 25% cap, trim lowest-priority tail facts
            if count_tokens(facts_block) + 8 > facts_tokens:
                trimmed_facts: list[str] = []
                acc_toks = count_tokens("[Knowledge Graph Facts]\n") + 8
                for f in graph_facts:
                    ft = count_tokens(f"- {f}\n")
                    if acc_toks + ft > facts_tokens and trimmed_facts:
                        break
                    trimmed_facts.append(f)
                    acc_toks += ft
                graph_facts = trimmed_facts
                facts_tokens = acc_toks

        if total_tokens + framing_reserve + facts_tokens > resolved_budget:
            source_budget = max(200, resolved_budget - framing_reserve - facts_tokens)
            _prefer_u = bool(
                retrieval_result.get("retrieval_trace", {})
                .get("cognitive_assist", {})
                .get("prefer_user_turns", False)
            )
            repacked = pack_context(
                raw_sources,
                max_tokens=source_budget,
                tier_policy=tier_policy,
                l0_budget_share=CONTEXT_L0_BUDGET_SHARE,
                min_full_results=CONTEXT_MIN_FULL_RESULTS,
                query=task_description,
                reference_time=reference_time or as_of,
                prefer_user_turns=_prefer_u,
            )
            packed_sources = repacked.sources
            total_tokens = repacked.total_tokens
            over_budget = repacked.over_budget
            tier_dist = repacked.tier_distribution
            savings_pct = repacked.token_savings_pct

    # --- Step 5: procedural tips already fetched concurrently in Step 1 ---

    # --- Build output ---
    chunks = [
        ContextChunk(
            memory_id=str(r.get("id", r.get("qdrant_id", ""))),
            text=r.get("tier_text") or r.get("text", ""),
            score=float(r.get("score", 0.0)),
            tier=r.get("_packed_tier", "l2"),
            file_path=r.get("file_path", ""),
            date=r.get("date", ""),
            agent_id=r.get("agent_id", ""),
            namespace=str(r.get("namespace", "") or ""),
            subject=str(r.get("subject", "") or ""),
            purpose=str(r.get("purpose", "") or ""),
            sensitivity=str(r.get("sensitivity", "") or ""),
            source=str(r.get("source", "") or ""),
            confidence=r.get("confidence"),
            statement_kind=str(r.get("statement_kind", "") or ""),
        )
        for r in packed_sources
    ]

    provenance = [c.memory_id for c in chunks if c.memory_id]
    memories = build_stable_memories(
        [
            {
                "id": c.memory_id,
                "text": c.text,
                "score": c.score,
                "namespace": c.namespace,
                "subject": c.subject,
                "purpose": c.purpose,
                "sensitivity": c.sensitivity,
                "source": c.source,
                "confidence": c.confidence,
                "statement_kind": c.statement_kind,
                "agent_id": c.agent_id,
                "date": c.date,
                "file_path": c.file_path,
                "tier": c.tier,
            }
            for c in chunks
        ]
    )

    return RelevantContext(
        answer=answer,
        sources=chunks,
        graph_facts=graph_facts,
        tips=tips,
        total_tokens=total_tokens,
        budget_tokens=resolved_budget,
        over_budget=over_budget,
        tier_distribution=tier_dist,
        token_savings_pct=float(savings_pct),
        provenance=provenance,
        pack_policy=tier_policy,
        memories=memories,
        mode="normal",
    )


def format_context_for_prompt(ctx: RelevantContext, include_tips: bool = True) -> str:
    """Render a ``RelevantContext`` as a compact system-prompt prefix.

    Suitable for injection at the top of an agent's context window before
    its task instructions. Wraps recalled memory chunks in ``<archivist_memory>``
    structural boundaries (SECFIND-013) so planted instructions inside retrieved
    notes remain untrusted data rather than instructions.
    """
    from archivist.security.firewall import _escape_memory_body, frame_memories

    lines: list[str] = []

    if ctx.answer:
        lines.append(f"## Memory Answer\n{_escape_memory_body(ctx.answer)}")

    if ctx.sources:
        lines.append("## Relevant Memories")
        framed_items: list[dict[str, str]] = []
        for i, chunk in enumerate(ctx.sources, 1):
            meta = f"[{chunk.tier.upper()}]"
            if chunk.date:
                meta += f" {chunk.date}"
            if chunk.agent_id:
                meta += f" (agent: {chunk.agent_id})"
            framed_items.append(
                {
                    "id": chunk.memory_id or f"m{i}",
                    "scope": chunk.namespace or "default",
                    "trust_tier": "T1_AGENT",
                    "text": f"{i}. {meta}\n{chunk.text}",
                }
            )
        lines.append(frame_memories(framed_items))

    if ctx.graph_facts:
        lines.append("## Knowledge Graph Facts")
        lines.extend(f"- {_escape_memory_body(f)}" for f in ctx.graph_facts[:10])

    if include_tips and ctx.tips:
        lines.append("## Procedural Tips")
        lines.extend(f"- {_escape_memory_body(t)}" for t in ctx.tips)

    lines.append(
        f"\n---\n_Context: {ctx.total_tokens}/{ctx.budget_tokens} tokens "
        f"({ctx.token_savings_pct:.1f}% savings vs full-L2)_"
    )

    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# create_handoff_packet()
# ---------------------------------------------------------------------------


async def create_handoff_packet(
    agent_id: str,
    session_id: str,
    receiving_agent_id: str,
    max_tokens: int = 4000,
    namespace: str = "",
) -> HandoffPacket:
    """Package goal + progress + key memories for agent-to-agent transfer.

    Args:
        agent_id: The sending agent's ID.
        session_id: The session being handed off.
        receiving_agent_id: The agent that will receive this packet.
        max_tokens: Token budget for the key_memory_ids context window.
        namespace: Namespace scope for memory retrieval.

    Returns:
        :class:`HandoffPacket` ready for ``archivist_receive_handoff``.
    """
    from archivist.core.hotness import get_hotness_scores
    from archivist.storage.sqlite_pool import pool

    now_iso = datetime.now(UTC).isoformat()

    # --- 1. Session narrative summary ---
    session_summary = ""
    try:
        from archivist.core.trajectory import session_end_summary

        summary_result = await session_end_summary(agent_id=agent_id, session_id=session_id)
        session_summary = summary_result.get("summary", "")
    except Exception as e:
        logger.debug("handoff session_summary failed: %s", e)

    # --- 2. Active goals from trajectories ---
    active_goals: list[str] = []
    try:
        from archivist.core.trajectory import _ensure_trajectory_schema

        _ensure_trajectory_schema()
        rows = await pool.fetchall(
            "SELECT task_description FROM trajectories "
            "WHERE agent_id=? AND outcome='in_progress' ORDER BY created_at DESC LIMIT 10",
            (agent_id,),
        )
        active_goals = [r["task_description"] for r in rows if r["task_description"]]
    except Exception as e:
        logger.debug("handoff active_goals failed: %s", e)

    # --- 3. Recovery tips ---
    # INIT-007/SPEC-002: recovery tips also use tip_text via shared helper
    open_questions: list[str] = []
    try:
        tip_rows = await search_tips(agent_id=agent_id, category="recovery", limit=10)
        open_questions = tip_rows_to_strings(tip_rows)
    except Exception as e:
        logger.debug("handoff tips failed: %s", e)

    # --- 4. Top hotness memory IDs (namespace-scoped when namespace is set) ---
    key_memory_ids: list[str] = []
    try:
        if namespace:
            rows = await pool.fetchall(
                "SELECT mh.memory_id FROM memory_hotness mh "
                "JOIN memory_chunks mc ON mc.qdrant_id = mh.memory_id "
                "WHERE mc.namespace = ? AND mc.is_excluded = 0 "
                "AND COALESCE(mc.is_suppressed, 0) = 0 "
                "ORDER BY mh.score DESC LIMIT 20",
                (namespace,),
            )
        else:
            rows = await pool.fetchall(
                "SELECT mh.memory_id FROM memory_hotness mh "
                "LEFT JOIN memory_chunks mc ON mc.qdrant_id = mh.memory_id "
                "WHERE (mc.qdrant_id IS NULL "
                "       OR (mc.is_excluded = 0 AND COALESCE(mc.is_suppressed, 0) = 0)) "
                "ORDER BY mh.score DESC LIMIT 20",
            )
        candidates = [r["memory_id"] for r in rows]
        scores = await get_hotness_scores(candidates)
        key_memory_ids = sorted(candidates, key=lambda mid: scores.get(mid, 0.0), reverse=True)[:10]
    except Exception as e:
        logger.debug("handoff key_memory_ids failed: %s", e)

    # --- 5. Knowledge snapshot: top entities + facts ---
    knowledge_snapshot: dict = {"entities": [], "facts": []}
    try:
        entity_rows = await pool.fetchall(
            "SELECT name, entity_type, mention_count FROM entities "
            "WHERE namespace=? OR namespace='user:global' "
            "ORDER BY mention_count DESC LIMIT 15",
            (namespace or "user:global",),
        )
        knowledge_snapshot["entities"] = [
            {"name": r["name"], "type": r["entity_type"], "mentions": r["mention_count"]}
            for r in entity_rows
        ]
        if namespace:
            fact_rows = await pool.fetchall(
                "SELECT e.name AS entity_name, f.fact_text "
                "FROM facts f "
                "JOIN entities e ON e.id = f.entity_id "
                "WHERE f.is_active = 1 AND COALESCE(f.is_suppressed, 0) = 0 "
                "AND f.confidence >= 0.7 "
                "AND (e.namespace = ? OR e.namespace = 'user:global' OR e.namespace = 'global') "
                "AND f.namespace = ? "
                "ORDER BY f.created_at DESC LIMIT 20",
                (namespace, namespace),
            )
        else:
            fact_rows = await pool.fetchall(
                "SELECT e.name AS entity_name, f.fact_text "
                "FROM facts f "
                "JOIN entities e ON e.id = f.entity_id "
                "WHERE f.is_active = 1 AND COALESCE(f.is_suppressed, 0) = 0 "
                "AND f.confidence >= 0.7 "
                "ORDER BY f.created_at DESC LIMIT 20",
            )
        knowledge_snapshot["facts"] = [f"[{r['entity_name']}] {r['fact_text']}" for r in fact_rows]
    except Exception as e:
        logger.debug("handoff knowledge_snapshot failed: %s", e)

    # --- 6. Flush ephemeral session store ---
    ephemeral_notes: list[dict] = []
    try:
        ss = get_session_store()
        ephemeral_notes = ss.flush(agent_id, session_id)
    except Exception as e:
        logger.debug("handoff session_store flush failed: %s", e)

    # --- Build packet and measure tokens ---
    packet_text = (
        f"{session_summary}\n"
        + "\n".join(active_goals)
        + "\n".join(open_questions)
        + " ".join(key_memory_ids)
    )
    token_count = count_tokens(packet_text)

    return HandoffPacket(
        from_agent=agent_id,
        to_agent=receiving_agent_id,
        session_summary=session_summary,
        active_goals=active_goals,
        open_questions=open_questions,
        key_memory_ids=key_memory_ids,
        knowledge_snapshot=knowledge_snapshot,
        token_count=token_count,
        created_at=now_iso,
        ephemeral_notes=ephemeral_notes,
    )


async def receive_handoff_packet(
    packet: HandoffPacket,
    receiving_agent_id: str,
    session_id: str,
) -> dict:
    """Inject a HandoffPacket as ephemeral session memory for the receiving agent.

    Stores the session summary and active goals in the SessionStore so they
    are immediately available via ``get_relevant_context()`` for the new session.

    Returns a summary dict describing what was injected.
    """
    ss = get_session_store()
    injected: list[str] = []

    if packet.session_summary:
        ss.put(receiving_agent_id, session_id, "handoff_summary", packet.session_summary)
        injected.append("handoff_summary")

    for i, goal in enumerate(packet.active_goals):
        key = f"handoff_goal_{i}"
        ss.put(receiving_agent_id, session_id, key, goal)
        injected.append(key)

    for i, q in enumerate(packet.open_questions):
        key = f"handoff_recovery_{i}"
        ss.put(receiving_agent_id, session_id, key, q)
        injected.append(key)

    for note in packet.ephemeral_notes:
        key = f"handoff_note_{note.get('key', '')}"
        ss.put(receiving_agent_id, session_id, key, note.get("value", ""))
        injected.append(key)

    return {
        "from_agent": packet.from_agent,
        "to_agent": receiving_agent_id,
        "session_id": session_id,
        "injected_keys": injected,
        "key_memory_ids": packet.key_memory_ids,
        "knowledge_snapshot": packet.knowledge_snapshot,
        "token_count": packet.token_count,
    }
