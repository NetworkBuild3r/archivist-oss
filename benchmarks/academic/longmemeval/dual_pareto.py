"""Sealed 500-Q LongMemEval_S Dual-Pareto Runner with First-Class DGX Spark Support (SPEC-016).

Evaluates Archivist v3's two Stage 1A operating points (plus Memory Firewall OFF
control) on ``LongMemEval_S`` using Wave 3B's single-file ``SqliteRepository`` +
``UnifiedRetrievalPipeline`` + ``AsyncSessionConsolidator`` (zero Qdrant needed):

  1. ``zero_llm_local_default``      — $0 ingest, SQLite WAL+FTS5+sqlite-vec+ONNX, Firewall ON
  2. ``one_pass_async_consolidated`` — 1-pass batched session consolidator, Firewall ON
  3. ``firewall_off_control``        — Zero-LLM local with Firewall bypassed (<0.5% delta proof)

First-class local OpenAI-compatible support (DGX Spark / vLLM / SGLang / Ollama / llama.cpp):
  - ``--base-url`` / ``ARCHIVIST_EVAL_BASE_URL`` / ``OPENAI_BASE_URL``
  - ``--judge-base-url`` / ``ARCHIVIST_EVAL_JUDGE_BASE_URL`` (defaults to ``--base-url``)
  - ``--model`` and ``--judge-model``
  - Optional ``--api-key`` (defaults to ``"local"`` on local servers — never fails on missing
    ``OPENAI_API_KEY``), bounded ``--concurrency`` + retries/backoff, ``$0`` local cost
    tracking alongside token counts & tok/s throughput.
  - Strict cache-key isolation on ``(model, judge_model, backend_id, prompt_hash)`` so local
    DGX Spark runs and cloud runs never cross-contaminate cached outputs.
  - Honest provenance in JSON & Markdown reports (``backend_kind``, generator & judge IDs,
    and comparability caveat when judge differs from pinned ``gpt-4o-2024-08-06``).
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import logging
import os
import re
import sys
import tempfile
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from benchmarks.academic.longmemeval.adapter import (
    DEFAULT_CACHE_DIR,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_MAX_TOKENS,
    _append_checkpoint_jsonl,
    _format_packed_context,
    _get_judge_prompt,
    _judge_prompt_template_hash,
    _load_checkpoint_jsonl,
    _load_data,
    _ndcg_at_k,
    _recall_at_k,
    _sessions_to_markdown,
    map_sources_to_session_ids,
)
from benchmarks.academic.longmemeval.endpoints import (
    DEFAULT_CONCURRENCY,
    EvalEndpointConfig,
    OpenAICompatEvalClient,
)
from benchmarks.academic.longmemeval.remote_client import (
    DEFAULT_NAMESPACE_PREFIX,
    DEFAULT_OUTBOX_POLL_TIMEOUT,
    DEFAULT_OUTBOX_WAIT_SECONDS,
    DEFAULT_REMOTE_AGENT_ID,
    DEFAULT_REMOTE_RETRIEVAL_TOOL,
    VALID_REMOTE_RETRIEVAL_TOOLS,
    McpToolError,
    RemoteArchivistClient,
    RemoteArchivistConfig,
    RemoteMcpSession,
    format_remote_retrieval,
)
from benchmarks.cache import DiskCache, SpendTracker
from benchmarks.codemembench.schema import atomic_write_text
from benchmarks.env_loader import load_repo_env
from benchmarks.stats import (
    MIN_N_FOR_CI,
    build_run_manifest,
    compute_pareto_frontier,
    maybe_ci,
    mcnemar_exact_test,
    percentile,
    wilson_ci,
)

load_repo_env()

logger = logging.getLogger("archivist.benchmark.dual_pareto")

OPERATING_POINTS: tuple[str, ...] = (
    "zero_llm_local_default",
    "one_pass_async_consolidated",
    "firewall_off_control",
)
REMOTE_OPERATING_POINT = "remote_mcp"
ZERO_LLM_SINGLE_STORE_ALIAS = "zero_llm_single_store"
ALL_OPERATING_POINTS: tuple[str, ...] = (
    *OPERATING_POINTS,
    ZERO_LLM_SINGLE_STORE_ALIAS,
    REMOTE_OPERATING_POINT,
)

_ANSWER_SYSTEM_PROMPT = (
    "You are a concise, accurate personal memory assistant. Answer the user's "
    "question using ONLY the retrieved memory context provided. If the context "
    "does not contain enough information to answer the question, explicitly "
    "state that the information is not available in your memory."
)

_INDEX_QUERY_PLANNER_SYSTEM = (
    "You are an agent querying an Archivist memory store. You are shown the "
    "Memory Index (a navigational map of entities and topics in memory — NOT "
    "evidence) and a user question. Output 1 or 2 concise search queries (one "
    "per line, no numbering, bullets, or explanation) to pass to "
    "archivist_get_context so you retrieve all relevant memories. "
    "Preserve the user's exact question intent without guessing unstated facts "
    "or including agent IDs (e.g. longmemeval-bench). Add exact entity or topic "
    "names from the Memory Index ONLY when they clearly match the question; "
    "if none match, output the user's question verbatim. Output 2 queries only "
    "when the question compares, orders, or aggregates across two distinct "
    "events or topics; otherwise output 1 query."
)


def _parse_planned_queries(raw_plan: str, fallback: str) -> list[str]:
    """Extract 1–2 clean search queries from the index-guided query planner."""
    queries: list[str] = []
    seen: set[str] = set()
    for line in (raw_plan or "").splitlines():
        q = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip("\"'`")
        if not q or len(q) < 3:
            continue
        key = q.lower()
        if key not in seen:
            seen.add(key)
            queries.append(q)
        if len(queries) >= 2:
            break
    return queries or [fallback]


def _merge_remote_retrievals(raw_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge 1–2 ``archivist_get_context`` / ``search`` payloads by interleaved rank."""
    if len(raw_list) == 1:
        return raw_list[0]
    merged_sources: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    # Interleave rank 0 from q1, rank 0 from q2, rank 1 from q1, ...
    source_lists: list[list[dict[str, Any]]] = []
    for raw in raw_list:
        items = raw.get("sources") or raw.get("memories") or raw.get("results") or []
        source_lists.append([s for s in items if isinstance(s, dict)])
    max_len = max((len(lst) for lst in source_lists), default=0)
    for idx in range(max_len):
        for lst in source_lists:
            if idx >= len(lst):
                continue
            item = lst[idx]
            mid = str(
                item.get("memory_id") or item.get("id") or item.get("qdrant_id") or ""
            ).strip()
            dedup_key = mid or str(item.get("text") or "")[:120]
            if dedup_key in seen_ids:
                continue
            seen_ids.add(dedup_key)
            merged_sources.append(item)
    merged_facts: list[str] = []
    seen_facts: set[str] = set()
    for raw in raw_list:
        for f in raw.get("graph_facts") or []:
            fs = str(f).strip()
            if fs and fs not in seen_facts:
                seen_facts.add(fs)
                merged_facts.append(fs)
    out = dict(raw_list[0])
    out["sources"] = merged_sources
    if "memories" in out:
        out["memories"] = merged_sources
    if merged_facts:
        out["graph_facts"] = merged_facts
    return out


DGX_SPARK_HELP_EPILOG = """
DGX Spark (local OpenAI-compatible vLLM / SGLang / Ollama / llama.cpp) $0 cloud spend example:

  # 1. Download sealed 500-Q LongMemEval_S dataset (once):
  mkdir -p data/longmemeval .benchmarks
  curl -fsSL -o data/longmemeval/longmemeval_s_cleaned.json \\
    https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json

  # 2. Run full 500-Q Dual-Pareto evaluation on local DGX Spark ($0 cloud spend, resumable):
  python -m benchmarks.academic.longmemeval.dual_pareto \\
    --data-file data/longmemeval/longmemeval_s_cleaned.json \\
    --base-url http://127.0.0.1:8000/v1 \\
    --model Qwen/Qwen2.5-72B-Instruct \\
    --judge-model Qwen/Qwen2.5-72B-Instruct \\
    --max-tokens-sweep 2000,4000,8000 \\
    --concurrency 8 \\
    --cache-dir .benchmarks/cache \\
    --checkpoint-dir .benchmarks/checkpoints_dgx \\
    --output .benchmarks/v3_longmemeval_s_500q_dgx.json \\
    --markdown-output .benchmarks/v3_longmemeval_s_500q_dgx.md

  # 3. Benchmark a live remote K8s Archivist MCP deployment (--archivist-url):
  ARCHIVIST_API_KEY=... python -m benchmarks.academic.longmemeval.dual_pareto \\
    --data-file data/longmemeval/longmemeval_s_cleaned.json \\
    --archivist-url http://127.0.0.1:3100 \\
    --base-url http://127.0.0.1:11434/v1 \\
    --model Qwen/Qwen3.6-35B-A3B \\
    --judge-model Qwen/Qwen3.6-35B-A3B \\
    --max-tokens 4000 \\
    --concurrency 4 \\
    --cache-dir .benchmarks/cache_remote \\
    --checkpoint-dir .benchmarks/checkpoints_remote \\
    --output .benchmarks/remote_mcp_longmemeval_s.json \\
    --markdown-output .benchmarks/remote_mcp_longmemeval_s.md
"""


def _parse_question_date_iso(raw_date: str) -> str | None:
    """Convert LongMemEval date strings like ``2023/05/30 (Tue) 14:00`` to ISO UTC."""
    s = (raw_date or "").strip()
    if not s:
        return None
    m = re.match(r"^(\d{4})[/-](\d{2})[/-](\d{2})(?:[^0-9]*(\d{2}):(\d{2}))?", s)
    if not m:
        return None
    yyyy, mm, dd = m.group(1), m.group(2), m.group(3)
    hh = m.group(4) or "12"
    mi = m.group(5) or "00"
    return f"{yyyy}-{mm}-{dd}T{hh}:{mi}:00+00:00"


def generate_synthetic_longmemeval_s(n: int = 500) -> list[dict[str, Any]]:
    """Generate a deterministic 500-Q LongMemEval_S-shaped dataset for offline dry-run checks."""
    qtypes = (
        "single-session-user",
        "single-session-assistant",
        "single-session-preference",
        "multi-session",
        "temporal-reasoning",
        "knowledge-update",
    )
    items: list[dict[str, Any]] = []
    for i in range(n):
        qtype = qtypes[i % len(qtypes)]
        is_abs = (i % 16) == 0
        qid = f"dryrun_{i:04d}_abs" if is_abs else f"dryrun_{i:04d}"
        s1 = f"sess_{i:04d}_bg"
        s2 = f"sess_{i:04d}_ev"
        key_val = f"emerald-falcon-{i:04d}"
        items.append(
            {
                "question_id": qid,
                "question_type": qtype,
                "question": f"What codename was assigned to milestone {i:04d}?",
                "question_date": "2024/06/15 (Sat) 12:00",
                "answer": "Not available in memory." if is_abs else key_val,
                "answer_session_ids": [] if is_abs else [s2],
                "haystack_session_ids": [s1, s2],
                "haystack_dates": [
                    "2024/05/01 (Wed) 09:00",
                    "2024/06/01 (Sat) 10:00",
                ],
                "haystack_sessions": [
                    [
                        {"role": "user", "content": f"Planning kickoff for milestone {i:04d}."},
                        {"role": "assistant", "content": "Acknowledged kickoff notes."},
                    ],
                    [
                        {
                            "role": "user",
                            "content": (
                                f"We discussed routine budget formatting for milestone {i:04d}."
                                if is_abs
                                else f"Confirmed final codename for milestone {i:04d} is {key_val}."
                            ),
                        },
                        {"role": "assistant", "content": "Saved to notes."},
                    ],
                ],
            }
        )
    return items


def _deterministic_consolidate_prompt(prompt: str) -> str:
    """Offline 1-pass structured consolidation stub for ``--dry-run`` verification."""
    # Extract a concise atomic fact from the chunk text inside <chunk_...> tags.
    chunk_texts = re.findall(r"<chunk_[^>]+>(.*?)</chunk_[^>]+>", prompt, flags=re.DOTALL)
    facts: list[dict[str, Any]] = []
    entities: list[dict[str, str]] = []
    for idx, raw in enumerate(chunk_texts[:4]):
        snippet = " ".join(raw.split())[:180]
        if snippet:
            ent = f"SessionNode_{idx}"
            entities.append({"name": ent, "entity_type": "concept"})
            facts.append(
                {
                    "entity": ent,
                    "subject": ent,
                    "predicate": "records",
                    "object": snippet[:80],
                    "fact_text": snippet,
                    "confidence": 0.9,
                }
            )
    return json.dumps(
        {
            "entities": entities,
            "facts": facts,
            "relationships": [],
            "summaries": [],
        }
    )


class _PassthroughFirewall:
    """Benchmark-only no-op firewall for the ``firewall_off_control`` arm (SPEC-016)."""

    def scan(self, text: str, *, trust_tier: Any) -> Any:
        from archivist.security.firewall import FirewallResult

        return FirewallResult(
            text=text,
            trust_tier=trust_tier,
            allowed=True,
            quarantined=False,
            redacted_count=0,
        )


async def _evaluate_single_question_v3(
    *,
    item: dict[str, Any],
    operating_point: str,
    max_tokens: int,
    search_limit: int,
    dry_run: bool,
    offline_embed: bool,
    eval_client: OpenAICompatEvalClient | None,
    spend_tracker: SpendTracker,
    onnx: Any | None = None,
) -> dict[str, Any]:
    """Evaluate one LongMemEval question in an isolated Wave 3B SqliteRepository."""
    from archivist.features.local_onnx import LocalOnnxConfig, LocalOnnxRuntime
    from archivist.lifecycle.consolidator import AsyncSessionConsolidator, ConsolidatorConfig
    from archivist.retrieval.pipeline import RetrievalRequest, UnifiedRetrievalPipeline
    from archivist.security.firewall import FirewallPolicy, MemoryFirewall
    from archivist.security.trust_tiers import TrustTier
    from archivist.storage.sqlite_repo import SqliteRepository
    from archivist.write.tiering import extract_l0_deterministic, extract_l1_query_window

    qid = str(item.get("question_id", ""))
    question = str(item.get("question", ""))
    answer_gt = str(item.get("answer", ""))
    question_type = str(item.get("question_type", "unknown"))
    question_date = str(item.get("question_date") or "").strip()
    ref_iso = _parse_question_date_iso(question_date)
    is_abstention = qid.endswith("_abs")
    sessions = item.get("haystack_sessions", [])
    dates = item.get("haystack_dates", [])
    raw_sids = item.get("haystack_session_ids") or []
    session_ids = (
        [str(s) for s in raw_sids]
        if len(raw_sids) == len(sessions)
        else [f"session-{si + 1:04d}" for si in range(len(sessions))]
    )

    firewall_enabled = operating_point != "firewall_off_control"
    consolidate_enabled = operating_point == "one_pass_async_consolidated"

    owns_onnx = onnx is None
    if onnx is None:
        onnx = LocalOnnxRuntime(
            LocalOnnxConfig(
                offline_deterministic=(dry_run or offline_embed),
                rerank_enabled=True,
            )
        )
    firewall: Any = (
        MemoryFirewall(policy=FirewallPolicy.REDACT) if firewall_enabled else _PassthroughFirewall()
    )

    scope = f"repo:longmemeval/{re.sub(r'[^A-Za-z0-9._-]', '_', qid)}"
    tenant_id = "longmemeval"
    md_files, fname_to_sid = _sessions_to_markdown(sessions, dates, qid, session_ids=session_ids)

    with tempfile.TemporaryDirectory(prefix="lme_dp_") as tmp_dir:
        db_path = Path(tmp_dir) / "question.db"
        repo = SqliteRepository(db_path=db_path, vector_dim=onnx.vector_dim)
        await repo.initialize()
        try:
            t_ing = time.perf_counter()
            ingest_llm_calls = 0
            chunk_to_sid: dict[str, str] = {}

            for si, (fname, content) in enumerate(md_files):
                sid = fname_to_sid.get(fname, session_ids[si])
                s_date = _parse_question_date_iso(dates[si] if si < len(dates) else "")
                if firewall_enabled:
                    fw_res = firewall.scan(content, trust_tier=TrustTier.T1_AGENT)
                    clean_text = fw_res.text
                    eff_tier = fw_res.trust_tier
                    q_reasons = fw_res.quarantine_reasons
                else:
                    clean_text = content
                    eff_tier = TrustTier.T1_AGENT
                    q_reasons = ()

                emb = await asyncio.to_thread(onnx.embed_one, clean_text)
                cid = f"s_{si:04d}"
                chunk_to_sid[cid] = sid
                await repo.upsert_chunk(
                    tenant_id=tenant_id,
                    scope_id=scope,
                    content=clean_text,
                    embedding=emb,
                    chunk_id=cid,
                    l0=extract_l0_deterministic(clean_text, max_tokens=100),
                    l1=extract_l1_query_window(clean_text, "", max_tokens=256),
                    kind="fact",
                    tags=(sid,),
                    trust_tier=eff_tier,
                    actor_id="longmemeval",
                    source_client="dual_pareto",
                    event_time=s_date,
                    valid_from=s_date,
                    quarantine_reasons=q_reasons,
                )

            if consolidate_enabled:

                async def _consolidate_llm(system_prompt: str, user_prompt: str) -> str:
                    nonlocal ingest_llm_calls
                    ingest_llm_calls += 1
                    if dry_run or eval_client is None:
                        return _deterministic_consolidate_prompt(user_prompt)
                    return await eval_client.chat_completion(
                        role="consolidate",
                        prompt=user_prompt,
                        system=system_prompt,
                        max_tokens=512,
                        temperature=0.0,
                        json_mode=True,
                        use_judge_endpoint=False,
                    )

                consolidator = AsyncSessionConsolidator(
                    repo,
                    config=ConsolidatorConfig(
                        enabled=True,
                        debounce_seconds=0.0,
                        batch_size=max(1, len(md_files)),
                        session_token_budget=16_000,
                        daily_token_budget=2_000_000,
                    ),
                    llm_fn=_consolidate_llm,
                )
                for cid in chunk_to_sid:
                    await consolidator.enqueue(
                        tenant_id=tenant_id,
                        scope_id=scope,
                        session_id=f"sess_{qid}",
                        chunk_id=cid,
                    )
                await consolidator.run_once(
                    tenant_id=tenant_id,
                    scope_id=scope,
                    session_id=f"sess_{qid}",
                )

            ingest_time_ms = round((time.perf_counter() - t_ing) * 1000.0, 2)

            pipeline = UnifiedRetrievalPipeline(
                repo,
                embed_fn=onnx.embed_one,
                rerank_fn=onnx.rerank,
                firewall=firewall,
            )
            t_ret = time.perf_counter()
            resp = await pipeline.retrieve(
                RetrievalRequest(
                    query=question,
                    tenant_id=tenant_id,
                    scopes=[scope],
                    max_tokens=max_tokens,
                    limit=search_limit,
                    reference_time=ref_iso,
                    enable_graph=consolidate_enabled,
                )
            )
            latency_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

            # Annotate sources with session_id for exact B3 retrieval scoring.
            enriched_sources: list[dict[str, Any]] = []
            for src in resp.sources:
                s_copy = dict(src)
                cid = str(s_copy.get("id", ""))
                if cid in chunk_to_sid:
                    s_copy["session_id"] = chunk_to_sid[cid]
                enriched_sources.append(s_copy)

            evidence_ids = {str(e) for e in item.get("answer_session_ids", [])}
            retrieved_sids = map_sources_to_session_ids(enriched_sources, session_ids, fname_to_sid)

            retrieval_metrics: dict[str, float] = {}
            if evidence_ids and not is_abstention:
                for k in (5, 10):
                    retrieval_metrics[f"recall@{k}"] = round(
                        _recall_at_k(retrieved_sids, evidence_ids, k), 4
                    )
                    retrieval_metrics[f"ndcg@{k}"] = round(
                        _ndcg_at_k(retrieved_sids, evidence_ids, k), 4
                    )

            # For firewall_off_control, disable read-side structural framing as well
            # so the control truly measures Firewall ON vs OFF delta.
            if firewall_enabled:
                context_text = resp.context or _format_packed_context(enriched_sources)
            else:
                context_text = _format_packed_context(enriched_sources)

            if dry_run:
                # Deterministic offline answer & judge for end-to-end harness verification.
                if is_abstention:
                    hypothesis = "This information is not available in my memory."
                    correct = True
                else:
                    found_gt = answer_gt.lower() in context_text.lower()
                    hypothesis = answer_gt if found_gt else "Not available in memory."
                    correct = found_gt
                spend_tracker.record_usage(
                    prompt_tokens=max(1, resp.total_tokens),
                    completion_tokens=12,
                    elapsed_seconds=0.002,
                )
            else:
                assert eval_client is not None
                date_header = f"Current date: {question_date}\n\n" if question_date else ""
                ans_prompt = (
                    f"{date_header}"
                    f"Retrieved memories:\n{context_text or '(no memories retrieved)'}\n\n"
                    f"Question: {question}\n\nAnswer concisely:"
                )
                hypothesis = await eval_client.chat_completion(
                    role="answer",
                    prompt=ans_prompt,
                    system=_ANSWER_SYSTEM_PROMPT,
                    max_tokens=256,
                    temperature=0.0,
                    use_judge_endpoint=False,
                )
                judge_prompt = _get_judge_prompt(
                    task=question_type,
                    question=question,
                    answer=answer_gt,
                    response=hypothesis,
                    abstention=is_abstention,
                )
                verdict_text = await eval_client.chat_completion(
                    role="judge",
                    prompt=judge_prompt,
                    max_tokens=10,
                    temperature=0.0,
                    use_judge_endpoint=True,
                )
                correct = "yes" in (verdict_text or "").strip().lower()

            return {
                "question_id": qid,
                "question_type": question_type,
                "question_date": question_date,
                "is_abstention": is_abstention,
                "operating_point": operating_point,
                "max_tokens": max_tokens,
                "firewall_enabled": firewall_enabled,
                "correct": bool(correct),
                "hypothesis": hypothesis[:500],
                "retrieval": retrieval_metrics,
                "retrieved_session_ids": retrieved_sids[:10],
                "evidence_session_ids": sorted(evidence_ids),
                "latency_ms": latency_ms,
                "context_tokens": int(resp.total_tokens),
                "ingest_time_ms": ingest_time_ms,
                "ingest_llm_calls": ingest_llm_calls,
                "abstain_recommended": bool(resp.abstain_recommended),
            }
        finally:
            await repo.close()
            if owns_onnx:
                onnx.unload()


async def _shielded_cleanup_memories(
    *,
    mcp_session: RemoteMcpSession,
    memory_ids: Sequence[str],
    agent_id: str,
    namespace: str,
    per_delete_timeout_s: float = 30.0,
) -> tuple[int, int, bool]:
    """Delete every tracked scratch ``memory_id`` without aborting on ``CancelledError``.

    Shields each individual delete task inside a loop that absorbs mid-cleanup
    ``asyncio.CancelledError`` (e.g. Ctrl-C or sibling cancellation) until every
    pending delete settles, returning ``(deleted_count, cleanup_failures, saw_cancelled)``.
    """
    deleted = 0
    failures = 0
    saw_cancelled = False
    for mid in memory_ids:
        del_task = asyncio.create_task(
            asyncio.wait_for(
                mcp_session.delete(
                    memory_id=mid,
                    agent_id=agent_id,
                    namespace=namespace,
                    mode="delete",
                    reason="longmemeval benchmark cleanup",
                ),
                timeout=per_delete_timeout_s,
            )
        )
        while not del_task.done():
            try:
                await asyncio.shield(del_task)
            except asyncio.CancelledError:
                saw_cancelled = True
                continue
            except Exception:
                break
        try:
            del_task.result()
            deleted += 1
        except Exception as exc:
            failures += 1
            logger.warning(
                "Cleanup failed for memory_id=%s in namespace=%s: %s",
                mid,
                namespace,
                exc,
            )
    return deleted, failures, saw_cancelled


async def _gather_tasks_ordered_shutdown(
    tasks: Sequence[asyncio.Task[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Await all worker tasks; on any failure/cancellation, cancel & drain siblings first.

    Guarantees every in-flight worker's shielded ``finally:`` cleanup completes
    BEFORE outer ``finally:`` closes the shared :class:`RemoteArchivistClient`.
    """
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        pending = [t for t in tasks if not t.done()]
        for t in pending:
            t.cancel()
        if pending:
            drain_fut = asyncio.gather(*pending, return_exceptions=True)
            while not drain_fut.done():
                try:
                    await asyncio.shield(drain_fut)
                except asyncio.CancelledError:
                    continue
        raise


def _collect_returned_memory_ids(store_res: dict[str, Any]) -> list[str]:
    """Extract primary ``memory_id`` plus any micro-chunk IDs returned by ``archivist_store``."""
    ids: list[str] = []
    seen: set[str] = set()
    primary = str(store_res.get("memory_id") or "").strip()
    if primary:
        ids.append(primary)
        seen.add(primary)
    for key in ("chunk_ids", "memory_ids"):
        extra = store_res.get(key)
        if isinstance(extra, list):
            for raw_id in extra:
                cid = str(raw_id or "").strip()
                if cid and cid not in seen:
                    ids.append(cid)
                    seen.add(cid)
    return ids


async def _evaluate_single_question_remote_mcp(
    *,
    item: dict[str, Any],
    question_index: int,
    run_id: str,
    max_tokens: int,
    search_limit: int,
    dry_run: bool,
    eval_client: OpenAICompatEvalClient | None,
    spend_tracker: SpendTracker,
    remote_client: RemoteArchivistClient,
    remote_config: RemoteArchivistConfig,
) -> dict[str, Any]:
    """Evaluate one LongMemEval question against a live remote Archivist MCP server.

    Zero production pollution guarantee: every question uses a fresh scratch namespace
    (``{namespace_prefix}-{run_id}-q{idx:04d}``) and EVERY stored ``memory_id`` is
    deleted in a shielded ``finally:`` block via ``archivist_delete(mode="delete")``
    even if ingest, retrieval, answer, judge, or cancellation fires (opt-out only via
    ``--keep-namespaces``).
    """
    qid = str(item.get("question_id", ""))
    question = str(item.get("question", ""))
    answer_gt = str(item.get("answer", ""))
    question_type = str(item.get("question_type", "unknown"))
    question_date = str(item.get("question_date") or "").strip()
    is_abstention = qid.endswith("_abs")
    sessions = item.get("haystack_sessions", [])
    dates = item.get("haystack_dates", [])
    raw_sids = item.get("haystack_session_ids") or []
    session_ids = (
        [str(s) for s in raw_sids]
        if len(raw_sids) == len(sessions)
        else [f"session-{si + 1:04d}" for si in range(len(sessions))]
    )

    namespace = remote_config.make_question_namespace(run_id, question_index)
    md_files, fname_to_sid = _sessions_to_markdown(sessions, dates, qid, session_ids=session_ids)

    stored_memory_ids: list[str] = []
    memory_id_to_sid: dict[str, str] = {}
    store_latencies_ms: list[float] = []
    cleanup_deleted = 0
    cleanup_failures = 0

    ingest_time_ms = 0.0
    outbox_wait_ms = 0.0
    latency_ms = 0.0
    context_tokens = 0
    retrieval_metrics: dict[str, float] = {}
    retrieved_sids: list[str] = []
    evidence_ids = {str(e) for e in item.get("answer_session_ids", [])}
    hypothesis = ""
    correct = False

    async with remote_client.session() as mcp_session:
        body_failed = False
        try:
            # 1. Ingest all sessions into the isolated per-question scratch namespace.
            t_ing = time.perf_counter()
            for si, (fname, content) in enumerate(md_files):
                sid = fname_to_sid.get(fname, session_ids[si])
                t_s = time.perf_counter()
                store_res = await mcp_session.store(
                    text=content,
                    agent_id=remote_config.agent_id,
                    namespace=namespace,
                    source="longmemeval",
                    source_trace={
                        "tool": "longmemeval_remote_mcp",
                        "session_id": sid,
                    },
                    force_skip_conflict_check=True,
                )
                store_latencies_ms.append(round((time.perf_counter() - t_s) * 1000.0, 2))
                returned_ids = _collect_returned_memory_ids(store_res)
                if store_res.get("stored") is not True or not returned_ids:
                    raise McpToolError(
                        f"archivist_store did not confirm persistence for session={sid} "
                        f"in namespace={namespace}"
                    )
                for mid in returned_ids:
                    if mid not in memory_id_to_sid:
                        stored_memory_ids.append(mid)
                        memory_id_to_sid[mid] = sid
            ingest_time_ms = round((time.perf_counter() - t_ing) * 1000.0, 2)

            # 2. Wait for async outbox drain (OUTBOX_ENABLED=true) before retrieval.
            drain_info = await remote_client.wait_for_outbox_drain()
            outbox_wait_ms = float(drain_info.get("wait_ms", 0.0))

            # 2b. Optional Archivist-native deviation (--use-index-context):
            # fetch the live Memory Index map via archivist_index so the agent
            # knows what entities/topics exist in memory before querying.
            index_md = ""
            planned_queries: list[str] = [question]
            if remote_config.use_index_context:
                try:
                    index_res = await mcp_session.index(
                        agent_id=remote_config.agent_id,
                        namespace=namespace,
                    )
                    index_md = str(index_res.get("markdown") or "").strip()
                except Exception as exc:
                    logger.warning("archivist_index failed for %s (continuing): %s", qid, exc)
                if not dry_run and eval_client is not None and index_md:
                    plan_date = f"Current date: {question_date}\n\n" if question_date else ""
                    plan_prompt = (
                        f"{plan_date}"
                        f"{index_md}\n\n"
                        f"User question: {question}\n\n"
                        "Search queries (1 or 2 lines):"
                    )
                    raw_plan = await eval_client.chat_completion(
                        role="answer",
                        prompt=plan_prompt,
                        system=_INDEX_QUERY_PLANNER_SYSTEM,
                        max_tokens=96,
                        temperature=0.0,
                        use_judge_endpoint=False,
                    )
                    planned_queries = _parse_planned_queries(raw_plan, question)

            # 3. Retrieve context via configured core MCP tool.
            t_ret = time.perf_counter()
            per_q_budget = (
                max(512, max_tokens // len(planned_queries))
                if len(planned_queries) > 1
                else max_tokens
            )
            raw_rets: list[dict[str, Any]] = []
            for pq in planned_queries:
                if remote_config.retrieval_tool == "get_context":
                    raw_rets.append(
                        await mcp_session.get_context(
                            agent_id=remote_config.agent_id,
                            task_description=pq,
                            namespace=namespace,
                            max_tokens=per_q_budget,
                            mode="normal",
                            tier_policy="adaptive",
                            include_graph=True,
                            include_tips=False,
                        )
                    )
                else:
                    raw_rets.append(
                        await mcp_session.search(
                            query=pq,
                            agent_id=remote_config.agent_id,
                            namespace=namespace,
                            limit=search_limit,
                            max_tokens=per_q_budget,
                            refine=False,
                            tier="l2",
                            min_score=remote_config.min_score,
                        )
                    )
            raw_ret = _merge_remote_retrievals(raw_rets)
            latency_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

            context_text, enriched_sources, context_tokens = format_remote_retrieval(
                raw_ret,
                max_tokens=max_tokens,
                memory_id_to_session_id=memory_id_to_sid,
            )
            retrieved_sids = map_sources_to_session_ids(enriched_sources, session_ids, fname_to_sid)

            if evidence_ids and not is_abstention:
                for k in (5, 10):
                    retrieval_metrics[f"recall@{k}"] = round(
                        _recall_at_k(retrieved_sids, evidence_ids, k), 4
                    )
                    retrieval_metrics[f"ndcg@{k}"] = round(
                        _ndcg_at_k(retrieved_sids, evidence_ids, k), 4
                    )

            # 4. Generate answer and run judge (reusing exact endpoints.py + cache + SpendTracker).
            if dry_run:
                if is_abstention:
                    hypothesis = "This information is not available in my memory."
                    correct = True
                else:
                    found_gt = answer_gt.lower() in context_text.lower()
                    hypothesis = answer_gt if found_gt else "Not available in memory."
                    correct = found_gt
                spend_tracker.record_usage(
                    prompt_tokens=max(1, context_tokens),
                    completion_tokens=12,
                    elapsed_seconds=0.002,
                )
            else:
                assert eval_client is not None
                date_header = f"Current date: {question_date}\n\n" if question_date else ""
                index_header = (
                    f"Memory Index (navigational map only — NOT citable evidence):\n{index_md}\n\n"
                    if (remote_config.use_index_context and index_md)
                    else ""
                )
                ans_prompt = (
                    f"{date_header}"
                    f"{index_header}"
                    f"Retrieved memories:\n{context_text or '(no memories retrieved)'}\n\n"
                    f"Question: {question}\n\nAnswer concisely:"
                )
                hypothesis = await eval_client.chat_completion(
                    role="answer",
                    prompt=ans_prompt,
                    system=_ANSWER_SYSTEM_PROMPT,
                    max_tokens=256,
                    temperature=0.0,
                    use_judge_endpoint=False,
                )
                judge_prompt = _get_judge_prompt(
                    task=question_type,
                    question=question,
                    answer=answer_gt,
                    response=hypothesis,
                    abstention=is_abstention,
                )
                verdict_text = await eval_client.chat_completion(
                    role="judge",
                    prompt=judge_prompt,
                    max_tokens=10,
                    temperature=0.0,
                    use_judge_endpoint=True,
                )
                correct = "yes" in (verdict_text or "").strip().lower()
        except BaseException:
            body_failed = True
            raise
        finally:
            if not remote_config.keep_namespaces and stored_memory_ids:
                cleanup_deleted, cleanup_failures, saw_cancelled = await _shielded_cleanup_memories(
                    mcp_session=mcp_session,
                    memory_ids=stored_memory_ids,
                    agent_id=remote_config.agent_id,
                    namespace=namespace,
                )
                if saw_cancelled and not body_failed:
                    raise asyncio.CancelledError()

    return {
        "question_id": qid,
        "question_type": question_type,
        "question_date": question_date,
        "is_abstention": is_abstention,
        "operating_point": REMOTE_OPERATING_POINT,
        "max_tokens": max_tokens,
        "firewall_enabled": True,
        "correct": bool(correct),
        "hypothesis": hypothesis[:500],
        "retrieval": retrieval_metrics,
        "retrieved_session_ids": retrieved_sids[:10],
        "evidence_session_ids": sorted(evidence_ids),
        "latency_ms": latency_ms,
        "context_tokens": int(context_tokens),
        "ingest_time_ms": ingest_time_ms,
        "ingest_llm_calls": 0,
        "abstain_recommended": False,
        "namespace": namespace,
        "store_latencies_ms": store_latencies_ms,
        "outbox_wait_ms": round(outbox_wait_ms, 2),
        "stored_count": len(stored_memory_ids),
        "deleted_count": cleanup_deleted,
        "cleanup_failures": cleanup_failures,
        "keep_namespaces": remote_config.keep_namespaces,
        "use_index_context": remote_config.use_index_context,
        "planned_queries": planned_queries if remote_config.use_index_context else None,
    }


def _summarize_point(
    *,
    operating_point: str,
    max_tokens: int,
    entries: list[dict[str, Any]],
    total_questions: int,
    spend_summary: dict[str, Any],
) -> dict[str, Any]:
    non_abs = [r for r in entries if not r["is_abstention"]]
    abs_only = [r for r in entries if r["is_abstention"]]

    by_qtype_raw: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in entries:
        by_qtype_raw[str(r["question_type"])].append(r)

    by_qtype: dict[str, dict[str, Any]] = {}
    task_accs: list[float] = []
    for qt, rows in sorted(by_qtype_raw.items()):
        scores = [1.0 if r["correct"] else 0.0 for r in rows]
        qt_entry: dict[str, Any] = {"count": len(rows)}
        maybe_ci(scores, "accuracy", qt_entry)
        qt_correct = sum(1 for r in rows if r["correct"])
        if rows:
            qt_entry["accuracy_wilson_ci95"] = list(wilson_ci(qt_correct, len(rows)))
        task_accs.append(float(qt_entry["accuracy"]))
        for rk in ("recall@5", "ndcg@5", "recall@10", "ndcg@10"):
            vals = [r["retrieval"][rk] for r in rows if rk in r.get("retrieval", {})]
            if vals:
                qt_entry[rk] = round(sum(vals) / len(vals), 4)
        by_qtype[qt] = qt_entry

    all_scores = [1.0 if r["correct"] else 0.0 for r in entries]
    acc_bucket: dict[str, Any] = {}
    maybe_ci(all_scores, "overall_accuracy", acc_bucket)
    all_correct = sum(1 for r in entries if r["correct"])
    overall_wilson_ci95 = list(wilson_ci(all_correct, len(entries))) if entries else None

    abs_scores = [1.0 if r["correct"] else 0.0 for r in abs_only]
    abs_acc = round(sum(abs_scores) / len(abs_scores), 4) if abs_scores else None

    retr_summary: dict[str, Any] = {}
    for rk in ("recall@5", "ndcg@5", "recall@10", "ndcg@10"):
        vals = [r["retrieval"][rk] for r in non_abs if rk in r.get("retrieval", {})]
        if vals:
            maybe_ci(vals, rk, retr_summary)

    latencies = [float(r["latency_ms"]) for r in entries]
    ctx_tokens = [float(r["context_tokens"]) for r in entries]
    ingest_times = [float(r["ingest_time_ms"]) for r in entries]
    ingest_llm_calls = sum(int(r.get("ingest_llm_calls", 0)) for r in entries)

    p50_ms = round(percentile(latencies, 50), 2)
    p95_ms = round(percentile(latencies, 95), 2)

    point: dict[str, Any] = {
        "operating_point": operating_point,
        "max_tokens": max_tokens,
        "firewall_enabled": operating_point != "firewall_off_control",
        "evaluated_questions": len(entries),
        "total_questions": total_questions,
        "overall_accuracy": acc_bucket.get("overall_accuracy", 0.0),
        "overall_accuracy_ci95": acc_bucket.get("overall_accuracy_ci95"),
        "overall_accuracy_wilson_ci95": overall_wilson_ci95,
        "task_averaged_accuracy": (round(sum(task_accs) / len(task_accs), 4) if task_accs else 0.0),
        "abstention_accuracy": abs_acc,
        "retrieval": retr_summary,
        "by_question_type": by_qtype,
        "latency_p50_ms": p50_ms,
        "latency_p95_ms": p95_ms,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "median_context_tokens": round(percentile(ctx_tokens, 50), 1),
        "p95_context_tokens": round(percentile(ctx_tokens, 95), 1),
        "ingest_median_ms": round(percentile(ingest_times, 50), 2),
        "ingest_llm_calls": ingest_llm_calls,
        "judge_fallbacks": 0,
        "estimated_usd": spend_summary.get("estimated_usd", 0.0),
        "total_tokens": spend_summary.get("total_tokens", 0),
        "tokens_per_sec": spend_summary.get("tokens_per_sec", 0.0),
        "spend": spend_summary,
    }

    store_lats = [float(v) for r in entries for v in (r.get("store_latencies_ms") or ())]
    outbox_waits = [float(r["outbox_wait_ms"]) for r in entries if "outbox_wait_ms" in r]
    if operating_point == REMOTE_OPERATING_POINT or store_lats or outbox_waits:
        point["store_p50_ms"] = round(percentile(store_lats, 50), 2)
        point["store_p95_ms"] = round(percentile(store_lats, 95), 2)
        point["store_calls"] = len(store_lats)
        point["outbox_wait_p50_ms"] = round(percentile(outbox_waits, 50), 2)
        point["outbox_wait_p95_ms"] = round(percentile(outbox_waits, 95), 2)
        point["outbox_wait_total_ms"] = round(sum(outbox_waits), 2)
        point["cleanup"] = {
            "stored_count": sum(int(r.get("stored_count", 0)) for r in entries),
            "deleted_count": sum(int(r.get("deleted_count", 0)) for r in entries),
            "cleanup_failures": sum(int(r.get("cleanup_failures", 0)) for r in entries),
            "keep_namespaces": any(bool(r.get("keep_namespaces", False)) for r in entries),
        }

    return point


async def run_dual_pareto(
    *,
    data_file: str | None = None,
    operating_points: Sequence[str] | None = None,
    max_tokens_sweep: Sequence[int] = (DEFAULT_MAX_TOKENS,),
    limit: int = 0,
    search_limit: int = 10,
    dry_run: bool = False,
    offline_embed: bool = False,
    endpoint_config: EvalEndpointConfig | None = None,
    remote_config: RemoteArchivistConfig | None = None,
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    checkpoint_dir: str | Path | None = None,
    max_budget_usd: float | None = 85.0,
    transport: Any | None = None,
    remote_transport: Any | None = None,
    shared_spend_tracker: SpendTracker | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Execute the sealed LongMemEval_S dual-Pareto or remote MCP benchmark with full stats."""
    if operating_points is None:
        resolved_ops: tuple[str, ...] = (
            (REMOTE_OPERATING_POINT,) if remote_config is not None else OPERATING_POINTS
        )
    else:
        resolved_ops = tuple(operating_points)

    if not resolved_ops:
        raise ValueError("At least one operating point must be specified")

    for op in resolved_ops:
        if op not in ALL_OPERATING_POINTS:
            raise ValueError(f"Unknown operating point {op!r}; valid: {ALL_OPERATING_POINTS}")

    uses_remote = REMOTE_OPERATING_POINT in resolved_ops
    uses_local = any(op != REMOTE_OPERATING_POINT for op in resolved_ops)
    if uses_remote and remote_config is None:
        raise ValueError(
            "--archivist-url (remote_config) is required when operating point 'remote_mcp' is selected"
        )

    if data_file:
        items = _load_data(data_file)
        data_label = os.path.basename(data_file)
    elif dry_run:
        items = generate_synthetic_longmemeval_s(limit if limit > 0 else 500)
        data_label = f"synthetic_dryrun_{len(items)}q.json"
    else:
        raise ValueError("--data-file is required unless --dry-run is set")

    if limit > 0:
        items = items[:limit]
    if not items:
        raise ValueError("No LongMemEval items available to evaluate")

    ep_cfg = endpoint_config or EvalEndpointConfig.resolve()
    cache = DiskCache(cache_dir) if cache_dir else None
    global_spend = (
        shared_spend_tracker
        if shared_spend_tracker is not None
        else SpendTracker(max_budget_usd=max_budget_usd)
    )
    eval_client = (
        None
        if dry_run
        else OpenAICompatEvalClient(
            ep_cfg,
            cache=cache,
            spend_tracker=global_spend,
            transport=transport,
        )
    )
    ckpt_root = Path(checkpoint_dir) if checkpoint_dir else None

    # Lightweight execution: ONLY load LocalOnnxRuntime when a local operating point is requested.
    shared_onnx: Any | None = None
    active_embed_model_id = "remote-mcp-server"
    if uses_local:
        from archivist.features.local_onnx import LocalOnnxConfig, LocalOnnxRuntime

        # Instantiate ONE shared LocalOnnxRuntime per run so 500-Q sweeps never reload
        # ONNX weights per question, and record its actual active_embed_model_id honestly.
        shared_onnx = LocalOnnxRuntime(
            LocalOnnxConfig(
                offline_deterministic=(dry_run or offline_embed),
                rerank_enabled=True,
            )
        )
        # Prime embedder once so active_embed_model_id reflects the real runtime (ONNX vs fallback).
        shared_onnx.embed_one("warmup")
        active_embed_model_id = shared_onnx.active_embed_model_id

    remote_client: RemoteArchivistClient | None = None
    remote_health: dict[str, Any] | None = None
    base_run_id = (
        run_id.strip()
        if run_id and run_id.strip()
        else f"{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
    )

    if uses_remote:
        assert remote_config is not None
        remote_client = RemoteArchivistClient(
            remote_config,
            concurrency=ep_cfg.concurrency,
            transport=remote_transport,
        )

    point_summaries: list[dict[str, Any]] = []
    results_by_key: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    primary_budget = 4000 if 4000 in max_tokens_sweep else max_tokens_sweep[0]

    # Quiet per-question migration log noise during multi-question sweeps.
    logging.getLogger("archivist.migrations").setLevel(logging.WARNING)

    try:
        if remote_client is not None:
            remote_health = await remote_client.check_health()
            if remote_health.get("health_status") == "unavailable_or_protected":
                # Authoritative connectivity + auth preflight via MCP initialize + tools/list.
                async with remote_client.session() as preflight_sess:
                    await preflight_sess.list_tools()

        q_sem = asyncio.Semaphore(ep_cfg.concurrency)
        multi_budget = len(max_tokens_sweep) > 1

        for tok_budget in max_tokens_sweep:
            budget_run_id = f"{base_run_id}-t{tok_budget}" if multi_budget else base_run_id
            for op in resolved_ops:
                # Firewall-OFF control only needs the primary token budget.
                if op == "firewall_off_control" and tok_budget != primary_budget:
                    continue

                ckpt_path = (
                    ckpt_root / f"{op}_tok{tok_budget}.results.jsonl"
                    if ckpt_root is not None
                    else None
                )
                completed = _load_checkpoint_jsonl(ckpt_path)
                point_spend_snap = global_spend.snapshot()

                async def _run_one(
                    idx: int,
                    it: dict[str, Any],
                    *,
                    _op: str = op,
                    _tok: int = tok_budget,
                    _ckpt: Path | None = ckpt_path,
                    _completed: dict[str, dict[str, Any]] = completed,
                    _run_id: str = budget_run_id,
                ) -> dict[str, Any]:
                    qid = str(it.get("question_id", ""))
                    if qid in _completed:
                        return _completed[qid]
                    async with q_sem:
                        if _op == REMOTE_OPERATING_POINT:
                            assert remote_client is not None
                            assert remote_config is not None
                            rec = await _evaluate_single_question_remote_mcp(
                                item=it,
                                question_index=idx,
                                run_id=_run_id,
                                max_tokens=_tok,
                                search_limit=search_limit,
                                dry_run=dry_run,
                                eval_client=eval_client,
                                spend_tracker=global_spend,
                                remote_client=remote_client,
                                remote_config=remote_config,
                            )
                        else:
                            rec = await _evaluate_single_question_v3(
                                item=it,
                                operating_point=_op,
                                max_tokens=_tok,
                                search_limit=search_limit,
                                dry_run=dry_run,
                                offline_embed=offline_embed,
                                eval_client=eval_client,
                                spend_tracker=global_spend,
                                onnx=shared_onnx,
                            )
                    _append_checkpoint_jsonl(_ckpt, rec)
                    return rec

                tasks = [asyncio.create_task(_run_one(idx, it)) for idx, it in enumerate(items)]
                entries = await _gather_tasks_ordered_shutdown(tasks)
                results_by_key[(op, tok_budget)] = {str(r["question_id"]): r for r in entries}
                summary = _summarize_point(
                    operating_point=op,
                    max_tokens=tok_budget,
                    entries=entries,
                    total_questions=len(items),
                    spend_summary=global_spend.delta_since(point_spend_snap),
                )
                point_summaries.append(summary)
    finally:
        if shared_onnx is not None:
            shared_onnx.unload()
        if remote_client is not None:
            await remote_client.aclose()
        if eval_client is not None:
            await eval_client.aclose()

    # ── Paired exact McNemar comparisons (primary token budget) ─────────────
    paired_tests: dict[str, Any] = {}

    def _pair_outcomes(op_a: str, op_b: str, budget: int) -> tuple[list[bool], list[bool]] | None:
        map_a = results_by_key.get((op_a, budget))
        map_b = results_by_key.get((op_b, budget))
        if not map_a or not map_b:
            return None
        common_ids = sorted(set(map_a) & set(map_b))
        if not common_ids:
            return None
        return (
            [bool(map_a[qid]["correct"]) for qid in common_ids],
            [bool(map_b[qid]["correct"]) for qid in common_ids],
        )

    zero_llm_arm = (
        "zero_llm_local_default"
        if ("zero_llm_local_default", primary_budget) in results_by_key
        else ZERO_LLM_SINGLE_STORE_ALIAS
    )

    pair_cons = _pair_outcomes("one_pass_async_consolidated", zero_llm_arm, primary_budget)
    if pair_cons is not None:
        paired_tests["consolidated_vs_zero_llm"] = mcnemar_exact_test(*pair_cons)

    pair_fw = _pair_outcomes(zero_llm_arm, "firewall_off_control", primary_budget)
    firewall_delta_pp: float | None = None
    if pair_fw is not None:
        fw_test = mcnemar_exact_test(*pair_fw)
        firewall_delta_pp = abs(float(fw_test["delta_pp"]))
        fw_test["within_0_5pp_gate"] = firewall_delta_pp <= 0.5
        paired_tests["firewall_on_vs_off"] = fw_test

    pair_remote = _pair_outcomes(REMOTE_OPERATING_POINT, zero_llm_arm, primary_budget)
    if pair_remote is not None:
        paired_tests["remote_mcp_vs_zero_llm"] = mcnemar_exact_test(*pair_remote)

    # ── 3D Pareto frontier (accuracy ↑, latency p50 ↓, median context tokens ↓) ─
    pareto_points = compute_pareto_frontier(point_summaries)

    provenance = ep_cfg.to_provenance_dict()
    if remote_config is not None:
        provenance["remote_archivist"] = remote_config.to_provenance_dict(
            health_snapshot=remote_health
        )
    if dry_run:
        provenance["mode"] = "dry-run-offline"
        provenance["local_zero_cloud_spend"] = True
        provenance["comparability_caveat"] = (
            "Offline --dry-run harness verification using deterministic synthetic answers/judge "
            "($0 spend). Execute with --data-file and a live local DGX Spark or cloud endpoint "
            "for publishable LongMemEval_S accuracy."
        )
    else:
        provenance["mode"] = "live"

    remote_cleanup_summary: dict[str, Any] | None = None
    if uses_remote:
        remote_pts = [p for p in point_summaries if p["operating_point"] == REMOTE_OPERATING_POINT]
        remote_cleanup_summary = {
            "stored_count": sum(
                int(p.get("cleanup", {}).get("stored_count", 0)) for p in remote_pts
            ),
            "deleted_count": sum(
                int(p.get("cleanup", {}).get("deleted_count", 0)) for p in remote_pts
            ),
            "cleanup_failures": sum(
                int(p.get("cleanup", {}).get("cleanup_failures", 0)) for p in remote_pts
            ),
            "keep_namespaces": bool(remote_config.keep_namespaces) if remote_config else False,
        }

    spend_summary = global_spend.summary()
    reproduce_parts = [
        "python -m benchmarks.academic.longmemeval.dual_pareto",
        f"--data-file {data_label}",
    ]
    if remote_config is not None:
        reproduce_parts.append(f"--archivist-url {remote_config.base_url_sanitized}")
        reproduce_parts.append(f"--remote-retrieval-tool {remote_config.retrieval_tool}")
        if remote_config.min_score is not None:
            reproduce_parts.append(f"--remote-min-score {remote_config.min_score}")
    reproduce_parts.extend(
        [
            f"--operating-points {','.join(resolved_ops)}",
            f"--base-url {ep_cfg.base_url_sanitized}",
            f"--model {ep_cfg.model}",
            f"--judge-model {ep_cfg.judge_model}",
        ]
    )

    profile_name = "remote-mcp" if (uses_remote and not uses_local) else "v3-dual-pareto"
    if dry_run:
        profile_name += "-dry-run"

    manifest = build_run_manifest(
        benchmark="LongMemEval_S_DualPareto",
        profile=profile_name,
        data_file=data_label,
        evaluated_questions=len(items),
        total_questions=len(items),
        judge_model="dry-run-deterministic" if dry_run else ep_cfg.judge_model,
        judge_prompt_hash=_judge_prompt_template_hash(),
        answer_model="dry-run-deterministic" if dry_run else ep_cfg.model,
        embed_model=active_embed_model_id,
        max_tokens=primary_budget,
        judge_fallbacks=0,
        estimated_usd=spend_summary.get("estimated_usd", 0.0),
        metrics={
            "operating_points": [
                {
                    "operating_point": p["operating_point"],
                    "max_tokens": p["max_tokens"],
                    "overall_accuracy": p["overall_accuracy"],
                    "overall_accuracy_ci95": p.get("overall_accuracy_ci95"),
                    "overall_accuracy_wilson_ci95": p.get("overall_accuracy_wilson_ci95"),
                    "latency_p50_ms": p["latency_p50_ms"],
                    "median_context_tokens": p["median_context_tokens"],
                    "is_pareto_optimal": p["is_pareto_optimal"],
                }
                for p in pareto_points
            ],
            "firewall_delta_pp": firewall_delta_pp,
            "cleanup": remote_cleanup_summary,
        },
        reproduce_cmd=" ".join(reproduce_parts),
    )
    manifest["provenance"] = provenance

    per_point_outcomes = {
        f"{op}@tok{budget}": {qid: bool(rec["correct"]) for qid, rec in by_qid.items()}
        for (op, budget), by_qid in results_by_key.items()
    }

    return {
        "manifest": manifest,
        "provenance": provenance,
        "pareto_frontier": pareto_points,
        "paired_tests": paired_tests,
        "per_point_outcomes": per_point_outcomes,
        "firewall_delta_pp": firewall_delta_pp,
        "cleanup": remote_cleanup_summary,
        "spend": spend_summary,
        "cache": cache.stats() if cache is not None else None,
        "operating_points": point_summaries,
    }


def render_dual_pareto_markdown(report: dict[str, Any]) -> str:
    """Render an honest, publication-grade Markdown Dual-Pareto / Remote MCP summary."""
    prov = report.get("provenance", {})
    spend = report.get("spend", {})
    lines = [
        "# LongMemEval_S Dual-Pareto Benchmark Report (SPEC-016)",
        "",
        "## Provenance & Throughput",
        "",
        f"- **Mode:** `{prov.get('mode', 'live')}`",
        f"- **Generator Backend:** `{prov.get('backend_kind')}` (`{prov.get('base_url')}`) — model `{prov.get('generator_model')}`",
        f"- **Judge Backend:** `{prov.get('judge_backend_kind')}` (`{prov.get('judge_base_url')}`) — model `{prov.get('judge_model')}`",
        f"- **Cloud Spend:** `${spend.get('estimated_usd', 0.0):.4f}` (local zero-cloud-spend: `{prov.get('local_zero_cloud_spend')}`)",
        f"- **Token Throughput:** `{spend.get('total_tokens', 0):,}` total tokens (`{spend.get('prompt_tokens', 0):,}` prompt / `{spend.get('completion_tokens', 0):,}` completion) @ `{spend.get('tokens_per_sec', 0.0):.1f}` tok/s",
    ]
    remote_prov = prov.get("remote_archivist")
    if isinstance(remote_prov, dict):
        health_info = remote_prov.get("health") or {}
        subsystems = health_info.get("subsystems") or {}
        sub_str = (
            ", ".join(
                f"{k}={'UP' if v.get('healthy') else 'DOWN'}"
                for k, v in sorted(subsystems.items())
                if isinstance(v, dict)
            )
            or "none reported"
        )
        lines.extend(
            [
                f"- **Remote Archivist:** `{remote_prov.get('archivist_url')}` "
                f"(version `{health_info.get('version', 'unknown')}`, "
                f"status `{health_info.get('status', 'unknown')}`, subsystems: `{sub_str}`)",
                f"- **Remote Retrieval Tool:** `{remote_prov.get('retrieval_tool')}` "
                f"(agent=`{remote_prov.get('agent_id')}`, prefix=`{remote_prov.get('namespace_prefix')}`)",
            ]
        )
        cleanup = report.get("cleanup")
        if isinstance(cleanup, dict):
            lines.append(
                f"- **Scratch Cleanup:** deleted `{cleanup.get('deleted_count', 0)}` / "
                f"`{cleanup.get('stored_count', 0)}` stored memories "
                f"(failures=`{cleanup.get('cleanup_failures', 0)}`, "
                f"keep_namespaces=`{cleanup.get('keep_namespaces', False)}`)"
            )
    caveat = prov.get("comparability_caveat")
    if caveat:
        lines.append(f"- **Comparability Caveat:** {caveat}")
    lines.extend(
        [
            "",
            "## Dual-Pareto Operating Points",
            "",
            "| Operating Point | Budget | Accuracy | Wilson 95% CI | Bootstrap 95% CI | R@5 | NDCG@5 | p50 (ms) | Median Tok | Firewall | Pareto |",
            "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for p in report.get("pareto_frontier", []):
        wci = p.get("overall_accuracy_wilson_ci95")
        wci_str = f"[{wci[0]:.1%}, {wci[1]:.1%}]" if wci else "—"
        ci = p.get("overall_accuracy_ci95")
        ci_str = f"[{ci[0]:.1%}, {ci[1]:.1%}]" if ci else f"n<{MIN_N_FOR_CI}"
        retr = p.get("retrieval", {})
        r5 = f"{retr.get('recall@5', 0.0):.4f}" if "recall@5" in retr else "—"
        n5 = f"{retr.get('ndcg@5', 0.0):.4f}" if "ndcg@5" in retr else "—"
        fw = "ON" if p.get("firewall_enabled") else "OFF"
        par = "YES" if p.get("is_pareto_optimal") else "no"
        lines.append(
            f"| `{p['operating_point']}` | {p['max_tokens']} | "
            f"{p['overall_accuracy']:.1%} | {wci_str} | {ci_str} | {r5} | {n5} | "
            f"{p['latency_p50_ms']:.1f} | {p['median_context_tokens']:.0f} | {fw} | {par} |"
        )

    remote_points = [
        p
        for p in report.get("operating_points", [])
        if p.get("operating_point") == REMOTE_OPERATING_POINT
    ]
    if remote_points:
        lines.extend(
            [
                "",
                "## Remote MCP Latency & Cleanup Breakdown",
                "",
                "| Budget | Store p50 (ms) | Store p95 (ms) | Outbox Wait p50 (ms) | Retrieval p50 (ms) | Retrieval p95 (ms) | Deleted / Stored | Cleanup Failures |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
            ]
        )
        for rp in remote_points:
            cl = rp.get("cleanup") or {}
            lines.append(
                f"| {rp['max_tokens']} | {rp.get('store_p50_ms', 0.0):.1f} | "
                f"{rp.get('store_p95_ms', 0.0):.1f} | {rp.get('outbox_wait_p50_ms', 0.0):.1f} | "
                f"{rp.get('p50_ms', rp.get('latency_p50_ms', 0.0)):.1f} | "
                f"{rp.get('p95_ms', rp.get('latency_p95_ms', 0.0)):.1f} | "
                f"{cl.get('deleted_count', 0)} / {cl.get('stored_count', 0)} | "
                f"{cl.get('cleanup_failures', 0)} |"
            )

    for p in report.get("operating_points", []):
        by_qt = p.get("by_question_type") or {}
        if not by_qt:
            continue
        lines.extend(
            [
                "",
                f"### Per-Category Accuracy — `{p['operating_point']}` (budget={p['max_tokens']})",
                "",
                "| Category | n | Accuracy | Wilson 95% CI | R@5 | NDCG@5 |",
                "| --- | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for qt, vals in sorted(by_qt.items()):
            wci = vals.get("accuracy_wilson_ci95")
            wci_str = f"[{wci[0]:.1%}, {wci[1]:.1%}]" if wci else "—"
            r5 = f"{vals['recall@5']:.4f}" if "recall@5" in vals else "—"
            n5 = f"{vals['ndcg@5']:.4f}" if "ndcg@5" in vals else "—"
            lines.append(
                f"| `{qt}` | {vals['count']} | {vals.get('accuracy', 0.0):.1%} | "
                f"{wci_str} | {r5} | {n5} |"
            )

    paired = report.get("paired_tests", {})
    if paired:
        lines.extend(["", "## Paired Statistical Tests (Exact McNemar)", ""])
        for name, t in paired.items():
            lines.append(
                f"- **`{name}`:** delta=`{t['delta_pp']:+.3f}pp` "
                f"(discordant `n_10={t['n_10']}`, `n_01={t['n_01']}`, "
                f"exact `p={t['p_value']:.6f}`, significant@0.05=`{t['significant_005']}`)"
            )
    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sealed 500-Q LongMemEval_S Dual-Pareto & Remote MCP Runner (SPEC-016)",
        epilog=DGX_SPARK_HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-file",
        type=str,
        default="",
        help="Path to longmemeval_s_cleaned.json (optional with --dry-run)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic offline verification ($0 spend, zero external network)",
    )
    parser.add_argument(
        "--offline-embed",
        action="store_true",
        help="Use deterministic offline embeddings instead of downloading ONNX weights",
    )
    parser.add_argument(
        "--operating-points",
        type=str,
        default="",
        help=(
            "Comma-separated operating points. Defaults to 'remote_mcp' when --archivist-url "
            f"is set, otherwise '{','.join(OPERATING_POINTS)}'. Valid: {','.join(ALL_OPERATING_POINTS)}"
        ),
    )
    parser.add_argument(
        "--archivist-url",
        type=str,
        default="",
        help=(
            "Remote Archivist base URL for live MCP Streamable HTTP benchmarking "
            "(e.g. http://127.0.0.1:3100). Enables 'remote_mcp' operating point."
        ),
    )
    parser.add_argument(
        "--archivist-api-key",
        type=str,
        default="",
        help=(
            "Bearer API key for --archivist-url (env fallback: ARCHIVIST_API_KEY). "
            "Strictly isolated from OPENAI_API_KEY / --base-url."
        ),
    )
    parser.add_argument(
        "--archivist-agent-id",
        type=str,
        default=DEFAULT_REMOTE_AGENT_ID,
        help=f"Agent ID for remote MCP store/retrieve/delete (default: {DEFAULT_REMOTE_AGENT_ID})",
    )
    parser.add_argument(
        "--namespace-prefix",
        type=str,
        default=DEFAULT_NAMESPACE_PREFIX,
        help=f"Per-question scratch namespace prefix (default: {DEFAULT_NAMESPACE_PREFIX})",
    )
    parser.add_argument(
        "--remote-retrieval-tool",
        type=str,
        choices=list(VALID_REMOTE_RETRIEVAL_TOOLS),
        default=DEFAULT_REMOTE_RETRIEVAL_TOOL,
        help=("Core MCP retrieval tool for remote_mcp: 'get_context' (default) or 'search'"),
    )
    parser.add_argument(
        "--remote-min-score",
        type=float,
        default=None,
        help="Optional min_score override (0..1) when using --remote-retrieval-tool search",
    )
    parser.add_argument(
        "--outbox-wait-seconds",
        type=float,
        default=DEFAULT_OUTBOX_WAIT_SECONDS,
        help=(
            "Seconds to settle after ingest before polling /metrics (and fallback wait when "
            f"/metrics is unavailable; default: {DEFAULT_OUTBOX_WAIT_SECONDS})"
        ),
    )
    parser.add_argument(
        "--outbox-poll-timeout",
        type=float,
        default=DEFAULT_OUTBOX_POLL_TIMEOUT,
        help=(
            "Max seconds polling GET /metrics for outbox pending/lag == 0 "
            f"(default: {DEFAULT_OUTBOX_POLL_TIMEOUT})"
        ),
    )
    parser.add_argument(
        "--keep-namespaces",
        action="store_true",
        help="Opt out of guaranteed finally: archivist_delete scratch cleanup (debug only)",
    )
    parser.add_argument(
        "--use-index-context",
        action="store_true",
        help=(
            "Opt-in Archivist-native deviation: fetch live archivist_index map before "
            "retrieval so the agent uses the Memory Index to plan its query and answer."
        ),
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Primary context token budget (default: 4000)",
    )
    parser.add_argument(
        "--max-tokens-sweep",
        type=str,
        default="",
        help="Comma-separated token budgets for Pareto sweep (e.g. 2000,4000,8000)",
    )
    parser.add_argument("--limit", type=int, default=0, help="Limit questions (0 = full 500)")
    parser.add_argument("--search-limit", type=int, default=10, help="Top-k retrieval limit")
    parser.add_argument(
        "--base-url",
        type=str,
        default="",
        help="OpenAI-compatible base URL (DGX Spark / vLLM / SGLang / Ollama / llama.cpp)",
    )
    parser.add_argument(
        "--judge-base-url",
        type=str,
        default="",
        help="Optional separate OpenAI-compatible base URL for judge (defaults to --base-url)",
    )
    parser.add_argument(
        "--model",
        "--answer-model",
        dest="model",
        type=str,
        default="",
        help="Generator / Answer LLM model ID",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=DEFAULT_JUDGE_MODEL,
        help=f"Judge model ID (default: {DEFAULT_JUDGE_MODEL})",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="",
        help="Optional API key (defaults to 'local' when targeting a local --base-url)",
    )
    parser.add_argument(
        "--judge-api-key",
        type=str,
        default="",
        help="Optional judge API key (defaults to --api-key)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Bounded concurrent requests (1..64, default: {DEFAULT_CONCURRENCY})",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=DEFAULT_CACHE_DIR,
        help="SHA-256 disk cache directory (empty disables cache)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="",
        help="Directory for per-operating-point resumable JSONL checkpoints",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=85.0,
        help="Hard USD spend ceiling for cloud runs (local endpoints cost $0.00)",
    )
    parser.add_argument(
        "--output",
        "--output-json",
        dest="output",
        type=str,
        default="",
        help="Optional output JSON report path (alias: --output-json)",
    )
    parser.add_argument(
        "--markdown-output",
        "--output-md",
        dest="markdown_output",
        type=str,
        default="",
        help="Optional output Markdown summary path (alias: --output-md)",
    )
    return parser


async def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    ep_cfg = EvalEndpointConfig.resolve(
        base_url=args.base_url or None,
        judge_base_url=args.judge_base_url or None,
        model=args.model or None,
        judge_model=args.judge_model or None,
        api_key=args.api_key or None,
        judge_api_key=args.judge_api_key or None,
        concurrency=args.concurrency,
    )
    remote_cfg: RemoteArchivistConfig | None = None
    if args.archivist_url.strip():
        remote_cfg = RemoteArchivistConfig.resolve(
            archivist_url=args.archivist_url,
            archivist_api_key=args.archivist_api_key or None,
            agent_id=args.archivist_agent_id,
            namespace_prefix=args.namespace_prefix,
            retrieval_tool=args.remote_retrieval_tool,
            min_score=args.remote_min_score,
            outbox_wait_seconds=args.outbox_wait_seconds,
            outbox_poll_timeout=args.outbox_poll_timeout,
            keep_namespaces=bool(args.keep_namespaces),
            use_index_context=bool(args.use_index_context),
        )
    budgets = (
        tuple(int(x.strip()) for x in args.max_tokens_sweep.split(",") if x.strip())
        if args.max_tokens_sweep
        else (args.max_tokens,)
    )
    raw_ops = tuple(x.strip() for x in args.operating_points.split(",") if x.strip())
    ops: tuple[str, ...] | None = raw_ops if raw_ops else None

    report = await run_dual_pareto(
        data_file=args.data_file or None,
        operating_points=ops,
        max_tokens_sweep=budgets,
        limit=args.limit,
        search_limit=args.search_limit,
        dry_run=bool(args.dry_run),
        offline_embed=bool(args.offline_embed),
        endpoint_config=ep_cfg,
        remote_config=remote_cfg,
        cache_dir=args.cache_dir or None,
        checkpoint_dir=args.checkpoint_dir or None,
        max_budget_usd=args.max_budget_usd,
    )

    md = render_dual_pareto_markdown(report)
    if args.output:
        atomic_write_text(
            Path(args.output),
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        )
    if args.markdown_output:
        atomic_write_text(Path(args.markdown_output), md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
