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
from collections.abc import Sequence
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
)

load_repo_env()

logger = logging.getLogger("archivist.benchmark.dual_pareto")

OPERATING_POINTS: tuple[str, ...] = (
    "zero_llm_local_default",
    "one_pass_async_consolidated",
    "firewall_off_control",
)

_ANSWER_SYSTEM_PROMPT = (
    "You are a concise, accurate personal memory assistant. Answer the user's "
    "question using ONLY the retrieved memory context provided. If the context "
    "does not contain enough information to answer the question, explicitly "
    "state that the information is not available in your memory."
)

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
        task_accs.append(float(qt_entry["accuracy"]))
        for rk in ("recall@5", "ndcg@5", "recall@10", "ndcg@10"):
            vals = [r["retrieval"][rk] for r in rows if rk in r.get("retrieval", {})]
            if vals:
                qt_entry[rk] = round(sum(vals) / len(vals), 4)
        by_qtype[qt] = qt_entry

    all_scores = [1.0 if r["correct"] else 0.0 for r in entries]
    acc_bucket: dict[str, Any] = {}
    maybe_ci(all_scores, "overall_accuracy", acc_bucket)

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

    return {
        "operating_point": operating_point,
        "max_tokens": max_tokens,
        "firewall_enabled": operating_point != "firewall_off_control",
        "evaluated_questions": len(entries),
        "total_questions": total_questions,
        "overall_accuracy": acc_bucket.get("overall_accuracy", 0.0),
        "overall_accuracy_ci95": acc_bucket.get("overall_accuracy_ci95"),
        "task_averaged_accuracy": (round(sum(task_accs) / len(task_accs), 4) if task_accs else 0.0),
        "abstention_accuracy": abs_acc,
        "retrieval": retr_summary,
        "by_question_type": by_qtype,
        "latency_p50_ms": round(percentile(latencies, 50), 2),
        "latency_p95_ms": round(percentile(latencies, 95), 2),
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


async def run_dual_pareto(
    *,
    data_file: str | None = None,
    operating_points: Sequence[str] = OPERATING_POINTS,
    max_tokens_sweep: Sequence[int] = (DEFAULT_MAX_TOKENS,),
    limit: int = 0,
    search_limit: int = 10,
    dry_run: bool = False,
    offline_embed: bool = False,
    endpoint_config: EvalEndpointConfig | None = None,
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    checkpoint_dir: str | Path | None = None,
    max_budget_usd: float | None = 85.0,
    transport: Any | None = None,
    shared_spend_tracker: SpendTracker | None = None,
) -> dict[str, Any]:
    """Execute the sealed LongMemEval_S dual-Pareto benchmark with full statistical reporting."""
    from archivist.features.local_onnx import LocalOnnxConfig, LocalOnnxRuntime

    for op in operating_points:
        if op not in OPERATING_POINTS:
            raise ValueError(f"Unknown operating point {op!r}; valid: {OPERATING_POINTS}")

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

    point_summaries: list[dict[str, Any]] = []
    results_by_key: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    primary_budget = 4000 if 4000 in max_tokens_sweep else max_tokens_sweep[0]

    # Quiet per-question migration log noise during multi-question sweeps.
    logging.getLogger("archivist.migrations").setLevel(logging.WARNING)

    try:
        q_sem = asyncio.Semaphore(ep_cfg.concurrency)

        for tok_budget in max_tokens_sweep:
            for op in operating_points:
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
                    it: dict[str, Any],
                    *,
                    _op: str = op,
                    _tok: int = tok_budget,
                    _ckpt: Path | None = ckpt_path,
                    _completed: dict[str, dict[str, Any]] = completed,
                ) -> dict[str, Any]:
                    qid = str(it.get("question_id", ""))
                    if qid in _completed:
                        return _completed[qid]
                    async with q_sem:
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

                entries = list(await asyncio.gather(*(_run_one(it) for it in items)))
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
        shared_onnx.unload()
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

    pair_cons = _pair_outcomes(
        "one_pass_async_consolidated", "zero_llm_local_default", primary_budget
    )
    if pair_cons is not None:
        paired_tests["consolidated_vs_zero_llm"] = mcnemar_exact_test(*pair_cons)

    pair_fw = _pair_outcomes("zero_llm_local_default", "firewall_off_control", primary_budget)
    firewall_delta_pp: float | None = None
    if pair_fw is not None:
        fw_test = mcnemar_exact_test(*pair_fw)
        firewall_delta_pp = abs(float(fw_test["delta_pp"]))
        fw_test["within_0_5pp_gate"] = firewall_delta_pp <= 0.5
        paired_tests["firewall_on_vs_off"] = fw_test

    # ── 3D Pareto frontier (accuracy ↑, latency p50 ↓, median context tokens ↓) ─
    pareto_points = compute_pareto_frontier(point_summaries)

    provenance = ep_cfg.to_provenance_dict()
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

    spend_summary = global_spend.summary()
    manifest = build_run_manifest(
        benchmark="LongMemEval_S_DualPareto",
        profile="v3-dual-pareto" + ("-dry-run" if dry_run else ""),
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
                    "latency_p50_ms": p["latency_p50_ms"],
                    "median_context_tokens": p["median_context_tokens"],
                    "is_pareto_optimal": p["is_pareto_optimal"],
                }
                for p in pareto_points
            ],
            "firewall_delta_pp": firewall_delta_pp,
        },
        reproduce_cmd=(
            f"python -m benchmarks.academic.longmemeval.dual_pareto "
            f"--data-file {data_label} --base-url {ep_cfg.base_url_sanitized} "
            f"--model {ep_cfg.model} --judge-model {ep_cfg.judge_model}"
        ),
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
        "spend": spend_summary,
        "cache": cache.stats() if cache is not None else None,
        "operating_points": point_summaries,
    }


def render_dual_pareto_markdown(report: dict[str, Any]) -> str:
    """Render an honest, publication-grade Markdown Dual-Pareto summary."""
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
    caveat = prov.get("comparability_caveat")
    if caveat:
        lines.append(f"- **Comparability Caveat:** {caveat}")
    lines.extend(
        [
            "",
            "## Dual-Pareto Operating Points",
            "",
            "| Operating Point | Budget | Accuracy | 95% CI | R@5 | NDCG@5 | p50 (ms) | Median Tok | Firewall | Pareto |",
            "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for p in report.get("pareto_frontier", []):
        ci = p.get("overall_accuracy_ci95")
        ci_str = f"[{ci[0]:.1%}, {ci[1]:.1%}]" if ci else f"n<{MIN_N_FOR_CI}"
        retr = p.get("retrieval", {})
        r5 = f"{retr.get('recall@5', 0.0):.4f}" if "recall@5" in retr else "—"
        n5 = f"{retr.get('ndcg@5', 0.0):.4f}" if "ndcg@5" in retr else "—"
        fw = "ON" if p.get("firewall_enabled") else "OFF"
        par = "YES" if p.get("is_pareto_optimal") else "no"
        lines.append(
            f"| `{p['operating_point']}` | {p['max_tokens']} | "
            f"{p['overall_accuracy']:.1%} | {ci_str} | {r5} | {n5} | "
            f"{p['latency_p50_ms']:.1f} | {p['median_context_tokens']:.0f} | {fw} | {par} |"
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
        description="Sealed 500-Q LongMemEval_S Dual-Pareto Runner with First-Class DGX Spark Support (SPEC-016)",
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
        default=",".join(OPERATING_POINTS),
        help=f"Comma-separated operating points (default: {','.join(OPERATING_POINTS)})",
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
        type=str,
        default="",
        help="Optional output JSON report path",
    )
    parser.add_argument(
        "--markdown-output",
        type=str,
        default="",
        help="Optional output Markdown summary path",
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
    budgets = (
        tuple(int(x.strip()) for x in args.max_tokens_sweep.split(",") if x.strip())
        if args.max_tokens_sweep
        else (args.max_tokens,)
    )
    ops = tuple(x.strip() for x in args.operating_points.split(",") if x.strip())

    report = await run_dual_pareto(
        data_file=args.data_file or None,
        operating_points=ops,
        max_tokens_sweep=budgets,
        limit=args.limit,
        search_limit=args.search_limit,
        dry_run=bool(args.dry_run),
        offline_embed=bool(args.offline_embed),
        endpoint_config=ep_cfg,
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
