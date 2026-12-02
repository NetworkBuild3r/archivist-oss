"""Live Dockerized head-to-head LongMemEval_S runner (INIT-027/SPEC-016).

Runs Archivist v3 and external baselines (Mem0 OSS, Graphiti, Hindsight,
Full-Context) under identical Answer & Judge endpoints (supports local DGX Spark
``--base-url`` for $0 cloud spend as well as cloud OpenAI).

Policy:
  - Never hardcode or fabricate competitor numbers.
  - Systems without a live reachable endpoint (or explicit ``--dry-run``) are
    marked honestly as ``skipped_unconfigured`` rather than estimated.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from benchmarks.academic.longmemeval.adapter import (
    DEFAULT_CACHE_DIR,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_MAX_TOKENS,
    _get_judge_prompt,
    _load_data,
    _sessions_to_markdown,
)
from benchmarks.academic.longmemeval.dual_pareto import (
    generate_synthetic_longmemeval_s,
    run_dual_pareto,
)
from benchmarks.academic.longmemeval.endpoints import (
    DEFAULT_CONCURRENCY,
    EvalEndpointConfig,
    OpenAICompatEvalClient,
)
from benchmarks.cache import DiskCache, SpendTracker, normalize_endpoint_url
from benchmarks.codemembench.schema import atomic_write_text
from benchmarks.stats import compute_pareto_frontier, maybe_ci, mcnemar_exact_test, percentile


@dataclass(frozen=True)
class HeadToHeadSystemSpec:
    """Declarative runner contract for a head-to-head comparison baseline."""

    name: str
    kind: str  # "archivist" | "full_context" | "http_adapter"
    description: str
    endpoint_env_var: str = ""
    docker_image_hint: str = ""


COMPETITOR_SYSTEMS: dict[str, HeadToHeadSystemSpec] = {
    "archivist_v3_zero_llm": HeadToHeadSystemSpec(
        name="archivist_v3_zero_llm",
        kind="archivist",
        description="Archivist v3 local single-file SQLite+FTS5+sqlite-vec+ONNX (Firewall ON, $0 ingest)",
    ),
    "archivist_v3_consolidated": HeadToHeadSystemSpec(
        name="archivist_v3_consolidated",
        kind="archivist",
        description="Archivist v3 with 1-pass batched AsyncSessionConsolidator (Firewall ON)",
    ),
    "full_context": HeadToHeadSystemSpec(
        name="full_context",
        kind="full_context",
        description="Full-context baseline concatenating all haystack sessions into the prompt",
    ),
    "mem0_oss": HeadToHeadSystemSpec(
        name="mem0_oss",
        kind="http_adapter",
        description="Mem0 OSS Dockerized HTTP adapter (POST /ingest, POST /retrieve)",
        endpoint_env_var="MEM0_BENCH_URL",
        docker_image_hint="mem0ai/mem0:latest",
    ),
    "graphiti": HeadToHeadSystemSpec(
        name="graphiti",
        kind="http_adapter",
        description="Graphiti Dockerized HTTP adapter (POST /ingest, POST /retrieve)",
        endpoint_env_var="GRAPHITI_BENCH_URL",
        docker_image_hint="zepai/graphiti:latest",
    ),
    "hindsight": HeadToHeadSystemSpec(
        name="hindsight",
        kind="http_adapter",
        description="Hindsight Dockerized HTTP adapter (POST /ingest, POST /retrieve)",
        endpoint_env_var="HINDSIGHT_BENCH_URL",
        docker_image_hint="vectorize/hindsight:latest",
    ),
    "letta": HeadToHeadSystemSpec(
        name="letta",
        kind="http_adapter",
        description="Letta (MemGPT) Dockerized HTTP adapter (POST /ingest, POST /retrieve)",
        endpoint_env_var="LETTA_BENCH_URL",
        docker_image_hint="letta/letta:latest",
    ),
    "raw_claude_md": HeadToHeadSystemSpec(
        name="raw_claude_md",
        kind="raw_claude_md",
        description="Flat append-only CLAUDE.md baseline truncated to max_tokens budget",
    ),
}


async def _run_full_context_baseline(
    *,
    items: list[dict[str, Any]],
    dry_run: bool,
    eval_client: OpenAICompatEvalClient | None,
) -> tuple[dict[str, Any], dict[str, bool]]:
    """Evaluate the full-context baseline (all sessions passed directly to generator)."""
    from archivist.utils.tokenizer import count_tokens

    correct_by_qid: dict[str, bool] = {}
    latencies: list[float] = []
    ctx_tokens: list[float] = []

    for it in items:
        qid = str(it.get("question_id", ""))
        question = str(it.get("question", ""))
        answer_gt = str(it.get("answer", ""))
        question_type = str(it.get("question_type", "unknown"))
        question_date = str(it.get("question_date") or "").strip()
        is_abs = qid.endswith("_abs")
        md_files, _ = _sessions_to_markdown(
            it.get("haystack_sessions", []),
            it.get("haystack_dates", []),
            qid,
            session_ids=it.get("haystack_session_ids"),
        )
        t0 = time.perf_counter()
        full_ctx = "\n\n".join(content for _, content in md_files)
        toks = count_tokens(full_ctx)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        if dry_run:
            ok = True if is_abs else (answer_gt.lower() in full_ctx.lower())
        else:
            assert eval_client is not None
            date_hdr = f"Current date: {question_date}\n\n" if question_date else ""
            hyp = await eval_client.chat_completion(
                role="answer_full_context",
                prompt=f"{date_hdr}History:\n{full_ctx}\n\nQuestion: {question}\n\nAnswer concisely:",
                max_tokens=256,
                temperature=0.0,
                use_judge_endpoint=False,
            )
            j_prompt = _get_judge_prompt(
                task=question_type,
                question=question,
                answer=answer_gt,
                response=hyp,
                abstention=is_abs,
            )
            verdict = await eval_client.chat_completion(
                role="judge_full_context",
                prompt=j_prompt,
                max_tokens=10,
                temperature=0.0,
                use_judge_endpoint=True,
            )
            ok = "yes" in (verdict or "").strip().lower()

        correct_by_qid[qid] = ok
        latencies.append(lat_ms)
        ctx_tokens.append(float(toks))

    scores = [1.0 if ok else 0.0 for ok in correct_by_qid.values()]
    bucket: dict[str, Any] = {}
    maybe_ci(scores, "overall_accuracy", bucket)
    summary = {
        "system": "full_context",
        "status": "completed",
        "evaluated_questions": len(items),
        "overall_accuracy": bucket.get("overall_accuracy", 0.0),
        "overall_accuracy_ci95": bucket.get("overall_accuracy_ci95"),
        "latency_p50_ms": round(percentile(latencies, 50), 2),
        "median_context_tokens": round(percentile(ctx_tokens, 50), 1),
    }
    return summary, correct_by_qid


async def _run_raw_claude_md_baseline(
    *,
    items: list[dict[str, Any]],
    max_tokens: int,
    dry_run: bool,
    eval_client: OpenAICompatEvalClient | None,
) -> tuple[dict[str, Any], dict[str, bool]]:
    """Flat append-only CLAUDE.md baseline truncated cleanly to *max_tokens*."""
    from archivist.utils.tokenizer import count_tokens

    correct_by_qid: dict[str, bool] = {}
    latencies: list[float] = []
    ctx_tokens: list[float] = []

    for it in items:
        qid = str(it.get("question_id", ""))
        question = str(it.get("question", ""))
        answer_gt = str(it.get("answer", ""))
        question_type = str(it.get("question_type", "unknown"))
        question_date = str(it.get("question_date") or "").strip()
        is_abs = qid.endswith("_abs")
        md_files, _ = _sessions_to_markdown(
            it.get("haystack_sessions", []),
            it.get("haystack_dates", []),
            qid,
            session_ids=it.get("haystack_session_ids"),
        )
        t0 = time.perf_counter()
        # Append-only CLAUDE.md: keep most-recent entries up to max_tokens.
        kept: list[str] = []
        toks = 0
        for _, content in reversed(md_files):
            for ln in reversed(content.splitlines()):
                lt = count_tokens(ln)
                if toks + lt > max_tokens:
                    break
                kept.append(ln)
                toks += lt
            if toks >= max_tokens:
                break
        claude_md = "\n".join(reversed(kept))
        lat_ms = (time.perf_counter() - t0) * 1000.0

        if dry_run:
            ok = True if is_abs else (answer_gt.lower() in claude_md.lower())
        else:
            assert eval_client is not None
            date_hdr = f"Current date: {question_date}\n\n" if question_date else ""
            hyp = await eval_client.chat_completion(
                role="answer_raw_claude_md",
                prompt=f"{date_hdr}CLAUDE.md:\n{claude_md}\n\nQuestion: {question}\n\nAnswer concisely:",
                max_tokens=256,
                temperature=0.0,
                use_judge_endpoint=False,
            )
            j_prompt = _get_judge_prompt(
                task=question_type,
                question=question,
                answer=answer_gt,
                response=hyp,
                abstention=is_abs,
            )
            verdict = await eval_client.chat_completion(
                role="judge_raw_claude_md",
                prompt=j_prompt,
                max_tokens=10,
                temperature=0.0,
                use_judge_endpoint=True,
            )
            ok = "yes" in (verdict or "").strip().lower()

        correct_by_qid[qid] = ok
        latencies.append(lat_ms)
        ctx_tokens.append(float(toks))

    scores = [1.0 if ok else 0.0 for ok in correct_by_qid.values()]
    bucket: dict[str, Any] = {}
    maybe_ci(scores, "overall_accuracy", bucket)
    summary = {
        "system": "raw_claude_md",
        "status": "completed",
        "evaluated_questions": len(items),
        "overall_accuracy": bucket.get("overall_accuracy", 0.0),
        "overall_accuracy_ci95": bucket.get("overall_accuracy_ci95"),
        "latency_p50_ms": round(percentile(latencies, 50), 2),
        "median_context_tokens": round(percentile(ctx_tokens, 50), 1),
    }
    return summary, correct_by_qid


async def _run_http_competitor_adapter(
    *,
    spec: HeadToHeadSystemSpec,
    adapter_url: str,
    items: list[dict[str, Any]],
    max_tokens: int,
    dry_run: bool,
    eval_client: OpenAICompatEvalClient | None,
) -> tuple[dict[str, Any], dict[str, bool]]:
    """Run a Dockerized external memory baseline via HTTP ``POST /ingest`` & ``POST /retrieve``."""
    norm_url = normalize_endpoint_url(adapter_url)
    from archivist.utils.tokenizer import count_tokens

    correct_by_qid: dict[str, bool] = {}
    latencies: list[float] = []
    ctx_tokens: list[float] = []

    async with httpx.AsyncClient(timeout=60.0) as client:
        for it in items:
            qid = str(it.get("question_id", ""))
            question = str(it.get("question", ""))
            answer_gt = str(it.get("answer", ""))
            question_type = str(it.get("question_type", "unknown"))
            question_date = str(it.get("question_date") or "").strip()
            is_abs = qid.endswith("_abs")

            ing = await client.post(
                f"{norm_url}/ingest",
                json={
                    "question_id": qid,
                    "sessions": it.get("haystack_sessions", []),
                    "dates": it.get("haystack_dates", []),
                },
            )
            ing.raise_for_status()
            t0 = time.perf_counter()
            ret = await client.post(
                f"{norm_url}/retrieve",
                json={
                    "question_id": qid,
                    "query": question,
                    "max_tokens": max_tokens,
                    "reference_time": question_date,
                },
            )
            ret.raise_for_status()
            lat_ms = (time.perf_counter() - t0) * 1000.0
            payload = ret.json()
            ctx = str(payload.get("context") or "")
            toks = int(payload.get("context_tokens") or count_tokens(ctx))

            if dry_run:
                ok = True if is_abs else (answer_gt.lower() in ctx.lower())
            else:
                assert eval_client is not None
                hyp = await eval_client.chat_completion(
                    role=f"answer_{spec.name}",
                    prompt=f"Retrieved memories:\n{ctx}\n\nQuestion: {question}\n\nAnswer concisely:",
                    max_tokens=256,
                    temperature=0.0,
                    use_judge_endpoint=False,
                )
                j_prompt = _get_judge_prompt(
                    task=question_type,
                    question=question,
                    answer=answer_gt,
                    response=hyp,
                    abstention=is_abs,
                )
                verdict = await eval_client.chat_completion(
                    role=f"judge_{spec.name}",
                    prompt=j_prompt,
                    max_tokens=10,
                    temperature=0.0,
                    use_judge_endpoint=True,
                )
                ok = "yes" in (verdict or "").strip().lower()

            correct_by_qid[qid] = ok
            latencies.append(lat_ms)
            ctx_tokens.append(float(toks))

    scores = [1.0 if ok else 0.0 for ok in correct_by_qid.values()]
    bucket: dict[str, Any] = {}
    maybe_ci(scores, "overall_accuracy", bucket)
    summary = {
        "system": spec.name,
        "status": "completed",
        "adapter_url": norm_url,
        "evaluated_questions": len(items),
        "overall_accuracy": bucket.get("overall_accuracy", 0.0),
        "overall_accuracy_ci95": bucket.get("overall_accuracy_ci95"),
        "latency_p50_ms": round(percentile(latencies, 50), 2),
        "median_context_tokens": round(percentile(ctx_tokens, 50), 1),
    }
    return summary, correct_by_qid


async def run_head_to_head(
    *,
    systems: Sequence[str] = (
        "archivist_v3_zero_llm",
        "archivist_v3_consolidated",
        "full_context",
        "raw_claude_md",
        "mem0_oss",
        "graphiti",
        "hindsight",
        "letta",
    ),
    data_file: str | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    limit: int = 0,
    dry_run: bool = False,
    endpoint_config: EvalEndpointConfig | None = None,
    competitor_urls: dict[str, str] | None = None,
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    max_budget_usd: float | None = 85.0,
) -> dict[str, Any]:
    """Run reproducible head-to-head comparison with zero fabricated rows."""
    for sname in systems:
        if sname not in COMPETITOR_SYSTEMS:
            raise ValueError(f"Unknown system {sname!r}; valid: {sorted(COMPETITOR_SYSTEMS)}")

    if data_file:
        items = _load_data(data_file)
    elif dry_run:
        items = generate_synthetic_longmemeval_s(limit if limit > 0 else 30)
    else:
        raise ValueError("--data-file is required unless --dry-run is set")

    if limit > 0:
        items = items[:limit]

    ep_cfg = endpoint_config or EvalEndpointConfig.resolve()
    cache = DiskCache(cache_dir) if cache_dir else None
    spend = SpendTracker(max_budget_usd=max_budget_usd)
    eval_client = (
        None if dry_run else OpenAICompatEvalClient(ep_cfg, cache=cache, spend_tracker=spend)
    )
    urls = dict(competitor_urls or {})

    rows: list[dict[str, Any]] = []
    outcomes_by_system: dict[str, dict[str, bool]] = {}

    try:
        arch_ops: list[str] = []
        if "archivist_v3_zero_llm" in systems:
            arch_ops.append("zero_llm_local_default")
        if "archivist_v3_consolidated" in systems:
            arch_ops.append("one_pass_async_consolidated")

        if arch_ops:
            dp = await run_dual_pareto(
                data_file=data_file,
                operating_points=arch_ops,
                max_tokens_sweep=(max_tokens,),
                limit=len(items),
                dry_run=dry_run,
                endpoint_config=ep_cfg,
                cache_dir=cache_dir,
                max_budget_usd=max_budget_usd,
                shared_spend_tracker=spend,
            )
            op_to_sys = {
                "zero_llm_local_default": "archivist_v3_zero_llm",
                "one_pass_async_consolidated": "archivist_v3_consolidated",
            }
            per_pt = dp.get("per_point_outcomes", {})
            for pt in dp["operating_points"]:
                op_name = pt["operating_point"]
                sname = op_to_sys.get(op_name, op_name)
                rows.append(
                    {
                        "system": sname,
                        "status": "completed",
                        "evaluated_questions": pt["evaluated_questions"],
                        "overall_accuracy": pt["overall_accuracy"],
                        "overall_accuracy_ci95": pt.get("overall_accuracy_ci95"),
                        "latency_p50_ms": pt["latency_p50_ms"],
                        "median_context_tokens": pt["median_context_tokens"],
                    }
                )
                pt_key = f"{op_name}@tok{pt['max_tokens']}"
                if pt_key in per_pt:
                    outcomes_by_system[sname] = dict(per_pt[pt_key])

        if "full_context" in systems:
            fc_row, fc_out = await _run_full_context_baseline(
                items=items,
                dry_run=dry_run,
                eval_client=eval_client,
            )
            rows.append(fc_row)
            outcomes_by_system["full_context"] = fc_out

        if "raw_claude_md" in systems:
            rc_row, rc_out = await _run_raw_claude_md_baseline(
                items=items,
                max_tokens=max_tokens,
                dry_run=dry_run,
                eval_client=eval_client,
            )
            rows.append(rc_row)
            outcomes_by_system["raw_claude_md"] = rc_out

        for sname in systems:
            spec = COMPETITOR_SYSTEMS[sname]
            if spec.kind != "http_adapter":
                continue
            url = urls.get(sname, "").strip()
            if not url:
                rows.append(
                    {
                        "system": sname,
                        "status": "skipped_unconfigured",
                        "reason": (
                            f"Set --{sname.replace('_', '-')}-url or {spec.endpoint_env_var} "
                            f"(Docker image hint: {spec.docker_image_hint}) for live measurement; "
                            f"fabricated estimates are prohibited."
                        ),
                        "overall_accuracy": None,
                        "latency_p50_ms": None,
                        "median_context_tokens": None,
                    }
                )
                continue
            comp_row, comp_out = await _run_http_competitor_adapter(
                spec=spec,
                adapter_url=url,
                items=items,
                max_tokens=max_tokens,
                dry_run=dry_run,
                eval_client=eval_client,
            )
            rows.append(comp_row)
            outcomes_by_system[sname] = comp_out
    finally:
        if eval_client is not None:
            await eval_client.aclose()

    completed_rows = [r for r in rows if r["status"] == "completed"]
    pareto = compute_pareto_frontier(completed_rows)

    paired: dict[str, Any] = {}
    if "full_context" in outcomes_by_system:
        for sname, s_out in outcomes_by_system.items():
            if sname == "full_context":
                continue
            common = sorted(set(s_out) & set(outcomes_by_system["full_context"]))
            if common:
                paired[f"{sname}_vs_full_context"] = mcnemar_exact_test(
                    [s_out[q] for q in common],
                    [outcomes_by_system["full_context"][q] for q in common],
                )

    return {
        "benchmark": "LongMemEval_S_HeadToHead",
        "mode": "dry-run-offline" if dry_run else "live",
        "provenance": ep_cfg.to_provenance_dict(),
        "systems": rows,
        "pareto_frontier": pareto,
        "paired_tests": paired,
        "spend": spend.summary(),
        "available_specs": {k: asdict(v) for k, v in COMPETITOR_SYSTEMS.items()},
    }


async def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Live Dockerized Head-to-Head LongMemEval_S Runner (SPEC-016)"
    )
    parser.add_argument("--data-file", type=str, default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--base-url", type=str, default="")
    parser.add_argument("--judge-base-url", type=str, default="")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--api-key", type=str, default="")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--mem0-url", type=str, default="")
    parser.add_argument("--graphiti-url", type=str, default="")
    parser.add_argument("--hindsight-url", type=str, default="")
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args(argv)

    ep_cfg = EvalEndpointConfig.resolve(
        base_url=args.base_url or None,
        judge_base_url=args.judge_base_url or None,
        model=args.model or None,
        judge_model=args.judge_model or None,
        api_key=args.api_key or None,
        concurrency=args.concurrency,
    )
    comp_urls = {
        "mem0_oss": args.mem0_url or os.environ.get("MEM0_BENCH_URL", ""),
        "graphiti": args.graphiti_url or os.environ.get("GRAPHITI_BENCH_URL", ""),
        "hindsight": args.hindsight_url or os.environ.get("HINDSIGHT_BENCH_URL", ""),
    }
    report = await run_head_to_head(
        data_file=args.data_file or None,
        max_tokens=args.max_tokens,
        limit=args.limit,
        dry_run=bool(args.dry_run),
        endpoint_config=ep_cfg,
        competitor_urls=comp_urls,
    )
    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        atomic_write_text(Path(args.output), serialized)
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
