"""Deterministic offline evaluation runner for CodeMemBench (INIT-027/SPEC-015).

Evaluates any subset or split (``evolve`` 120 tasks, ``heldout`` 60 tasks, or all
180 tasks) strictly against Archivist's real Wave 3B ``SqliteRepository`` +
``UnifiedRetrievalPipeline`` + ``LocalOnnxRuntime(offline_deterministic=True)``.

Zero paid LLM calls, zero ``archivist.crsi`` imports, zero LongMemEval contamination.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.append(str(_SRC_ROOT))

from benchmarks.codemembench.generator import (
    DEFAULT_SEED,
    generate_codemembench_tasks,
    materialize_codemembench_private_dir,
)
from benchmarks.codemembench.schema import (
    CATEGORIES,
    CATEGORY_TARGETS,
    P50_LATENCY_CEILING_MS,
    CodeMemBenchTask,
    TaskEvalOutcome,
    assert_no_longmemeval_contamination,
    atomic_write_text,
)
from benchmarks.stats import MIN_N_FOR_CI, build_run_manifest, maybe_ci, percentile


async def evaluate_single_task(
    task: CodeMemBenchTask,
    *,
    pipeline_kwargs: dict[str, Any] | None = None,
    tenant_id: str = "codemembench",
) -> TaskEvalOutcome:
    """Seed an isolated SQLite Wave 3B repository and score one CodeMemBench task."""
    assert_no_longmemeval_contamination(task.id, task.prompt, task.scope)

    from archivist.features.local_onnx import LocalOnnxConfig, LocalOnnxRuntime
    from archivist.retrieval.pipeline import RetrievalRequest, UnifiedRetrievalPipeline
    from archivist.security.trust_tiers import TrustTier
    from archivist.storage.sqlite_repo import SqliteRepository
    from archivist.write.tiering import extract_l0_deterministic, extract_l1_query_window

    onnx = LocalOnnxRuntime(LocalOnnxConfig(offline_deterministic=True, rerank_enabled=True))

    with tempfile.TemporaryDirectory(prefix="codemembench_task_") as tmp_dir:
        db_path = Path(tmp_dir) / "task.db"
        repo = SqliteRepository(db_path=db_path, vector_dim=onnx.vector_dim)
        await repo.initialize()
        try:
            # Seed chunks (preserving bi-temporal validity & supersession links).
            for mem in task.memories:
                emb = onnx.embed_one(mem.content)
                try:
                    tier = TrustTier(mem.trust_tier)
                except ValueError:
                    tier = TrustTier.T1_AGENT
                await repo.upsert_chunk(
                    tenant_id=tenant_id,
                    scope_id=task.scope,
                    content=mem.content,
                    embedding=emb,
                    chunk_id=mem.chunk_id,
                    l0=extract_l0_deterministic(mem.content, max_tokens=100),
                    l1=extract_l1_query_window(mem.content, "", max_tokens=256),
                    kind=mem.kind,
                    tags=mem.tags,
                    trust_tier=tier,
                    actor_id="codemembench",
                    source_client="codemembench",
                    valid_from=mem.valid_from,
                    valid_to=mem.valid_to,
                    supersedes_id=mem.supersedes_id or "",
                )

            # Seed optional bi-temporal knowledge graph entities, facts, and relationships.
            entity_ids: dict[str, int] = {}
            for ent in task.entities:
                rec = await repo.upsert_entity(
                    ent.name,
                    tenant_id=tenant_id,
                    scope_id=task.scope,
                    entity_type=ent.entity_type,
                )
                entity_ids[ent.name] = rec.id

            for fact in task.facts:
                eid = entity_ids.get(fact.subject)
                if eid is None:
                    rec = await repo.upsert_entity(
                        fact.subject,
                        tenant_id=tenant_id,
                        scope_id=task.scope,
                    )
                    eid = rec.id
                    entity_ids[fact.subject] = eid
                await repo.upsert_fact(
                    tenant_id=tenant_id,
                    scope_id=task.scope,
                    entity_id=eid,
                    fact_text=fact.fact_text,
                    subject=fact.subject,
                    predicate=fact.predicate,
                    object_val=fact.obj,
                    valid_at=fact.valid_from,
                    invalid_at=fact.valid_to,
                )

            for rel in task.relationships:
                src_id = entity_ids.get(rel.source)
                if src_id is None:
                    src_id = (
                        await repo.upsert_entity(
                            rel.source, tenant_id=tenant_id, scope_id=task.scope
                        )
                    ).id
                    entity_ids[rel.source] = src_id
                tgt_id = entity_ids.get(rel.target)
                if tgt_id is None:
                    tgt_id = (
                        await repo.upsert_entity(
                            rel.target, tenant_id=tenant_id, scope_id=task.scope
                        )
                    ).id
                    entity_ids[rel.target] = tgt_id
                await repo.upsert_relationship(
                    tenant_id=tenant_id,
                    scope_id=task.scope,
                    source_entity_id=src_id,
                    target_entity_id=tgt_id,
                    relation_type=rel.relation_type,
                    evidence=rel.evidence,
                    valid_at=rel.valid_from,
                    invalid_at=rel.valid_to,
                )

            # Build UnifiedRetrievalPipeline with optional CRSI-tuned hyperparameters.
            p_kwargs = dict(pipeline_kwargs or {})
            abstention_threshold = float(p_kwargs.pop("abstention_threshold", 0.15))
            pipeline = UnifiedRetrievalPipeline(
                repo,
                embed_fn=onnx.embed_one,
                rerank_fn=onnx.rerank,
                **p_kwargs,
            )

            t0 = time.perf_counter()
            resp = await pipeline.retrieve(
                RetrievalRequest(
                    query=task.prompt,
                    tenant_id=tenant_id,
                    scopes=[task.scope],
                    max_tokens=task.max_tokens,
                    limit=10,
                    as_of=task.as_of,
                    reference_time=task.reference_time,
                    kind=task.kind_filter,
                    abstention_threshold=abstention_threshold,
                )
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            await repo.close()

    return _score_retrieval_response(task, resp, elapsed_ms)


def _score_retrieval_response(
    task: CodeMemBenchTask,
    resp: Any,
    elapsed_ms: float,
) -> TaskEvalOutcome:
    """Deterministically score a ``RetrievalResponse`` against a ``CodeMemBenchTask``."""
    retrieved_ids = [str(s.get("id", "")) for s in (resp.sources or []) if s.get("id")]
    # Search across framed context + source texts + graph facts/relationships.
    combined_parts: list[str] = [str(resp.context or "")]
    for src in resp.sources or []:
        combined_parts.append(str(src.get("text") or ""))
    for gf in resp.graph_facts or []:
        combined_parts.append(str(gf.get("fact_text") or ""))
        combined_parts.append(str(gf.get("object") or ""))
    for gr in resp.graph_relationships or []:
        combined_parts.append(str(gr.get("target_name") or ""))
        combined_parts.append(str(gr.get("evidence") or ""))
    haystack = "\n".join(combined_parts)
    haystack_lower = haystack.lower()

    if task.expect_abstain:
        # Unanswerable query: Stage 4 calibrated abstention gate must fire honestly.
        effective_abstain = bool(resp.abstain_recommended)
        score = 1.0 if effective_abstain else 0.0
        passed = effective_abstain
        summary = (
            f"Correctly abstained ({resp.abstention_reason or 'low_confidence'})"
            if passed
            else f"Failed to abstain (top_score={resp.top_score:.4f}, sources={len(retrieved_ids)})"
        )
        return TaskEvalOutcome(
            task_id=task.id,
            category=task.category,
            split=task.split,
            score=score,
            passed=passed,
            latency_ms=round(elapsed_ms, 3),
            context_tokens=int(resp.total_tokens),
            abstained=effective_abstain,
            top_score=float(resp.top_score),
            retrieved_chunk_ids=retrieved_ids,
            summary=summary,
        )

    matched: list[str] = []
    missing: list[str] = []
    for tok in task.expected_tokens:
        if tok.lower() in haystack_lower:
            matched.append(tok)
        else:
            missing.append(tok)

    forbidden_hits: list[str] = [
        tok for tok in task.forbidden_tokens if tok.lower() in haystack_lower
    ]

    retrieved_set = set(retrieved_ids)
    missing_chunks = [cid for cid in task.expected_chunk_ids if cid not in retrieved_set]
    chunk_recall = (
        (len(task.expected_chunk_ids) - len(missing_chunks)) / len(task.expected_chunk_ids)
        if task.expected_chunk_ids
        else 1.0
    )

    token_recall = len(matched) / len(task.expected_tokens) if task.expected_tokens else 1.0
    base_recall = 0.8 * token_recall + 0.2 * chunk_recall
    penalty = (
        0.5 * (len(forbidden_hits) / len(task.forbidden_tokens)) if task.forbidden_tokens else 0.0
    )
    abstain_penalty = 0.5 if resp.abstain_recommended else 0.0
    score = max(0.0, min(1.0, base_recall - penalty - abstain_penalty))
    passed = (
        len(missing) == 0
        and len(missing_chunks) == 0
        and len(forbidden_hits) == 0
        and not bool(resp.abstain_recommended)
    )
    summary = (
        f"PASS ({len(matched)}/{len(task.expected_tokens)} expected tokens, "
        f"{len(task.expected_chunk_ids) - len(missing_chunks)}/{len(task.expected_chunk_ids)} chunks, "
        f"0 forbidden)"
        if passed
        else (
            f"FAIL missing={missing} missing_chunks={missing_chunks} "
            f"forbidden={forbidden_hits} abstained={resp.abstain_recommended}"
        )
    )
    return TaskEvalOutcome(
        task_id=task.id,
        category=task.category,
        split=task.split,
        score=round(score, 6),
        passed=passed,
        latency_ms=round(elapsed_ms, 3),
        context_tokens=int(resp.total_tokens),
        abstained=bool(resp.abstain_recommended),
        top_score=float(resp.top_score),
        matched_tokens=matched,
        missing_tokens=missing,
        forbidden_hits=forbidden_hits,
        retrieved_chunk_ids=retrieved_ids,
        summary=summary,
    )


async def run_codemembench(
    *,
    split: str = "heldout",
    seed: int = DEFAULT_SEED,
    limit: int = 0,
    tasks: Sequence[CodeMemBenchTask] | None = None,
    pipeline_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run deterministic offline CodeMemBench evaluation on ``evolve``, ``heldout``, or ``all``."""
    if split not in ("evolve", "heldout", "all"):
        raise ValueError(f"Unsupported split {split!r}; expected 'evolve', 'heldout', or 'all'")

    all_tasks = list(tasks) if tasks is not None else generate_codemembench_tasks(seed=seed)
    selected = all_tasks if split == "all" else [t for t in all_tasks if t.split == split]
    if limit > 0:
        selected = selected[:limit]

    outcomes: list[TaskEvalOutcome] = []
    by_category: dict[str, list[TaskEvalOutcome]] = collections.defaultdict(list)
    for task in selected:
        out = await evaluate_single_task(task, pipeline_kwargs=pipeline_kwargs)
        outcomes.append(out)
        by_category[task.category].append(out)

    all_scores = [o.score for o in outcomes]
    all_passed = [1.0 if o.passed else 0.0 for o in outcomes]
    latencies = [o.latency_ms for o in outcomes]
    ctx_tokens = [float(o.context_tokens) for o in outcomes]

    overall_bucket: dict[str, Any] = {}
    maybe_ci(all_passed, "success_rate", overall_bucket)
    maybe_ci(all_scores, "mean_score", overall_bucket)

    cat_summary: dict[str, dict[str, Any]] = {}
    targets_met: dict[str, bool] = {}
    for cat in CATEGORIES:
        cat_outs = by_category.get(cat, [])
        if not cat_outs:
            continue
        cat_pass = [1.0 if o.passed else 0.0 for o in cat_outs]
        cat_scores = [o.score for o in cat_outs]
        entry: dict[str, Any] = {
            "count": len(cat_outs),
            "passed": sum(1 for o in cat_outs if o.passed),
            "target": CATEGORY_TARGETS[cat],
            "latency_p50_ms": round(percentile([o.latency_ms for o in cat_outs], 50), 2),
        }
        maybe_ci(cat_pass, "success_rate", entry)
        if len(cat_scores) >= MIN_N_FOR_CI:
            maybe_ci(cat_scores, "mean_score", entry)
        else:
            entry["mean_score"] = round(sum(cat_scores) / len(cat_scores), 4)
        met = float(entry["success_rate"]) >= CATEGORY_TARGETS[cat]
        entry["target_met"] = met
        targets_met[cat] = met
        cat_summary[cat] = entry

    p50_ms = round(percentile(latencies, 50), 2)
    p95_ms = round(percentile(latencies, 95), 2)
    latency_target_met = p50_ms < P50_LATENCY_CEILING_MS

    summary: dict[str, Any] = {
        "benchmark": "CodeMemBench",
        "split": split,
        "seed": seed,
        "total_tasks": len(outcomes),
        "passed_tasks": sum(1 for o in outcomes if o.passed),
        **overall_bucket,
        "by_category": cat_summary,
        "latency_ms": {"p50": p50_ms, "p95": p95_ms},
        "context_tokens": {
            "median": round(percentile(ctx_tokens, 50), 1),
            "p95": round(percentile(ctx_tokens, 95), 1),
        },
        "targets_met": {
            **targets_met,
            "p50_under_200ms": latency_target_met,
        },
        "all_targets_met": all(targets_met.values()) and latency_target_met,
        "estimated_usd": 0.0,
        "llm_calls": 0,
    }

    manifest = build_run_manifest(
        benchmark="CodeMemBench",
        profile=f"v3-offline-{split}",
        data_file=f"codemembench_seed{seed}_{split}",
        evaluated_questions=len(outcomes),
        total_questions=len(selected),
        judge_model="deterministic-offline",
        judge_prompt_hash="deterministic-offline-v1",
        answer_model="none",
        embed_model="offline-deterministic-hash-384d",
        max_tokens=2000,
        judge_fallbacks=0,
        estimated_usd=0.0,
        metrics={
            "success_rate": summary.get("success_rate"),
            "mean_score": summary.get("mean_score"),
            "by_category": cat_summary,
            "latency_ms": summary["latency_ms"],
            "all_targets_met": summary["all_targets_met"],
        },
        reproduce_cmd=f"python -m benchmarks.codemembench.runner --split {split} --seed {seed}",
    )

    return {
        "manifest": manifest,
        "summary": summary,
        "results": [asdict(o) for o in outcomes],
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a compact Markdown report for CodeMemBench."""
    s = report["summary"]
    lines = [
        f"# CodeMemBench Report (`split={s['split']}`, `n={s['total_tasks']}`)",
        "",
        f"- **Overall Memory->Action SR:** `{s['success_rate']:.1%}` "
        f"(`{s['passed_tasks']}/{s['total_tasks']}`)",
        f"- **Latency:** `p50={s['latency_ms']['p50']:.2f}ms`, `p95={s['latency_ms']['p95']:.2f}ms` "
        f"(ceiling `< {P50_LATENCY_CEILING_MS:.0f}ms`)",
        f"- **Context Tokens:** `median={s['context_tokens']['median']:.0f}`, "
        f"`p95={s['context_tokens']['p95']:.0f}`",
        "- **LLM Calls / Cost:** `0` calls / `$0.00` (deterministic offline)",
        f"- **All SPEC-015 Targets Met:** `{s['all_targets_met']}`",
        "",
        "| Category | Passed | SR | Target | p50 (ms) | Status |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for cat, entry in s.get("by_category", {}).items():
        status = "PASS" if entry.get("target_met") else "FAIL"
        lines.append(
            f"| `{cat}` | {entry['passed']}/{entry['count']} | "
            f"{entry['success_rate']:.1%} | >= {entry['target']:.0%} | "
            f"{entry['latency_p50_ms']:.2f} | {status} |"
        )
    return "\n".join(lines) + "\n"


async def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CodeMemBench (180-task coding-agent memory benchmark, SPEC-015)"
    )
    parser.add_argument(
        "--split",
        choices=["evolve", "heldout", "all"],
        default="heldout",
        help="Dataset split to evaluate (default: heldout)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed")
    parser.add_argument("--limit", type=int, default=0, help="Limit tasks (0 = full split)")
    parser.add_argument(
        "--materialize-private-dir",
        type=str,
        default="",
        help="Optional directory outside git to materialize CRSI tasks_evolve/heldout JSONL",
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
    args = parser.parse_args(argv)

    if args.materialize_private_dir:
        paths = materialize_codemembench_private_dir(
            Path(args.materialize_private_dir).expanduser(),
            seed=args.seed,
        )
        print(
            json.dumps(
                {k: str(v) for k, v in paths.items()},
                indent=2,
            )
        )

    report = await run_codemembench(split=args.split, seed=args.seed, limit=args.limit)
    if args.output:
        atomic_write_text(
            Path(args.output),
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        )
    if args.markdown_output:
        atomic_write_text(Path(args.markdown_output), render_markdown_report(report))

    print(render_markdown_report(report))
    return 0 if report["summary"]["all_targets_met"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
