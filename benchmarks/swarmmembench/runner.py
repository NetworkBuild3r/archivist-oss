"""SwarmMemBench CLI runner with Wilson 95% CIs, McNemar exact tests & honest-losses report.

Usage (zero-cost offline CI mode):
    uv run python -m benchmarks.swarmmembench.runner --offline --out-dir benchmarks/results/swarmmembench

Optional live provider-metered KV-cache probes (explicit opt-in only):
    uv run python -m benchmarks.swarmmembench.runner --live-anthropic --live-xai
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from benchmarks.codemembench.schema import atomic_write_text
from benchmarks.stats import compute_pareto_frontier, maybe_ci, mcnemar_exact_test, percentile
from benchmarks.swarmmembench.adapters import (
    ArchivistBranchedAdapter,
    ArchivistFlatAdapter,
    HttpSwarmAdapter,
    RawClaudeMdAdapter,
)
from benchmarks.swarmmembench.graders import evaluate_task
from benchmarks.swarmmembench.scenarios import generate_swarmmembench_tasks
from benchmarks.swarmmembench.schema import SWARM_LANES, TaskOutcome

EXTERNAL_SWARM_ENV_VARS: dict[str, str] = {
    "mem0_oss": "MEM0_SWARM_URL",
    "graphiti": "GRAPHITI_SWARM_URL",
    "letta": "LETTA_SWARM_URL",
}


def _summarize_system(name: str, outcomes: list[TaskOutcome]) -> dict[str, Any]:
    scores = [1.0 if o.passed else 0.0 for o in outcomes]
    overall: dict[str, Any] = {}
    maybe_ci(scores, "pass_rate", overall)

    by_lane: dict[str, dict[str, Any]] = {}
    for lane in SWARM_LANES:
        l_out = [o for o in outcomes if o.lane == lane]
        if not l_out:
            continue
        l_scores = [1.0 if o.passed else 0.0 for o in l_out]
        l_bucket: dict[str, Any] = {
            "passed": sum(1 for o in l_out if o.passed),
            "total": len(l_out),
        }
        maybe_ci(l_scores, "pass_rate", l_bucket)
        if lane == "prompt_cache_economics":
            l_bucket["mean_prefix_hit_rate"] = round(
                sum(o.prefix_hit_rate for o in l_out) / len(l_out), 4
            )
        by_lane[lane] = l_bucket

    latencies = [o.latency_ms for o in outcomes]
    tokens = [float(o.context_tokens) for o in outcomes]
    return {
        "system": name,
        "status": "completed",
        "evaluated_tasks": len(outcomes),
        "passed_tasks": sum(1 for o in outcomes if o.passed),
        "pass_rate": overall.get("pass_rate", 0.0),
        "pass_rate_ci95": overall.get("pass_rate_ci95"),
        "latency_p50_ms": round(percentile(latencies, 50), 3),
        "latency_p95_ms": round(percentile(latencies, 95), 3),
        "median_context_tokens": round(percentile(tokens, 50), 1),
        "leaks_detected": sum(1 for o in outcomes if o.leak_detected),
        "unrelated_noise_events": sum(1 for o in outcomes if o.unrelated_noise),
        "by_lane": by_lane,
    }


def _probe_live_provider_cache(*, provider: str) -> dict[str, Any]:
    """Optional live provider-metered KV-cache probe (ONLY invoked when explicitly requested)."""
    import tempfile

    import httpx

    from archivist.adapters import ArchivistClaudeAdapter, ArchivistXaiAdapter
    from archivist.storage.local_store import LocalMemoryStore

    if provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            return {
                "provider": "anthropic",
                "status": "skipped_unconfigured",
                "reason": "ANTHROPIC_API_KEY not set",
            }
        model = os.environ.get("ANTHROPIC_BENCH_MODEL", "claude-sonnet-4-5-20250929")
    elif provider == "xai":
        api_key = os.environ.get("XAI_API_KEY", "").strip()
        if not api_key:
            return {
                "provider": "xai",
                "status": "skipped_unconfigured",
                "reason": "XAI_API_KEY not set",
            }
        model = os.environ.get("XAI_BENCH_MODEL", "grok-4-fast-reasoning")
    else:
        raise ValueError(f"Unsupported provider: {provider!r}")

    # Seed >= 1,200 tokens of stable architectural invariants so Anthropic's 1,024-token
    # minimum cacheable prefix threshold is crossed cleanly.
    with tempfile.TemporaryDirectory(prefix=f"smb-live-{provider}-") as td:
        store = LocalMemoryStore(Path(td) / "live.db", offline_deterministic=True)
        try:
            scope = "project:kv-probe"
            for i in range(18):
                store.save_memory(
                    f"Architecture Decision #{i:02d}: service module_{i} enforces deterministic "
                    f"WAL persistence, zero-trust RBAC scope boundaries, strict token budgets, "
                    f"and non-blocking telemetry export across multi-agent worker pools. "
                    f"Invariant checksum key_{i:02d} must remain stable across parallel turns.",
                    scope=scope,
                    kind="decision",
                )
            queries = [
                "Summarize module_01 and module_02 invariants in one sentence.",
                "Summarize module_05 and module_06 invariants in one sentence.",
                "Summarize module_10 and module_11 invariants in one sentence.",
            ]
            turns: list[dict[str, Any]] = []
            with httpx.Client(timeout=60.0) as client:
                if provider == "anthropic":
                    adapter = ArchivistClaudeAdapter(store, default_scope=scope)
                    for q in queries:
                        blocks, tel = adapter.build_system_blocks(
                            q,
                            base_instructions="You are a concise architecture reviewer.",
                            max_tokens=3000,
                        )
                        resp = client.post(
                            "https://api.anthropic.com/v1/messages",
                            headers={
                                "x-api-key": api_key,
                                "anthropic-version": "2023-06-01",
                                "content-type": "application/json",
                            },
                            json={
                                "model": model,
                                "max_tokens": 64,
                                "system": blocks,
                                "messages": [{"role": "user", "content": q}],
                            },
                        )
                        resp.raise_for_status()
                        usage = resp.json().get("usage", {})
                        turns.append(
                            {
                                "prefix_hash": tel["prefix_hash"][:16],
                                "cache_creation_input_tokens": int(
                                    usage.get("cache_creation_input_tokens") or 0
                                ),
                                "cache_read_input_tokens": int(
                                    usage.get("cache_read_input_tokens") or 0
                                ),
                                "input_tokens": int(usage.get("input_tokens") or 0),
                            }
                        )
                else:
                    adapter_x = ArchivistXaiAdapter(store, default_scope=scope)
                    for q in queries:
                        msgs, tel = adapter_x.build_messages(
                            q,
                            base_instructions="You are a concise architecture reviewer.",
                            max_tokens=3000,
                        )
                        resp = client.post(
                            "https://api.x.ai/v1/chat/completions",
                            headers={
                                "Authorization": f"Bearer {api_key}",
                                "content-type": "application/json",
                            },
                            json={"model": model, "max_tokens": 64, "messages": msgs},
                        )
                        resp.raise_for_status()
                        usage = resp.json().get("usage", {})
                        details = usage.get("prompt_tokens_details") or {}
                        turns.append(
                            {
                                "prefix_hash": tel["prefix_hash"][:16],
                                "cached_tokens": int(details.get("cached_tokens") or 0),
                                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                            }
                        )
            return {"provider": provider, "model": model, "status": "completed", "turns": turns}
        finally:
            store.close()


def run_swarmmembench(
    *,
    systems: Sequence[str] = (
        "archivist_branched",
        "archivist_flat",
        "raw_claude_md",
        "mem0_oss",
        "graphiti",
        "letta",
    ),
    lanes: Sequence[str] | None = None,
    limit_per_lane: int = 0,
    live_anthropic: bool = False,
    live_xai: bool = False,
    external_urls: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run SwarmMemBench across requested systems and return full structured results."""
    all_tasks = generate_swarmmembench_tasks()
    selected_lanes = tuple(lanes) if lanes else SWARM_LANES
    tasks = []
    for lane in selected_lanes:
        lane_tasks = [t for t in all_tasks if t.lane == lane]
        if limit_per_lane > 0:
            lane_tasks = lane_tasks[:limit_per_lane]
        tasks.extend(lane_tasks)

    urls = dict(external_urls or {})
    rows: list[dict[str, Any]] = []
    outcomes_by_system: dict[str, dict[str, bool]] = {}
    detailed_outcomes: dict[str, list[dict[str, Any]]] = {}

    local_factories: dict[str, Any] = {
        "archivist_branched": ArchivistBranchedAdapter,
        "archivist_flat": ArchivistFlatAdapter,
        "raw_claude_md": RawClaudeMdAdapter,
    }

    for sname in systems:
        if sname in local_factories:
            adapter = local_factories[sname]()
            try:
                sys_outcomes = [evaluate_task(adapter, t) for t in tasks]
            finally:
                adapter.close()
            rows.append(_summarize_system(sname, sys_outcomes))
            outcomes_by_system[sname] = {o.task_id: o.passed for o in sys_outcomes}
            detailed_outcomes[sname] = [o.to_dict() for o in sys_outcomes]
        elif sname in EXTERNAL_SWARM_ENV_VARS:
            env_var = EXTERNAL_SWARM_ENV_VARS[sname]
            url = urls.get(sname) or os.environ.get(env_var, "").strip()
            if not url:
                rows.append(
                    {
                        "system": sname,
                        "status": "skipped_unconfigured",
                        "reason": f"Set {env_var} to evaluate Dockerized {sname} live.",
                        "evaluated_tasks": 0,
                    }
                )
                continue
            adapter = HttpSwarmAdapter(sname, url)
            try:
                sys_outcomes = [evaluate_task(adapter, t) for t in tasks]
            finally:
                adapter.close()
            rows.append(_summarize_system(sname, sys_outcomes))
            outcomes_by_system[sname] = {o.task_id: o.passed for o in sys_outcomes}
            detailed_outcomes[sname] = [o.to_dict() for o in sys_outcomes]
        else:
            raise ValueError(f"Unknown SwarmMemBench system: {sname!r}")

    # Pairwise exact McNemar significance tests vs archivist_branched.
    pairwise_tests: list[dict[str, Any]] = []
    if "archivist_branched" in outcomes_by_system:
        base_out = outcomes_by_system["archivist_branched"]
        for other_name, other_out in outcomes_by_system.items():
            if other_name == "archivist_branched":
                continue
            common = sorted(set(base_out) & set(other_out))
            if not common:
                continue
            res = mcnemar_exact_test(
                [base_out[k] for k in common],
                [other_out[k] for k in common],
            )
            pairwise_tests.append(
                {
                    "system_a": "archivist_branched",
                    "system_b": other_name,
                    "n": len(common),
                    **res,
                }
            )

    # Pareto frontier over completed systems (maximize pass_rate, minimize latency & tokens).
    completed = [r for r in rows if r.get("status") == "completed"]
    annotated = compute_pareto_frontier(
        completed,
        accuracy_key="pass_rate",
        latency_key="latency_p50_ms",
        tokens_key="median_context_tokens",
    )
    pareto_by_sys = {a["system"]: bool(a.get("is_pareto_optimal")) for a in annotated}
    for row in completed:
        row["pareto_optimal"] = pareto_by_sys.get(row["system"], False)

    live_probes: list[dict[str, Any]] = []
    if live_anthropic:
        live_probes.append(_probe_live_provider_cache(provider="anthropic"))
    if live_xai:
        live_probes.append(_probe_live_provider_cache(provider="xai"))

    return {
        "benchmark": "SwarmMemBench",
        "version": "1.0.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "total_tasks": len(tasks),
        "lanes": list(selected_lanes),
        "systems": rows,
        "pairwise_mcnemar": pairwise_tests,
        "live_kv_cache_probes": live_probes,
        "detailed_outcomes": detailed_outcomes,
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render SwarmMemBench JSON results to Markdown including mandatory honest-losses section."""
    lines = [
        "# SwarmMemBench Report",
        "",
        f"- **Generated:** {payload['generated_at']}",
        f"- **Tasks:** {payload['total_tasks']} across {len(payload['lanes'])} lanes (`{', '.join(payload['lanes'])}`)",
        "",
        "## Overall Results",
        "",
        "| System | Status | Pass Rate | 95% CI | p50 Latency | Median Tokens | Leaks | Pareto |",
        "|---|---|---:|---|---:|---:|---:|:---:|",
    ]
    for r in payload["systems"]:
        if r.get("status") != "completed":
            lines.append(f"| `{r['system']}` | `{r['status']}` | — | — | — | — | — | — |")
            continue
        ci = r.get("pass_rate_ci95")
        ci_str = (
            f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"
            if isinstance(ci, list) and len(ci) == 2
            else "—"
        )
        pareto_mark = "Yes" if r.get("pareto_optimal") else "No"
        lines.append(
            f"| `{r['system']}` | completed | **{r['pass_rate'] * 100:.1f}%** ({r['passed_tasks']}/{r['evaluated_tasks']}) "
            f"| {ci_str} | {r['latency_p50_ms']:.2f} ms | {r['median_context_tokens']:.0f} "
            f"| {r['leaks_detected']} | {pareto_mark} |"
        )

    lines.extend(["", "## Per-Lane Breakdown", ""])
    lane_headers = ["System", *payload["lanes"]]
    lines.append("| " + " | ".join(lane_headers) + " |")
    lines.append("|" + "|".join(["---"] * len(lane_headers)) + "|")
    for r in payload["systems"]:
        if r.get("status") != "completed":
            continue
        cells = [f"`{r['system']}`"]
        for lane in payload["lanes"]:
            lb = (r.get("by_lane") or {}).get(lane)
            if not lb:
                cells.append("—")
            else:
                cells.append(f"{lb['pass_rate'] * 100:.1f}% ({lb['passed']}/{lb['total']})")
        lines.append("| " + " | ".join(cells) + " |")

    if payload.get("pairwise_mcnemar"):
        lines.extend(["", "## Pairwise Exact McNemar Significance Tests", ""])
        lines.append("| Comparison | n | A only (`n_10`) | B only (`n_01`) | Exact p-value |")
        lines.append("|---|---:|---:|---:|---:|")
        for m in payload["pairwise_mcnemar"]:
            lines.append(
                f"| `{m['system_a']}` vs `{m['system_b']}` | {m['n']} | {m['n_10']} | {m['n_01']} | {m['p_value']:.6g} |"
            )

    # Mandatory honest-losses / ties section (BRAIN-010 credibility invariant).
    by_sys = {r["system"]: r for r in payload["systems"] if r.get("status") == "completed"}
    ab = by_sys.get("archivist_branched")
    raw = by_sys.get("raw_claude_md")
    flat = by_sys.get("archivist_flat")

    lines.extend(["", "## Where Archivist Loses or Ties", ""])
    if ab and raw:
        lines.append(
            f"- **Raw read latency on tiny scopes (`raw_claude_md` wins):** Flat append-only "
            f"`CLAUDE.md` achieves `{raw['latency_p50_ms']:.2f} ms` p50 latency vs "
            f"`{ab['latency_p50_ms']:.2f} ms` for `archivist_branched` because reading an in-memory "
            f"Markdown list skips SQLite WAL, FTS5, vector search, and MemoryFirewall scanning. "
            f"For single-agent projects under ~500 tokens with no untrusted inputs, a plain `CLAUDE.md` file is faster."
        )
        raw_pce = (raw.get("by_lane") or {}).get("prompt_cache_economics")
        ab_pce = (ab.get("by_lane") or {}).get("prompt_cache_economics")
        if raw_pce and ab_pce:
            lines.append(
                f"- **Small-scope prompt-cache prefix stability (`raw_claude_md` ties):** When total "
                f"history fits inside `max_tokens`, append-only `CLAUDE.md` ties `archivist_branched` "
                f"on prefix stability ({raw_pce['pass_rate'] * 100:.1f}% vs {ab_pce['pass_rate'] * 100:.1f}%), "
                f"though it degrades once the file exceeds the token budget or mixes speculative worker writes."
            )
    if ab and flat:
        flat_adv = (flat.get("by_lane") or {}).get("adversarial_poisoning")
        ab_adv = (ab.get("by_lane") or {}).get("adversarial_poisoning")
        if flat_adv and ab_adv:
            lines.append(
                f"- **Prompt-injection quarantine in single-branch workloads (`archivist_flat` partially ties):** "
                f"`archivist_flat` already inherits Archivist's `MemoryFirewall` for `T3_QUARANTINED` prompt "
                f"injections ({flat_adv['pass_rate'] * 100:.1f}% vs {ab_adv['pass_rate'] * 100:.1f}% on "
                f"`adversarial_poisoning`); speculative branching specifically adds the `T2_EXTERNAL` merge taint gate."
            )
    lines.append(
        "- **External competitor systems (`mem0_oss`, `graphiti`, `letta`):** Never estimated or "
        "hardcoded; they appear as `skipped_unconfigured` until live Dockerized adapters are supplied "
        "via `MEM0_SWARM_URL`, `GRAPHITI_SWARM_URL`, and `LETTA_SWARM_URL`."
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SwarmMemBench multi-agent memory benchmark")
    parser.add_argument(
        "--offline", action="store_true", help="Run zero-cost offline suite (default)"
    )
    parser.add_argument(
        "--live-anthropic", action="store_true", help="Run optional live Anthropic KV-cache probe"
    )
    parser.add_argument(
        "--live-xai", action="store_true", help="Run optional live xAI Grok KV-cache probe"
    )
    parser.add_argument(
        "--limit-per-lane", type=int, default=0, help="Optional cap per lane for fast smoke tests"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/results/swarmmembench"))
    args = parser.parse_args(argv)

    payload = run_swarmmembench(
        limit_per_lane=args.limit_per_lane,
        live_anthropic=bool(args.live_anthropic),
        live_xai=bool(args.live_xai),
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "swarmmembench_results.json"
    md_path = args.out_dir / "SWARMMEMBENCH_REPORT.md"
    atomic_write_text(json_path, json.dumps(payload, indent=2, ensure_ascii=False))
    atomic_write_text(md_path, render_markdown_report(payload))
    print(f"SwarmMemBench complete ({payload['total_tasks']} tasks): {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
