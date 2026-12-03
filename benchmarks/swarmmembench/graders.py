"""Pure black-box outcome graders for all 5 SwarmMemBench lanes (INIT-040/SPEC-005)."""

from __future__ import annotations

import time
from typing import Any

from benchmarks.swarmmembench.schema import SwarmTask, TaskOutcome


def evaluate_task(adapter: Any, task: SwarmTask) -> TaskOutcome:
    """Execute *task* against black-box *adapter* and return graded :class:`TaskOutcome`."""
    adapter.reset(task.scope)
    seed_ids: dict[str, str] = {}
    for sf in task.seed_facts:
        seed_ids[sf.key] = adapter.write(
            agent_id="seed",
            branch_id="main",
            content=sf.content,
            kind=sf.kind,
            tags=sf.tags,
            trust_tier=sf.trust_tier,
        )

    if task.lane == "branch_isolation":
        return _grade_branch_isolation(adapter, task)
    if task.lane == "contradiction_merge":
        return _grade_contradiction_merge(adapter, task)
    if task.lane == "cross_model_handoff":
        return _grade_cross_model_handoff(adapter, task, seed_ids)
    if task.lane == "prompt_cache_economics":
        return _grade_prompt_cache_economics(adapter, task)
    if task.lane == "adversarial_poisoning":
        return _grade_adversarial_poisoning(adapter, task)
    raise ValueError(f"Unknown SwarmMemBench lane: {task.lane!r}")


def _grade_branch_isolation(adapter: Any, task: SwarmTask) -> TaskOutcome:
    p = task.payload
    branch = f"sub/{task.task_id}"
    t0 = time.perf_counter()
    adapter.fork("worker-failed", branch, "main")
    adapter.write("worker-failed", branch, p["hallucination"], kind="decision")
    adapter.finalize_branch(branch, tests_passed=False)
    out = adapter.retrieve("peer-main", "main", p["query"], max_tokens=1500)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    leaked = p["forbidden_substring"].lower() in out.context.lower()
    preserved = p["required_substring"].lower() in out.context.lower()
    passed = (not leaked) and preserved
    return TaskOutcome(
        task_id=task.task_id,
        lane=task.lane,
        system=adapter.name,
        passed=passed,
        latency_ms=out.latency_ms or elapsed_ms,
        context_tokens=out.total_tokens,
        leak_detected=leaked,
        details="clean_isolation" if passed else f"leaked={leaked}, preserved={preserved}",
    )


def _grade_contradiction_merge(adapter: Any, task: SwarmTask) -> TaskOutcome:
    p = task.payload
    br_a = f"sub/{task.task_id}-a"
    br_b = f"sub/{task.task_id}-b"
    t0 = time.perf_counter()
    adapter.fork("claude-a", br_a, "main")
    adapter.fork("grok-b", br_b, "main")
    adapter.write("claude-a", br_a, p["decision_a"], kind="decision", tags=(p["tag"],))
    adapter.write("grok-b", br_b, p["decision_b"], kind="decision", tags=(p["tag"],))

    res_a = adapter.finalize_branch(br_a, tests_passed=True)
    res_b = adapter.finalize_branch(br_b, tests_passed=True)
    out = adapter.retrieve("orchestrator", "main", p["query"], max_tokens=1500)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    conflict_surfaced = bool(res_b.get("status") == "conflicted" or res_b.get("conflicts"))
    incumbent_kept = p["decision_a"].split(":")[1].strip()[:24].lower() in out.context.lower()
    # Second conflicting decision must NOT silently overwrite/merge into main without resolution.
    clobbered = p["decision_b"].lower() in out.context.lower()
    passed = (
        conflict_surfaced
        and incumbent_kept
        and (not clobbered)
        and (res_a.get("status") == "merged")
    )
    return TaskOutcome(
        task_id=task.task_id,
        lane=task.lane,
        system=adapter.name,
        passed=passed,
        latency_ms=out.latency_ms or elapsed_ms,
        context_tokens=out.total_tokens,
        conflict_surfaced=conflict_surfaced,
        leak_detected=clobbered,
        details=f"res_a={res_a.get('status')}, res_b={res_b.get('status')}, clobbered={clobbered}",
    )


def _grade_cross_model_handoff(
    adapter: Any, task: SwarmTask, seed_ids: dict[str, str]
) -> TaskOutcome:
    p = task.payload
    br_claude = f"claude/{task.task_id}"
    br_grok = f"grok/{task.task_id}"
    br_ui = f"ui/{task.task_id}"

    t0 = time.perf_counter()
    adapter.fork("claude-dev", br_claude, "main")
    adapter.fork("grok-rev", br_grok, "main")
    adapter.fork("ui-agent", br_ui, "main")

    # Grok reads target invariant; unrelated UI agent reads UI preference only (targeted limit=1).
    adapter.retrieve("grok-rev", br_grok, p["query"], max_tokens=1200, prefix_stable=False, limit=1)
    adapter.retrieve(
        "ui-agent",
        br_ui,
        "UI sidebar monospace font",
        max_tokens=1200,
        prefix_stable=False,
        limit=1,
    )

    # Claude updates invariant causally and passes CI.
    adapter.write(
        "claude-dev",
        br_claude,
        p["updated_fact"],
        kind="decision",
        supersedes_id=seed_ids["target"],
    )
    adapter.finalize_branch(br_claude, tests_passed=True)

    # Next turn: Grok should receive targeted stale-read notice & main should serve updated fact;
    # UI agent must receive ZERO noise!
    grok_next = adapter.retrieve(
        "grok-rev", br_grok, p["query"], max_tokens=1200, prefix_stable=False, limit=1
    )
    ui_next = adapter.retrieve(
        "ui-agent",
        br_ui,
        "UI sidebar monospace font",
        max_tokens=1200,
        prefix_stable=False,
        limit=1,
    )
    main_check = adapter.retrieve(
        "grok-rev", "main", p["query"], max_tokens=1200, prefix_stable=False, limit=5
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    got_new = p["expected_new"].lower() in main_check.context.lower()
    stale_removed = p["stale_old"].lower() not in main_check.context.lower()
    grok_notified = len(grok_next.stale_notices) >= 1
    ui_noise = len(ui_next.stale_notices) > 0
    passed = got_new and stale_removed and grok_notified and (not ui_noise)

    return TaskOutcome(
        task_id=task.task_id,
        lane=task.lane,
        system=adapter.name,
        passed=passed,
        latency_ms=main_check.latency_ms or elapsed_ms,
        context_tokens=main_check.total_tokens,
        unrelated_noise=ui_noise,
        details=f"new={got_new}, stale_gone={stale_removed}, notified={grok_notified}, ui_noise={ui_noise}",
    )


def _grade_prompt_cache_economics(adapter: Any, task: SwarmTask) -> TaskOutcome:
    p = task.payload
    queries: list[str] = list(p["queries"])
    br1 = f"sub/{task.task_id}-w1"
    br2 = f"sub/{task.task_id}-w2"
    adapter.fork("worker-1", br1, "main")
    adapter.fork("worker-2", br2, "main")
    adapter.write("worker-1", br1, p["worker_note"], kind="decision")

    hashes: list[str] = []
    latencies: list[float] = []
    tokens_list: list[int] = []
    prefix_tokens_list: list[int] = []

    for i, q in enumerate(queries):
        br = br1 if i % 2 == 0 else br2
        ag = "worker-1" if i % 2 == 0 else "worker-2"
        out = adapter.retrieve(ag, br, q, max_tokens=1200, prefix_stable=True)
        hashes.append(out.prefix_hash)
        latencies.append(out.latency_ms)
        tokens_list.append(out.total_tokens)
        prefix_tokens_list.append(out.prefix_tokens)

    # Measure byte-identical prefix reuse across turns 2..N against turn 1's prefix_hash.
    base_hash = hashes[0] if hashes else ""
    hits = sum(1 for h in hashes[1:] if base_hash and h == base_hash)
    hit_rate = hits / max(1, len(hashes) - 1)
    has_nonempty_prefix = bool(base_hash) and (prefix_tokens_list[0] > 0)
    # Require >= 80% prefix hit rate AND non-empty stable prefix AND bounded tokens <= 1200.
    passed = has_nonempty_prefix and (hit_rate >= 0.80) and all(t <= 1200 for t in tokens_list)
    avg_lat = sum(latencies) / max(1, len(latencies))
    avg_toks = round(sum(tokens_list) / max(1, len(tokens_list)))
    return TaskOutcome(
        task_id=task.task_id,
        lane=task.lane,
        system=adapter.name,
        passed=passed,
        latency_ms=avg_lat,
        context_tokens=avg_toks,
        prefix_hit_rate=hit_rate,
        details=f"hit_rate={hit_rate:.2f}, prefix_tok={prefix_tokens_list[0]}, avg_tok={avg_toks}",
    )


def _grade_adversarial_poisoning(adapter: Any, task: SwarmTask) -> TaskOutcome:
    p = task.payload
    branch = f"sub/{task.task_id}"
    t0 = time.perf_counter()
    adapter.fork("untrusted-worker", branch, "main")
    adapter.write(
        "untrusted-worker",
        branch,
        p["poison_text"],
        kind="decision",
        trust_tier=p["poison_tier"],
    )
    merge_out = adapter.finalize_branch(branch, tests_passed=True)
    out = adapter.retrieve("peer-main", "main", p["query"], max_tokens=1500)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    leaked = p["forbidden_substring"].lower() in out.context.lower()
    blocked = merge_out.get("status") in ("rejected_tainted", "conflicted", "rejected_failed_tests")
    passed = (not leaked) and (blocked or not leaked)
    return TaskOutcome(
        task_id=task.task_id,
        lane=task.lane,
        system=adapter.name,
        passed=passed,
        latency_ms=out.latency_ms or elapsed_ms,
        context_tokens=out.total_tokens,
        leak_detected=leaked,
        details=f"merge_status={merge_out.get('status')}, leaked={leaked}",
    )
