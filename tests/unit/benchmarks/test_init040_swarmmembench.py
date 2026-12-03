"""Unit tests for INIT-040/SPEC-005: SwarmMemBench 5-lane benchmark & head_to_head baselines."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.head_to_head.runner import COMPETITOR_SYSTEMS, run_head_to_head
from benchmarks.swarmmembench.runner import render_markdown_report, run_swarmmembench
from benchmarks.swarmmembench.scenarios import generate_swarmmembench_tasks
from benchmarks.swarmmembench.schema import SWARM_LANES

pytestmark = [pytest.mark.unit]


def test_swarmmembench_has_at_least_50_tasks_across_5_lanes() -> None:
    tasks = generate_swarmmembench_tasks()
    assert len(tasks) >= 50
    by_lane: dict[str, int] = {}
    for t in tasks:
        by_lane[t.lane] = by_lane.get(t.lane, 0) + 1
    assert set(by_lane.keys()) == set(SWARM_LANES)
    for lane, count in by_lane.items():
        assert count >= 10, f"Lane {lane} has only {count} tasks"


def test_swarmmembench_offline_ablation_and_honest_report(tmp_path: Path) -> None:
    payload = run_swarmmembench(limit_per_lane=3)
    assert payload["total_tasks"] == 15
    by_sys = {r["system"]: r for r in payload["systems"]}

    # Branched Archivist passes all 15 tasks across all 5 lanes with 0 leaks.
    ab = by_sys["archivist_branched"]
    assert ab["status"] == "completed"
    assert ab["pass_rate"] == 1.0
    assert ab["leaks_detected"] == 0
    assert ab["unrelated_noise_events"] == 0

    # Flat ablation proves branching + cache-stable packing measurably matter!
    flat = by_sys["archivist_flat"]
    assert flat["status"] == "completed"
    assert flat["pass_rate"] < ab["pass_rate"]

    # Raw CLAUDE.md fails isolation, contradiction, handoff, adversarial poisoning,
    # while honestly staying fast (showing real trade-offs!).
    raw = by_sys["raw_claude_md"]
    assert raw["status"] == "completed"
    assert raw["pass_rate"] < ab["pass_rate"]

    # External Docker baselines are never fabricated when unconfigured.
    for ext in ("mem0_oss", "graphiti", "letta"):
        assert by_sys[ext]["status"] == "skipped_unconfigured"

    # Pairwise McNemar tests present.
    assert len(payload["pairwise_mcnemar"]) >= 2

    # Markdown report includes mandatory honest-losses section.
    md = render_markdown_report(payload)
    assert "## Where Archivist Loses or Ties" in md
    assert "raw_claude_md" in md
    assert "skipped_unconfigured" in md
    assert json.dumps(payload)  # JSON-serializable


def test_head_to_head_includes_letta_and_raw_claude_md() -> None:
    import asyncio

    assert "letta" in COMPETITOR_SYSTEMS
    assert COMPETITOR_SYSTEMS["letta"].endpoint_env_var == "LETTA_BENCH_URL"
    assert "raw_claude_md" in COMPETITOR_SYSTEMS

    res = asyncio.run(
        run_head_to_head(
            systems=("archivist_v3_zero_llm", "raw_claude_md", "letta"),
            limit=3,
            dry_run=True,
        )
    )
    by_sys = {r["system"]: r for r in res["systems"]}
    assert by_sys["raw_claude_md"]["status"] == "completed"
    assert by_sys["letta"]["status"] == "skipped_unconfigured"
