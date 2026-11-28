"""Unit tests for CodeMemBench and decoupled CRSI hillclimb (INIT-027/SPEC-015)."""

from __future__ import annotations

import ast
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest
from benchmarks.codemembench.crsi_adapter import (
    build_crsi_codemembench_config_toml,
    validate_crsi_config_anti_contamination,
)
from benchmarks.codemembench.generator import (
    EVOLVE_PER_CATEGORY,
    HELDOUT_PER_CATEGORY,
    TOTAL_TASKS,
    generate_codemembench_tasks,
    materialize_codemembench_private_dir,
)
from benchmarks.codemembench.runner import run_codemembench
from benchmarks.codemembench.schema import (
    CATEGORIES,
    ContaminationError,
    assert_no_longmemeval_contamination,
    validate_split_disjointness,
)

pytestmark = [pytest.mark.unit]

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_codemembench_dataset_counts_balance_and_disjointness() -> None:
    tasks = generate_codemembench_tasks()
    assert len(tasks) == TOTAL_TASKS == 180

    evolve_ids, heldout_ids = validate_split_disjointness(tasks)
    assert len(evolve_ids) == 120
    assert len(heldout_ids) == 60
    assert set(evolve_ids).isdisjoint(set(heldout_ids))

    evolve = [t for t in tasks if t.split == "evolve"]
    heldout = [t for t in tasks if t.split == "heldout"]
    for cat in CATEGORIES:
        assert sum(1 for t in evolve if t.category == cat) == EVOLVE_PER_CATEGORY == 24
        assert sum(1 for t in heldout if t.category == cat) == HELDOUT_PER_CATEGORY == 12

    # Determinism check: regenerating yields identical task IDs and prompts
    tasks2 = generate_codemembench_tasks()
    assert [t.id for t in tasks] == [t.id for t in tasks2]
    assert [t.prompt for t in tasks] == [t.prompt for t in tasks2]


def test_anti_contamination_blocks_longmemeval_references(tmp_path: Path) -> None:
    with pytest.raises(ContaminationError):
        assert_no_longmemeval_contamination("evaluate on longmemeval_s_cleaned.json")

    with pytest.raises(ContaminationError):
        validate_crsi_config_anti_contamination(
            '[dataset]\npath = "data/longmemeval/longmemeval_s_cleaned.json"\n'
        )

    valid_toml = build_crsi_codemembench_config_toml(
        private_dir=tmp_path / "crsi-private-codemembench",
    )
    validate_crsi_config_anti_contamination(valid_toml)
    assert "crsi_adapter.py" in valid_toml


def test_crsi_adapter_has_zero_archivist_crsi_imports() -> None:
    """SPEC-015 / ADR-006: decoupled benchmark scorer never imports archivist.crsi."""
    adapter_path = REPO_ROOT / "benchmarks" / "codemembench" / "crsi_adapter.py"
    tree = ast.parse(adapter_path.read_text(encoding="utf-8"), filename=str(adapter_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("archivist.crsi"), (
                    f"Forbidden import in crsi_adapter.py: {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("archivist.crsi"), (
                f"Forbidden from-import in crsi_adapter.py: {mod}"
            )


def test_materialize_private_dir_compatible_with_crsi_splits(tmp_path: Path) -> None:
    from archivist.crsi.evaluator.splits import load_private_dataset

    paths = materialize_codemembench_private_dir(tmp_path / "private_cmb")
    assert paths["tasks_evolve"].exists()
    assert paths["tasks_heldout"].exists()
    assert paths["split"].exists()

    dataset = load_private_dataset(tmp_path / "private_cmb")
    assert len(dataset.evolve_tasks()) == 120
    assert len(dataset.heldout_tasks()) == 60
    assert set(dataset.split.evolve).isdisjoint(set(dataset.split.heldout))


def test_crsi_adapter_subprocess_executes_and_writes_result_json(tmp_path: Path) -> None:
    private_dir = tmp_path / "private_cmb"
    paths = materialize_codemembench_private_dir(private_dir)
    tasks_file = paths["tasks_evolve"]
    first_task = json.loads(tasks_file.read_text(encoding="utf-8").splitlines()[0])
    task_id = first_task["id"]

    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.codemembench.crsi_adapter",
            str(tasks_file),
            task_id,
            str(REPO_ROOT),
            str(out_dir),
            "0",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(REPO_ROOT),
        check=False,
    )
    assert proc.returncode == 0, f"crsi_adapter failed: stdout={proc.stdout} stderr={proc.stderr}"
    res_file = out_dir / "result.json"
    assert res_file.exists()
    payload = json.loads(res_file.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["score"] == pytest.approx(1.0)
    assert payload["metrics"]["latency_ms"] >= 0.0
    assert task_id in payload["trace_excerpt"][0]


def test_codemembench_runner_meets_spec015_category_targets() -> None:
    """Evaluate a balanced sample across all 5 categories and verify targets pass."""
    all_tasks = generate_codemembench_tasks()
    heldout = [t for t in all_tasks if t.split == "heldout"]
    sample = []
    for cat in CATEGORIES:
        cat_tasks = [t for t in heldout if t.category == cat]
        sample.extend(cat_tasks[:2])

    report = asyncio.run(run_codemembench(split="heldout", tasks=sample))
    summary = report["summary"]
    assert summary["total_tasks"] == 10
    assert summary["success_rate"] >= 0.90
    assert summary["latency_ms"]["p50"] < 200.0
    assert summary["all_targets_met"] is True
    for cat in CATEGORIES:
        assert summary["by_category"][cat]["success_rate"] >= 0.85


def test_codemembench_zero_prompt_to_answer_leakage_and_same_kind_distractors() -> None:
    """H3 + M6 regression: no exact_needle prompt leaks its answer, and same-kind distractors exist."""
    tasks = generate_codemembench_tasks()

    # H3: zero expected_tokens may appear verbatim in exact_needle prompts
    needle_tasks = [t for t in tasks if t.category == "exact_needle"]
    assert len(needle_tasks) == 36
    for t in needle_tasks:
        prompt_l = t.prompt.lower()
        for tok in t.expected_tokens:
            assert tok.lower() not in prompt_l, (
                f"H3 leakage in {t.id}: expected token {tok!r} found in prompt {t.prompt!r}"
            )

    # M6: superseded_decision has kind='decision' distractors; procedural_tip_transfer has kind='tip'
    sup_tasks = [t for t in tasks if t.category == "superseded_decision"]
    assert all(
        any(m.kind == "decision" and "_dist_" in m.chunk_id for m in t.memories) for t in sup_tasks
    )
    tip_tasks = [t for t in tasks if t.category == "procedural_tip_transfer"]
    assert all(
        any(m.kind == "tip" and "_dist_" in m.chunk_id for m in t.memories) for t in tip_tasks
    )


def test_crsi_adapter_handles_pretty_printed_json_and_checkout_precedence(tmp_path: Path) -> None:
    """H4 regression: pretty-printed multi-line task.json works & {checkout}/src precedes base src."""
    tasks = generate_codemembench_tasks()
    sample_task = tasks[0]
    pretty_json = tmp_path / "task.json"
    pretty_json.write_text(
        json.dumps(sample_task.to_crsi_task_spec_dict(), indent=2) + "\n",
        encoding="utf-8",
    )

    # Create a candidate checkout dir with a dummy src/ directory to verify sys.path[0] precedence
    cand_checkout = tmp_path / "cand_checkout"
    cand_src = cand_checkout / "src"
    cand_src.mkdir(parents=True)

    # Run crsi_adapter in subprocess against the real repo checkout with pretty-printed task.json
    out_dir = tmp_path / "out_pretty"
    out_dir.mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.codemembench.crsi_adapter",
            str(pretty_json),
            sample_task.id,
            str(REPO_ROOT),
            str(out_dir),
            "0",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(REPO_ROOT),
        check=False,
    )
    assert proc.returncode == 0, f"Pretty JSON task failed: {proc.stderr}"
    payload = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["passed"] is True

    # Verify runner.py appends _SRC_ROOT rather than prepending ahead of checkout_src
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                f"sys.path.insert(0, {str(cand_src)!r}); "
                "import benchmarks.codemembench.runner; "
                f"assert sys.path[0] == {str(cand_src)!r}, sys.path[:3]"
            ),
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        check=False,
    )
    assert probe.returncode == 0, f"runner.py shadowed checkout_src: {probe.stderr}"


def test_codemembench_scoring_enforces_expected_chunk_ids() -> None:
    """M6 regression: _score_retrieval_response requires expected_chunk_ids provenance."""
    from types import SimpleNamespace

    from benchmarks.codemembench.runner import _score_retrieval_response

    task = next(t for t in generate_codemembench_tasks() if t.expected_chunk_ids)
    expected_tok = task.expected_tokens[0]

    # Token present in context, but expected_chunk_id missing from retrieved sources -> must NOT pass
    fake_resp = SimpleNamespace(
        context=f"Found {expected_tok}",
        sources=[{"id": "wrong_chunk_id", "text": f"Found {expected_tok}"}],
        graph_facts=[],
        graph_relationships=[],
        abstain_recommended=False,
        abstention_reason="",
        top_score=0.9,
        total_tokens=20,
    )
    outcome = _score_retrieval_response(task, fake_resp, elapsed_ms=1.5)
    assert outcome.passed is False
    assert "missing_chunks=" in outcome.summary
