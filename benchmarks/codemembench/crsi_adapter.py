"""Decoupled CRSI external scorer adapter for CodeMemBench (INIT-027/SPEC-015, ADR-006).

Invoked strictly as an external subprocess by ``FrozenEvaluator._run_single_command``
via CRSI's ``commands.run_task`` configuration:

    python3 benchmarks/codemembench/crsi_adapter.py {task_file} {task_id} {checkout} {out} {rollout}

Strict architectural invariants (GR-LAYER-001 / SPEC-015):
  - ZERO imports from ``archivist.crsi`` (CRSI invokes this script as a black-box CLI).
  - Evaluates the target ``{checkout}`` by prepending ``{checkout}/src`` to ``sys.path``.
  - Writes ``{out}/result.json`` atomically (sibling temp file + fsync + ``os.replace``).
  - Enforces strict anti-contamination: rejects any ``LongMemEval`` path or task reference.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.codemembench.schema import (
    CodeMemBenchTask,
    assert_no_longmemeval_contamination,
    atomic_write_text,
)

# Paths forbidden from CRSI editing or contamination (LongMemEval is 100% sealed).
CRSI_FORBIDDEN_PATTERNS: tuple[str, ...] = (
    "benchmarks/academic/longmemeval/**",
    "benchmarks/splits/longmemeval*",
    "data/longmemeval/**",
    "benchmarks/codemembench/crsi_adapter.py",
    "benchmarks/codemembench/generator.py",
    "benchmarks/codemembench/schema.py",
)

# Default editable surface for retrieval hyperparameter/heuristic hillclimbing.
CRSI_CODEMEMBENCH_EDITABLE: tuple[str, ...] = (
    "src/archivist/retrieval/pipeline.py",
    "src/archivist/retrieval/temporal_parser.py",
    "src/archivist/retrieval/context_packer.py",
)


def validate_crsi_config_anti_contamination(config_text: str) -> None:
    """Reject any CRSI TOML config or manifest that mentions LongMemEval."""
    assert_no_longmemeval_contamination(config_text)


def build_crsi_codemembench_config_toml(
    *,
    private_dir: Path,
    adapter_script: Path | None = None,
    python_exe: str = sys.executable,
    rounds: int = 3,
    candidates: int = 2,
    parallelism: int = 2,
) -> str:
    """Render a safe-by-default CRSI ``config.toml`` wired to CodeMemBench via ``run_task``.

    Note: deliberately omits any literal reference to forbidden sealed benchmarks
    and points ``commands.run_task`` strictly at this decoupled subprocess adapter.
    """
    assert_no_longmemeval_contamination(private_dir)
    script_path = (adapter_script or Path(__file__)).resolve()
    priv_resolved = private_dir.resolve()

    run_task_argv = [
        python_exe,
        str(script_path),
        "{task_file}",
        "{task_id}",
        "{checkout}",
        "{out}",
        "{rollout}",
    ]
    check_argv = [
        python_exe,
        "-m",
        "pytest",
        "-m",
        "unit or coach_core or agentic_memory",
        "-q",
    ]
    editable_json = json.dumps(list(CRSI_CODEMEMBENCH_EDITABLE))
    run_task_json = json.dumps(run_task_argv)
    check_json = json.dumps(check_argv)

    return (
        'project_name = "archivist-codemembench"\n'
        'domain = "codemembench"\n'
        'memory_mode = "full"\n\n'
        "[budget]\n"
        f"rounds = {max(1, int(rounds))}\n"
        f"candidates = {max(1, int(candidates))}\n"
        f"parallelism = {max(1, int(parallelism))}\n"
        "rollouts = 1\n"
        "task_timeout_s = 30.0\n"
        "agent_timeout_s = 120.0\n"
        "total_wall_timeout_s = 1800.0\n"
        "max_llm_calls = 200\n"
        "max_spend_usd = 0.0\n"
        "allow_paid_apis = false\n"
        "regression_tolerance = 0.0\n\n"
        "[models.policy]\n"
        'provider = "fake"\n'
        'model = "fake-policy-v1"\n\n'
        "[models.proposer]\n"
        'provider = "fake"\n'
        'model = "fake-proposer-v1"\n\n'
        "[models.selector]\n"
        'provider = "fake"\n'
        'model = "fake-selector-v1"\n\n'
        "[harness]\n"
        f"editable = {editable_json}\n"
        'frozen = ["benchmarks/codemembench/**", "tests/**"]\n\n'
        "[commands]\n"
        f"run_task = {run_task_json}\n"
        f"check = {check_json}\n\n"
        "[paths]\n"
        'sim_path = ".crsi/sim.json"\n'
        'state_dir = ".crsi/runs"\n'
        f'private_dir = "{priv_resolved.as_posix()}"\n'
        'base_branch = "main"\n'
        'branch_prefix = "crsi/"\n'
    )


async def score_task_file(
    *,
    task_file: Path,
    task_id: str,
    checkout_dir: Path,
    out_dir: Path,
    rollout: int = 0,
    pipeline_kwargs: dict[str, Any] | None = None,
) -> Path:
    """Evaluate a single CRSI ``task.json`` (or ``.jsonl``) against *checkout_dir*."""
    assert_no_longmemeval_contamination(task_file, task_id, checkout_dir, out_dir)

    raw_text = task_file.read_text(encoding="utf-8").strip()
    raw_task: dict[str, Any] | None = None
    if task_file.suffix.lower() != ".jsonl":
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                if str(parsed.get("id", "")) != task_id:
                    raise ValueError(
                        f"Task ID mismatch: task_file has {parsed.get('id')!r}, "
                        f"argv passed {task_id!r}"
                    )
                raw_task = parsed
        except json.JSONDecodeError:
            raw_task = None

    if raw_task is None:
        for line in raw_text.splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            cand = json.loads(line_s)
            if str(cand.get("id", "")) == task_id:
                raw_task = cand
                break
        if raw_task is None:
            raise ValueError(f"Task ID {task_id!r} not found in {task_file}")

    task = CodeMemBenchTask.from_crsi_task_spec_dict(raw_task)

    # Import runner BEFORE binding checkout_src at sys.path[0] so runner's sys.path
    # setup cannot shadow the CRSI candidate worktree's src/ in non-editable venvs.
    from benchmarks.codemembench.runner import evaluate_single_task

    checkout_src = (checkout_dir.resolve() / "src").resolve()
    if checkout_src.is_dir():
        src_str = str(checkout_src)
        while src_str in sys.path:
            sys.path.remove(src_str)
        sys.path.insert(0, src_str)
        # Evict any previously imported archivist modules so candidate code is loaded.
        for mod_name in [
            m for m in list(sys.modules) if m == "archivist" or m.startswith("archivist.")
        ]:
            del sys.modules[mod_name]

    outcome = await evaluate_single_task(task, pipeline_kwargs=pipeline_kwargs)
    result_payload = outcome.to_crsi_result_dict()
    result_payload["metrics"]["rollout"] = float(rollout)

    out_resolved = out_dir.resolve()
    out_resolved.mkdir(parents=True, exist_ok=True)
    result_path = (out_resolved / "result.json").resolve()
    if not result_path.is_relative_to(out_resolved):
        raise ValueError(f"Output path escapes out_dir: {result_path}")

    atomic_write_text(
        result_path,
        json.dumps(result_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )
    return result_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Decoupled CRSI external scorer for CodeMemBench (SPEC-015)"
    )
    parser.add_argument("task_file", type=Path, help="Path to CRSI task.json")
    parser.add_argument("task_id", type=str, help="Expected task ID")
    parser.add_argument("checkout", type=Path, help="Target git worktree / checkout path")
    parser.add_argument("out", type=Path, help="Output directory for result.json")
    parser.add_argument("rollout", type=int, default=0, nargs="?", help="Rollout index")
    parser.add_argument(
        "--pipeline-kwargs-json",
        type=str,
        default="",
        help="Optional JSON dict of UnifiedRetrievalPipeline tuning parameters",
    )
    args = parser.parse_args(argv)

    p_kwargs: dict[str, Any] | None = None
    if args.pipeline_kwargs_json.strip():
        parsed = json.loads(args.pipeline_kwargs_json)
        if not isinstance(parsed, dict):
            raise ValueError("--pipeline-kwargs-json must decode to a JSON object")
        p_kwargs = parsed

    asyncio.run(
        score_task_file(
            task_file=args.task_file,
            task_id=args.task_id,
            checkout_dir=args.checkout,
            out_dir=args.out,
            rollout=args.rollout,
            pipeline_kwargs=p_kwargs,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
