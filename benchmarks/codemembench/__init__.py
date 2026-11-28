"""CodeMemBench — 180-task coding-agent Memory->Action benchmark (INIT-027/SPEC-015).

Partitions 180 deterministic tasks into strictly disjoint ``120 evolve / 60 heldout``
splits across five coding-agent memory capabilities:
  1. ``superseded_decision`` — bi-temporal architecture decision updates & ``as_of`` queries
  2. ``exact_needle`` — stress-scale codebase needles (SHAs, UUIDs, error codes, flags, paths)
  3. ``multi_hop_dependency`` — 2-hop service/module/table dependency tracing
  4. ``cite_or_refuse`` — calibrated abstention on unanswerable queries & grounded citation
  5. ``procedural_tip_transfer`` — cross-session debugging/workflow tip transfer (ADR-007)

Strict decoupling (GR-LAYER-001 / ADR-006):
  - ``src/archivist/crsi/`` never imports core ``archivist.*``.
  - ``benchmarks/codemembench/crsi_adapter.py`` never imports ``archivist.crsi``; CRSI
    invokes it strictly as a black-box subprocess via ``commands.run_task``.
  - ``LongMemEval`` paths and datasets are explicitly forbidden here (anti-contamination).
"""

from __future__ import annotations

from benchmarks.codemembench.schema import (
    CATEGORIES,
    CATEGORY_TARGETS,
    FORBIDDEN_CONTAMINATION_MARKERS,
    CodeMemBenchCategory,
    CodeMemBenchTask,
    ContaminationError,
    assert_no_longmemeval_contamination,
)

__all__ = [
    "CATEGORIES",
    "CATEGORY_TARGETS",
    "FORBIDDEN_CONTAMINATION_MARKERS",
    "CodeMemBenchCategory",
    "CodeMemBenchTask",
    "ContaminationError",
    "assert_no_longmemeval_contamination",
]
