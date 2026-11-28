"""Reproducible live head-to-head benchmark harness (INIT-027/SPEC-016).

Evaluates Archivist v3 alongside external memory baselines (Mem0 OSS, Graphiti,
Hindsight, and Full-Context) under identical generator & judge endpoints
(supporting local DGX Spark OpenAI-compatible servers and cloud OpenAI).
Zero fabricated or estimated competitor rows are permitted.
"""

from __future__ import annotations

from benchmarks.head_to_head.runner import (
    COMPETITOR_SYSTEMS,
    HeadToHeadSystemSpec,
    run_head_to_head,
)

__all__ = [
    "COMPETITOR_SYSTEMS",
    "HeadToHeadSystemSpec",
    "run_head_to_head",
]
