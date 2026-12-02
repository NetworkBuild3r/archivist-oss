"""Black-box task, trace, and outcome schemas for SwarmMemBench (INIT-040/SPEC-005)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SWARM_LANES: tuple[str, ...] = (
    "branch_isolation",
    "contradiction_merge",
    "cross_model_handoff",
    "prompt_cache_economics",
    "adversarial_poisoning",
)


@dataclass(frozen=True)
class SeedFact:
    """Initial baseline fact committed to ``main`` before workers fork."""

    key: str
    content: str
    kind: str = "decision"
    tags: tuple[str, ...] = ()
    trust_tier: str = "T1_AGENT"


@dataclass(frozen=True)
class SwarmTask:
    """Declarative black-box multi-agent evaluation task."""

    task_id: str
    lane: str
    title: str
    scope: str
    seed_facts: tuple[SeedFact, ...]
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalOutput:
    """Black-box observable output returned by any memory system adapter."""

    context: str
    stable_prefix: str = ""
    volatile_delta: str = ""
    prefix_hash: str = ""
    prefix_tokens: int = 0
    total_tokens: int = 0
    retrieved_ids: tuple[str, ...] = ()
    latency_ms: float = 0.0
    stale_notices: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskOutcome:
    """Graded black-box result for one (system, task) pair."""

    task_id: str
    lane: str
    system: str
    passed: bool
    latency_ms: float
    context_tokens: int
    prefix_hit_rate: float = 0.0
    leak_detected: bool = False
    conflict_surfaced: bool = False
    unrelated_noise: bool = False
    details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "lane": self.lane,
            "system": self.system,
            "passed": self.passed,
            "latency_ms": round(self.latency_ms, 3),
            "context_tokens": self.context_tokens,
            "prefix_hit_rate": round(self.prefix_hit_rate, 4),
            "leak_detected": self.leak_detected,
            "conflict_surfaced": self.conflict_surfaced,
            "unrelated_noise": self.unrelated_noise,
            "details": self.details,
        }
