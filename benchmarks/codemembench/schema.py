"""Schema, scoring contracts, and anti-contamination guards for CodeMemBench (SPEC-015)."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

CodeMemBenchCategory = Literal[
    "superseded_decision",
    "exact_needle",
    "multi_hop_dependency",
    "cite_or_refuse",
    "procedural_tip_transfer",
]

CATEGORIES: tuple[CodeMemBenchCategory, ...] = (
    "superseded_decision",
    "exact_needle",
    "multi_hop_dependency",
    "cite_or_refuse",
    "procedural_tip_transfer",
)

# Quantitative SPEC-015 targets for held-out generalization verification.
CATEGORY_TARGETS: dict[str, float] = {
    "exact_needle": 0.85,
    "multi_hop_dependency": 0.80,
    "cite_or_refuse": 0.80,
    "superseded_decision": 0.80,
    "procedural_tip_transfer": 0.80,
}

P50_LATENCY_CEILING_MS: float = 200.0

FORBIDDEN_CONTAMINATION_MARKERS: tuple[str, ...] = (
    "longmemeval",
    "longmemeval_s",
    "longmemeval_m",
    "longmemeval_oracle",
    "longmemeval_s_cleaned",
    "longmemeval_s_dev100",
)


class ContaminationError(ValueError):
    """Raised when LongMemEval artifacts or paths enter CRSI or CodeMemBench."""


def assert_no_longmemeval_contamination(*values: str | Path | None) -> None:
    """Fail closed if any path, task ID, or config string references LongMemEval."""
    for raw in values:
        if raw is None:
            continue
        lowered = str(raw).strip().lower()
        if not lowered:
            continue
        for marker in FORBIDDEN_CONTAMINATION_MARKERS:
            if marker in lowered:
                raise ContaminationError(
                    f"Anti-contamination violation (SPEC-015): forbidden LongMemEval "
                    f"reference ({marker!r}) detected in {str(raw)!r}."
                )


@dataclass(frozen=True)
class MemorySeed:
    """One memory chunk seeded into the per-task isolated store."""

    chunk_id: str
    content: str
    kind: str = "fact"
    tags: tuple[str, ...] = ()
    valid_from: str | None = None
    valid_to: str | None = None
    expired_at: str | None = None
    trust_tier: str = "T1_AGENT"
    supersedes_id: str | None = None


@dataclass(frozen=True)
class GraphEntitySeed:
    name: str
    entity_type: str = "service"


@dataclass(frozen=True)
class GraphFactSeed:
    subject: str
    predicate: str
    obj: str
    fact_text: str
    valid_from: str | None = None
    valid_to: str | None = None
    expired_at: str | None = None


@dataclass(frozen=True)
class GraphRelSeed:
    source: str
    target: str
    relation_type: str
    evidence: str = ""
    valid_from: str | None = None
    valid_to: str | None = None
    expired_at: str | None = None


@dataclass(frozen=True)
class CodeMemBenchTask:
    """One deterministic coding-agent Memory->Action evaluation task."""

    id: str
    category: CodeMemBenchCategory
    split: Literal["evolve", "heldout"]
    prompt: str
    scope: str
    memories: tuple[MemorySeed, ...]
    entities: tuple[GraphEntitySeed, ...] = ()
    facts: tuple[GraphFactSeed, ...] = ()
    relationships: tuple[GraphRelSeed, ...] = ()
    as_of: str | None = None
    reference_time: str | None = None
    kind_filter: str | None = None
    expected_tokens: tuple[str, ...] = ()
    forbidden_tokens: tuple[str, ...] = ()
    expected_chunk_ids: tuple[str, ...] = ()
    expect_abstain: bool = False
    max_tokens: int = 2000
    tags: tuple[str, ...] = ()

    def to_crsi_task_spec_dict(self) -> dict[str, Any]:
        """Serialize into a CRSI ``TaskSpec``-compatible dictionary (extra='forbid' safe)."""
        assert_no_longmemeval_contamination(self.id, self.prompt, self.scope)
        expected: dict[str, Any] = {
            "expected_tokens": list(self.expected_tokens),
            "forbidden_tokens": list(self.forbidden_tokens),
            "expected_chunk_ids": list(self.expected_chunk_ids),
            "expect_abstain": self.expect_abstain,
        }
        verifier_params: dict[str, Any] = {
            "category": self.category,
            "split": self.split,
            "scope": self.scope,
            "as_of": self.as_of,
            "reference_time": self.reference_time,
            "kind_filter": self.kind_filter,
            "max_tokens": self.max_tokens,
            "memories": [asdict(m) for m in self.memories],
            "entities": [asdict(e) for e in self.entities],
            "facts": [asdict(f) for f in self.facts],
            "relationships": [asdict(r) for r in self.relationships],
        }
        return {
            "id": self.id,
            "prompt": self.prompt,
            "input_files": {},
            "expected": expected,
            "verifier_params": verifier_params,
            "tags": list(self.tags) or [self.category, self.split],
            "max_steps": 4,
        }

    @classmethod
    def from_crsi_task_spec_dict(cls, raw: dict[str, Any]) -> CodeMemBenchTask:
        """Reconstruct a :class:`CodeMemBenchTask` from a CRSI ``task.json`` payload."""
        tid = str(raw["id"])
        prompt = str(raw["prompt"])
        vp = dict(raw.get("verifier_params") or {})
        exp = dict(raw.get("expected") or {})
        scope = str(vp.get("scope") or "repo:github.com/archivist/codemembench")
        assert_no_longmemeval_contamination(tid, prompt, scope)

        memories = tuple(
            MemorySeed(
                chunk_id=str(m["chunk_id"]),
                content=str(m["content"]),
                kind=str(m.get("kind", "fact")),
                tags=tuple(str(t) for t in (m.get("tags") or ())),
                valid_from=m.get("valid_from"),
                valid_to=m.get("valid_to"),
                expired_at=m.get("expired_at"),
                trust_tier=str(m.get("trust_tier", "T1_AGENT")),
                supersedes_id=m.get("supersedes_id"),
            )
            for m in (vp.get("memories") or ())
        )
        entities = tuple(
            GraphEntitySeed(
                name=str(e["name"]),
                entity_type=str(e.get("entity_type", "service")),
            )
            for e in (vp.get("entities") or ())
        )
        facts = tuple(
            GraphFactSeed(
                subject=str(f["subject"]),
                predicate=str(f["predicate"]),
                obj=str(f["obj"]),
                fact_text=str(f["fact_text"]),
                valid_from=f.get("valid_from"),
                valid_to=f.get("valid_to"),
                expired_at=f.get("expired_at"),
            )
            for f in (vp.get("facts") or ())
        )
        relationships = tuple(
            GraphRelSeed(
                source=str(r["source"]),
                target=str(r["target"]),
                relation_type=str(r["relation_type"]),
                evidence=str(r.get("evidence", "")),
                valid_from=r.get("valid_from"),
                valid_to=r.get("valid_to"),
                expired_at=r.get("expired_at"),
            )
            for r in (vp.get("relationships") or ())
        )

        return cls(
            id=tid,
            category=vp["category"],
            split=vp.get("split", "evolve"),
            prompt=prompt,
            scope=scope,
            memories=memories,
            entities=entities,
            facts=facts,
            relationships=relationships,
            as_of=vp.get("as_of"),
            reference_time=vp.get("reference_time"),
            kind_filter=vp.get("kind_filter"),
            expected_tokens=tuple(str(t) for t in (exp.get("expected_tokens") or ())),
            forbidden_tokens=tuple(str(t) for t in (exp.get("forbidden_tokens") or ())),
            expected_chunk_ids=tuple(str(t) for t in (exp.get("expected_chunk_ids") or ())),
            expect_abstain=bool(exp.get("expect_abstain", False)),
            max_tokens=int(vp.get("max_tokens", 2000)),
            tags=tuple(str(t) for t in (raw.get("tags") or ())),
        )


@dataclass
class TaskEvalOutcome:
    """Deterministic per-task evaluation outcome."""

    task_id: str
    category: str
    split: str
    score: float
    passed: bool
    latency_ms: float
    context_tokens: int
    abstained: bool
    top_score: float
    matched_tokens: list[str] = field(default_factory=list)
    missing_tokens: list[str] = field(default_factory=list)
    forbidden_hits: list[str] = field(default_factory=list)
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    summary: str = ""
    errors: list[str] = field(default_factory=list)

    def to_crsi_result_dict(self) -> dict[str, Any]:
        """Serialize to the exact ``result.json`` schema expected by ``FrozenEvaluator``."""
        return {
            "score": round(max(0.0, min(1.0, float(self.score))), 6),
            "passed": bool(self.passed),
            "summary": self.summary,
            "metrics": {
                "latency_ms": round(float(self.latency_ms), 3),
                "context_tokens": float(self.context_tokens),
                "top_score": round(float(self.top_score), 6),
                "abstained": 1.0 if self.abstained else 0.0,
            },
            "errors": list(self.errors),
            "trace_excerpt": [
                (
                    f"task={self.task_id} cat={self.category} score={self.score:.3f} "
                    f"passed={self.passed} lat_ms={self.latency_ms:.2f} "
                    f"tok={self.context_tokens} abstained={self.abstained}"
                )
            ],
        }


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to *path* via a sibling temporary file + fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def validate_split_disjointness(tasks: Sequence[CodeMemBenchTask]) -> tuple[list[str], list[str]]:
    """Validate that evolve and heldout task IDs are non-empty, unique, and disjoint."""
    evolve_ids: list[str] = []
    heldout_ids: list[str] = []
    seen: set[str] = set()
    for t in tasks:
        assert_no_longmemeval_contamination(t.id, t.prompt, t.scope)
        if t.id in seen:
            raise ValueError(f"Duplicate CodeMemBench task ID: {t.id!r}")
        seen.add(t.id)
        if t.split == "evolve":
            evolve_ids.append(t.id)
        elif t.split == "heldout":
            heldout_ids.append(t.id)
        else:
            raise ValueError(f"Invalid split {t.split!r} for task {t.id!r}")
    overlap = set(evolve_ids) & set(heldout_ids)
    if overlap:
        raise ValueError(f"Evolve and heldout splits overlap: {sorted(overlap)}")
    return evolve_ids, heldout_ids


def write_jsonl_atomic(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    """Atomically persist dictionaries as canonical sorted-key JSONL."""
    lines = [json.dumps(row, sort_keys=True, ensure_ascii=False) for row in rows]
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))
    return path
