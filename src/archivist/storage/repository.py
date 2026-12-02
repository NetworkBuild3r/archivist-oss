"""Explicit-dialect ``StorageRepository`` Protocol and shared domain records (INIT-026/SPEC-013).

Narrows the persistence boundary to 12 explicit async methods implemented
natively by ``SqliteRepository`` and ``PostgresRepository`` with zero runtime
SQL rewriting and mandatory ``(tenant_id, scope_id)`` scoping (rejecting the
legacy bare ``'global'`` sentinel).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

from archivist.security.trust_tiers import TrustTier
from archivist.utils.chunking import NEEDLE_PATTERNS

# Bare 'global' is forbidden as a scope_id; use canonical 'user:global' or 'repo:...'.
FORBIDDEN_SENTINEL_SCOPES: frozenset[str] = frozenset({"", "global"})

_UTC_ISO_FMT = "%Y-%m-%dT%H:%M:%S.%f+00:00"
_FILE_PATH_NEEDLE_RE = re.compile(r"(?:^|[\s'\"(])(/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+)")


def now_utc_iso() -> str:
    """Return current UTC timestamp in canonical fixed-width ISO-8601 format."""
    return datetime.now(UTC).strftime(_UTC_ISO_FMT)


def normalize_utc_iso(value: str | datetime | None) -> str | None:
    """Normalize an ISO-8601 string or datetime to fixed-width UTC ISO-8601.

    Fixed-width ``YYYY-MM-DDTHH:MM:SS.ffffff+00:00`` ensures lexicographical
    SQL ordering matches chronological UTC ordering across ``Z``, offsets
    (e.g. ``-07:00``), and varying fractional-second precisions.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return dt.astimezone(UTC).strftime(_UTC_ISO_FMT)
    raw = str(value).strip()
    if not raw:
        return None
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        raw = f"{raw}T00:00:00+00:00"
    elif raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp: {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).strftime(_UTC_ISO_FMT)


def escape_like_pattern(term: str) -> str:
    """Escape SQL LIKE/ILIKE wildcard characters using backslash as ESCAPE."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def extract_storage_needles(text: str) -> list[tuple[str, str]]:
    """Extract exact technical needle tokens (including POSIX file paths) at write time."""
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    body = text or ""
    for pat in NEEDLE_PATTERNS:
        for match in pat.finditer(body):
            tok = match.group().strip()
            if tok and len(tok) >= 3 and tok not in seen:
                seen.add(tok)
                out.append((tok, "token"))
    for match in _FILE_PATH_NEEDLE_RE.finditer(body):
        tok = match.group(1).strip()
        if tok and len(tok) >= 3 and tok not in seen:
            seen.add(tok)
            out.append((tok, "path"))
    return out


def validate_tenant_scope(tenant_id: str, scope_id: str) -> tuple[str, str]:
    """Validate and normalize mandatory ``(tenant_id, scope_id)`` pair.

    Raises:
        ValueError: If *tenant_id* is empty or *scope_id* is empty or the
            forbidden bare ``'global'`` sentinel.
    """
    tid = (tenant_id or "").strip()
    sid = (scope_id or "").strip()
    if not tid:
        raise ValueError("tenant_id must be a non-empty string")
    if sid.lower() in FORBIDDEN_SENTINEL_SCOPES:
        raise ValueError(
            "scope_id must be explicit (e.g. 'user:global' or 'repo:host/org/name'); "
            f"bare {scope_id!r} sentinel is forbidden"
        )
    return tid, sid


def validate_read_scopes(tenant_id: str, scopes: Sequence[str]) -> tuple[str, list[str]]:
    """Validate *tenant_id* and a non-empty sequence of explicit read scopes."""
    tid = (tenant_id or "").strip()
    if not tid:
        raise ValueError("tenant_id must be a non-empty string")
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in scopes:
        sid = (raw or "").strip()
        if sid.lower() in FORBIDDEN_SENTINEL_SCOPES:
            raise ValueError(
                f"Invalid scope {raw!r} in read scopes; use explicit scopes such as 'user:global'"
            )
        if sid not in seen:
            seen.add(sid)
            cleaned.append(sid)
    if not cleaned:
        raise ValueError("scopes must contain at least one explicit scope_id")
    return tid, cleaned


def compute_audit_entry_hash(
    *,
    prev_hash: str,
    event_id: str,
    tenant_id: str,
    scope_id: str,
    actor_id: str,
    action: str,
    target_id: str,
    payload_json: str,
    created_at: str,
) -> str:
    """Compute deterministic SHA-256 hash-chain link for an audit event."""
    material = json.dumps(
        {
            "prev_hash": prev_hash,
            "id": event_id,
            "tenant_id": tenant_id,
            "scope_id": scope_id,
            "actor_id": actor_id,
            "action": action,
            "target_id": target_id,
            "payload_json": payload_json,
            "created_at": created_at,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Domain records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkRecord:
    """Bi-temporal memory chunk stored in ``StorageRepository``."""

    id: str
    tenant_id: str
    scope_id: str
    content: str
    l0: str = ""
    l1: str = ""
    kind: str = "fact"
    tags: tuple[str, ...] = ()
    trust_tier: str = TrustTier.T1_AGENT.value
    actor_id: str = "local"
    source_client: str = "unknown"
    event_time: str = ""
    valid_from: str = ""
    valid_to: str | None = None
    ingested_at: str = ""
    superseded_at: str | None = None
    supersedes_id: str = ""
    suppressed: bool = False
    suppress_reason: str = ""
    quarantine_reasons: tuple[str, ...] = ()
    content_hash: str = ""
    token_count: int = 0
    updated_at: str = ""
    deduplicated: bool = False

    def to_retrieval_dict(self, *, score: float = 0.0, source_channel: str = "") -> dict[str, Any]:
        """Convert to canonical retrieval/packer dictionary shape."""
        return {
            "id": self.id,
            "tenant_id": self.tenant_id,
            "scope": self.scope_id,
            "scope_id": self.scope_id,
            "text": self.content,
            "l0": self.l0,
            "l1": self.l1,
            "l2": self.content,
            "kind": self.kind,
            "tags": list(self.tags),
            "trust_tier": self.trust_tier,
            "actor": self.actor_id,
            "source_client": self.source_client,
            "event_time": self.event_time,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "created_at": self.ingested_at,
            "ingested_at": self.ingested_at,
            "superseded_at": self.superseded_at,
            "supersedes_id": self.supersedes_id,
            "suppressed": self.suppressed,
            "is_suppressed": self.suppressed,
            "score": score,
            "source_channel": source_channel,
        }


@dataclass(frozen=True)
class ChunkHit:
    """Ranked chunk hit returned by vector, FTS, or needle search."""

    chunk: ChunkRecord
    score: float
    channel: Literal["vector", "fts", "needle"]


@dataclass(frozen=True)
class EntityRecord:
    """Scoped knowledge-graph entity."""

    id: int
    tenant_id: str
    scope_id: str
    name: str
    entity_type: str = "concept"
    mention_count: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)
    first_seen: str = ""
    last_seen: str = ""


@dataclass(frozen=True)
class FactRecord:
    """Bi-temporal scoped knowledge-graph fact."""

    id: int
    tenant_id: str
    scope_id: str
    entity_id: int
    fact_text: str
    subject: str = ""
    predicate: str = ""
    object: str = ""
    source_chunk_id: str = ""
    trust_tier: str = TrustTier.T1_AGENT.value
    confidence: float = 1.0
    valid_at: str | None = None
    invalid_at: str | None = None
    created_at: str = ""
    expired_at: str | None = None
    supersedes_id: int | None = None
    suppressed: bool = False
    entity_name: str = ""


@dataclass(frozen=True)
class RelationshipRecord:
    """Bi-temporal scoped knowledge-graph relationship edge."""

    id: int
    tenant_id: str
    scope_id: str
    source_entity_id: int
    target_entity_id: int
    relation_type: str
    evidence: str = ""
    source_chunk_id: str = ""
    trust_tier: str = TrustTier.T1_AGENT.value
    confidence: float = 1.0
    valid_at: str | None = None
    invalid_at: str | None = None
    created_at: str = ""
    expired_at: str | None = None
    supersedes_id: int | None = None
    suppressed: bool = False
    source_name: str = ""
    target_name: str = ""
    hop: int = 0


@dataclass(frozen=True)
class GraphNeighborhood:
    """Result of a scoped 1-to-N hop bi-temporal graph neighborhood query."""

    entities: list[EntityRecord]
    facts: list[FactRecord]
    relationships: list[RelationshipRecord]


@dataclass(frozen=True)
class ScopeInventory:
    """Inventory summary for a tenant / scope."""

    tenant_id: str
    scope_id: str
    total_chunks: int
    active_chunks: int
    quarantined_chunks: int
    suppressed_chunks: int
    entity_count: int
    active_fact_count: int
    active_relationship_count: int
    trust_tier_counts: dict[str, int]
    chunks: list[ChunkRecord]


@dataclass(frozen=True)
class AuditEventRecord:
    """Hash-chained audit log entry."""

    id: str
    tenant_id: str
    scope_id: str
    actor_id: str
    action: str
    target_id: str
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str
    created_at: str


# ---------------------------------------------------------------------------
# 12-Method StorageRepository Protocol (SPEC-013)
# ---------------------------------------------------------------------------


@runtime_checkable
class StorageRepository(Protocol):
    """Explicit-dialect 12-method persistence protocol for SQLite & PostgreSQL."""

    async def upsert_chunk(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        content: str,
        embedding: Sequence[float] | None = None,
        chunk_id: str | None = None,
        l0: str = "",
        l1: str = "",
        kind: str = "fact",
        tags: Sequence[str] = (),
        trust_tier: TrustTier = TrustTier.T1_AGENT,
        actor_id: str = "local",
        source_client: str = "unknown",
        event_time: str | None = None,
        valid_from: str | None = None,
        valid_to: str | None = None,
        supersedes_id: str = "",
        quarantine_reasons: Sequence[str] = (),
        needles: Sequence[tuple[str, str]] | None = None,
        entities: Sequence[tuple[str, str]] | None = None,
        deduplicate: bool = False,
    ) -> ChunkRecord:
        """Persist chunk, FTS entry, vector, needle tokens, and optional entities atomically."""
        ...

    async def delete_or_suppress_chunk(
        self,
        chunk_id: str,
        *,
        tenant_id: str,
        scope_id: str,
        mode: Literal["suppress", "delete"] = "suppress",
        reason: str = "",
    ) -> bool:
        """Atomically suppress or hard-delete *chunk_id* across chunks, FTS, needles, and vectors."""
        ...

    async def get_chunk(
        self,
        chunk_id: str,
        *,
        tenant_id: str,
        scope_id: str | None = None,
        include_suppressed: bool = False,
    ) -> ChunkRecord | None:
        """Return a single chunk by ID within *tenant_id* (and optional *scope_id*)."""
        ...

    async def search_vector(
        self,
        query_vector: Sequence[float],
        *,
        tenant_id: str,
        scopes: Sequence[str],
        limit: int = 20,
        as_of: str | None = None,
        valid_at: str | None = None,
        include_quarantined: bool = False,
        kind: str | None = None,
    ) -> list[ChunkHit]:
        """Dense vector similarity search with bi-temporal, suppression, and trust filters."""
        ...

    async def search_fts(
        self,
        query: str,
        *,
        tenant_id: str,
        scopes: Sequence[str],
        limit: int = 20,
        as_of: str | None = None,
        valid_at: str | None = None,
        include_quarantined: bool = False,
        kind: str | None = None,
    ) -> list[ChunkHit]:
        """Full-text BM25/tsvector search with bi-temporal, suppression, and trust filters."""
        ...

    async def search_needles(
        self,
        tokens: Sequence[str],
        *,
        tenant_id: str,
        scopes: Sequence[str],
        limit: int = 20,
        as_of: str | None = None,
        valid_at: str | None = None,
        include_quarantined: bool = False,
        kind: str | None = None,
    ) -> list[ChunkHit]:
        """Exact needle-token lookup with bi-temporal, suppression, and trust filters."""
        ...

    async def upsert_entity(
        self,
        name: str,
        *,
        tenant_id: str,
        scope_id: str,
        entity_type: str = "concept",
        metadata: dict[str, Any] | None = None,
    ) -> EntityRecord:
        """Insert or increment an entity uniquely keyed by ``(tenant_id, scope_id, name)``."""
        ...

    async def upsert_fact(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        entity_id: int,
        fact_text: str,
        subject: str = "",
        predicate: str = "",
        object_val: str = "",
        source_chunk_id: str = "",
        trust_tier: TrustTier = TrustTier.T1_AGENT,
        confidence: float = 1.0,
        valid_at: str | None = None,
        invalid_at: str | None = None,
        supersedes_id: int | None = None,
    ) -> FactRecord:
        """Insert a bi-temporal fact, optionally superseding an existing fact monotonically."""
        ...

    async def upsert_relationship(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        source_entity_id: int,
        target_entity_id: int,
        relation_type: str,
        evidence: str = "",
        source_chunk_id: str = "",
        trust_tier: TrustTier = TrustTier.T1_AGENT,
        confidence: float = 1.0,
        valid_at: str | None = None,
        invalid_at: str | None = None,
        supersedes_id: int | None = None,
        supersede_existing: bool = False,
    ) -> RelationshipRecord:
        """Upsert or bi-temporally supersede a relationship edge while preserving history."""
        ...

    async def query_graph_neighborhood(
        self,
        *,
        tenant_id: str,
        scopes: Sequence[str],
        seed_entity_ids: Sequence[int] = (),
        seed_terms: Sequence[str] = (),
        seed_chunk_ids: Sequence[str] = (),
        max_hops: int = 2,
        limit: int = 30,
        as_of: str | None = None,
        valid_at: str | None = None,
        include_quarantined: bool = False,
    ) -> GraphNeighborhood:
        """Expand up to *max_hops* bi-temporal facts & edges from entity, term, or chunk seeds."""
        ...

    async def list_scope_inventory(
        self,
        *,
        tenant_id: str,
        scope_id: str | None = None,
        limit: int = 50,
        include_suppressed: bool = False,
        include_quarantined: bool = False,
    ) -> ScopeInventory:
        """Return counts and recent chunks for *tenant_id* and optional *scope_id*."""
        ...

    async def record_audit_event(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        actor_id: str,
        action: str,
        target_id: str = "",
        payload: dict[str, Any] | None = None,
    ) -> AuditEventRecord:
        """Append a SHA-256 hash-chained audit record."""
        ...


@dataclass(frozen=True)
class ConsolidationSummaryWrite:
    """Validated L0/L1 chunk summary update for atomic batch persistence."""

    chunk_id: str
    l0: str
    l1: str
    challenger_tier: TrustTier


@dataclass(frozen=True)
class ConsolidationEntityWrite:
    """Validated entity upsert for atomic batch persistence."""

    name: str
    entity_type: str = "concept"


@dataclass(frozen=True)
class ConsolidationFactWrite:
    """Validated bi-temporal fact write for atomic batch persistence."""

    entity_name: str
    fact_text: str
    subject: str = ""
    predicate: str = ""
    object_val: str = ""
    source_chunk_id: str = ""
    trust_tier: TrustTier = TrustTier.T1_AGENT
    confidence: float = 0.9
    valid_at: str | None = None
    invalid_at: str | None = None
    supersedes_id: int | None = None


@dataclass(frozen=True)
class ConsolidationRelationshipWrite:
    """Validated bi-temporal relationship write for atomic batch persistence."""

    source_name: str
    target_name: str
    relation_type: str
    evidence: str = ""
    source_chunk_id: str = ""
    trust_tier: TrustTier = TrustTier.T1_AGENT
    confidence: float = 0.9
    valid_at: str | None = None
    invalid_at: str | None = None
    supersedes_id: int | None = None
    supersede_existing: bool = False


@dataclass(frozen=True)
class ConsolidationInvalidationWrite:
    """Validated explicit fact invalidation for atomic batch persistence."""

    fact_id: int
    challenger_tier: TrustTier
    invalid_at: str | None = None


@dataclass(frozen=True)
class ConsolidationBatchWritePlan:
    """Complete pre-validated unit-of-work applied atomically in one DB transaction."""

    tenant_id: str
    scope_id: str
    session_id: str
    worker_id: str
    queue_ids: tuple[str, ...]
    summaries: tuple[ConsolidationSummaryWrite, ...] = ()
    entities: tuple[ConsolidationEntityWrite, ...] = ()
    facts: tuple[ConsolidationFactWrite, ...] = ()
    relationships: tuple[ConsolidationRelationshipWrite, ...] = ()
    invalidations: tuple[ConsolidationInvalidationWrite, ...] = ()
    audit_payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConsolidationApplyStats:
    """Counters returned by atomic ``apply_consolidation_batch``."""

    summaries_updated: int = 0
    entities_upserted: int = 0
    facts_upserted: int = 0
    relationships_upserted: int = 0
    supersessions_applied: int = 0
    supersessions_blocked: int = 0
    completed_queue_rows: int = 0


def create_storage_repository(
    *,
    backend: str | None = None,
    sqlite_path: Any | None = None,
    db_path: Any | None = None,
    vector_dim: int = 384,
    vector_backend: str = "sqlite-vec",
) -> Any:
    """Construct the dialect-native :class:`StorageRepository` for the configured backend.

    Imports backend modules lazily so lean local installs never pull optional
    PostgreSQL/vector server packages unless requested.
    """
    import os
    from pathlib import Path

    eff_backend = (backend or os.environ.get("ARCHIVIST_STORAGE_BACKEND", "sqlite")).strip().lower()
    if eff_backend in ("postgres", "postgresql", "pg"):
        from archivist.storage.postgres_repo import PostgresRepository

        return PostgresRepository()

    from archivist.storage.sqlite_repo import SqliteRepository

    chosen_path = sqlite_path if sqlite_path is not None else db_path
    default_path = (
        str(chosen_path)
        if chosen_path is not None
        else (
            os.environ.get("ARCHIVIST_LOCAL_DB", "").strip()
            or str(Path.home() / ".archivist" / "memory.db")
        )
    )
    return SqliteRepository(
        default_path,
        vector_dim=vector_dim,
        vector_backend=vector_backend,
    )
