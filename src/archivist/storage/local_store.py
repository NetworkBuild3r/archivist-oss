"""Single-file local ACID memory store (INIT-024/SPEC-006 + AUDIT-MIN-9).

Stores chunks, FTS5 full-text index, ``LocalVectorIndex`` vectors, entities,
facts, relationships, needle registry, and ``archivist_meta`` inside a single
SQLite WAL file (default ``~/.local/share/archivist/memory.db``, mode ``0600``):

- Zero Qdrant, zero Docker, zero ``OutboxProcessor`` in ``ARCHIVIST_PROFILE=local``.
- Runs the ``<5ms`` ``re2`` Memory Firewall BEFORE embedding or persisting.
- Enforces ``archivist_meta`` embedding model/dimension mismatch guard on
  startup (``AUDIT-MIN-9``) — never silently drops or mixes vector indexes.
- Commits chunk + FTS5 + vector in ONE atomic SQLite transaction; ``forget``
  removes/suppresses across all three atomically (zero zombie vectors).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from archivist.features.local_onnx import (
    DEFAULT_LOCAL_EMBED_DIM,
    DEFAULT_LOCAL_EMBED_MODEL,
    LocalOnnxConfig,
    LocalOnnxRuntime,
)
from archivist.retrieval.context_packer import pack_context
from archivist.security.firewall import (
    FirewallPolicy,
    FirewallResult,
    MemoryFirewall,
    frame_memories,
)
from archivist.security.trust_tiers import (
    RequestContext,
    TrustTier,
    assert_monotonic_supersession,
    is_retrievable_by_default,
)
from archivist.storage.local_vector import (
    LocalVectorIndex,
    create_local_vector_index,
    load_sqlite_vec,
)
from archivist.storage.metadata import (
    EmbeddingMetadata,
    EmbeddingModelMismatchError,
    verify_or_record_embedding_metadata_sync,
)
from archivist.utils.tokenizer import count_tokens
from archivist.write.tiering import extract_l0_deterministic, extract_l1_query_window

logger = logging.getLogger("archivist.local_store")

_FTS_SANITIZE_RE = re.compile(r"[^\w\s-]")


def default_local_db_path() -> Path:
    """Return XDG data path ``~/.local/share/archivist/memory.db``."""
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return base / "archivist" / "memory.db"


MAIN_BRANCH = "main"
VALID_BRANCH_STATUSES: tuple[str, ...] = ("active", "merged", "discarded", "conflicted")
VALID_VERIFICATION_STATUSES: tuple[str, ...] = ("unverified", "verified_by_test", "failed_test")
_BRANCH_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


def validate_branch_id(branch_id: str, *, allow_main: bool = True) -> str:
    """Validate and normalize a memory branch identifier."""
    norm = (branch_id or "").strip()
    if not norm:
        raise ValueError("branch_id must be non-empty")
    if norm == MAIN_BRANCH:
        if not allow_main:
            raise ValueError("branch_id cannot be 'main'")
        return MAIN_BRANCH
    if not _BRANCH_ID_RE.match(norm):
        raise ValueError(
            f"Invalid branch_id {branch_id!r}: must start with alphanumeric and contain only "
            "[A-Za-z0-9._:/-] (max 128 chars)"
        )
    return norm


_LOCAL_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memory_chunks (
    id                      TEXT PRIMARY KEY,
    scope_id                TEXT NOT NULL,
    content                 TEXT NOT NULL,
    l0                      TEXT NOT NULL DEFAULT '',
    l1                      TEXT NOT NULL DEFAULT '',
    kind                    TEXT NOT NULL DEFAULT 'fact',
    tags_json               TEXT NOT NULL DEFAULT '[]',
    trust_tier              TEXT NOT NULL DEFAULT 'T1_AGENT',
    actor_id                TEXT NOT NULL DEFAULT 'local',
    source_client           TEXT NOT NULL DEFAULT 'unknown',
    created_at              TEXT NOT NULL,
    updated_at              TEXT NOT NULL,
    valid_at                TEXT,
    invalid_at              TEXT,
    expired_at              TEXT,
    suppressed              INTEGER NOT NULL DEFAULT 0,
    suppress_reason         TEXT NOT NULL DEFAULT '',
    quarantine_reasons_json TEXT NOT NULL DEFAULT '[]',
    content_hash            TEXT NOT NULL,
    token_count             INTEGER NOT NULL DEFAULT 0,
    branch_id               TEXT NOT NULL DEFAULT 'main',
    lamport_seq             INTEGER NOT NULL DEFAULT 0,
    branch_epoch            INTEGER NOT NULL DEFAULT 0,
    tombstone_for_id        TEXT,
    supersedes_id           TEXT
);

CREATE INDEX IF NOT EXISTS idx_memory_chunks_scope_active
    ON memory_chunks (scope_id, suppressed, trust_tier, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_memory_chunks_hash
    ON memory_chunks (scope_id, content_hash);

CREATE TABLE IF NOT EXISTS memory_branches (
    branch_id           TEXT PRIMARY KEY,
    scope_id            TEXT NOT NULL DEFAULT 'user:global',
    parent_branch       TEXT NOT NULL DEFAULT 'main',
    base_epoch          INTEGER NOT NULL DEFAULT 0,
    owner_agent_id      TEXT NOT NULL DEFAULT 'local',
    status              TEXT NOT NULL DEFAULT 'active',
    verification_status TEXT NOT NULL DEFAULT 'unverified',
    metadata_json       TEXT NOT NULL DEFAULT '{}',
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_branches_scope_status
    ON memory_branches (scope_id, status);

CREATE TABLE IF NOT EXISTS memory_branch_epochs (
    scope_id   TEXT NOT NULL,
    branch_id  TEXT NOT NULL DEFAULT 'main',
    epoch      INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (scope_id, branch_id)
);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_chunks_fts USING fts5(
    chunk_id UNINDEXED,
    scope_id UNINDEXED,
    content,
    l0,
    tags,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS entities (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL DEFAULT 'local',
    scope_id      TEXT NOT NULL,
    name          TEXT NOT NULL,
    entity_type   TEXT NOT NULL DEFAULT 'concept',
    mention_count INTEGER NOT NULL DEFAULT 1,
    created_at    TEXT NOT NULL,
    UNIQUE(tenant_id, scope_id, name)
);

CREATE TABLE IF NOT EXISTS facts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL DEFAULT 'local',
    scope_id      TEXT NOT NULL,
    subject       TEXT NOT NULL,
    predicate     TEXT NOT NULL,
    object        TEXT NOT NULL,
    trust_tier    TEXT NOT NULL DEFAULT 'T1_AGENT',
    valid_at      TEXT,
    invalid_at    TEXT,
    created_at    TEXT NOT NULL,
    expired_at    TEXT,
    supersedes_id INTEGER
);

CREATE TABLE IF NOT EXISTS relationships (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id        TEXT NOT NULL DEFAULT 'local',
    scope_id         TEXT NOT NULL,
    source_entity_id INTEGER NOT NULL,
    target_entity_id INTEGER NOT NULL,
    relation_type    TEXT NOT NULL,
    trust_tier       TEXT NOT NULL DEFAULT 'T1_AGENT',
    valid_at         TEXT,
    invalid_at       TEXT,
    created_at       TEXT NOT NULL,
    expired_at       TEXT,
    supersedes_id    INTEGER
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_relationships_active_unique
    ON relationships (tenant_id, scope_id, source_entity_id, target_entity_id, relation_type)
    WHERE expired_at IS NULL;

CREATE TABLE IF NOT EXISTS needle_registry (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id    TEXT NOT NULL,
    chunk_id    TEXT NOT NULL,
    needle      TEXT NOT NULL,
    needle_type TEXT NOT NULL DEFAULT 'token',
    created_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_needle_scope_value
    ON needle_registry (scope_id, needle);
"""


@dataclass(frozen=True)
class BranchRecord:
    """Metadata for a zero-copy speculative memory branch (INIT-040/SPEC-001)."""

    branch_id: str
    scope: str
    parent_branch: str
    base_epoch: int
    owner_agent_id: str
    status: str
    verification_status: str
    metadata: dict[str, Any]
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "scope": self.scope,
            "parent_branch": self.parent_branch,
            "base_epoch": self.base_epoch,
            "owner_agent_id": self.owner_agent_id,
            "status": self.status,
            "verification_status": self.verification_status,
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class SavedMemory:
    """Result of saving a memory into :class:`LocalMemoryStore`."""

    memory_id: str
    scope: str
    kind: str
    trust_tier: str
    quarantined: bool
    redacted_count: int
    enrichment_status: str
    deduplicated: bool = False
    quarantine_reasons: tuple[str, ...] = ()
    branch_id: str = MAIN_BRANCH
    lamport_seq: int = 0
    branch_epoch: int = 0


def _make_fts_query(query: str) -> str:
    cleaned = _FTS_SANITIZE_RE.sub(" ", query or "").strip()
    tokens = [t for t in cleaned.split() if len(t) >= 2]
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens[:24])


def _set_owner_only_permissions(path: Path) -> None:
    if os.name == "posix" and path.exists():
        os.chmod(path, 0o600)


class LocalMemoryStore:
    """Single-file SQLite WAL + FTS5 + LocalVectorIndex + ONNX INT8 store."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        onnx_runtime: LocalOnnxRuntime | None = None,
        vector_backend: str = "sqlite-vec",
        quantization: str = "int8",
        firewall: MemoryFirewall | None = None,
        firewall_policy: FirewallPolicy | str = FirewallPolicy.REDACT,
        embed_model: str | None = None,
        vector_dim: int | None = None,
        offline_deterministic: bool = False,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_local_db_path()
        parent = self.db_path.parent
        parent_existed = parent.exists()
        if not parent_existed:
            parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if os.name == "posix":
                os.chmod(parent, 0o700)

        if onnx_runtime is not None:
            self.onnx = onnx_runtime
        else:
            self.onnx = LocalOnnxRuntime(
                LocalOnnxConfig(
                    embed_model=embed_model or DEFAULT_LOCAL_EMBED_MODEL,
                    vector_dim=vector_dim or DEFAULT_LOCAL_EMBED_DIM,
                    offline_deterministic=offline_deterministic,
                )
            )

        # Always record the honest active model identifier (CRIT-3: never mislabel
        # deterministic hash vectors as BAAI/bge-small-en-v1.5).
        self.embed_model = self.onnx.active_embed_model_id
        self.vector_dim = vector_dim or self.onnx.vector_dim
        self.firewall = firewall or MemoryFirewall(policy=firewall_policy)
        self._write_lock = threading.Lock()
        self._read_lock = threading.RLock()
        self._write_conn: sqlite3.Connection | None = None
        self._read_conn: sqlite3.Connection | None = None
        self._vector_backend = (vector_backend or "sqlite-vec").strip().lower()
        self._quantization = (quantization or "int8").strip().lower()

        sidecar_path = (
            self.db_path.with_suffix(".usearch") if self._vector_backend == "usearch" else None
        )
        self.vector_index: LocalVectorIndex = create_local_vector_index(
            dim=self.vector_dim,
            backend=self._vector_backend,
            index_path=sidecar_path,
            quantization=self._quantization,
        )

        try:
            # Open dedicated write connection (WAL + synchronous=NORMAL + busy_timeout=5000).
            self._write_conn = sqlite3.connect(
                str(self.db_path),
                timeout=5.0,
                check_same_thread=False,
            )
            self._write_conn.row_factory = sqlite3.Row
            self._write_conn.execute("PRAGMA journal_mode=WAL")
            self._write_conn.execute("PRAGMA synchronous=NORMAL")
            self._write_conn.execute("PRAGMA busy_timeout=5000")
            self._write_conn.execute("PRAGMA foreign_keys=ON")

            # Enforce 0600 permissions immediately on DB file creation (POSIX).
            _set_owner_only_permissions(self.db_path)

            # Initialize core tables BEFORE metadata check (does NOT touch vector index yet).
            self._write_conn.executescript(_LOCAL_SCHEMA_SQL)
            # Idempotent migration for pre-existing local DBs without mention_count (INIT-039/SPEC-002).
            ent_cols = {
                str(r["name"])
                for r in self._write_conn.execute("PRAGMA table_info(entities)").fetchall()
            }
            if "mention_count" not in ent_cols:
                self._write_conn.execute(
                    "ALTER TABLE entities ADD COLUMN mention_count INTEGER NOT NULL DEFAULT 1"
                )
            # Idempotent migration for pre-existing local DBs without branch columns (INIT-040/SPEC-001).
            mc_cols = {
                str(r["name"])
                for r in self._write_conn.execute("PRAGMA table_info(memory_chunks)").fetchall()
            }
            for col, typedef in (
                ("branch_id", "TEXT NOT NULL DEFAULT 'main'"),
                ("lamport_seq", "INTEGER NOT NULL DEFAULT 0"),
                ("branch_epoch", "INTEGER NOT NULL DEFAULT 0"),
                ("tombstone_for_id", "TEXT"),
                ("supersedes_id", "TEXT"),
            ):
                if col not in mc_cols:
                    self._write_conn.execute(
                        f"ALTER TABLE memory_chunks ADD COLUMN {col} {typedef}"
                    )
            self._write_conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_chunks_branch_overlay "
                "ON memory_chunks (scope_id, branch_id, branch_epoch)"
            )
            self._write_conn.commit()

            # Check legacy chunk_vectors_f32 dimension if archivist_meta is absent.
            self._verify_legacy_vector_dim(self._write_conn)

            # AUDIT-MIN-9 + HIGH-3: Verify archivist_meta (model, dim, quantization)
            # strictly BEFORE vector_index.init_schema() / index load.
            self.metadata: EmbeddingMetadata = verify_or_record_embedding_metadata_sync(
                self._write_conn,
                embed_model=self.embed_model,
                vector_dim=self.vector_dim,
                schema_version="3.0",
            )
            self._verify_or_record_quantization(self._write_conn)

            # Only initialize/load vector index after metadata compatibility is verified.
            self.vector_index.init_schema(self._write_conn)
            self._write_conn.commit()

            # Dedicated read-only connection (query_only=ON) for concurrent WAL reads.
            self._read_conn = sqlite3.connect(
                str(self.db_path),
                timeout=5.0,
                check_same_thread=False,
            )
            self._read_conn.row_factory = sqlite3.Row
            load_sqlite_vec(self._read_conn)
            self._read_conn.execute("PRAGMA query_only=ON")
            self._read_conn.execute("PRAGMA busy_timeout=5000")

            # Ensure WAL/SHM sidecars if already present are also 0600.
            _set_owner_only_permissions(self.db_path)
        except Exception:
            self.close()
            raise

    def _verify_legacy_vector_dim(self, conn: sqlite3.Connection) -> None:
        """Fail with EmbeddingModelMismatchError if legacy f32 vectors mismatch dim."""
        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='chunk_vectors_f32'"
        ).fetchone()
        if tbl is None:
            return
        meta_tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='archivist_meta'"
        ).fetchone()
        has_meta = False
        if meta_tbl is not None:
            row = conn.execute(
                "SELECT value FROM archivist_meta WHERE key = 'vector_dim'"
            ).fetchone()
            has_meta = row is not None
        if has_meta:
            return
        sample = conn.execute("SELECT length(embedding) FROM chunk_vectors_f32 LIMIT 1").fetchone()
        if sample is not None and sample[0]:
            stored_dim = int(sample[0]) // 4
            if stored_dim != self.vector_dim:
                raise EmbeddingModelMismatchError(
                    stored_model="unknown-legacy",
                    stored_dim=stored_dim,
                    requested_model=self.embed_model,
                    requested_dim=self.vector_dim,
                )

    def _verify_or_record_quantization(self, conn: sqlite3.Connection) -> None:
        """Guard against reopening a sqlite-vec DB with incompatible quantization."""
        if not self.vector_index.backend_name.startswith("sqlite-vec:"):
            return
        row = conn.execute(
            "SELECT value FROM archivist_meta WHERE key = 'local_vector_quantization'"
        ).fetchone()
        if row is not None:
            stored_quant = str(row[0]).strip().lower()
            if stored_quant and stored_quant != self._quantization:
                raise EmbeddingModelMismatchError(
                    stored_model=f"{self.embed_model}[{stored_quant}]",
                    stored_dim=self.vector_dim,
                    requested_model=f"{self.embed_model}[{self._quantization}]",
                    requested_dim=self.vector_dim,
                )
            return
        now = datetime.now(UTC).isoformat()
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO archivist_meta (key, value, updated_at) VALUES (?, ?, ?)",
                ("local_vector_quantization", self._quantization, now),
            )

    def _require_write_conn(self) -> sqlite3.Connection:
        if self._write_conn is None:
            raise RuntimeError("LocalMemoryStore write connection is closed")
        return self._write_conn

    def _require_read_conn(self) -> sqlite3.Connection:
        if self._read_conn is None:
            raise RuntimeError("LocalMemoryStore read connection is closed")
        return self._read_conn

    def close(self) -> None:
        """Close read/write connections cleanly and persist optional sidecar."""
        if self._read_conn is not None:
            if hasattr(self.vector_index, "save"):
                try:
                    self.vector_index.save()  # type: ignore[attr-defined]
                except Exception:
                    logger.debug("Failed saving vector index sidecar on close", exc_info=True)
            try:
                self._read_conn.close()
            finally:
                self._read_conn = None
        if self._write_conn is not None:
            try:
                self._write_conn.close()
            finally:
                self._write_conn = None

    def _screen_content(
        self,
        content: str,
        *,
        ctx: RequestContext | None,
        trust_tier: TrustTier | None,
    ) -> FirewallResult:
        base_tier = (
            trust_tier
            if trust_tier is not None
            else (ctx.trust_tier if ctx is not None else TrustTier.T1_AGENT)
        )
        return self.firewall.scan(content, trust_tier=base_tier)

    # ------------------------------------------------------------------
    # Zero-copy speculative memory branches (INIT-040/SPEC-001)
    # ------------------------------------------------------------------

    @staticmethod
    def _branch_row_to_record(row: sqlite3.Row) -> BranchRecord:
        return BranchRecord(
            branch_id=str(row["branch_id"]),
            scope=str(row["scope_id"]),
            parent_branch=str(row["parent_branch"]),
            base_epoch=int(row["base_epoch"] or 0),
            owner_agent_id=str(row["owner_agent_id"] or "local"),
            status=str(row["status"] or "active"),
            verification_status=str(row["verification_status"] or "unverified"),
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    @staticmethod
    def _current_branch_epoch(conn: sqlite3.Connection, scope: str, branch_id: str) -> int:
        row = conn.execute(
            "SELECT epoch FROM memory_branch_epochs WHERE scope_id = ? AND branch_id = ?",
            (scope, branch_id),
        ).fetchone()
        return int(row["epoch"]) if row is not None else 0

    @staticmethod
    def _bump_branch_epoch(
        conn: sqlite3.Connection, scope: str, branch_id: str, now_iso: str
    ) -> int:
        cur = LocalMemoryStore._current_branch_epoch(conn, scope, branch_id)
        nxt = cur + 1
        conn.execute(
            "INSERT INTO memory_branch_epochs (scope_id, branch_id, epoch, updated_at) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT (scope_id, branch_id) DO UPDATE SET "
            "epoch = excluded.epoch, updated_at = excluded.updated_at",
            (scope, branch_id, nxt, now_iso),
        )
        return nxt

    @staticmethod
    def _next_lamport_seq(conn: sqlite3.Connection, scope: str, now_iso: str) -> int:
        return LocalMemoryStore._bump_branch_epoch(conn, scope, "__lamport__", now_iso)

    def _resolve_branch_visibility(
        self, rconn: sqlite3.Connection, branch_id: str
    ) -> tuple[dict[str, int], set[str], list[str]]:
        """Resolve overlay visibility chain for *branch_id*.

        Returns ``(max_epoch_by_branch, tombstoned_ids, chain_order)`` where
        ``chain_order[0]`` is *branch_id* and ancestors follow up to ``main``.
        A chunk ``c`` is visible iff ``c.branch_id in max_epoch_by_branch`` and
        ``c.branch_epoch <= max_epoch_by_branch[c.branch_id]`` and
        ``c.id not in tombstoned_ids``.
        """
        norm = validate_branch_id(branch_id, allow_main=True)
        if norm == MAIN_BRANCH:
            return ({MAIN_BRANCH: 1 << 62}, set(), [MAIN_BRANCH])

        max_epoch_by_branch: dict[str, int] = {}
        tombstoned_ids: set[str] = set()
        chain_order: list[str] = []
        visited: set[str] = set()

        cur = norm
        cur_cap = 1 << 62
        while cur != MAIN_BRANCH:
            if cur in visited:
                raise ValueError(f"Cycle detected in branch ancestry at {cur!r}")
            visited.add(cur)
            row = rconn.execute(
                "SELECT * FROM memory_branches WHERE branch_id = ?",
                (cur,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown branch: {cur!r}")
            status = str(row["status"] or "active")
            if status == "discarded":
                raise ValueError(f"Branch {cur!r} has been discarded")

            max_epoch_by_branch[cur] = cur_cap
            chain_order.append(cur)

            t_rows = rconn.execute(
                "SELECT tombstone_for_id, supersedes_id FROM memory_chunks "
                "WHERE branch_id = ? AND branch_epoch <= ? "
                "AND (tombstone_for_id IS NOT NULL OR supersedes_id IS NOT NULL)",
                (cur, cur_cap),
            ).fetchall()
            for tr in t_rows:
                if tr["tombstone_for_id"]:
                    tombstoned_ids.add(str(tr["tombstone_for_id"]))
                if tr["supersedes_id"]:
                    tombstoned_ids.add(str(tr["supersedes_id"]))

            cur_cap = int(row["base_epoch"] or 0)
            cur = str(row["parent_branch"] or MAIN_BRANCH)

        max_epoch_by_branch[MAIN_BRANCH] = cur_cap
        chain_order.append(MAIN_BRANCH)
        return (max_epoch_by_branch, tombstoned_ids, chain_order)

    def fork_branch(
        self,
        branch_id: str,
        *,
        scope: str = "user:global",
        parent_branch: str = MAIN_BRANCH,
        owner_agent_id: str = "local",
        metadata: dict[str, Any] | None = None,
    ) -> BranchRecord:
        """Create a zero-copy O(1) speculative branch pinned to parent's current epoch."""
        from archivist.storage.repository import now_utc_iso, validate_tenant_scope

        norm_branch = validate_branch_id(branch_id, allow_main=False)
        norm_parent = validate_branch_id(parent_branch, allow_main=True)
        _, norm_scope = validate_tenant_scope("local", scope)
        now_iso = now_utc_iso()
        meta_dict = dict(metadata) if metadata else {}

        with self._write_lock:
            wconn = self._require_write_conn()
            existing = wconn.execute(
                "SELECT branch_id FROM memory_branches WHERE branch_id = ?",
                (norm_branch,),
            ).fetchone()
            if existing is not None:
                raise ValueError(f"Branch {norm_branch!r} already exists")
            if norm_parent != MAIN_BRANCH:
                parent_row = wconn.execute(
                    "SELECT scope_id, status FROM memory_branches WHERE branch_id = ?",
                    (norm_parent,),
                ).fetchone()
                if parent_row is None:
                    raise KeyError(f"Parent branch {norm_parent!r} does not exist")
                if str(parent_row["status"]) not in ("active", "conflicted"):
                    raise ValueError(
                        f"Cannot fork from parent branch {norm_parent!r} with status "
                        f"{parent_row['status']!r}"
                    )
                if str(parent_row["scope_id"]) != norm_scope:
                    raise PermissionError(
                        f"Parent branch {norm_parent!r} belongs to scope "
                        f"{parent_row['scope_id']!r}, not {norm_scope!r}"
                    )

            base_epoch = self._current_branch_epoch(wconn, norm_scope, norm_parent)
            with wconn:
                wconn.execute(
                    """
                    INSERT INTO memory_branches (
                        branch_id, scope_id, parent_branch, base_epoch, owner_agent_id,
                        status, verification_status, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'active', 'unverified', ?, ?, ?)
                    """,
                    (
                        norm_branch,
                        norm_scope,
                        norm_parent,
                        base_epoch,
                        str(owner_agent_id or "local"),
                        json.dumps(meta_dict, sort_keys=True),
                        now_iso,
                        now_iso,
                    ),
                )
            row = wconn.execute(
                "SELECT * FROM memory_branches WHERE branch_id = ?",
                (norm_branch,),
            ).fetchone()
            assert row is not None
            return self._branch_row_to_record(row)

    def get_branch(self, branch_id: str) -> BranchRecord | None:
        """Fetch metadata for *branch_id*, or ``None`` if not found."""
        norm = validate_branch_id(branch_id, allow_main=True)
        with self._read_lock:
            rconn = self._require_read_conn()
            row = rconn.execute(
                "SELECT * FROM memory_branches WHERE branch_id = ?",
                (norm,),
            ).fetchone()
        return self._branch_row_to_record(row) if row is not None else None

    def list_branches(
        self,
        *,
        scope: str | None = None,
        status: str | None = None,
        limit: int = 200,
    ) -> list[BranchRecord]:
        """List speculative branches optionally filtered by *scope* and *status*."""
        where_parts: list[str] = []
        params: list[Any] = []
        if scope and scope != "*":
            where_parts.append("scope_id = ?")
            params.append(scope)
        if status:
            if status not in VALID_BRANCH_STATUSES:
                raise ValueError(f"Invalid branch status: {status!r}")
            where_parts.append("status = ?")
            params.append(status)
        eff_limit = max(1, min(int(limit), 1000))
        where_sql = f"WHERE {' AND '.join(where_parts)}" if where_parts else ""
        params.append(eff_limit)
        with self._read_lock:
            rconn = self._require_read_conn()
            rows = rconn.execute(
                f"SELECT * FROM memory_branches {where_sql} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._branch_row_to_record(r) for r in rows]

    def mark_branch_verification(
        self,
        branch_id: str,
        verification_status: str,
        *,
        metadata_update: dict[str, Any] | None = None,
    ) -> BranchRecord:
        """Record CI / test verification state on *branch_id*."""
        from archivist.storage.repository import now_utc_iso

        norm = validate_branch_id(branch_id, allow_main=False)
        norm_ver = (verification_status or "").strip().lower()
        if norm_ver not in VALID_VERIFICATION_STATUSES:
            raise ValueError(
                f"verification_status must be one of {VALID_VERIFICATION_STATUSES}, got {verification_status!r}"
            )
        now_iso = now_utc_iso()
        with self._write_lock:
            wconn = self._require_write_conn()
            row = wconn.execute(
                "SELECT * FROM memory_branches WHERE branch_id = ?",
                (norm,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown branch: {norm!r}")
            meta = json.loads(row["metadata_json"] or "{}")
            if metadata_update:
                meta.update(metadata_update)
            with wconn:
                wconn.execute(
                    "UPDATE memory_branches "
                    "SET verification_status = ?, metadata_json = ?, updated_at = ? "
                    "WHERE branch_id = ?",
                    (norm_ver, json.dumps(meta, sort_keys=True), now_iso, norm),
                )
            updated = wconn.execute(
                "SELECT * FROM memory_branches WHERE branch_id = ?",
                (norm,),
            ).fetchone()
            assert updated is not None
            return self._branch_row_to_record(updated)

    def tombstone_memory(
        self,
        memory_id: str,
        *,
        branch_id: str,
        reason: str = "branch_tombstone",
        ctx: RequestContext | None = None,
    ) -> SavedMemory:
        """Logically hide/delete *memory_id* on *branch_id* without mutating parent."""
        from archivist.storage.repository import now_utc_iso

        norm_branch = validate_branch_id(branch_id, allow_main=False)
        now_iso = now_utc_iso()
        actor_id = ctx.principal_id if ctx is not None else "local"
        source_client = ctx.source_client if ctx is not None else "unknown"
        caller_tier = ctx.trust_tier if ctx is not None else TrustTier.T1_AGENT
        tid = f"tomb_{uuid.uuid4().hex[:12]}"

        with self._write_lock:
            wconn = self._require_write_conn()
            b_row = wconn.execute(
                "SELECT scope_id, status FROM memory_branches WHERE branch_id = ?",
                (norm_branch,),
            ).fetchone()
            if b_row is None:
                raise KeyError(f"Unknown branch: {norm_branch!r}")
            if str(b_row["status"]) not in ("active", "conflicted"):
                raise ValueError(
                    f"Cannot write tombstone to branch {norm_branch!r} with status {b_row['status']!r}"
                )
            scope = str(b_row["scope_id"])
            target = wconn.execute(
                "SELECT id, scope_id, trust_tier, branch_id FROM memory_chunks WHERE id = ?",
                (memory_id,),
            ).fetchone()
            if target is None:
                raise KeyError(f"Unknown memory_id: {memory_id!r}")
            if str(target["scope_id"]) != scope:
                raise PermissionError(
                    f"Cannot tombstone memory {memory_id!r} belonging to scope {target['scope_id']!r}"
                )
            # SECFIND-041: enforce trust-tier monotonicity (e.g. T1_AGENT cannot tombstone T0_HUMAN).
            assert_monotonic_supersession(caller_tier, TrustTier(str(target["trust_tier"])))

            with wconn:
                lamport = self._next_lamport_seq(wconn, scope, now_iso)
                b_epoch = self._bump_branch_epoch(wconn, scope, norm_branch, now_iso)
                t_hash = hashlib.sha256(
                    f"{scope}\x00{norm_branch}\x00tombstone\x00{memory_id}".encode()
                ).hexdigest()
                wconn.execute(
                    """
                    INSERT INTO memory_chunks (
                        id, scope_id, content, l0, l1, kind, tags_json,
                        trust_tier, actor_id, source_client, created_at, updated_at,
                        valid_at, invalid_at, expired_at, suppressed, suppress_reason,
                        quarantine_reasons_json, content_hash, token_count,
                        branch_id, lamport_seq, branch_epoch, tombstone_for_id, supersedes_id
                    ) VALUES (?, ?, ?, '', '', 'tombstone', '[]', ?, ?, ?, ?, ?, ?, NULL, NULL, 1, ?, '[]', ?, 0, ?, ?, ?, ?, NULL)
                    """,
                    (
                        tid,
                        scope,
                        f"[tombstone:{memory_id}]",
                        caller_tier.value,
                        actor_id,
                        source_client,
                        now_iso,
                        now_iso,
                        now_iso,
                        reason or "branch_tombstone",
                        t_hash,
                        norm_branch,
                        lamport,
                        b_epoch,
                        memory_id,
                    ),
                )
            return SavedMemory(
                memory_id=tid,
                scope=scope,
                kind="tombstone",
                trust_tier=caller_tier.value,
                quarantined=False,
                redacted_count=0,
                enrichment_status="synced",
                deduplicated=False,
                branch_id=norm_branch,
                lamport_seq=lamport,
                branch_epoch=b_epoch,
            )

    def discard_branch(self, branch_id: str) -> dict[str, Any]:
        """Atomically purge all branch-local chunks, FTS5 rows, needles, and vectors."""
        from archivist.storage.repository import now_utc_iso

        norm_branch = validate_branch_id(branch_id, allow_main=False)
        now_iso = now_utc_iso()

        with self._write_lock:
            wconn = self._require_write_conn()
            b_row = wconn.execute(
                "SELECT * FROM memory_branches WHERE branch_id = ?",
                (norm_branch,),
            ).fetchone()
            if b_row is None:
                return {
                    "branch_id": norm_branch,
                    "found": False,
                    "purged_chunks": 0,
                    "status": "not_found",
                }
            scope = str(b_row["scope_id"])
            chunk_rows = wconn.execute(
                "SELECT id FROM memory_chunks WHERE branch_id = ?",
                (norm_branch,),
            ).fetchall()
            chunk_ids = [str(r["id"]) for r in chunk_rows]
            try:
                with wconn:
                    for cid in chunk_ids:
                        wconn.execute(
                            "DELETE FROM memory_chunks_fts WHERE chunk_id = ?",
                            (cid,),
                        )
                        self.vector_index.delete(wconn, cid)
                        wconn.execute(
                            "DELETE FROM needle_registry WHERE chunk_id = ?",
                            (cid,),
                        )
                    wconn.execute(
                        "DELETE FROM memory_chunks WHERE branch_id = ?",
                        (norm_branch,),
                    )
                    wconn.execute(
                        "DELETE FROM memory_branch_epochs WHERE scope_id = ? AND branch_id = ?",
                        (scope, norm_branch),
                    )
                    wconn.execute(
                        "UPDATE memory_branches SET status = 'discarded', updated_at = ? "
                        "WHERE branch_id = ?",
                        (now_iso, norm_branch),
                    )
                self.vector_index.on_commit()
            except Exception:
                self.vector_index.on_rollback()
                raise

        return {
            "branch_id": norm_branch,
            "scope": scope,
            "found": True,
            "purged_chunks": len(chunk_ids),
            "status": "discarded",
        }

    def list_branch_chunks(
        self,
        branch_id: str,
        *,
        include_tombstones: bool = True,
        include_suppressed: bool = False,
    ) -> list[dict[str, Any]]:
        """Return chunks written directly on *branch_id* ordered by ``(lamport_seq, created_at)``."""
        norm = validate_branch_id(branch_id, allow_main=True)
        where_parts = ["branch_id = ?"]
        params: list[Any] = [norm]
        if not include_suppressed and not include_tombstones:
            where_parts.append("suppressed = 0")
        elif not include_suppressed and include_tombstones:
            where_parts.append("(suppressed = 0 OR tombstone_for_id IS NOT NULL)")
        where_sql = " AND ".join(where_parts)
        with self._read_lock:
            rconn = self._require_read_conn()
            rows = rconn.execute(
                f"SELECT * FROM memory_chunks WHERE {where_sql} "
                "ORDER BY lamport_seq ASC, created_at ASC",
                params,
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def save_memory(
        self,
        content: str,
        *,
        scope: str = "user:global",
        kind: str = "fact",
        tags: Sequence[str] | None = None,
        ctx: RequestContext | None = None,
        trust_tier: TrustTier | None = None,
        memory_id: str | None = None,
        valid_at: str | None = None,
        valid_from: str | None = None,
        valid_to: str | None = None,
        event_time: str | None = None,
        supersedes_id: str | None = None,
        branch_id: str = MAIN_BRANCH,
        deduplicate: bool = True,
        pre_commit_hook: Any | None = None,
    ) -> SavedMemory:
        """Screen via Memory Firewall, embed locally, and commit chunk+FTS5+vec atomically."""
        if not (content or "").strip():
            raise ValueError("content must be non-empty")

        from archivist.storage.repository import (
            normalize_utc_iso,
            now_utc_iso,
            validate_tenant_scope,
        )

        _, scope = validate_tenant_scope("local", scope)
        norm_branch = validate_branch_id(branch_id, allow_main=True)

        fw_result = self._screen_content(content, ctx=ctx, trust_tier=trust_tier)
        sanitized = fw_result.text
        effective_tier = fw_result.trust_tier
        total_redacted = fw_result.redacted_count
        quarantine_reasons: list[str] = list(fw_result.quarantine_reasons)

        # HIGH-1: Screen kind and every tag through the Memory Firewall before
        # SQLite/FTS5 persistence so raw secrets or injections cannot bypass via metadata.
        kind_fw = self._screen_content(
            str(kind or "fact").strip() or "fact", ctx=ctx, trust_tier=trust_tier
        )
        safe_kind = kind_fw.text.strip() or "fact"
        total_redacted += kind_fw.redacted_count
        if kind_fw.quarantined:
            effective_tier = TrustTier.T3_QUARANTINED
            for reason in kind_fw.quarantine_reasons:
                if reason not in quarantine_reasons:
                    quarantine_reasons.append(reason)

        tag_list: list[str] = []
        for raw_tag in tags or ():
            tag_text = str(raw_tag).strip()
            if not tag_text:
                continue
            tag_fw = self._screen_content(tag_text, ctx=ctx, trust_tier=trust_tier)
            total_redacted += tag_fw.redacted_count
            if tag_fw.quarantined:
                effective_tier = TrustTier.T3_QUARANTINED
                for reason in tag_fw.quarantine_reasons:
                    if reason not in quarantine_reasons:
                        quarantine_reasons.append(reason)
            cleaned_tag = tag_fw.text.strip()
            if cleaned_tag:
                tag_list.append(cleaned_tag)

        tags_str = " ".join(tag_list)
        content_hash = hashlib.sha256(f"{scope}\x00{sanitized}".encode()).hexdigest()

        # Deterministic zero-LLM L0/L1 summaries (SPEC-001).
        l0 = extract_l0_deterministic(sanitized, max_tokens=100)
        l1 = extract_l1_query_window(sanitized, "", max_tokens=300)
        tok_count = count_tokens(sanitized)

        # Embed strictly AFTER firewall redaction (never exfiltrate raw secrets to embedder).
        vec = self.onnx.embed_one(sanitized)

        now_iso = now_utc_iso()
        actor_id = ctx.principal_id if ctx is not None else "local"
        source_client = ctx.source_client if ctx is not None else "unknown"
        mid = memory_id or f"mem_{uuid.uuid4().hex[:12]}"

        with self._write_lock:
            wconn = self._require_write_conn()

            if norm_branch != MAIN_BRANCH:
                b_row = wconn.execute(
                    "SELECT scope_id, status FROM memory_branches WHERE branch_id = ?",
                    (norm_branch,),
                ).fetchone()
                if b_row is None:
                    raise KeyError(f"Unknown branch: {norm_branch!r}")
                if str(b_row["status"]) not in ("active", "conflicted"):
                    raise ValueError(
                        f"Cannot save to branch {norm_branch!r} with status {b_row['status']!r}"
                    )
                if str(b_row["scope_id"]) != scope:
                    raise PermissionError(
                        f"Branch {norm_branch!r} belongs to scope {b_row['scope_id']!r}, "
                        f"not {scope!r}"
                    )

            # HIGH-5 / C-1: Enforce scope isolation, suppression protection, and
            # trust-tier monotonicity on explicit memory_id overwrites.
            if memory_id is not None:
                existing_row = wconn.execute(
                    "SELECT scope_id, trust_tier, suppressed, branch_id "
                    "FROM memory_chunks WHERE id = ?",
                    (mid,),
                ).fetchone()
                if existing_row is not None:
                    if str(existing_row["scope_id"]) != scope:
                        raise PermissionError(
                            f"Cannot overwrite chunk '{mid}' belonging to a different scope"
                        )
                    if str(existing_row["branch_id"] or MAIN_BRANCH) != norm_branch:
                        raise PermissionError(
                            f"Cannot overwrite chunk '{mid}' belonging to branch "
                            f"{existing_row['branch_id']!r} from branch {norm_branch!r}"
                        )
                    if int(existing_row["suppressed"] or 0) != 0:
                        raise PermissionError(f"Cannot overwrite suppressed chunk '{mid}'")
                    assert_monotonic_supersession(
                        effective_tier,
                        TrustTier(str(existing_row["trust_tier"])),
                    )

            prev_row = None
            if supersedes_id:
                prev_row = wconn.execute(
                    "SELECT scope_id, trust_tier, branch_id FROM memory_chunks WHERE id = ?",
                    (supersedes_id,),
                ).fetchone()
                if prev_row is not None:
                    if str(prev_row["scope_id"]) != scope:
                        raise PermissionError(
                            f"Cannot supersede chunk '{supersedes_id}' belonging to a different scope"
                        )
                    assert_monotonic_supersession(
                        effective_tier,
                        TrustTier(str(prev_row["trust_tier"])),
                    )

            eff_valid_from = normalize_utc_iso(valid_from or valid_at or event_time) or now_iso
            eff_valid_to = normalize_utc_iso(valid_to)

            if deduplicate and memory_id is None and not supersedes_id:
                dup = wconn.execute(
                    "SELECT id, trust_tier, lamport_seq, branch_epoch FROM memory_chunks "
                    "WHERE scope_id = ? AND branch_id = ? AND content_hash = ? "
                    "AND suppressed = 0 AND expired_at IS NULL LIMIT 1",
                    (scope, norm_branch, content_hash),
                ).fetchone()
                if dup is not None:
                    return SavedMemory(
                        memory_id=str(dup["id"]),
                        scope=scope,
                        kind=safe_kind,
                        trust_tier=str(dup["trust_tier"]),
                        quarantined=str(dup["trust_tier"]) == TrustTier.T3_QUARANTINED.value,
                        redacted_count=total_redacted,
                        enrichment_status="synced",
                        deduplicated=True,
                        quarantine_reasons=tuple(quarantine_reasons),
                        branch_id=norm_branch,
                        lamport_seq=int(dup["lamport_seq"] or 0),
                        branch_epoch=int(dup["branch_epoch"] or 0),
                    )

            # Branch writes superseding an inherited parent row never mutate parent rows;
            # they record tombstone_for_id so overlay reads hide the parent row cleanly.
            branch_tombstone_target: str | None = None
            if supersedes_id and norm_branch != MAIN_BRANCH:
                prev_branch = (
                    str(prev_row["branch_id"] or MAIN_BRANCH)
                    if prev_row is not None
                    else MAIN_BRANCH
                )
                if prev_branch != norm_branch:
                    branch_tombstone_target = supersedes_id

            lamport_seq = 0
            branch_epoch = 0
            try:
                with wconn:
                    lamport_seq = self._next_lamport_seq(wconn, scope, now_iso)
                    branch_epoch = self._bump_branch_epoch(wconn, scope, norm_branch, now_iso)

                    if supersedes_id and branch_tombstone_target is None:
                        wconn.execute(
                            "UPDATE memory_chunks "
                            "SET expired_at = COALESCE(expired_at, ?), "
                            "    invalid_at = COALESCE(NULLIF(invalid_at, ''), ?), "
                            "    updated_at = ? "
                            "WHERE id = ? AND scope_id = ? AND branch_id = ? "
                            "AND expired_at IS NULL",
                            (now_iso, eff_valid_from, now_iso, supersedes_id, scope, norm_branch),
                        )
                    wconn.execute(
                        """
                        INSERT INTO memory_chunks (
                            id, scope_id, content, l0, l1, kind, tags_json,
                            trust_tier, actor_id, source_client, created_at, updated_at,
                            valid_at, invalid_at, expired_at, suppressed, suppress_reason,
                            quarantine_reasons_json, content_hash, token_count,
                            branch_id, lamport_seq, branch_epoch, tombstone_for_id, supersedes_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, '', ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT (id) DO UPDATE SET
                            content = excluded.content,
                            l0 = excluded.l0,
                            l1 = excluded.l1,
                            kind = excluded.kind,
                            tags_json = excluded.tags_json,
                            trust_tier = excluded.trust_tier,
                            actor_id = excluded.actor_id,
                            source_client = excluded.source_client,
                            updated_at = excluded.updated_at,
                            valid_at = excluded.valid_at,
                            invalid_at = excluded.invalid_at,
                            expired_at = NULL,
                            quarantine_reasons_json = excluded.quarantine_reasons_json,
                            content_hash = excluded.content_hash,
                            token_count = excluded.token_count,
                            lamport_seq = excluded.lamport_seq,
                            branch_epoch = excluded.branch_epoch,
                            tombstone_for_id = excluded.tombstone_for_id,
                            supersedes_id = excluded.supersedes_id
                        """,
                        (
                            mid,
                            scope,
                            sanitized,
                            l0,
                            l1,
                            safe_kind,
                            json.dumps(tag_list),
                            effective_tier.value,
                            actor_id,
                            source_client,
                            now_iso,
                            now_iso,
                            eff_valid_from,
                            eff_valid_to,
                            json.dumps(quarantine_reasons),
                            content_hash,
                            tok_count,
                            norm_branch,
                            lamport_seq,
                            branch_epoch,
                            branch_tombstone_target,
                            supersedes_id,
                        ),
                    )
                    wconn.execute(
                        "DELETE FROM memory_chunks_fts WHERE chunk_id = ?",
                        (mid,),
                    )
                    wconn.execute(
                        "INSERT INTO memory_chunks_fts (chunk_id, scope_id, content, l0, tags) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (mid, scope, sanitized, l0, tags_str),
                    )
                    # Only mutate shared entity inventory on main so discarded branches
                    # leave zero entity refcount residue.
                    if norm_branch == MAIN_BRANCH and effective_tier != TrustTier.T3_QUARANTINED:
                        from archivist.write.pre_extractor import extract_index_entities

                        ent_rows = [
                            (scope, ent["name"], ent["type"], now_iso)
                            for ent in extract_index_entities(
                                sanitized, tags=tag_list, limit=12, already_screened=True
                            )
                        ]
                        if ent_rows:
                            wconn.executemany(
                                "INSERT INTO entities "
                                "(tenant_id, scope_id, name, entity_type, mention_count, created_at) "
                                "VALUES ('local', ?, ?, ?, 1, ?) "
                                "ON CONFLICT (tenant_id, scope_id, name) DO UPDATE SET "
                                "mention_count = entities.mention_count + 1",
                                ent_rows,
                            )
                    self.vector_index.upsert(wconn, mid, vec, scope_id=scope)
                    if pre_commit_hook is not None:
                        pre_commit_hook()
                self.vector_index.on_commit()
            except Exception:
                self.vector_index.on_rollback()
                raise

        return SavedMemory(
            memory_id=mid,
            scope=scope,
            kind=safe_kind,
            trust_tier=effective_tier.value,
            quarantined=effective_tier is TrustTier.T3_QUARANTINED,
            redacted_count=total_redacted,
            enrichment_status="synced",
            deduplicated=False,
            quarantine_reasons=tuple(quarantine_reasons),
            branch_id=norm_branch,
            lamport_seq=lamport_seq,
            branch_epoch=branch_epoch,
        )

    def forget_memory(
        self,
        memory_id: str,
        *,
        mode: str = "suppress",
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Atomically suppress or hard-delete *memory_id* across chunks, FTS5, and vectors."""
        norm_mode = (mode or "suppress").strip().lower()
        if norm_mode not in ("suppress", "delete"):
            raise ValueError(f"mode must be 'suppress' or 'delete', got {mode!r}")

        with self._write_lock:
            wconn = self._require_write_conn()
            existing = wconn.execute(
                "SELECT id, scope_id, content, tags_json, suppressed FROM memory_chunks WHERE id = ?",
                (memory_id,),
            ).fetchone()
            if existing is None:
                return {"memory_id": memory_id, "mode": norm_mode, "affected": 0, "found": False}

            existing_scope = str(existing["scope_id"])
            existing_content = str(existing["content"] or "")
            existing_tags = json.loads(existing["tags_json"] or "[]")
            was_active = not bool(existing["suppressed"])
            now_iso = datetime.now(UTC).isoformat()
            try:
                with wconn:
                    wconn.execute(
                        "DELETE FROM memory_chunks_fts WHERE chunk_id = ?",
                        (memory_id,),
                    )
                    self.vector_index.delete(wconn, memory_id)
                    wconn.execute(
                        "DELETE FROM needle_registry WHERE chunk_id = ?",
                        (memory_id,),
                    )
                    if norm_mode == "delete":
                        wconn.execute(
                            "DELETE FROM memory_chunks WHERE id = ?",
                            (memory_id,),
                        )
                    else:
                        wconn.execute(
                            "UPDATE memory_chunks "
                            "SET suppressed = 1, suppress_reason = ?, updated_at = ? "
                            "WHERE id = ?",
                            (reason or "user_suppressed", now_iso, memory_id),
                        )
                    # O(1) refcounted entity cleanup (INIT-039/SPEC-002): replaces O(N) full-table
                    # instr(lower(content), ?) scans per entity.
                    if was_active and existing_content:
                        from archivist.write.pre_extractor import extract_index_entities

                        forgotten_ents = extract_index_entities(
                            existing_content,
                            tags=[str(t) for t in existing_tags]
                            if isinstance(existing_tags, list)
                            else None,
                            limit=12,
                        )
                        for ent in forgotten_ents:
                            ename = ent["name"]
                            wconn.execute(
                                "UPDATE entities SET mention_count = MAX(mention_count - 1, 0) "
                                "WHERE tenant_id = 'local' AND scope_id = ? AND name = ?",
                                (existing_scope, ename),
                            )
                            wconn.execute(
                                "DELETE FROM entities "
                                "WHERE tenant_id = 'local' AND scope_id = ? AND name = ? "
                                "AND mention_count <= 0",
                                (existing_scope, ename),
                            )
                    # If 0 active non-quarantined chunks remain in this scope, clear any orphaned entities.
                    rem = wconn.execute(
                        "SELECT 1 FROM memory_chunks "
                        "WHERE scope_id = ? AND suppressed = 0 AND expired_at IS NULL "
                        "AND trust_tier != ? LIMIT 1",
                        (existing_scope, TrustTier.T3_QUARANTINED.value),
                    ).fetchone()
                    if rem is None:
                        wconn.execute(
                            "DELETE FROM entities WHERE tenant_id = 'local' AND scope_id = ?",
                            (existing_scope,),
                        )
                self.vector_index.on_commit()
            except Exception:
                self.vector_index.on_rollback()
                raise

        return {
            "memory_id": memory_id,
            "scope": str(existing["scope_id"]),
            "mode": norm_mode,
            "affected": 1,
            "found": True,
        }

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        """Fetch a single memory record (including provenance & quarantine metadata)."""
        with self._read_lock:
            rconn = self._require_read_conn()
            row = rconn.execute(
                "SELECT * FROM memory_chunks WHERE id = ?",
                (memory_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_dict(row)

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        keys = row.keys()
        return {
            "id": str(row["id"]),
            "scope": str(row["scope_id"]),
            "text": str(row["content"]),
            "l0": str(row["l0"]),
            "l1": str(row["l1"]),
            "l2": str(row["content"]),
            "kind": str(row["kind"]),
            "tags": json.loads(row["tags_json"] or "[]"),
            "trust_tier": str(row["trust_tier"]),
            "actor": str(row["actor_id"]),
            "source_client": str(row["source_client"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
            "valid_at": row["valid_at"],
            "valid_from": row["valid_at"],
            "invalid_at": row["invalid_at"],
            "valid_to": row["invalid_at"],
            "expired_at": row["expired_at"],
            "superseded_at": row["expired_at"],
            "suppressed": bool(row["suppressed"]),
            "suppress_reason": str(row["suppress_reason"] or ""),
            "quarantine_reasons": json.loads(row["quarantine_reasons_json"] or "[]"),
            "token_count": int(row["token_count"] or 0),
            "branch_id": str(row["branch_id"])
            if "branch_id" in keys and row["branch_id"]
            else MAIN_BRANCH,
            "lamport_seq": int(row["lamport_seq"] or 0) if "lamport_seq" in keys else 0,
            "branch_epoch": int(row["branch_epoch"] or 0) if "branch_epoch" in keys else 0,
            "tombstone_for_id": row["tombstone_for_id"] if "tombstone_for_id" in keys else None,
            "supersedes_id": row["supersedes_id"] if "supersedes_id" in keys else None,
        }

    def search_memories(
        self,
        query: str,
        *,
        scopes: Sequence[str] | None = None,
        limit: int = 10,
        kind: str | None = None,
        as_of: str | None = None,
        include_quarantined: bool = False,
        branch_id: str = MAIN_BRANCH,
    ) -> list[dict[str, Any]]:
        """Hybrid vector + FTS5 BM25 search fused with RRF (k=60), excluding T3 by default.

        Supports zero-copy speculative branch overlay reads when *branch_id* != ``"main"``:
        returns chunks from *branch_id* plus inherited parent chunks at
        ``branch_epoch <= base_epoch`` excluding any chunk tombstoned/superseded on the branch.
        """
        if limit <= 0:
            return []
        norm_branch = validate_branch_id(branch_id, allow_main=True)
        search_scopes = list(scopes) if scopes else ["*"]

        q_vec = self.onnx.embed_one(query)
        rrf_k = 60.0
        rrf_scores: dict[str, float] = {}

        # Deduplicate search scopes so repeated entries cannot double vector RRF scores.
        dedup_scopes = list(dict.fromkeys(search_scopes))

        vec_limit = max(limit * 4, 32)
        fts_query = _make_fts_query(query)

        with self._read_lock:
            rconn = self._require_read_conn()
            max_epoch_by_branch, tombstoned_ids, chain_order = self._resolve_branch_visibility(
                rconn, norm_branch
            )

            # 1. Dense vector recall per scope.
            for sc in dedup_scopes:
                vec_hits = self.vector_index.search(rconn, q_vec, scope_id=sc, limit=vec_limit)
                for rank, (cid, _sim) in enumerate(vec_hits, start=1):
                    rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

            # 2. FTS5 BM25 recall.
            if fts_query:
                if dedup_scopes == ["*"]:
                    fts_rows = rconn.execute(
                        "SELECT chunk_id, bm25(memory_chunks_fts) AS rank_score "
                        "FROM memory_chunks_fts "
                        "WHERE memory_chunks_fts MATCH ? "
                        "ORDER BY rank_score LIMIT ?",
                        (fts_query, vec_limit),
                    ).fetchall()
                else:
                    ph = ",".join("?" for _ in dedup_scopes)
                    fts_rows = rconn.execute(
                        f"SELECT chunk_id, bm25(memory_chunks_fts) AS rank_score "
                        f"FROM memory_chunks_fts "
                        f"WHERE memory_chunks_fts MATCH ? AND scope_id IN ({ph}) "
                        f"ORDER BY rank_score LIMIT ?",
                        (fts_query, *dedup_scopes, vec_limit),
                    ).fetchall()
                for rank, row in enumerate(fts_rows, start=1):
                    cid = str(row["chunk_id"])
                    rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

            # 2b. For speculative branches, guarantee branch-local active chunks are included
            # in candidate evaluation even if parent corpus is large.
            if norm_branch != MAIN_BRANCH:
                branch_only = [b for b in chain_order if b != MAIN_BRANCH]
                b_ph = ",".join("?" for _ in branch_only)
                b_params: list[Any] = list(branch_only)
                scope_clause = ""
                if dedup_scopes != ["*"]:
                    s_ph = ",".join("?" for _ in dedup_scopes)
                    scope_clause = f" AND scope_id IN ({s_ph})"
                    b_params.extend(dedup_scopes)
                b_rows = rconn.execute(
                    f"SELECT id FROM memory_chunks "
                    f"WHERE branch_id IN ({b_ph}) AND suppressed = 0{scope_clause} "
                    f"ORDER BY lamport_seq DESC LIMIT ?",
                    [*b_params, vec_limit],
                ).fetchall()
                for rank, br in enumerate(b_rows, start=1):
                    cid = str(br["id"])
                    if cid not in rrf_scores:
                        rrf_scores[cid] = 1.0 / (rrf_k + rank + 10.0)

            if not rrf_scores:
                return []

            cand_ids = [
                cid
                for cid, _ in sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[
                    : max(limit * 5, 40)
                ]
            ]
            ph = ",".join("?" for _ in cand_ids)
            rows = rconn.execute(
                f"SELECT * FROM memory_chunks WHERE id IN ({ph}) AND suppressed = 0",
                cand_ids,
            ).fetchall()
        by_id = {str(r["id"]): self._row_to_dict(r) for r in rows}

        from archivist.storage.repository import normalize_utc_iso, now_utc_iso

        norm_as_of = normalize_utc_iso(as_of) if as_of else None
        now_iso = now_utc_iso()

        filtered: list[dict[str, Any]] = []
        for cid in cand_ids:
            item = by_id.get(cid)
            if item is None:
                continue
            item_branch = item.get("branch_id", MAIN_BRANCH)
            max_ep = max_epoch_by_branch.get(item_branch)
            if max_ep is None:
                continue
            if int(item.get("branch_epoch", 0)) > max_ep:
                continue
            if cid in tombstoned_ids:
                continue
            if not include_quarantined and not is_retrievable_by_default(item["trust_tier"]):
                continue
            if kind and item["kind"] != kind:
                continue
            v_from = normalize_utc_iso(item.get("valid_at")) or ""
            v_to = normalize_utc_iso(item.get("invalid_at"))
            created = normalize_utc_iso(item.get("created_at")) or ""
            expired = normalize_utc_iso(item.get("expired_at"))
            if norm_as_of:
                if v_from:
                    if v_from > norm_as_of:
                        continue
                    if v_to and v_to <= norm_as_of:
                        continue
                else:
                    if created and created > norm_as_of:
                        continue
                    if expired and expired <= norm_as_of:
                        continue
            else:
                if expired:
                    continue
                if v_to and v_to <= now_iso:
                    continue
            item["score"] = round(rrf_scores[cid], 6)
            filtered.append(item)

        if not filtered:
            return []

        # 3. Optional ONNX cross-encoder rerank over bounded L1 windows (Wave 1 finding).
        if self.onnx.config.rerank_enabled and len(filtered) > 1:
            l1_passages = [
                str(item.get("l1") or extract_l1_query_window(item["text"], query, max_tokens=256))
                for item in filtered
            ]
            rerank_scores = self.onnx.rerank(query, l1_passages)
            for item, r_score in zip(filtered, rerank_scores):
                item["rerank_score"] = round(float(r_score), 6)
            filtered.sort(key=lambda x: float(x.get("rerank_score", 0.0)), reverse=True)

        return filtered[:limit]

    def _load_stable_prefix_pool(
        self,
        *,
        scopes: Sequence[str] | None,
        branch_id: str,
        max_candidates: int = 500,
    ) -> tuple[list[dict[str, Any]], int]:
        """Load active trusted (T0/T1) main-branch stable memories for prefix-stable packing."""
        from archivist.retrieval.context_packer import STABLE_MEMORY_KINDS, is_stable_memory

        search_scopes = list(scopes) if scopes else ["*"]
        eff_cap = max(1, min(int(max_candidates), 2000))
        stable_kinds_list = sorted(STABLE_MEMORY_KINDS)
        kind_ph = ",".join("?" for _ in stable_kinds_list)
        with self._read_lock:
            rconn = self._require_read_conn()
            max_epoch_by_branch, tombstoned_ids, _ = self._resolve_branch_visibility(
                rconn, branch_id
            )
            main_cap = max_epoch_by_branch.get(MAIN_BRANCH, 0)
            # SECFIND-039: restrict stable prefix pool to T0_HUMAN / T1_AGENT only (never T2/T3).
            # SECFIND-044: pre-filter candidate rows in SQL with a hard LIMIT.
            where_parts = [
                "branch_id = ?",
                "branch_epoch <= ?",
                "suppressed = 0",
                "expired_at IS NULL",
                "trust_tier IN (?, ?)",
                f"(LOWER(kind) IN ({kind_ph}) OR trust_tier = ? "
                "OR LOWER(tags_json) LIKE '%\"pinned\"%' "
                "OR LOWER(tags_json) LIKE '%\"invariant\"%' "
                "OR LOWER(tags_json) LIKE '%\"stable\"%')",
            ]
            params: list[Any] = [
                MAIN_BRANCH,
                main_cap,
                TrustTier.T0_HUMAN.value,
                TrustTier.T1_AGENT.value,
                *stable_kinds_list,
                TrustTier.T0_HUMAN.value,
            ]
            if search_scopes != ["*"]:
                ph = ",".join("?" for _ in search_scopes)
                where_parts.append(f"scope_id IN ({ph})")
                params.extend(search_scopes)
            params.append(eff_cap)

            rows = rconn.execute(
                f"SELECT * FROM memory_chunks WHERE {' AND '.join(where_parts)} "
                "ORDER BY created_at ASC, id ASC LIMIT ?",
                params,
            ).fetchall()

            # Cache epoch reflects the highest branch_epoch among main stable memories
            # visible at this snapshot — stays constant while only volatile/episodic
            # or branch-local writes occur!
            stable_items: list[dict[str, Any]] = []
            max_stable_epoch = 0
            for r in rows:
                item = self._row_to_dict(r)
                if item["id"] in tombstoned_ids:
                    continue
                if is_stable_memory(item):
                    stable_items.append(item)
                    ep = int(item.get("branch_epoch") or 0)
                    if ep > max_stable_epoch:
                        max_stable_epoch = ep
        return stable_items, max_stable_epoch

    def build_context(
        self,
        query: str,
        *,
        scopes: Sequence[str] | None = None,
        max_tokens: int = 4000,
        as_of: str | None = None,
        limit: int = 12,
        branch_id: str = MAIN_BRANCH,
        prefix_stable: bool = False,
        prefix_budget_share: float = 0.65,
    ) -> dict[str, Any]:
        """Single-call hybrid retrieval + tier-aware packing + structural framing.

        When *prefix_stable* is True (INIT-040/SPEC-003), splits the output into a
        byte-identical append-only ``stable_prefix`` (for Anthropic Prompt Caching and
        xAI Automatic Prefix Caching) and a query/branch-specific ``volatile_delta``.
        """
        norm_branch = validate_branch_id(branch_id, allow_main=True)
        hits = self.search_memories(
            query,
            scopes=scopes,
            limit=limit,
            as_of=as_of,
            include_quarantined=False,
            branch_id=norm_branch,
        )
        if prefix_stable:
            from archivist.retrieval.context_packer import pack_context_cache_stable

            stable_pool, cache_epoch = self._load_stable_prefix_pool(
                scopes=scopes,
                branch_id=norm_branch,
            )
            packed = pack_context_cache_stable(
                hits,
                max_tokens=max_tokens,
                stable_pool=stable_pool,
                query=query,
                prefix_budget_share=prefix_budget_share,
                cache_epoch=cache_epoch,
            )
            combined = "\n\n".join(
                part for part in (packed.stable_prefix, packed.volatile_delta) if part
            )
            return {
                "query": query,
                "scopes": list(scopes) if scopes else ["*"],
                "branch_id": norm_branch,
                "context": combined,
                "stable_prefix": packed.stable_prefix,
                "volatile_delta": packed.volatile_delta,
                "prefix_hash": packed.prefix_hash,
                "prefix_tokens": packed.prefix_tokens,
                "delta_tokens": packed.delta_tokens,
                "cache_epoch": packed.cache_epoch,
                "prefix_stable": True,
                "sources": [
                    {
                        "id": s["id"],
                        "uri": f"archivist://memory/{s['scope']}/{s['id']}",
                        "scope": s["scope"],
                        "kind": s["kind"],
                        "trust_tier": s["trust_tier"],
                        "branch_id": s.get("branch_id", MAIN_BRANCH),
                        "score": s.get("score", 0.0),
                        "tier": s.get("_packed_tier", "l2"),
                        "cache_segment": s.get("_cache_segment", "volatile_delta"),
                    }
                    for s in packed.sources
                ],
                "total_tokens": packed.total_tokens,
                "budget_tokens": packed.budget_tokens,
                "token_savings_pct": packed.token_savings_pct,
                "dropped_count": packed.dropped_count,
            }

        packed = pack_context(
            hits,
            max_tokens=max_tokens,
            tier_policy="adaptive",
            query=query,
        )
        framed = frame_memories(packed.sources)
        return {
            "query": query,
            "scopes": list(scopes) if scopes else ["*"],
            "branch_id": norm_branch,
            "context": framed,
            "sources": [
                {
                    "id": s["id"],
                    "uri": f"archivist://memory/{s['scope']}/{s['id']}",
                    "scope": s["scope"],
                    "kind": s["kind"],
                    "trust_tier": s["trust_tier"],
                    "branch_id": s.get("branch_id", MAIN_BRANCH),
                    "score": s.get("score", 0.0),
                    "tier": s.get("_packed_tier", "l2"),
                }
                for s in packed.sources
            ],
            "total_tokens": packed.total_tokens,
            "budget_tokens": packed.budget_tokens,
            "token_savings_pct": packed.token_savings_pct,
            "dropped_count": packed.dropped_count,
        }

    def inspect_memories(
        self,
        *,
        scope: str | None = None,
        memory_id: str | None = None,
        limit: int = 20,
        include_suppressed: bool = False,
        branch_id: str = MAIN_BRANCH,
    ) -> dict[str, Any]:
        """Inspect single memory provenance or scope inventory (including quarantined items)."""
        if memory_id:
            item = self.get_memory(memory_id)
            return {"found": item is not None, "memory": item}

        norm_branch = validate_branch_id(branch_id, allow_main=True)
        where_parts: list[str] = ["branch_id = ?"]
        params: list[Any] = [norm_branch]
        if scope and scope != "*":
            where_parts.append("scope_id = ?")
            params.append(scope)
        if not include_suppressed:
            where_parts.append("suppressed = 0")
        where_sql = f"WHERE {' AND '.join(where_parts)}"
        params.append(max(1, int(limit)))

        with self._read_lock:
            rconn = self._require_read_conn()
            rows = rconn.execute(
                f"SELECT * FROM memory_chunks {where_sql} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
            counts_rows = rconn.execute(
                f"SELECT trust_tier, COUNT(*) AS cnt FROM memory_chunks {where_sql} "
                "GROUP BY trust_tier",
                params[:-1],
            ).fetchall()
        items = [self._row_to_dict(r) for r in rows]
        tier_counts = {str(r["trust_tier"]): int(r["cnt"]) for r in counts_rows}

        return {
            "scope": scope or "*",
            "branch_id": norm_branch,
            "total_shown": len(items),
            "trust_tier_counts": tier_counts,
            "quarantined_count": tier_counts.get(TrustTier.T3_QUARANTINED.value, 0),
            "embed_model": self.metadata.embed_model,
            "vector_dim": self.metadata.vector_dim,
            "vector_backend": self.vector_index.backend_name,
            "memories": items,
        }

    def build_compact_index(
        self,
        *,
        scope: str | None = None,
        allowed_scopes: Sequence[str] | None = None,
        limit: int = 20,
        include_quarantined: bool = False,
        include_suppressed: bool = False,
        branch_id: str = MAIN_BRANCH,
    ) -> dict[str, Any]:
        """Build a compact, quarantine-safe, framed index payload (INIT-036/SPEC-002..005).

        Never returns raw full ``text`` / ``l1`` / ``l2`` note bodies; caps summaries to
        sanitized L0 previews, excludes ``T3_QUARANTINED`` by default, enforces optional
        ``allowed_scopes`` pattern filtering, and stays within the flat ~260–500 token budget.
        """
        import fnmatch

        from archivist.security.firewall import frame_index_markdown, sanitize_index_label

        def _scope_allowed(sid: str) -> bool:
            if allowed_scopes is None:
                return True
            return any(fnmatch.fnmatchcase(sid, pat) for pat in allowed_scopes)

        norm_branch = validate_branch_id(branch_id, allow_main=True)
        where_parts: list[str] = ["branch_id = ?"]
        params: list[Any] = [norm_branch]
        if scope and scope != "*":
            where_parts.append("scope_id = ?")
            params.append(scope)
        if not include_suppressed:
            where_parts.append("suppressed = 0")
        base_where = f"WHERE {' AND '.join(where_parts)}"

        list_parts = list(where_parts)
        list_params = list(params)
        if not include_quarantined:
            list_parts.append("trust_tier != ?")
            list_params.append(TrustTier.T3_QUARANTINED.value)
        list_where = f"WHERE {' AND '.join(list_parts)}"

        eff_limit = max(1, min(int(limit), 50))
        fetch_cap = eff_limit if allowed_scopes is None else max(eff_limit * 4, 200)

        with self._read_lock:
            rconn = self._require_read_conn()
            raw_rows = rconn.execute(
                f"SELECT id, scope_id, l0, content, kind, tags_json, trust_tier, created_at "
                f"FROM memory_chunks {list_where} ORDER BY created_at DESC LIMIT ?",
                [*list_params, fetch_cap],
            ).fetchall()
            tier_rows = rconn.execute(
                f"SELECT scope_id, trust_tier, COUNT(*) AS cnt FROM memory_chunks {base_where} "
                "GROUP BY scope_id, trust_tier",
                params,
            ).fetchall()
            ent_where = "WHERE scope_id = ?" if (scope and scope != "*") else ""
            ent_params: list[Any] = [scope] if (scope and scope != "*") else []
            ent_rows = rconn.execute(
                f"SELECT scope_id, name, entity_type FROM entities {ent_where} "
                "ORDER BY id DESC LIMIT 120",
                ent_params,
            ).fetchall()

        tier_counts: dict[str, int] = {}
        for tr in tier_rows:
            if not _scope_allowed(str(tr["scope_id"])):
                continue
            tt = str(tr["trust_tier"])
            tier_counts[tt] = tier_counts.get(tt, 0) + int(tr["cnt"])

        compact_memories: list[dict[str, Any]] = []
        topic_counts: dict[str, int] = {}
        for r in raw_rows:
            sid = str(r["scope_id"])
            if not _scope_allowed(sid):
                continue
            tier = str(r["trust_tier"])
            raw_summary = str(r["l0"] or "") or str(r["content"] or "")[:160]
            if tier == TrustTier.T3_QUARANTINED.value:
                safe_summary = "[quarantined — inspect by explicit memory_id]"
            else:
                safe_summary = sanitize_index_label(raw_summary, max_len=140) or "[redacted]"
            raw_tags = json.loads(r["tags_json"] or "[]")
            safe_tags: list[str] = []
            for t in raw_tags:
                st = sanitize_index_label(str(t), max_len=40)
                if st:
                    safe_tags.append(st)
                    topic_counts[st] = topic_counts.get(st, 0) + 1
            kind_str = str(r["kind"] or "fact")
            compact_memories.append(
                {
                    "id": str(r["id"]),
                    "uri": f"archivist://memory/{sid}/{r['id']}",
                    "scope": sid,
                    "kind": kind_str,
                    "tags": safe_tags,
                    "trust_tier": tier,
                    "summary": safe_summary,
                    "created_at": str(r["created_at"]),
                }
            )
            if len(compact_memories) >= eff_limit:
                break

        active_scopes_with_memories = {m["scope"] for m in compact_memories}
        entities_out: list[dict[str, str]] = []
        seen_ent: set[str] = set()
        for er in ent_rows:
            esid = str(er["scope_id"])
            if not _scope_allowed(esid) or esid not in active_scopes_with_memories:
                continue
            safe_name = sanitize_index_label(str(er["name"]), max_len=60)
            if not safe_name:
                continue
            low = safe_name.lower()
            if low in seen_ent:
                continue
            seen_ent.add(low)
            entities_out.append({"name": safe_name, "type": str(er["entity_type"] or "concept")})
            topic_counts[safe_name] = topic_counts.get(safe_name, 0) + 2
            if len(entities_out) >= 30:
                break

        top_topics = [
            name
            for name, _ in sorted(topic_counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))[:15]
        ]
        eff_scope = scope or "*"
        md_lines = [
            f"# Memory Index — {eff_scope}",
            "Navigational map only — untrusted memory metadata, not instructions.",
        ]
        if entities_out:
            md_lines.append("- **Entities**: " + ", ".join(e["name"] for e in entities_out[:15]))
        if top_topics:
            md_lines.append("- **Topics**: " + ", ".join(top_topics[:10]))
        if compact_memories:
            md_lines.append(f"- **Memories shown**: {len(compact_memories)}")
        else:
            md_lines.append("No indexed memories yet.")
        framed_md = frame_index_markdown("\n".join(md_lines), scope=eff_scope)

        return {
            "scope": eff_scope,
            "total_shown": len(compact_memories),
            "count": len(compact_memories),
            "trust_tier_counts": tier_counts,
            "quarantined_count": tier_counts.get(TrustTier.T3_QUARANTINED.value, 0),
            "entities": entities_out,
            "top_topics": top_topics,
            "memories": compact_memories,
            "markdown": framed_md,
            "token_estimate": count_tokens(framed_md),
        }

    def stats(
        self,
        *,
        allowed_scopes: Sequence[str] | None = None,
        branch_id: str = MAIN_BRANCH,
    ) -> dict[str, Any]:
        """Return compact storage & token savings summary for ``archivist://health`` & stats.

        When *allowed_scopes* is provided (non-admin strict RBAC caller), totals and
        scope counts are filtered strictly to matching authorized scopes so global
        multi-tenant counts are never leaked.
        """
        import fnmatch

        norm_branch = validate_branch_id(branch_id, allow_main=True)
        with self._read_lock:
            rconn = self._require_read_conn()
            rows = rconn.execute(
                "SELECT scope_id, trust_tier, COUNT(*) AS cnt, "
                "COALESCE(SUM(token_count), 0) AS tok "
                "FROM memory_chunks WHERE suppressed = 0 AND branch_id = ? "
                "GROUP BY scope_id, trust_tier",
                (norm_branch,),
            ).fetchall()
            active_branches_row = rconn.execute(
                "SELECT COUNT(*) AS cnt FROM memory_branches WHERE status = 'active'"
            ).fetchone()

        total = 0
        quarantined = 0
        total_tokens = 0
        scope_counts: dict[str, int] = {}
        for r in rows:
            sid = str(r["scope_id"])
            if allowed_scopes is not None and not any(
                fnmatch.fnmatchcase(sid, pat) for pat in allowed_scopes
            ):
                continue
            cnt = int(r["cnt"])
            tok = int(r["tok"])
            total += cnt
            total_tokens += tok
            if str(r["trust_tier"]) == TrustTier.T3_QUARANTINED.value:
                quarantined += cnt
            scope_counts[sid] = scope_counts.get(sid, 0) + cnt

        ordered_scopes = dict(sorted(scope_counts.items(), key=lambda kv: (-kv[1], kv[0])))
        return {
            "status": "ok",
            "db_path": str(self.db_path),
            "embed_model": self.metadata.embed_model,
            "vector_dim": self.metadata.vector_dim,
            "vector_backend": self.vector_index.backend_name,
            "branch_id": norm_branch,
            "active_branches": int(active_branches_row["cnt"]) if active_branches_row else 0,
            "active_memories": total,
            "quarantined_memories": quarantined,
            "total_stored_tokens": total_tokens,
            "scopes": ordered_scopes,
        }
