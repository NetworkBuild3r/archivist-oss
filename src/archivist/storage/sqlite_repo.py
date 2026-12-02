"""Native SQLite implementation of :class:`StorageRepository` (INIT-026/SPEC-013).

Uses explicit SQLite parameterized SQL, WAL mode with a dedicated
``query_only=ON`` read connection, single-transaction ``LocalVectorIndex`` +
FTS5 + needle commits, versioned forward migrations (``schema_migrations``),
and ``asyncio.to_thread`` offloading so the asyncio event loop never stalls.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from archivist.security.trust_tiers import (
    TrustTier,
    TrustTierViolationError,
    assert_monotonic_supersession,
)
from archivist.storage.local_vector import (
    LocalVectorIndex,
    create_local_vector_index,
    load_sqlite_vec,
)
from archivist.storage.migrations import apply_sqlite_migrations
from archivist.storage.repository import (
    AuditEventRecord,
    ChunkHit,
    ChunkRecord,
    ConsolidationApplyStats,
    ConsolidationBatchWritePlan,
    EntityRecord,
    FactRecord,
    GraphNeighborhood,
    RelationshipRecord,
    ScopeInventory,
    compute_audit_entry_hash,
    escape_like_pattern,
    extract_storage_needles,
    normalize_utc_iso,
    now_utc_iso,
    validate_read_scopes,
    validate_tenant_scope,
)
from archivist.utils.tokenizer import count_tokens
from archivist.write.tiering import extract_l0_deterministic, extract_l1_query_window

logger = logging.getLogger("archivist.sqlite_repo")

_FTS_SANITIZE_RE = re.compile(r"[^\w\s-]")


def _make_fts_query(query: str) -> str:
    cleaned = _FTS_SANITIZE_RE.sub(" ", query or "").strip()
    tokens = [t for t in cleaned.split() if len(t) >= 2]
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens[:24])


def _extract_needles(text: str) -> list[tuple[str, str]]:
    return extract_storage_needles(text)


def _composite_vector_scope(tenant_id: str, scope_id: str) -> str:
    return f"{tenant_id}\x1f{scope_id}"


def _chunk_from_row(row: sqlite3.Row) -> ChunkRecord:
    raw_tags = row["tags_json"]
    tags: tuple[str, ...] = (
        () if (not raw_tags or raw_tags == "[]") else tuple(json.loads(raw_tags))
    )
    raw_qr = row["quarantine_reasons_json"]
    quarantine_reasons: tuple[str, ...] = (
        () if (not raw_qr or raw_qr == "[]") else tuple(json.loads(raw_qr))
    )
    return ChunkRecord(
        id=str(row["id"]),
        tenant_id=str(row["tenant_id"]),
        scope_id=str(row["scope_id"]),
        content=str(row["content"]),
        l0=str(row["l0"] or ""),
        l1=str(row["l1"] or ""),
        kind=str(row["kind"] or "fact"),
        tags=tags,
        trust_tier=str(row["trust_tier"] or TrustTier.T1_AGENT.value),
        actor_id=str(row["actor_id"] or "local"),
        source_client=str(row["source_client"] or "unknown"),
        event_time=str(row["event_time"] or ""),
        valid_from=str(row["valid_from"] or ""),
        valid_to=str(row["valid_to"]) if row["valid_to"] else None,
        ingested_at=str(row["ingested_at"] or ""),
        superseded_at=str(row["superseded_at"]) if row["superseded_at"] else None,
        supersedes_id=str(row["supersedes_id"] or ""),
        suppressed=bool(row["suppressed"]),
        suppress_reason=str(row["suppress_reason"] or ""),
        quarantine_reasons=quarantine_reasons,
        content_hash=str(row["content_hash"] or ""),
        token_count=int(row["token_count"] or 0),
        updated_at=str(row["updated_at"] or ""),
    )


def _entity_from_row(row: sqlite3.Row) -> EntityRecord:
    return EntityRecord(
        id=int(row["id"]),
        tenant_id=str(row["tenant_id"]),
        scope_id=str(row["scope_id"]),
        name=str(row["name"]),
        entity_type=str(row["entity_type"] or "concept"),
        mention_count=int(row["mention_count"] or 1),
        metadata=json.loads(row["metadata_json"] or "{}"),
        first_seen=str(row["first_seen"] or ""),
        last_seen=str(row["last_seen"] or ""),
    )


def _fact_from_row(row: sqlite3.Row, entity_name: str = "") -> FactRecord:
    return FactRecord(
        id=int(row["id"]),
        tenant_id=str(row["tenant_id"]),
        scope_id=str(row["scope_id"]),
        entity_id=int(row["entity_id"]),
        fact_text=str(row["fact_text"]),
        subject=str(row["subject"] or ""),
        predicate=str(row["predicate"] or ""),
        object=str(row["object"] or ""),
        source_chunk_id=str(row["source_chunk_id"] or ""),
        trust_tier=str(row["trust_tier"] or TrustTier.T1_AGENT.value),
        confidence=float(row["confidence"] if row["confidence"] is not None else 1.0),
        valid_at=str(row["valid_at"]) if row["valid_at"] else None,
        invalid_at=str(row["invalid_at"]) if row["invalid_at"] else None,
        created_at=str(row["created_at"] or ""),
        expired_at=str(row["expired_at"]) if row["expired_at"] else None,
        supersedes_id=int(row["supersedes_id"]) if row["supersedes_id"] is not None else None,
        suppressed=bool(row["suppressed"]),
        entity_name=entity_name or (str(row["entity_name"]) if "entity_name" in row.keys() else ""),
    )


def _rel_from_row(row: sqlite3.Row, hop: int = 0) -> RelationshipRecord:
    keys = set(row.keys())
    return RelationshipRecord(
        id=int(row["id"]),
        tenant_id=str(row["tenant_id"]),
        scope_id=str(row["scope_id"]),
        source_entity_id=int(row["source_entity_id"]),
        target_entity_id=int(row["target_entity_id"]),
        relation_type=str(row["relation_type"]),
        evidence=str(row["evidence"] or ""),
        source_chunk_id=str(row["source_chunk_id"] or ""),
        trust_tier=str(row["trust_tier"] or TrustTier.T1_AGENT.value),
        confidence=float(row["confidence"] if row["confidence"] is not None else 1.0),
        valid_at=str(row["valid_at"]) if row["valid_at"] else None,
        invalid_at=str(row["invalid_at"]) if row["invalid_at"] else None,
        created_at=str(row["created_at"] or ""),
        expired_at=str(row["expired_at"]) if row["expired_at"] else None,
        supersedes_id=int(row["supersedes_id"]) if row["supersedes_id"] is not None else None,
        suppressed=bool(row["suppressed"]),
        source_name=str(row["source_name"]) if "source_name" in keys else "",
        target_name=str(row["target_name"]) if "target_name" in keys else "",
        hop=hop,
    )


def _bitemporal_chunk_sql_clause(
    alias: str,
    *,
    as_of: str | None,
    valid_at: str | None,
) -> tuple[str, list[Any]]:
    """Build explicit SQLite bi-temporal WHERE fragment for ``v3_chunks``."""
    as_of_utc = normalize_utc_iso(as_of)
    valid_at_utc = normalize_utc_iso(valid_at)

    if as_of_utc is None and valid_at_utc is None:
        now_iso = now_utc_iso()
        clause = (
            f"({alias}.superseded_at IS NULL "
            f"AND ({alias}.valid_from = '' OR {alias}.valid_from <= ?) "
            f"AND ({alias}.valid_to IS NULL OR {alias}.valid_to = '' OR {alias}.valid_to > ?))"
        )
        return clause, [now_iso, now_iso]

    if as_of_utc is not None and valid_at_utc is not None:
        # True 2-axis bi-temporal query: transaction time (as_of) AND valid time (valid_at).
        clause = (
            f"({alias}.ingested_at <= ? "
            f"AND ({alias}.superseded_at IS NULL OR {alias}.superseded_at = '' OR {alias}.superseded_at > ?) "
            f"AND ({alias}.valid_from = '' OR {alias}.valid_from <= ?) "
            f"AND ({alias}.valid_to IS NULL OR {alias}.valid_to = '' OR {alias}.valid_to > ?))"
        )
        return clause, [as_of_utc, as_of_utc, valid_at_utc, valid_at_utc]

    target = valid_at_utc or as_of_utc
    assert target is not None
    clause = (
        f"(("
        f"({alias}.valid_from <> '' AND {alias}.valid_from <= ?) "
        f"AND ({alias}.valid_to IS NULL OR {alias}.valid_to = '' OR {alias}.valid_to > ?)"
        f") OR ("
        f"{alias}.valid_from = '' "
        f"AND {alias}.ingested_at <= ? "
        f"AND ({alias}.superseded_at IS NULL OR {alias}.superseded_at = '' OR {alias}.superseded_at > ?)"
        f"))"
    )
    return clause, [target, target, target, target]


def _bitemporal_graph_sql_clause(
    alias: str,
    *,
    as_of: str | None,
    valid_at: str | None,
) -> tuple[str, list[Any]]:
    """Build explicit SQLite bi-temporal WHERE fragment for ``v3_facts`` / ``v3_relationships``."""
    as_of_utc = normalize_utc_iso(as_of)
    valid_at_utc = normalize_utc_iso(valid_at)

    if as_of_utc is None and valid_at_utc is None:
        now_iso = now_utc_iso()
        clause = (
            f"({alias}.expired_at IS NULL "
            f"AND ({alias}.valid_at IS NULL OR {alias}.valid_at = '' OR {alias}.valid_at <= ?) "
            f"AND ({alias}.invalid_at IS NULL OR {alias}.invalid_at = '' OR {alias}.invalid_at > ?))"
        )
        return clause, [now_iso, now_iso]

    if as_of_utc is not None and valid_at_utc is not None:
        clause = (
            f"({alias}.created_at <= ? "
            f"AND ({alias}.expired_at IS NULL OR {alias}.expired_at = '' OR {alias}.expired_at > ?) "
            f"AND ({alias}.valid_at IS NULL OR {alias}.valid_at = '' OR {alias}.valid_at <= ?) "
            f"AND ({alias}.invalid_at IS NULL OR {alias}.invalid_at = '' OR {alias}.invalid_at > ?))"
        )
        return clause, [as_of_utc, as_of_utc, valid_at_utc, valid_at_utc]

    target = valid_at_utc or as_of_utc
    assert target is not None
    clause = (
        f"(("
        f"({alias}.valid_at IS NOT NULL AND {alias}.valid_at <> '' AND {alias}.valid_at <= ?) "
        f"AND ({alias}.invalid_at IS NULL OR {alias}.invalid_at = '' OR {alias}.invalid_at > ?)"
        f") OR ("
        f"({alias}.valid_at IS NULL OR {alias}.valid_at = '') "
        f"AND {alias}.created_at <= ? "
        f"AND ({alias}.expired_at IS NULL OR {alias}.expired_at = '' OR {alias}.expired_at > ?)"
        f"))"
    )
    return clause, [target, target, target, target]


class SqliteRepository:
    """Explicit-dialect SQLite implementation of :class:`StorageRepository`."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        vector_dim: int = 384,
        vector_backend: str = "sqlite-vec",
        quantization: str = "int8",
    ) -> None:
        self.db_path = Path(db_path)
        self.vector_dim = int(vector_dim)
        self._vector_backend = (vector_backend or "sqlite-vec").strip().lower()
        self._quantization = (quantization or "int8").strip().lower()
        self._write_lock = threading.Lock()
        self._read_lock = threading.RLock()
        self._write_conn: sqlite3.Connection | None = None
        self._read_conn: sqlite3.Connection | None = None
        self._write_epoch: int = 0
        self._graph_scopes: set[tuple[str, str]] = set()
        sidecar = (
            self.db_path.with_suffix(".repo.usearch") if self._vector_backend == "usearch" else None
        )
        self.vector_index: LocalVectorIndex = create_local_vector_index(
            dim=self.vector_dim,
            backend=self._vector_backend,
            index_path=sidecar,
            quantization=self._quantization,
        )

    @property
    def write_epoch(self) -> int:
        """Monotonic write generation incremented on every mutation (INIT-039/SPEC-002)."""
        return self._write_epoch

    def has_graph_data_for_scopes(self, tenant_id: str, scopes: Sequence[str]) -> bool:
        """O(1) check whether any requested scope has facts or relationships (INIT-039/SPEC-003)."""
        if not self._graph_scopes:
            return False
        return any((tenant_id, s) in self._graph_scopes for s in scopes)

    def initialize_sync(self) -> list[str]:
        """Open SQLite WAL connections, apply forward migrations, and init vector index."""
        if self._write_conn is not None:
            return []
        parent = self.db_path.parent
        if not parent.exists():
            parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        wconn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        wconn.row_factory = sqlite3.Row
        wconn.execute("PRAGMA journal_mode=WAL")
        wconn.execute("PRAGMA synchronous=NORMAL")
        wconn.execute("PRAGMA busy_timeout=5000")
        wconn.execute("PRAGMA foreign_keys=ON")
        if os.name == "posix" and self.db_path.exists():
            os.chmod(self.db_path, 0o600)

        applied = apply_sqlite_migrations(wconn)
        self.vector_index.init_schema(wconn)
        wconn.commit()
        self._write_conn = wconn

        rconn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        rconn.row_factory = sqlite3.Row
        load_sqlite_vec(rconn)
        rconn.execute("PRAGMA query_only=ON")
        rconn.execute("PRAGMA busy_timeout=5000")
        self._read_conn = rconn
        # Seed O(1) graph-presence tracker from persisted facts/relationships (INIT-039/SPEC-003).
        graph_rows = rconn.execute(
            "SELECT DISTINCT tenant_id, scope_id FROM v3_facts "
            "UNION "
            "SELECT DISTINCT tenant_id, scope_id FROM v3_relationships"
        ).fetchall()
        self._graph_scopes = {(str(r["tenant_id"]), str(r["scope_id"])) for r in graph_rows}
        return applied

    async def initialize(self) -> list[str]:
        """Async non-blocking initialization."""
        return await asyncio.to_thread(self.initialize_sync)

    def close_sync(self) -> None:
        if self._read_conn is not None:
            if hasattr(self.vector_index, "save"):
                try:
                    self.vector_index.save()  # type: ignore[attr-defined]
                except Exception:
                    logger.debug("Failed saving vector sidecar on close", exc_info=True)
            try:
                self._read_conn.close()
            finally:
                self._read_conn = None
        if self._write_conn is not None:
            try:
                self._write_conn.close()
            finally:
                self._write_conn = None

    async def close(self) -> None:
        await asyncio.to_thread(self.close_sync)

    def _wconn(self) -> sqlite3.Connection:
        if self._write_conn is None:
            raise RuntimeError("SqliteRepository not initialized — call initialize() first")
        return self._write_conn

    def _rconn(self) -> sqlite3.Connection:
        if self._read_conn is None:
            raise RuntimeError("SqliteRepository not initialized — call initialize() first")
        return self._read_conn

    # ------------------------------------------------------------------
    # 1. upsert_chunk
    # ------------------------------------------------------------------

    def _upsert_chunk_sync(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        content: str,
        embedding: Sequence[float] | None,
        chunk_id: str | None,
        l0: str,
        l1: str,
        kind: str,
        tags: Sequence[str],
        trust_tier: TrustTier,
        actor_id: str,
        source_client: str,
        event_time: str | None,
        valid_from: str | None,
        valid_to: str | None,
        supersedes_id: str,
        quarantine_reasons: Sequence[str],
        needles: Sequence[tuple[str, str]] | None,
        entities: Sequence[tuple[str, str]] | None = None,
        deduplicate: bool = False,
    ) -> ChunkRecord:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        if not (content or "").strip():
            raise ValueError("content must be non-empty")

        now_iso = now_utc_iso()
        ev_time = normalize_utc_iso(event_time) or now_iso
        v_from = normalize_utc_iso(valid_from) or ev_time
        v_to = normalize_utc_iso(valid_to)
        cid = chunk_id or f"chk_{uuid.uuid4().hex[:12]}"
        l0_val = l0 or extract_l0_deterministic(content, max_tokens=100)
        l1_val = l1 or extract_l1_query_window(content, "", max_tokens=300)
        tag_list = [str(t).strip() for t in tags if str(t).strip()]
        tags_str = " ".join(tag_list)
        content_hash = hashlib.sha256(f"{tid}\x00{sid}\x00{content}".encode()).hexdigest()
        tok_count = count_tokens(content)
        needle_items = list(needles) if needles is not None else _extract_needles(content)
        q_reasons = [str(r) for r in quarantine_reasons]
        v_scope = _composite_vector_scope(tid, sid)

        with self._write_lock:
            wconn = self._wconn()
            existing = wconn.execute(
                "SELECT tenant_id, scope_id, trust_tier, suppressed FROM v3_chunks WHERE id = ?",
                (cid,),
            ).fetchone()
            if existing is not None:
                if (str(existing["tenant_id"]), str(existing["scope_id"])) != (tid, sid):
                    raise PermissionError(
                        f"Chunk id {cid!r} belongs to another tenant/scope and cannot be overwritten"
                    )
                if bool(existing["suppressed"]):
                    raise PermissionError(
                        f"Chunk id {cid!r} is suppressed and cannot be overwritten"
                    )
                assert_monotonic_supersession(trust_tier, TrustTier(str(existing["trust_tier"])))
            elif deduplicate and not supersedes_id:
                dup = wconn.execute(
                    "SELECT * FROM v3_chunks "
                    "WHERE tenant_id = ? AND scope_id = ? AND content_hash = ? "
                    "AND suppressed = 0 AND superseded_at IS NULL "
                    "LIMIT 1",
                    (tid, sid, content_hash),
                ).fetchone()
                if dup is not None:
                    from dataclasses import replace as _dc_replace

                    return _dc_replace(_chunk_from_row(dup), deduplicated=True)

            if supersedes_id:
                prev = wconn.execute(
                    "SELECT tenant_id, scope_id, trust_tier FROM v3_chunks WHERE id = ?",
                    (supersedes_id,),
                ).fetchone()
                if prev is not None:
                    if (str(prev["tenant_id"]), str(prev["scope_id"])) != (tid, sid):
                        raise PermissionError(
                            f"Cannot supersede chunk {supersedes_id!r} from another tenant/scope"
                        )
                    assert_monotonic_supersession(trust_tier, TrustTier(str(prev["trust_tier"])))

            try:
                with wconn:
                    if supersedes_id:
                        wconn.execute(
                            "UPDATE v3_chunks "
                            "SET superseded_at = ?, "
                            "    valid_to = COALESCE(NULLIF(valid_to, ''), ?), "
                            "    updated_at = ? "
                            "WHERE id = ? AND tenant_id = ? AND scope_id = ? AND superseded_at IS NULL",
                            (now_iso, v_from, now_iso, supersedes_id, tid, sid),
                        )

                    wconn.execute(
                        """
                        INSERT INTO v3_chunks (
                            id, tenant_id, scope_id, content, l0, l1, kind, tags_json,
                            trust_tier, actor_id, source_client, event_time, valid_from,
                            valid_to, ingested_at, superseded_at, supersedes_id,
                            suppressed, suppress_reason, quarantine_reasons_json,
                            content_hash, token_count, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, 0, '', ?, ?, ?, ?)
                        ON CONFLICT (id) DO UPDATE SET
                            content = excluded.content,
                            l0 = excluded.l0,
                            l1 = excluded.l1,
                            kind = excluded.kind,
                            tags_json = excluded.tags_json,
                            trust_tier = excluded.trust_tier,
                            actor_id = excluded.actor_id,
                            source_client = excluded.source_client,
                            event_time = excluded.event_time,
                            valid_from = excluded.valid_from,
                            valid_to = excluded.valid_to,
                            superseded_at = NULL,
                            supersedes_id = excluded.supersedes_id,
                            quarantine_reasons_json = excluded.quarantine_reasons_json,
                            content_hash = excluded.content_hash,
                            token_count = excluded.token_count,
                            updated_at = excluded.updated_at
                        """,
                        (
                            cid,
                            tid,
                            sid,
                            content,
                            l0_val,
                            l1_val,
                            kind or "fact",
                            json.dumps(tag_list),
                            trust_tier.value,
                            actor_id,
                            source_client,
                            ev_time,
                            v_from,
                            v_to,
                            now_iso,
                            supersedes_id,
                            json.dumps(q_reasons),
                            content_hash,
                            tok_count,
                            now_iso,
                        ),
                    )
                    wconn.execute("DELETE FROM v3_chunks_fts WHERE chunk_id = ?", (cid,))
                    wconn.execute(
                        "INSERT INTO v3_chunks_fts (chunk_id, tenant_id, scope_id, content, l0, tags) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (cid, tid, sid, content, l0_val, tags_str),
                    )
                    wconn.execute("DELETE FROM v3_needles WHERE chunk_id = ?", (cid,))
                    if needle_items:
                        snippet = content[:500]
                        wconn.executemany(
                            "INSERT INTO v3_needles "
                            "(token, chunk_id, tenant_id, scope_id, needle_type, chunk_text, ingested_at) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?) "
                            "ON CONFLICT (tenant_id, scope_id, token, chunk_id) DO UPDATE SET "
                            "needle_type = excluded.needle_type, chunk_text = excluded.chunk_text",
                            [
                                (tok, cid, tid, sid, ntype, snippet, now_iso)
                                for tok, ntype in needle_items
                            ],
                        )
                    if embedding is not None:
                        self.vector_index.upsert(wconn, cid, embedding, scope_id=v_scope)
                    elif existing is not None:
                        self.vector_index.delete(wconn, cid)

                    # INIT-039/SPEC-002: fold deterministic entity upserts into the same atomic tx.
                    if entities and trust_tier != TrustTier.T3_QUARANTINED:
                        ent_rows = [
                            (
                                tid,
                                sid,
                                ename.strip(),
                                (etype or "concept").strip(),
                                now_iso,
                                now_iso,
                            )
                            for ename, etype in entities
                            if (ename or "").strip()
                        ]
                        if ent_rows:
                            wconn.executemany(
                                """
                                INSERT INTO v3_entities (
                                    tenant_id, scope_id, name, entity_type, mention_count,
                                    metadata_json, first_seen, last_seen
                                ) VALUES (?, ?, ?, ?, 1, '{}', ?, ?)
                                ON CONFLICT (tenant_id, scope_id, name) DO UPDATE SET
                                    mention_count = v3_entities.mention_count + 1,
                                    last_seen = excluded.last_seen
                                """,
                                ent_rows,
                            )

                    row = wconn.execute("SELECT * FROM v3_chunks WHERE id = ?", (cid,)).fetchone()
                self.vector_index.on_commit()
                self._write_epoch += 1
            except Exception:
                self.vector_index.on_rollback()
                raise

        if row is None:
            raise RuntimeError(f"Inserted v3_chunks row {cid!r} not found")
        return _chunk_from_row(row)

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
        return await asyncio.to_thread(
            self._upsert_chunk_sync,
            tenant_id=tenant_id,
            scope_id=scope_id,
            content=content,
            embedding=embedding,
            chunk_id=chunk_id,
            l0=l0,
            l1=l1,
            kind=kind,
            tags=tags,
            trust_tier=trust_tier,
            actor_id=actor_id,
            source_client=source_client,
            event_time=event_time,
            valid_from=valid_from,
            valid_to=valid_to,
            supersedes_id=supersedes_id,
            quarantine_reasons=quarantine_reasons,
            needles=needles,
            entities=entities,
            deduplicate=deduplicate,
        )

    # ------------------------------------------------------------------
    # 2. delete_or_suppress_chunk
    # ------------------------------------------------------------------

    def _delete_or_suppress_chunk_sync(
        self,
        chunk_id: str,
        *,
        tenant_id: str,
        scope_id: str,
        mode: Literal["suppress", "delete"],
        reason: str,
    ) -> bool:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        norm_mode = mode.strip().lower()
        if norm_mode not in ("suppress", "delete"):
            raise ValueError(f"mode must be 'suppress' or 'delete', got {mode!r}")

        now_iso = now_utc_iso()
        with self._write_lock:
            wconn = self._wconn()
            existing = wconn.execute(
                "SELECT id, content, tags_json, suppressed FROM v3_chunks "
                "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                (chunk_id, tid, sid),
            ).fetchone()
            if existing is None:
                return False

            chunk_content = str(existing["content"] or "")
            was_active = not bool(existing["suppressed"])
            try:
                raw_tags = json.loads(str(existing["tags_json"] or "[]"))
                chunk_tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []
            except Exception:
                chunk_tags = []

            try:
                with wconn:
                    # Collect entity IDs referenced by facts/relationships tied to this chunk
                    # before suppressing them so orphaned entities can be cleaned up.
                    fact_eids = [
                        int(r["entity_id"])
                        for r in wconn.execute(
                            "SELECT DISTINCT entity_id FROM v3_facts "
                            "WHERE source_chunk_id = ? AND tenant_id = ? AND scope_id = ?",
                            (chunk_id, tid, sid),
                        ).fetchall()
                    ]
                    rel_rows = wconn.execute(
                        "SELECT source_entity_id, target_entity_id FROM v3_relationships "
                        "WHERE source_chunk_id = ? AND tenant_id = ? AND scope_id = ?",
                        (chunk_id, tid, sid),
                    ).fetchall()
                    linked_eids: set[int] = set(fact_eids)
                    for r in rel_rows:
                        linked_eids.add(int(r["source_entity_id"]))
                        linked_eids.add(int(r["target_entity_id"]))

                    wconn.execute("DELETE FROM v3_chunks_fts WHERE chunk_id = ?", (chunk_id,))
                    wconn.execute("DELETE FROM v3_needles WHERE chunk_id = ?", (chunk_id,))
                    self.vector_index.delete(wconn, chunk_id)
                    if norm_mode == "delete":
                        wconn.execute(
                            "UPDATE v3_facts SET suppressed = 1, expired_at = COALESCE(expired_at, ?) "
                            "WHERE source_chunk_id = ? AND tenant_id = ? AND scope_id = ?",
                            (now_iso, chunk_id, tid, sid),
                        )
                        wconn.execute(
                            "UPDATE v3_relationships SET suppressed = 1, expired_at = COALESCE(expired_at, ?) "
                            "WHERE source_chunk_id = ? AND tenant_id = ? AND scope_id = ?",
                            (now_iso, chunk_id, tid, sid),
                        )
                        wconn.execute(
                            "DELETE FROM v3_chunks WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                            (chunk_id, tid, sid),
                        )
                    else:
                        wconn.execute(
                            "UPDATE v3_chunks SET suppressed = 1, suppress_reason = ?, updated_at = ? "
                            "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                            (reason or "user_suppressed", now_iso, chunk_id, tid, sid),
                        )
                        wconn.execute(
                            "UPDATE v3_facts SET suppressed = 1, expired_at = COALESCE(expired_at, ?) "
                            "WHERE source_chunk_id = ? AND tenant_id = ? AND scope_id = ?",
                            (now_iso, chunk_id, tid, sid),
                        )
                        wconn.execute(
                            "UPDATE v3_relationships SET suppressed = 1, expired_at = COALESCE(expired_at, ?) "
                            "WHERE source_chunk_id = ? AND tenant_id = ? AND scope_id = ?",
                            (now_iso, chunk_id, tid, sid),
                        )

                    # Decrement/prune entities that were created for this forgotten chunk
                    # (both deterministic memory_save entities and fact/rel-linked entities).
                    if was_active and chunk_content:
                        from archivist.write.pre_extractor import extract_index_entities

                        for ent in extract_index_entities(chunk_content, tags=chunk_tags, limit=12):
                            erow = wconn.execute(
                                "SELECT id FROM v3_entities "
                                "WHERE tenant_id = ? AND scope_id = ? AND name = ?",
                                (tid, sid, ent["name"]),
                            ).fetchone()
                            if erow is not None:
                                eid = int(erow["id"])
                                linked_eids.add(eid)
                                wconn.execute(
                                    "UPDATE v3_entities SET mention_count = MAX(mention_count - 1, 0) "
                                    "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                                    (eid, tid, sid),
                                )

                    for eid in linked_eids:
                        wconn.execute(
                            "DELETE FROM v3_entities "
                            "WHERE id = ? AND tenant_id = ? AND scope_id = ? "
                            "AND mention_count <= 0 "
                            "AND NOT EXISTS ("
                            "  SELECT 1 FROM v3_facts f "
                            "  WHERE f.entity_id = v3_entities.id"
                            ") "
                            "AND NOT EXISTS ("
                            "  SELECT 1 FROM v3_relationships r "
                            "  WHERE r.source_entity_id = v3_entities.id "
                            "     OR r.target_entity_id = v3_entities.id"
                            ")",
                            (eid, tid, sid),
                        )

                    # If no active chunks remain in this scope, prune any orphaned entities
                    # that have no referencing facts or relationships (preserving FK integrity
                    # for soft-suppressed rows).
                    rem_row = wconn.execute(
                        "SELECT COUNT(*) AS cnt FROM v3_chunks "
                        "WHERE tenant_id = ? AND scope_id = ? AND suppressed = 0",
                        (tid, sid),
                    ).fetchone()
                    if rem_row is not None and int(rem_row["cnt"]) == 0:
                        wconn.execute(
                            "DELETE FROM v3_entities "
                            "WHERE tenant_id = ? AND scope_id = ? "
                            "AND NOT EXISTS ("
                            "  SELECT 1 FROM v3_facts f "
                            "  WHERE f.entity_id = v3_entities.id"
                            ") "
                            "AND NOT EXISTS ("
                            "  SELECT 1 FROM v3_relationships r "
                            "  WHERE r.source_entity_id = v3_entities.id "
                            "     OR r.target_entity_id = v3_entities.id"
                            ")",
                            (tid, sid),
                        )
                self.vector_index.on_commit()
                self._write_epoch += 1
            except Exception:
                self.vector_index.on_rollback()
                raise
        return True

    async def delete_or_suppress_chunk(
        self,
        chunk_id: str,
        *,
        tenant_id: str,
        scope_id: str,
        mode: Literal["suppress", "delete"] = "suppress",
        reason: str = "",
    ) -> bool:
        return await asyncio.to_thread(
            self._delete_or_suppress_chunk_sync,
            chunk_id,
            tenant_id=tenant_id,
            scope_id=scope_id,
            mode=mode,
            reason=reason,
        )

    # ------------------------------------------------------------------
    # 3. get_chunk
    # ------------------------------------------------------------------

    def _get_chunk_sync(
        self,
        chunk_id: str,
        *,
        tenant_id: str,
        scope_id: str | None,
        include_suppressed: bool,
    ) -> ChunkRecord | None:
        tid = (tenant_id or "").strip()
        if not tid:
            raise ValueError("tenant_id must be a non-empty string")
        sql = "SELECT * FROM v3_chunks WHERE id = ? AND tenant_id = ?"
        params: list[Any] = [chunk_id, tid]
        if scope_id is not None:
            _, sid = validate_tenant_scope(tid, scope_id)
            sql += " AND scope_id = ?"
            params.append(sid)
        if not include_suppressed:
            sql += " AND suppressed = 0"
        with self._read_lock:
            row = self._rconn().execute(sql, params).fetchone()
        return _chunk_from_row(row) if row is not None else None

    async def get_chunk(
        self,
        chunk_id: str,
        *,
        tenant_id: str,
        scope_id: str | None = None,
        include_suppressed: bool = False,
    ) -> ChunkRecord | None:
        return await asyncio.to_thread(
            self._get_chunk_sync,
            chunk_id,
            tenant_id=tenant_id,
            scope_id=scope_id,
            include_suppressed=include_suppressed,
        )

    # ------------------------------------------------------------------
    # 4. search_vector
    # ------------------------------------------------------------------

    def _search_vector_sync(
        self,
        query_vector: Sequence[float],
        *,
        tenant_id: str,
        scopes: Sequence[str],
        limit: int,
        as_of: str | None,
        valid_at: str | None,
        include_quarantined: bool,
        kind: str | None,
    ) -> list[ChunkHit]:
        if limit <= 0:
            return []
        tid, clean_scopes = validate_read_scopes(tenant_id, scopes)
        bt_sql, bt_params = _bitemporal_chunk_sql_clause("c", as_of=as_of, valid_at=valid_at)
        trust_sql = "" if include_quarantined else " AND c.trust_tier <> 'T3_QUARANTINED'"
        kind_sql = " AND c.kind = ?" if kind else ""
        kind_params: list[Any] = [kind] if kind else []
        scope_ph = ",".join("?" for _ in clean_scopes)

        with self._read_lock:
            rconn = self._rconn()
            total_in_scope = int(
                rconn.execute(
                    f"SELECT COUNT(*) FROM v3_chunks c "
                    f"WHERE c.tenant_id = ? AND c.scope_id IN ({scope_ph}) AND c.suppressed = 0",
                    [tid, *clean_scopes],
                ).fetchone()[0]
                or 0
            )
            if total_in_scope == 0:
                return []

            max_fetch = max(total_in_scope, limit)
            fetch_limit = min(max(limit * 4, 32), max_fetch)
            out: list[ChunkHit] = []
            while True:
                raw_scores: dict[str, float] = {}
                saturated = False
                for sid in clean_scopes:
                    v_scope = _composite_vector_scope(tid, sid)
                    hits = self.vector_index.search(
                        rconn, query_vector, scope_id=v_scope, limit=fetch_limit
                    )
                    if len(hits) >= fetch_limit:
                        saturated = True
                    for cid, sim in hits:
                        prev = raw_scores.get(cid)
                        if prev is None or sim > prev:
                            raw_scores[cid] = float(sim)

                if not raw_scores:
                    return []

                ordered_ids = [
                    cid for cid, _ in sorted(raw_scores.items(), key=lambda kv: kv[1], reverse=True)
                ]
                ph = ",".join("?" for _ in ordered_ids)
                rows = rconn.execute(
                    f"SELECT c.* FROM v3_chunks c "
                    f"WHERE c.id IN ({ph}) AND c.tenant_id = ? AND c.scope_id IN ({scope_ph}) "
                    f"AND c.suppressed = 0{trust_sql}{kind_sql} AND {bt_sql}",
                    [*ordered_ids, tid, *clean_scopes, *kind_params, *bt_params],
                ).fetchall()

                by_id = {str(r["id"]): _chunk_from_row(r) for r in rows}
                out = []
                for cid in ordered_ids:
                    chunk = by_id.get(cid)
                    if chunk is None:
                        continue
                    out.append(
                        ChunkHit(chunk=chunk, score=round(raw_scores[cid], 6), channel="vector")
                    )
                    if len(out) >= limit:
                        return out

                if not saturated or fetch_limit >= max_fetch:
                    return out
                fetch_limit = min(fetch_limit * 4, max_fetch)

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
        return await asyncio.to_thread(
            self._search_vector_sync,
            query_vector,
            tenant_id=tenant_id,
            scopes=scopes,
            limit=limit,
            as_of=as_of,
            valid_at=valid_at,
            include_quarantined=include_quarantined,
            kind=kind,
        )

    # ------------------------------------------------------------------
    # 5. search_fts
    # ------------------------------------------------------------------

    def _search_fts_sync(
        self,
        query: str,
        *,
        tenant_id: str,
        scopes: Sequence[str],
        limit: int,
        as_of: str | None,
        valid_at: str | None,
        include_quarantined: bool,
        kind: str | None,
    ) -> list[ChunkHit]:
        if limit <= 0:
            return []
        tid, clean_scopes = validate_read_scopes(tenant_id, scopes)
        fts_q = _make_fts_query(query)
        if not fts_q:
            return []

        scope_ph = ",".join("?" for _ in clean_scopes)
        bt_sql, bt_params = _bitemporal_chunk_sql_clause("c", as_of=as_of, valid_at=valid_at)
        trust_sql = "" if include_quarantined else " AND c.trust_tier <> 'T3_QUARANTINED'"
        kind_sql = " AND c.kind = ?" if kind else ""
        kind_params: list[Any] = [kind] if kind else []
        with self._read_lock:
            rconn = self._rconn()
            rows = rconn.execute(
                f"SELECT c.*, bm25(v3_chunks_fts) AS rank_score "
                f"FROM v3_chunks_fts "
                f"JOIN v3_chunks c ON c.id = v3_chunks_fts.chunk_id "
                f"WHERE v3_chunks_fts MATCH ? "
                f"AND v3_chunks_fts.tenant_id = ? "
                f"AND v3_chunks_fts.scope_id IN ({scope_ph}) "
                f"AND c.tenant_id = ? AND c.scope_id IN ({scope_ph}) "
                f"AND c.suppressed = 0{trust_sql}{kind_sql} AND {bt_sql} "
                f"ORDER BY rank_score LIMIT ?",
                [
                    fts_q,
                    tid,
                    *clean_scopes,
                    tid,
                    *clean_scopes,
                    *kind_params,
                    *bt_params,
                    limit,
                ],
            ).fetchall()

        out: list[ChunkHit] = []
        for r in rows:
            chunk = _chunk_from_row(r)
            bm25_score = max(0.0, -float(r["rank_score"]))
            out.append(ChunkHit(chunk=chunk, score=round(bm25_score, 6), channel="fts"))
        return out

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
        return await asyncio.to_thread(
            self._search_fts_sync,
            query,
            tenant_id=tenant_id,
            scopes=scopes,
            limit=limit,
            as_of=as_of,
            valid_at=valid_at,
            include_quarantined=include_quarantined,
            kind=kind,
        )

    # ------------------------------------------------------------------
    # 6. search_needles
    # ------------------------------------------------------------------

    def _search_needles_sync(
        self,
        tokens: Sequence[str],
        *,
        tenant_id: str,
        scopes: Sequence[str],
        limit: int,
        as_of: str | None,
        valid_at: str | None,
        include_quarantined: bool,
        kind: str | None,
    ) -> list[ChunkHit]:
        if limit <= 0:
            return []
        tid, clean_scopes = validate_read_scopes(tenant_id, scopes)
        clean_tokens = list(dict.fromkeys(str(t).strip() for t in tokens if str(t).strip()))
        if not clean_tokens:
            return []

        tok_ph = ",".join("?" for _ in clean_tokens)
        scope_ph = ",".join("?" for _ in clean_scopes)
        bt_sql, bt_params = _bitemporal_chunk_sql_clause("c", as_of=as_of, valid_at=valid_at)
        trust_sql = "" if include_quarantined else " AND c.trust_tier <> 'T3_QUARANTINED'"
        kind_sql = " AND c.kind = ?" if kind else ""
        kind_params: list[Any] = [kind] if kind else []
        with self._read_lock:
            rconn = self._rconn()
            rows = rconn.execute(
                f"SELECT c.*, COUNT(DISTINCT n.token) AS match_count "
                f"FROM v3_needles n "
                f"JOIN v3_chunks c ON c.id = n.chunk_id "
                f"WHERE n.tenant_id = ? AND n.scope_id IN ({scope_ph}) "
                f"AND n.token IN ({tok_ph}) "
                f"AND c.tenant_id = ? AND c.scope_id IN ({scope_ph}) "
                f"AND c.suppressed = 0{trust_sql}{kind_sql} AND {bt_sql} "
                f"GROUP BY c.id "
                f"ORDER BY match_count DESC, c.ingested_at DESC "
                f"LIMIT ?",
                [
                    tid,
                    *clean_scopes,
                    *clean_tokens,
                    tid,
                    *clean_scopes,
                    *kind_params,
                    *bt_params,
                    limit,
                ],
            ).fetchall()

        out: list[ChunkHit] = []
        denom = float(len(clean_tokens))
        for r in rows:
            chunk = _chunk_from_row(r)
            score = round(float(r["match_count"]) / denom, 6)
            out.append(ChunkHit(chunk=chunk, score=score, channel="needle"))
        return out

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
        return await asyncio.to_thread(
            self._search_needles_sync,
            tokens,
            tenant_id=tenant_id,
            scopes=scopes,
            limit=limit,
            as_of=as_of,
            valid_at=valid_at,
            include_quarantined=include_quarantined,
            kind=kind,
        )

    # ------------------------------------------------------------------
    # 7. upsert_entity
    # ------------------------------------------------------------------

    def _upsert_entity_sync(
        self,
        name: str,
        *,
        tenant_id: str,
        scope_id: str,
        entity_type: str,
        metadata: dict[str, Any] | None,
    ) -> EntityRecord:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("entity name must be non-empty")
        now_iso = now_utc_iso()
        meta_json = json.dumps(metadata or {}, sort_keys=True)

        with self._write_lock:
            wconn = self._wconn()
            with wconn:
                wconn.execute(
                    """
                    INSERT INTO v3_entities (
                        tenant_id, scope_id, name, entity_type, mention_count,
                        metadata_json, first_seen, last_seen
                    ) VALUES (?, ?, ?, ?, 1, ?, ?, ?)
                    ON CONFLICT (tenant_id, scope_id, name) DO UPDATE SET
                        mention_count = v3_entities.mention_count + 1,
                        entity_type = CASE
                            WHEN excluded.entity_type <> 'concept' THEN excluded.entity_type
                            ELSE v3_entities.entity_type
                        END,
                        metadata_json = CASE
                            WHEN excluded.metadata_json <> '{}' THEN excluded.metadata_json
                            ELSE v3_entities.metadata_json
                        END,
                        last_seen = excluded.last_seen
                    """,
                    (tid, sid, clean_name, entity_type or "concept", meta_json, now_iso, now_iso),
                )
                row = wconn.execute(
                    "SELECT * FROM v3_entities WHERE tenant_id = ? AND scope_id = ? AND name = ?",
                    (tid, sid, clean_name),
                ).fetchone()
            self._write_epoch += 1
        if row is None:
            raise RuntimeError(f"Upserted entity {clean_name!r} not found")
        return _entity_from_row(row)

    async def upsert_entity(
        self,
        name: str,
        *,
        tenant_id: str,
        scope_id: str,
        entity_type: str = "concept",
        metadata: dict[str, Any] | None = None,
    ) -> EntityRecord:
        return await asyncio.to_thread(
            self._upsert_entity_sync,
            name,
            tenant_id=tenant_id,
            scope_id=scope_id,
            entity_type=entity_type,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # 8. upsert_fact
    # ------------------------------------------------------------------

    def _upsert_fact_sync(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        entity_id: int,
        fact_text: str,
        subject: str,
        predicate: str,
        object_val: str,
        source_chunk_id: str,
        trust_tier: TrustTier,
        confidence: float,
        valid_at: str | None,
        invalid_at: str | None,
        supersedes_id: int | None,
    ) -> FactRecord:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        if not (fact_text or "").strip():
            raise ValueError("fact_text must be non-empty")
        now_iso = now_utc_iso()
        eff_valid_at = normalize_utc_iso(valid_at) if valid_at is not None else now_iso
        eff_invalid_at = normalize_utc_iso(invalid_at)

        with self._write_lock:
            wconn = self._wconn()
            with wconn:
                # INIT-038/SPEC-004 (SECFIND-023): verify entity_id is owned by (tid, sid)
                # so one tenant/scope cannot attach facts to another tenant's entity.
                owner = wconn.execute(
                    "SELECT 1 FROM v3_entities WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                    (entity_id, tid, sid),
                ).fetchone()
                if owner is None:
                    raise PermissionError(
                        f"entity_id={entity_id} does not belong to ({tid}, {sid})"
                    )

                if supersedes_id is not None:
                    prev = wconn.execute(
                        "SELECT id, trust_tier, invalid_at FROM v3_facts "
                        "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                        (supersedes_id, tid, sid),
                    ).fetchone()
                    if prev is None:
                        raise LookupError(
                            f"supersedes_id={supersedes_id} not found in ({tid}, {sid})"
                        )
                    assert_monotonic_supersession(trust_tier, TrustTier(str(prev["trust_tier"])))
                    wconn.execute(
                        "UPDATE v3_facts "
                        "SET expired_at = COALESCE(expired_at, ?), "
                        "    invalid_at = COALESCE(NULLIF(invalid_at, ''), ?) "
                        "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                        (now_iso, eff_valid_at, supersedes_id, tid, sid),
                    )

                cur = wconn.execute(
                    """
                    INSERT INTO v3_facts (
                        tenant_id, scope_id, entity_id, subject, predicate, object,
                        fact_text, source_chunk_id, trust_tier, confidence,
                        valid_at, invalid_at, created_at, expired_at, supersedes_id, suppressed
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, 0)
                    """,
                    (
                        tid,
                        sid,
                        entity_id,
                        subject,
                        predicate,
                        object_val,
                        fact_text,
                        source_chunk_id,
                        trust_tier.value,
                        float(confidence),
                        eff_valid_at,
                        eff_invalid_at,
                        now_iso,
                        supersedes_id,
                    ),
                )
                fid = int(cur.lastrowid or 0)
                row = wconn.execute(
                    "SELECT f.*, e.name AS entity_name "
                    "FROM v3_facts f "
                    "JOIN v3_entities e ON e.id = f.entity_id "
                    "AND e.tenant_id = f.tenant_id AND e.scope_id = f.scope_id "
                    "WHERE f.id = ? AND f.tenant_id = ? AND f.scope_id = ?",
                    (fid, tid, sid),
                ).fetchone()
            self._graph_scopes.add((tid, sid))
            self._write_epoch += 1
        if row is None:
            raise RuntimeError(f"Inserted fact {fid} not found")
        return _fact_from_row(row)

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
        return await asyncio.to_thread(
            self._upsert_fact_sync,
            tenant_id=tenant_id,
            scope_id=scope_id,
            entity_id=entity_id,
            fact_text=fact_text,
            subject=subject,
            predicate=predicate,
            object_val=object_val,
            source_chunk_id=source_chunk_id,
            trust_tier=trust_tier,
            confidence=confidence,
            valid_at=valid_at,
            invalid_at=invalid_at,
            supersedes_id=supersedes_id,
        )

    # ------------------------------------------------------------------
    # 9. upsert_relationship
    # ------------------------------------------------------------------

    def _upsert_relationship_sync(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        source_entity_id: int,
        target_entity_id: int,
        relation_type: str,
        evidence: str,
        source_chunk_id: str,
        trust_tier: TrustTier,
        confidence: float,
        valid_at: str | None,
        invalid_at: str | None,
        supersedes_id: int | None,
        supersede_existing: bool,
    ) -> RelationshipRecord:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        rel_type = (relation_type or "").strip()
        if not rel_type:
            raise ValueError("relation_type must be non-empty")
        now_iso = now_utc_iso()
        eff_valid_at = normalize_utc_iso(valid_at) if valid_at is not None else now_iso
        eff_invalid_at = normalize_utc_iso(invalid_at)

        with self._write_lock:
            wconn = self._wconn()
            with wconn:
                # INIT-038/SPEC-004 (SECFIND-023): verify both endpoint entities belong
                # to (tid, sid) before inserting/updating a relationship.
                for label, eid in (
                    ("source_entity_id", source_entity_id),
                    ("target_entity_id", target_entity_id),
                ):
                    owner = wconn.execute(
                        "SELECT 1 FROM v3_entities WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                        (eid, tid, sid),
                    ).fetchone()
                    if owner is None:
                        raise PermissionError(f"{label}={eid} does not belong to ({tid}, {sid})")

                target_prev_id = supersedes_id
                existing_active = wconn.execute(
                    "SELECT id, trust_tier FROM v3_relationships "
                    "WHERE tenant_id = ? AND scope_id = ? "
                    "AND source_entity_id = ? AND target_entity_id = ? "
                    "AND relation_type = ? AND expired_at IS NULL AND suppressed = 0",
                    (tid, sid, source_entity_id, target_entity_id, rel_type),
                ).fetchone()

                if target_prev_id is not None:
                    prev = wconn.execute(
                        "SELECT id, trust_tier FROM v3_relationships "
                        "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                        (target_prev_id, tid, sid),
                    ).fetchone()
                    if prev is None:
                        raise LookupError(
                            f"supersedes_id={target_prev_id} not found in ({tid}, {sid})"
                        )
                    assert_monotonic_supersession(trust_tier, TrustTier(str(prev["trust_tier"])))
                    wconn.execute(
                        "UPDATE v3_relationships "
                        "SET expired_at = COALESCE(expired_at, ?), "
                        "    invalid_at = COALESCE(NULLIF(invalid_at, ''), ?) "
                        "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                        (now_iso, eff_valid_at, target_prev_id, tid, sid),
                    )
                    if existing_active is not None and int(existing_active["id"]) != target_prev_id:
                        assert_monotonic_supersession(
                            trust_tier, TrustTier(str(existing_active["trust_tier"]))
                        )
                        wconn.execute(
                            "UPDATE v3_relationships "
                            "SET expired_at = ?, invalid_at = COALESCE(NULLIF(invalid_at, ''), ?) "
                            "WHERE id = ?",
                            (now_iso, eff_valid_at, int(existing_active["id"])),
                        )
                elif existing_active is not None and supersede_existing:
                    assert_monotonic_supersession(
                        trust_tier, TrustTier(str(existing_active["trust_tier"]))
                    )
                    target_prev_id = int(existing_active["id"])
                    wconn.execute(
                        "UPDATE v3_relationships "
                        "SET expired_at = ?, invalid_at = COALESCE(NULLIF(invalid_at, ''), ?) "
                        "WHERE id = ?",
                        (now_iso, eff_valid_at, target_prev_id),
                    )
                elif existing_active is not None:
                    # Reinforce active edge in place (trust-tier monotonic check).
                    assert_monotonic_supersession(
                        trust_tier, TrustTier(str(existing_active["trust_tier"]))
                    )
                    rid = int(existing_active["id"])
                    wconn.execute(
                        "UPDATE v3_relationships "
                        "SET evidence = CASE WHEN ? <> '' THEN ? ELSE evidence END, "
                        "    source_chunk_id = CASE WHEN ? <> '' THEN ? ELSE source_chunk_id END, "
                        "    confidence = MIN(confidence + 0.05, 1.0) "
                        "WHERE id = ?",
                        (evidence, evidence, source_chunk_id, source_chunk_id, rid),
                    )
                    row = wconn.execute(
                        "SELECT r.*, e1.name AS source_name, e2.name AS target_name "
                        "FROM v3_relationships r "
                        "JOIN v3_entities e1 ON e1.id = r.source_entity_id "
                        "AND e1.tenant_id = r.tenant_id AND e1.scope_id = r.scope_id "
                        "JOIN v3_entities e2 ON e2.id = r.target_entity_id "
                        "AND e2.tenant_id = r.tenant_id AND e2.scope_id = r.scope_id "
                        "WHERE r.id = ? AND r.tenant_id = ? AND r.scope_id = ?",
                        (rid, tid, sid),
                    ).fetchone()
                    if row is None:
                        raise RuntimeError(f"Updated relationship {rid} not found")
                    return _rel_from_row(row)

                cur = wconn.execute(
                    """
                    INSERT INTO v3_relationships (
                        tenant_id, scope_id, source_entity_id, target_entity_id,
                        relation_type, evidence, source_chunk_id, trust_tier,
                        confidence, valid_at, invalid_at, created_at, expired_at,
                        supersedes_id, suppressed
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, 0)
                    """,
                    (
                        tid,
                        sid,
                        source_entity_id,
                        target_entity_id,
                        rel_type,
                        evidence,
                        source_chunk_id,
                        trust_tier.value,
                        float(confidence),
                        eff_valid_at,
                        eff_invalid_at,
                        now_iso,
                        target_prev_id,
                    ),
                )
                rid = int(cur.lastrowid or 0)
                row = wconn.execute(
                    "SELECT r.*, e1.name AS source_name, e2.name AS target_name "
                    "FROM v3_relationships r "
                    "JOIN v3_entities e1 ON e1.id = r.source_entity_id "
                    "AND e1.tenant_id = r.tenant_id AND e1.scope_id = r.scope_id "
                    "JOIN v3_entities e2 ON e2.id = r.target_entity_id "
                    "AND e2.tenant_id = r.tenant_id AND e2.scope_id = r.scope_id "
                    "WHERE r.id = ? AND r.tenant_id = ? AND r.scope_id = ?",
                    (rid, tid, sid),
                ).fetchone()
            self._graph_scopes.add((tid, sid))
            self._write_epoch += 1
        if row is None:
            raise RuntimeError(f"Inserted relationship {rid} not found")
        return _rel_from_row(row)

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
        return await asyncio.to_thread(
            self._upsert_relationship_sync,
            tenant_id=tenant_id,
            scope_id=scope_id,
            source_entity_id=source_entity_id,
            target_entity_id=target_entity_id,
            relation_type=relation_type,
            evidence=evidence,
            source_chunk_id=source_chunk_id,
            trust_tier=trust_tier,
            confidence=confidence,
            valid_at=valid_at,
            invalid_at=invalid_at,
            supersedes_id=supersedes_id,
            supersede_existing=supersede_existing,
        )

    # ------------------------------------------------------------------
    # 10. query_graph_neighborhood
    # ------------------------------------------------------------------

    def _query_graph_neighborhood_sync(
        self,
        *,
        tenant_id: str,
        scopes: Sequence[str],
        seed_entity_ids: Sequence[int],
        seed_terms: Sequence[str],
        seed_chunk_ids: Sequence[str],
        max_hops: int,
        limit: int,
        as_of: str | None,
        valid_at: str | None,
        include_quarantined: bool,
    ) -> GraphNeighborhood:
        tid, clean_scopes = validate_read_scopes(tenant_id, scopes)
        scope_ph = ",".join("?" for _ in clean_scopes)
        seed_eids: set[int] = {int(e) for e in seed_entity_ids}

        with self._read_lock:
            rconn = self._rconn()

            # Resolve term seeds against scoped entities (wildcards escaped).
            clean_terms = [t.strip() for t in seed_terms if t and len(t.strip()) >= 2][:16]
            for term in clean_terms:
                escaped = escape_like_pattern(term)
                rows = rconn.execute(
                    f"SELECT id FROM v3_entities "
                    f"WHERE tenant_id = ? AND scope_id IN ({scope_ph}) "
                    f"AND name LIKE ? ESCAPE '\\' COLLATE NOCASE "
                    f"ORDER BY mention_count DESC LIMIT 5",
                    [tid, *clean_scopes, f"%{escaped}%"],
                ).fetchall()
                for r in rows:
                    seed_eids.add(int(r["id"]))

            # Hit-seeded expansion from retrieved chunk IDs (facts + relationships).
            seed_trust_sql = "" if include_quarantined else " AND trust_tier <> 'T3_QUARANTINED'"
            clean_cids = [c.strip() for c in seed_chunk_ids if c and c.strip()][:24]
            if clean_cids:
                c_ph = ",".join("?" for _ in clean_cids)
                f_rows = rconn.execute(
                    f"SELECT DISTINCT entity_id FROM v3_facts "
                    f"WHERE tenant_id = ? AND scope_id IN ({scope_ph}) "
                    f"AND source_chunk_id IN ({c_ph}) AND suppressed = 0{seed_trust_sql}",
                    [tid, *clean_scopes, *clean_cids],
                ).fetchall()
                for r in f_rows:
                    seed_eids.add(int(r["entity_id"]))
                r_rows = rconn.execute(
                    f"SELECT source_entity_id, target_entity_id FROM v3_relationships "
                    f"WHERE tenant_id = ? AND scope_id IN ({scope_ph}) "
                    f"AND source_chunk_id IN ({c_ph}) AND suppressed = 0{seed_trust_sql}",
                    [tid, *clean_scopes, *clean_cids],
                ).fetchall()
                for r in r_rows:
                    seed_eids.add(int(r["source_entity_id"]))
                    seed_eids.add(int(r["target_entity_id"]))

            if not seed_eids:
                return GraphNeighborhood(entities=[], facts=[], relationships=[])

            visited_eids: set[int] = set()
            frontier: list[int] = sorted(seed_eids)
            facts_by_id: dict[int, FactRecord] = {}
            rels_by_id: dict[int, RelationshipRecord] = {}
            fact_bt_sql, fact_bt_params = _bitemporal_graph_sql_clause(
                "f", as_of=as_of, valid_at=valid_at
            )
            rel_bt_sql, rel_bt_params = _bitemporal_graph_sql_clause(
                "r", as_of=as_of, valid_at=valid_at
            )
            trust_fact_sql = "" if include_quarantined else " AND f.trust_tier <> 'T3_QUARANTINED'"
            trust_rel_sql = "" if include_quarantined else " AND r.trust_tier <> 'T3_QUARANTINED'"

            hops = max(1, min(int(max_hops), 3))
            for hop in range(hops):
                unvisited = [eid for eid in frontier if eid not in visited_eids]
                if not unvisited:
                    break
                visited_eids.update(unvisited)
                e_ph = ",".join("?" for _ in unvisited)

                f_rows = rconn.execute(
                    f"SELECT f.*, e.name AS entity_name "
                    f"FROM v3_facts f JOIN v3_entities e ON e.id = f.entity_id "
                    f"WHERE f.tenant_id = ? AND f.scope_id IN ({scope_ph}) "
                    f"AND f.entity_id IN ({e_ph}) AND f.suppressed = 0 "
                    f"AND {fact_bt_sql}{trust_fact_sql} "
                    f"ORDER BY f.confidence DESC, f.created_at DESC LIMIT ?",
                    [tid, *clean_scopes, *unvisited, *fact_bt_params, limit],
                ).fetchall()
                for fr in f_rows:
                    fid = int(fr["id"])
                    if fid not in facts_by_id:
                        facts_by_id[fid] = _fact_from_row(fr)

                r_rows = rconn.execute(
                    f"SELECT r.*, e1.name AS source_name, e2.name AS target_name "
                    f"FROM v3_relationships r "
                    f"JOIN v3_entities e1 ON e1.id = r.source_entity_id "
                    f"JOIN v3_entities e2 ON e2.id = r.target_entity_id "
                    f"WHERE r.tenant_id = ? AND r.scope_id IN ({scope_ph}) "
                    f"AND (r.source_entity_id IN ({e_ph}) OR r.target_entity_id IN ({e_ph})) "
                    f"AND r.suppressed = 0 "
                    f"AND {rel_bt_sql}{trust_rel_sql} "
                    f"ORDER BY r.confidence DESC, r.created_at DESC LIMIT ?",
                    [tid, *clean_scopes, *unvisited, *unvisited, *rel_bt_params, limit],
                ).fetchall()
                next_frontier: set[int] = set()
                for rr in r_rows:
                    rid = int(rr["id"])
                    if rid not in rels_by_id:
                        rels_by_id[rid] = _rel_from_row(rr, hop=hop)
                    src_id = int(rr["source_entity_id"])
                    tgt_id = int(rr["target_entity_id"])
                    if src_id not in visited_eids:
                        next_frontier.add(src_id)
                    if tgt_id not in visited_eids:
                        next_frontier.add(tgt_id)

                frontier = sorted(next_frontier)
                if len(facts_by_id) + len(rels_by_id) >= limit * 2:
                    break

            all_eids = sorted(visited_eids)
            e_ph = ",".join("?" for _ in all_eids)
            ent_rows = rconn.execute(
                f"SELECT * FROM v3_entities "
                f"WHERE tenant_id = ? AND scope_id IN ({scope_ph}) AND id IN ({e_ph}) "
                f"ORDER BY mention_count DESC",
                [tid, *clean_scopes, *all_eids],
            ).fetchall()

        return GraphNeighborhood(
            entities=[_entity_from_row(r) for r in ent_rows],
            facts=list(facts_by_id.values())[:limit],
            relationships=list(rels_by_id.values())[:limit],
        )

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
        return await asyncio.to_thread(
            self._query_graph_neighborhood_sync,
            tenant_id=tenant_id,
            scopes=scopes,
            seed_entity_ids=seed_entity_ids,
            seed_terms=seed_terms,
            seed_chunk_ids=seed_chunk_ids,
            max_hops=max_hops,
            limit=limit,
            as_of=as_of,
            valid_at=valid_at,
            include_quarantined=include_quarantined,
        )

    def _recall_hybrid_sync(
        self,
        *,
        query: str,
        query_vector: Sequence[float] | None,
        needles: Sequence[str],
        tenant_id: str,
        scopes: Sequence[str],
        recall_limit: int,
        as_of: str | None,
        valid_at: str | None,
        include_quarantined: bool,
        kind: str | None,
        enable_graph: bool,
        seed_terms: Sequence[str],
        graph_max_hops: int,
        graph_limit: int,
        run_graph_inline: bool,
    ) -> tuple[list[ChunkHit], list[ChunkHit], list[ChunkHit], GraphNeighborhood]:
        """Execute vector + FTS + needle + conditional graph inside ONE lock (INIT-039/SPEC-003)."""
        with self._read_lock:
            vec_hits = (
                self._search_vector_sync(
                    query_vector,
                    tenant_id=tenant_id,
                    scopes=scopes,
                    limit=recall_limit,
                    as_of=as_of,
                    valid_at=valid_at,
                    include_quarantined=include_quarantined,
                    kind=kind,
                )
                if query_vector
                else []
            )
            fts_hits = self._search_fts_sync(
                query,
                tenant_id=tenant_id,
                scopes=scopes,
                limit=recall_limit,
                as_of=as_of,
                valid_at=valid_at,
                include_quarantined=include_quarantined,
                kind=kind,
            )
            needle_hits = (
                self._search_needles_sync(
                    needles,
                    tenant_id=tenant_id,
                    scopes=scopes,
                    limit=recall_limit,
                    as_of=as_of,
                    valid_at=valid_at,
                    include_quarantined=include_quarantined,
                    kind=kind,
                )
                if needles
                else []
            )
            neighborhood = GraphNeighborhood(entities=[], facts=[], relationships=[])
            if (
                run_graph_inline
                and enable_graph
                and self.has_graph_data_for_scopes(tenant_id, scopes)
            ):
                seed_chunk_ids: list[str] = []
                seen_seed: set[str] = set()
                for hit_list in (needle_hits, vec_hits, fts_hits):
                    for hit in hit_list[:8]:
                        if hit.chunk.id not in seen_seed:
                            seen_seed.add(hit.chunk.id)
                            seed_chunk_ids.append(hit.chunk.id)
                if seed_chunk_ids or seed_terms:
                    neighborhood = self._query_graph_neighborhood_sync(
                        tenant_id=tenant_id,
                        scopes=scopes,
                        seed_entity_ids=(),
                        seed_terms=seed_terms,
                        seed_chunk_ids=seed_chunk_ids,
                        max_hops=graph_max_hops,
                        limit=graph_limit,
                        as_of=as_of,
                        valid_at=valid_at,
                        include_quarantined=include_quarantined,
                    )
        return vec_hits, fts_hits, needle_hits, neighborhood

    async def recall_hybrid(
        self,
        *,
        query: str,
        query_vector: Sequence[float] | None,
        needles: Sequence[str],
        tenant_id: str,
        scopes: Sequence[str],
        recall_limit: int,
        as_of: str | None = None,
        valid_at: str | None = None,
        include_quarantined: bool = False,
        kind: str | None = None,
        enable_graph: bool = True,
        seed_terms: Sequence[str] = (),
        graph_max_hops: int = 2,
        graph_limit: int = 24,
        run_graph_inline: bool = True,
    ) -> tuple[list[ChunkHit], list[ChunkHit], list[ChunkHit], GraphNeighborhood]:
        """Single-thread-hop, single-lock fused hybrid recall for SQLite (INIT-039/SPEC-003)."""
        return await asyncio.to_thread(
            self._recall_hybrid_sync,
            query=query,
            query_vector=query_vector,
            needles=needles,
            tenant_id=tenant_id,
            scopes=scopes,
            recall_limit=recall_limit,
            as_of=as_of,
            valid_at=valid_at,
            include_quarantined=include_quarantined,
            kind=kind,
            enable_graph=enable_graph,
            seed_terms=seed_terms,
            graph_max_hops=graph_max_hops,
            graph_limit=graph_limit,
            run_graph_inline=run_graph_inline,
        )

    # ------------------------------------------------------------------
    # 11. list_scope_inventory
    # ------------------------------------------------------------------

    def _list_scope_inventory_sync(
        self,
        *,
        tenant_id: str,
        scope_id: str | None,
        limit: int,
        include_suppressed: bool,
        include_quarantined: bool = False,
    ) -> ScopeInventory:
        tid = (tenant_id or "").strip()
        if not tid:
            raise ValueError("tenant_id must be a non-empty string")
        where_parts = ["tenant_id = ?"]
        params: list[Any] = [tid]
        effective_scope = "*"
        if scope_id is not None:
            _, sid = validate_tenant_scope(tid, scope_id)
            where_parts.append("scope_id = ?")
            params.append(sid)
            effective_scope = sid
        base_where = " AND ".join(where_parts)
        list_where = base_where + ("" if include_suppressed else " AND suppressed = 0")
        chunk_where = list_where + (
            "" if include_quarantined else " AND trust_tier != 'T3_QUARANTINED'"
        )

        with self._read_lock:
            rconn = self._rconn()
            total_chunks = int(
                rconn.execute(
                    f"SELECT COUNT(*) FROM v3_chunks WHERE {base_where}", params
                ).fetchone()[0]
            )
            active_chunks = int(
                rconn.execute(
                    f"SELECT COUNT(*) FROM v3_chunks WHERE {base_where} "
                    "AND suppressed = 0 AND superseded_at IS NULL",
                    params,
                ).fetchone()[0]
            )
            quarantined_chunks = int(
                rconn.execute(
                    f"SELECT COUNT(*) FROM v3_chunks WHERE {base_where} "
                    "AND suppressed = 0 AND trust_tier = 'T3_QUARANTINED'",
                    params,
                ).fetchone()[0]
            )
            suppressed_chunks = int(
                rconn.execute(
                    f"SELECT COUNT(*) FROM v3_chunks WHERE {base_where} AND suppressed = 1",
                    params,
                ).fetchone()[0]
            )
            entity_count = int(
                rconn.execute(
                    f"SELECT COUNT(*) FROM v3_entities WHERE {base_where}", params
                ).fetchone()[0]
            )
            active_facts = int(
                rconn.execute(
                    f"SELECT COUNT(*) FROM v3_facts WHERE {base_where} "
                    "AND suppressed = 0 AND expired_at IS NULL",
                    params,
                ).fetchone()[0]
            )
            active_rels = int(
                rconn.execute(
                    f"SELECT COUNT(*) FROM v3_relationships WHERE {base_where} "
                    "AND suppressed = 0 AND expired_at IS NULL",
                    params,
                ).fetchone()[0]
            )
            tier_rows = rconn.execute(
                f"SELECT trust_tier, COUNT(*) AS cnt FROM v3_chunks WHERE {list_where} "
                "GROUP BY trust_tier",
                params,
            ).fetchall()
            chunk_rows = rconn.execute(
                f"SELECT * FROM v3_chunks WHERE {chunk_where} ORDER BY ingested_at DESC LIMIT ?",
                [*params, max(1, int(limit))],
            ).fetchall()

        return ScopeInventory(
            tenant_id=tid,
            scope_id=effective_scope,
            total_chunks=total_chunks,
            active_chunks=active_chunks,
            quarantined_chunks=quarantined_chunks,
            suppressed_chunks=suppressed_chunks,
            entity_count=entity_count,
            active_fact_count=active_facts,
            active_relationship_count=active_rels,
            trust_tier_counts={str(r["trust_tier"]): int(r["cnt"]) for r in tier_rows},
            chunks=[_chunk_from_row(r) for r in chunk_rows],
        )

    async def list_scope_inventory(
        self,
        *,
        tenant_id: str,
        scope_id: str | None = None,
        limit: int = 50,
        include_suppressed: bool = False,
        include_quarantined: bool = False,
    ) -> ScopeInventory:
        return await asyncio.to_thread(
            self._list_scope_inventory_sync,
            tenant_id=tenant_id,
            scope_id=scope_id,
            limit=limit,
            include_suppressed=include_suppressed,
            include_quarantined=include_quarantined,
        )

    # ------------------------------------------------------------------
    # 12. record_audit_event
    # ------------------------------------------------------------------

    def _record_audit_event_sync(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        actor_id: str,
        action: str,
        target_id: str,
        payload: dict[str, Any] | None,
    ) -> AuditEventRecord:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        eid = f"aud_{uuid.uuid4().hex[:16]}"
        now_iso = now_utc_iso()
        payload_dict = dict(payload or {})
        payload_json = json.dumps(payload_dict, sort_keys=True, separators=(",", ":"))

        with self._write_lock:
            wconn = self._wconn()
            with wconn:
                prev_row = wconn.execute(
                    "SELECT entry_hash FROM v3_audit_events "
                    "WHERE tenant_id = ? AND scope_id = ? "
                    "ORDER BY rowid DESC LIMIT 1",
                    (tid, sid),
                ).fetchone()
                prev_hash = str(prev_row["entry_hash"]) if prev_row is not None else ""
                entry_hash = compute_audit_entry_hash(
                    prev_hash=prev_hash,
                    event_id=eid,
                    tenant_id=tid,
                    scope_id=sid,
                    actor_id=actor_id,
                    action=action,
                    target_id=target_id,
                    payload_json=payload_json,
                    created_at=now_iso,
                )
                wconn.execute(
                    """
                    INSERT INTO v3_audit_events (
                        id, tenant_id, scope_id, actor_id, action, target_id,
                        payload_json, prev_hash, entry_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        eid,
                        tid,
                        sid,
                        actor_id,
                        action,
                        target_id,
                        payload_json,
                        prev_hash,
                        entry_hash,
                        now_iso,
                    ),
                )

        return AuditEventRecord(
            id=eid,
            tenant_id=tid,
            scope_id=sid,
            actor_id=actor_id,
            action=action,
            target_id=target_id,
            payload=payload_dict,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            created_at=now_iso,
        )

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
        return await asyncio.to_thread(
            self._record_audit_event_sync,
            tenant_id=tenant_id,
            scope_id=scope_id,
            actor_id=actor_id,
            action=action,
            target_id=target_id,
            payload=payload,
        )

    # ------------------------------------------------------------------
    # Consolidation queue & budget helpers (SPEC-014)
    # ------------------------------------------------------------------

    def _enqueue_consolidation_sync(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        session_id: str,
        chunk_id: str,
    ) -> str:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        qid = f"cq_{uuid.uuid4().hex[:12]}"
        now_iso = now_utc_iso()
        with self._write_lock:
            wconn = self._wconn()
            with wconn:
                wconn.execute(
                    """
                    INSERT INTO v3_consolidation_queue (
                        id, tenant_id, scope_id, session_id, chunk_id, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, 'pending', ?)
                    """,
                    (qid, tid, sid, session_id, chunk_id, now_iso),
                )
        return qid

    async def enqueue_consolidation(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        session_id: str,
        chunk_id: str,
    ) -> str:
        return await asyncio.to_thread(
            self._enqueue_consolidation_sync,
            tenant_id=tenant_id,
            scope_id=scope_id,
            session_id=session_id,
            chunk_id=chunk_id,
        )

    def _claim_consolidation_batch_sync(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        session_id: str | None,
        worker_id: str,
        limit: int,
        claim_ttl_seconds: int,
        max_retries: int,
        debounce_seconds: float,
    ) -> list[tuple[str, str, ChunkRecord]]:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        now = datetime.now(UTC)
        now_iso = normalize_utc_iso(now)
        assert now_iso is not None
        stale_cutoff = normalize_utc_iso(now - timedelta(seconds=claim_ttl_seconds))
        assert stale_cutoff is not None
        eff_max_retries = max(1, int(max_retries))
        debounce_cutoff = (
            normalize_utc_iso(now - timedelta(seconds=float(debounce_seconds)))
            if debounce_seconds > 0.0
            else None
        )

        with self._write_lock:
            wconn = self._wconn()
            with wconn:
                # Reclaim stale crashed claims strictly within (tenant_id, scope_id[, session_id])
                # and increment retry_count so poison-pill rows cap cleanly at 'failed'.
                reclaim_sql = (
                    "UPDATE v3_consolidation_queue "
                    "SET retry_count = retry_count + 1, "
                    "    status = CASE WHEN retry_count + 1 >= ? THEN 'failed' ELSE 'pending' END, "
                    "    error = CASE WHEN retry_count + 1 >= ? THEN 'claim_lease_expired_max_retries' ELSE error END, "
                    "    claimed_by = '', "
                    "    claimed_at = NULL "
                    "WHERE tenant_id = ? AND scope_id = ? "
                    "AND status = 'claimed' AND claimed_at < ?"
                )
                reclaim_params: list[Any] = [
                    eff_max_retries,
                    eff_max_retries,
                    tid,
                    sid,
                    stale_cutoff,
                ]
                if session_id:
                    reclaim_sql += " AND session_id = ?"
                    reclaim_params.append(session_id)
                wconn.execute(reclaim_sql, reclaim_params)

                debounce_sql = " AND created_at <= ?" if debounce_cutoff is not None else ""
                debounce_params: list[Any] = (
                    [debounce_cutoff] if debounce_cutoff is not None else []
                )

                target_session = session_id
                if not target_session:
                    s_row = wconn.execute(
                        "SELECT session_id FROM v3_consolidation_queue "
                        f"WHERE tenant_id = ? AND scope_id = ? AND status = 'pending'{debounce_sql} "
                        "ORDER BY created_at ASC LIMIT 1",
                        [tid, sid, *debounce_params],
                    ).fetchone()
                    if s_row is None:
                        return []
                    target_session = str(s_row["session_id"])

                q_rows = wconn.execute(
                    "SELECT id, chunk_id, session_id FROM v3_consolidation_queue "
                    f"WHERE tenant_id = ? AND scope_id = ? AND session_id = ? AND status = 'pending'{debounce_sql} "
                    "ORDER BY created_at ASC LIMIT ?",
                    [tid, sid, target_session, *debounce_params, max(1, int(limit))],
                ).fetchall()
                if not q_rows:
                    return []

                q_ids = [str(r["id"]) for r in q_rows]
                q_ph = ",".join("?" for _ in q_ids)
                wconn.execute(
                    f"UPDATE v3_consolidation_queue "
                    f"SET status = 'claimed', claimed_by = ?, claimed_at = ? "
                    f"WHERE id IN ({q_ph}) AND tenant_id = ? AND scope_id = ? AND status = 'pending'",
                    [worker_id, now_iso, *q_ids, tid, sid],
                )
                chunk_ids = [str(r["chunk_id"]) for r in q_rows]
                c_ph = ",".join("?" for _ in chunk_ids)
                c_rows = wconn.execute(
                    f"SELECT * FROM v3_chunks WHERE id IN ({c_ph}) AND tenant_id = ? AND scope_id = ?",
                    [*chunk_ids, tid, sid],
                ).fetchall()
                by_cid = {str(r["id"]): _chunk_from_row(r) for r in c_rows}

        claimed: list[tuple[str, str, ChunkRecord]] = []
        for qr in q_rows:
            ch = by_cid.get(str(qr["chunk_id"]))
            if ch is not None:
                claimed.append((str(qr["id"]), str(qr["session_id"]), ch))
        return claimed

    async def claim_consolidation_batch(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        session_id: str | None = None,
        worker_id: str = "worker",
        limit: int = 12,
        claim_ttl_seconds: int = 120,
        max_retries: int = 3,
        debounce_seconds: float = 0.0,
    ) -> list[tuple[str, str, ChunkRecord]]:
        return await asyncio.to_thread(
            self._claim_consolidation_batch_sync,
            tenant_id=tenant_id,
            scope_id=scope_id,
            session_id=session_id,
            worker_id=worker_id,
            limit=limit,
            claim_ttl_seconds=claim_ttl_seconds,
            max_retries=max_retries,
            debounce_seconds=debounce_seconds,
        )

    def _complete_consolidation_batch_sync(
        self, queue_ids: Sequence[str], *, worker_id: str | None
    ) -> int:
        ids = [str(q) for q in queue_ids if q]
        if not ids:
            return 0
        now_iso = now_utc_iso()
        ph = ",".join("?" for _ in ids)
        fence_sql = " AND claimed_by = ?" if worker_id is not None else ""
        params: list[Any] = [now_iso, *ids]
        if worker_id is not None:
            params.append(worker_id)
        with self._write_lock:
            wconn = self._wconn()
            with wconn:
                cur = wconn.execute(
                    f"UPDATE v3_consolidation_queue "
                    f"SET status = 'completed', completed_at = ? "
                    f"WHERE id IN ({ph}) AND status = 'claimed'{fence_sql}",
                    params,
                )
                return int(cur.rowcount or 0)

    async def complete_consolidation_batch(
        self, queue_ids: Sequence[str], *, worker_id: str | None = None
    ) -> int:
        return await asyncio.to_thread(
            self._complete_consolidation_batch_sync, queue_ids, worker_id=worker_id
        )

    def _release_consolidation_batch_sync(
        self,
        queue_ids: Sequence[str],
        *,
        error: str,
        max_retries: int,
        worker_id: str | None,
        defer: bool,
    ) -> int:
        ids = [str(q) for q in queue_ids if q]
        if not ids:
            return 0
        ph = ",".join("?" for _ in ids)
        fence_sql = " AND claimed_by = ?" if worker_id is not None else ""
        with self._write_lock:
            wconn = self._wconn()
            with wconn:
                if defer:
                    params: list[Any] = [error[:1000], *ids]
                    if worker_id is not None:
                        params.append(worker_id)
                    cur = wconn.execute(
                        f"UPDATE v3_consolidation_queue "
                        f"SET status = 'pending', error = ?, claimed_by = '', claimed_at = NULL "
                        f"WHERE id IN ({ph}) AND status = 'claimed'{fence_sql}",
                        params,
                    )
                else:
                    params = [error[:1000], max(1, int(max_retries)), *ids]
                    if worker_id is not None:
                        params.append(worker_id)
                    cur = wconn.execute(
                        f"UPDATE v3_consolidation_queue "
                        f"SET retry_count = retry_count + 1, "
                        f"    error = ?, "
                        f"    status = CASE WHEN retry_count + 1 >= ? THEN 'failed' ELSE 'pending' END, "
                        f"    claimed_by = '', "
                        f"    claimed_at = NULL "
                        f"WHERE id IN ({ph}) AND status = 'claimed'{fence_sql}",
                        params,
                    )
                return int(cur.rowcount or 0)

    async def release_consolidation_batch(
        self,
        queue_ids: Sequence[str],
        *,
        error: str = "",
        max_retries: int = 3,
        worker_id: str | None = None,
        defer: bool = False,
    ) -> int:
        return await asyncio.to_thread(
            self._release_consolidation_batch_sync,
            queue_ids,
            error=error,
            max_retries=max_retries,
            worker_id=worker_id,
            defer=defer,
        )

    def _get_consolidation_usage_sync(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        session_id: str,
        day_utc: str,
    ) -> tuple[int, int]:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        with self._read_lock:
            rconn = self._rconn()
            sess_row = rconn.execute(
                "SELECT COALESCE(SUM(tokens_used), 0) FROM v3_consolidation_usage "
                "WHERE day_utc = ? AND tenant_id = ? AND scope_id = ? AND session_id = ?",
                (day_utc, tid, sid, session_id),
            ).fetchone()
            day_row = rconn.execute(
                "SELECT COALESCE(SUM(tokens_used), 0) FROM v3_consolidation_usage "
                "WHERE day_utc = ? AND tenant_id = ?",
                (day_utc, tid),
            ).fetchone()
        return int(sess_row[0] or 0), int(day_row[0] or 0)

    async def get_consolidation_usage(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        session_id: str,
        day_utc: str,
    ) -> tuple[int, int]:
        return await asyncio.to_thread(
            self._get_consolidation_usage_sync,
            tenant_id=tenant_id,
            scope_id=scope_id,
            session_id=session_id,
            day_utc=day_utc,
        )

    def _record_consolidation_usage_sync(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        session_id: str,
        day_utc: str,
        tokens_used: int,
    ) -> None:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        now_iso = now_utc_iso()
        with self._write_lock:
            wconn = self._wconn()
            with wconn:
                wconn.execute(
                    """
                    INSERT INTO v3_consolidation_usage (
                        day_utc, tenant_id, scope_id, session_id, tokens_used, calls_used, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 1, ?)
                    ON CONFLICT (day_utc, tenant_id, scope_id, session_id) DO UPDATE SET
                        tokens_used = v3_consolidation_usage.tokens_used + excluded.tokens_used,
                        calls_used = v3_consolidation_usage.calls_used + 1,
                        updated_at = excluded.updated_at
                    """,
                    (day_utc, tid, sid, session_id, max(0, int(tokens_used)), now_iso),
                )

    async def record_consolidation_usage(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        session_id: str,
        day_utc: str,
        tokens_used: int,
    ) -> None:
        await asyncio.to_thread(
            self._record_consolidation_usage_sync,
            tenant_id=tenant_id,
            scope_id=scope_id,
            session_id=session_id,
            day_utc=day_utc,
            tokens_used=tokens_used,
        )

    def _refresh_fts_row_sync(
        self, wconn: sqlite3.Connection, chunk_id: str, tid: str, sid: str
    ) -> None:
        row = wconn.execute(
            "SELECT content, l0, tags_json, suppressed FROM v3_chunks "
            "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
            (chunk_id, tid, sid),
        ).fetchone()
        wconn.execute("DELETE FROM v3_chunks_fts WHERE chunk_id = ?", (chunk_id,))
        if row is not None and not bool(row["suppressed"]):
            tags = " ".join(json.loads(row["tags_json"] or "[]"))
            wconn.execute(
                "INSERT INTO v3_chunks_fts (chunk_id, tenant_id, scope_id, content, l0, tags) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (chunk_id, tid, sid, str(row["content"]), str(row["l0"] or ""), tags),
            )

    def _update_chunk_summaries_sync(
        self,
        chunk_id: str,
        *,
        tenant_id: str,
        scope_id: str,
        l0: str,
        l1: str,
        challenger_tier: TrustTier | None = None,
    ) -> None:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        now_iso = now_utc_iso()
        with self._write_lock:
            wconn = self._wconn()
            with wconn:
                row = wconn.execute(
                    "SELECT trust_tier, suppressed FROM v3_chunks "
                    "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                    (chunk_id, tid, sid),
                ).fetchone()
                if row is None or bool(row["suppressed"]):
                    return
                if challenger_tier is not None:
                    assert_monotonic_supersession(
                        challenger_tier, TrustTier(str(row["trust_tier"]))
                    )
                wconn.execute(
                    "UPDATE v3_chunks SET l0 = ?, l1 = ?, updated_at = ? "
                    "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                    (l0, l1, now_iso, chunk_id, tid, sid),
                )
                self._refresh_fts_row_sync(wconn, chunk_id, tid, sid)
            self._write_epoch += 1

    async def update_chunk_summaries(
        self,
        chunk_id: str,
        *,
        tenant_id: str,
        scope_id: str,
        l0: str,
        l1: str,
        challenger_tier: TrustTier | None = None,
    ) -> None:
        await asyncio.to_thread(
            self._update_chunk_summaries_sync,
            chunk_id,
            tenant_id=tenant_id,
            scope_id=scope_id,
            l0=l0,
            l1=l1,
            challenger_tier=challenger_tier,
        )

    def _apply_consolidation_batch_sync(
        self, plan: ConsolidationBatchWritePlan
    ) -> ConsolidationApplyStats:
        """Apply an entire validated consolidation batch inside ONE atomic SQLite transaction."""
        tid, sid = validate_tenant_scope(plan.tenant_id, plan.scope_id)
        now_iso = now_utc_iso()
        stats = ConsolidationApplyStats()

        with self._write_lock:
            wconn = self._wconn()
            with wconn:
                # Verify lease ownership before mutating anything.
                q_ids = [str(q) for q in plan.queue_ids if q]
                if q_ids:
                    q_ph = ",".join("?" for _ in q_ids)
                    owned = int(
                        wconn.execute(
                            f"SELECT COUNT(*) FROM v3_consolidation_queue "
                            f"WHERE id IN ({q_ph}) AND status = 'claimed' AND claimed_by = ?",
                            [*q_ids, plan.worker_id],
                        ).fetchone()[0]
                        or 0
                    )
                    if owned != len(q_ids):
                        raise RuntimeError(
                            f"consolidation_lease_lost: worker {plan.worker_id!r} owns "
                            f"{owned}/{len(q_ids)} rows"
                        )

                entity_ids: dict[str, int] = {}

                def _ensure_ent(name: str, entity_type: str = "concept") -> int:
                    key = name.lower()
                    if key in entity_ids:
                        return entity_ids[key]
                    wconn.execute(
                        """
                        INSERT INTO v3_entities (
                            tenant_id, scope_id, name, entity_type, mention_count,
                            metadata_json, first_seen, last_seen
                        ) VALUES (?, ?, ?, ?, 1, '{}', ?, ?)
                        ON CONFLICT (tenant_id, scope_id, name) DO UPDATE SET
                            mention_count = v3_entities.mention_count + 1,
                            entity_type = CASE
                                WHEN excluded.entity_type <> 'concept' THEN excluded.entity_type
                                ELSE v3_entities.entity_type
                            END,
                            last_seen = excluded.last_seen
                        """,
                        (tid, sid, name, entity_type or "concept", now_iso, now_iso),
                    )
                    erow = wconn.execute(
                        "SELECT id FROM v3_entities WHERE tenant_id = ? AND scope_id = ? AND name = ?",
                        (tid, sid, name),
                    ).fetchone()
                    if erow is None:
                        raise RuntimeError(f"Upserted entity {name!r} not found")
                    eid = int(erow["id"])
                    entity_ids[key] = eid
                    stats.entities_upserted += 1
                    return eid

                # 1. Chunk L0/L1 summaries (strict monotonic trust check + FTS5 sync).
                for s in plan.summaries:
                    crow = wconn.execute(
                        "SELECT trust_tier, suppressed FROM v3_chunks "
                        "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                        (s.chunk_id, tid, sid),
                    ).fetchone()
                    if crow is None or bool(crow["suppressed"]):
                        continue
                    try:
                        assert_monotonic_supersession(
                            s.challenger_tier, TrustTier(str(crow["trust_tier"]))
                        )
                    except TrustTierViolationError:
                        stats.supersessions_blocked += 1
                        continue
                    wconn.execute(
                        "UPDATE v3_chunks SET l0 = ?, l1 = ?, updated_at = ? "
                        "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                        (s.l0, s.l1, now_iso, s.chunk_id, tid, sid),
                    )
                    self._refresh_fts_row_sync(wconn, s.chunk_id, tid, sid)
                    stats.summaries_updated += 1

                # 2. Entities.
                for ent in plan.entities:
                    _ensure_ent(ent.name, ent.entity_type)

                # 3. Bi-temporal facts.
                for f in plan.facts:
                    eff_valid_at = (
                        normalize_utc_iso(f.valid_at) if f.valid_at is not None else now_iso
                    )
                    eff_invalid_at = normalize_utc_iso(f.invalid_at)
                    sup_id = f.supersedes_id
                    if sup_id is not None:
                        prev = wconn.execute(
                            "SELECT id, trust_tier FROM v3_facts "
                            "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                            (sup_id, tid, sid),
                        ).fetchone()
                        if prev is None:
                            logger.warning(
                                "consolidator.skip_missing_supersedes_fact: id=%s", sup_id
                            )
                            stats.supersessions_blocked += 1
                            continue
                        try:
                            assert_monotonic_supersession(
                                f.trust_tier, TrustTier(str(prev["trust_tier"]))
                            )
                        except TrustTierViolationError:
                            stats.supersessions_blocked += 1
                            continue
                        wconn.execute(
                            "UPDATE v3_facts "
                            "SET expired_at = COALESCE(expired_at, ?), "
                            "    invalid_at = COALESCE(NULLIF(invalid_at, ''), ?) "
                            "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                            (now_iso, eff_valid_at, sup_id, tid, sid),
                        )
                        stats.supersessions_applied += 1

                    eid = _ensure_ent(f.entity_name)
                    wconn.execute(
                        """
                        INSERT INTO v3_facts (
                            tenant_id, scope_id, entity_id, subject, predicate, object,
                            fact_text, source_chunk_id, trust_tier, confidence,
                            valid_at, invalid_at, created_at, expired_at, supersedes_id, suppressed
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, 0)
                        """,
                        (
                            tid,
                            sid,
                            eid,
                            f.subject,
                            f.predicate,
                            f.object_val,
                            f.fact_text,
                            f.source_chunk_id,
                            f.trust_tier.value,
                            float(f.confidence),
                            eff_valid_at,
                            eff_invalid_at,
                            now_iso,
                            sup_id,
                        ),
                    )
                    stats.facts_upserted += 1

                # 4. Bi-temporal relationships.
                for r in plan.relationships:
                    eff_valid_at = (
                        normalize_utc_iso(r.valid_at) if r.valid_at is not None else now_iso
                    )
                    eff_invalid_at = normalize_utc_iso(r.invalid_at)
                    src_eid = _ensure_ent(r.source_name)
                    tgt_eid = _ensure_ent(r.target_name)
                    existing_active = wconn.execute(
                        "SELECT id, trust_tier FROM v3_relationships "
                        "WHERE tenant_id = ? AND scope_id = ? "
                        "AND source_entity_id = ? AND target_entity_id = ? "
                        "AND relation_type = ? AND expired_at IS NULL AND suppressed = 0",
                        (tid, sid, src_eid, tgt_eid, r.relation_type),
                    ).fetchone()

                    target_prev_id = r.supersedes_id
                    if target_prev_id is not None:
                        prev_r = wconn.execute(
                            "SELECT id, trust_tier FROM v3_relationships "
                            "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                            (target_prev_id, tid, sid),
                        ).fetchone()
                        if prev_r is None:
                            logger.warning(
                                "consolidator.skip_missing_supersedes_rel: id=%s", target_prev_id
                            )
                            stats.supersessions_blocked += 1
                            continue
                        try:
                            assert_monotonic_supersession(
                                r.trust_tier, TrustTier(str(prev_r["trust_tier"]))
                            )
                            if (
                                existing_active is not None
                                and int(existing_active["id"]) != target_prev_id
                            ):
                                assert_monotonic_supersession(
                                    r.trust_tier, TrustTier(str(existing_active["trust_tier"]))
                                )
                        except TrustTierViolationError:
                            stats.supersessions_blocked += 1
                            continue
                        wconn.execute(
                            "UPDATE v3_relationships "
                            "SET expired_at = COALESCE(expired_at, ?), "
                            "    invalid_at = COALESCE(NULLIF(invalid_at, ''), ?) "
                            "WHERE id = ? AND tenant_id = ? AND scope_id = ?",
                            (now_iso, eff_valid_at, target_prev_id, tid, sid),
                        )
                        if (
                            existing_active is not None
                            and int(existing_active["id"]) != target_prev_id
                        ):
                            wconn.execute(
                                "UPDATE v3_relationships "
                                "SET expired_at = ?, invalid_at = COALESCE(NULLIF(invalid_at, ''), ?) "
                                "WHERE id = ?",
                                (now_iso, eff_valid_at, int(existing_active["id"])),
                            )
                        stats.supersessions_applied += 1
                    elif existing_active is not None and r.supersede_existing:
                        try:
                            assert_monotonic_supersession(
                                r.trust_tier, TrustTier(str(existing_active["trust_tier"]))
                            )
                        except TrustTierViolationError:
                            stats.supersessions_blocked += 1
                            continue
                        target_prev_id = int(existing_active["id"])
                        wconn.execute(
                            "UPDATE v3_relationships "
                            "SET expired_at = ?, invalid_at = COALESCE(NULLIF(invalid_at, ''), ?) "
                            "WHERE id = ?",
                            (now_iso, eff_valid_at, target_prev_id),
                        )
                        stats.supersessions_applied += 1
                    elif existing_active is not None:
                        try:
                            assert_monotonic_supersession(
                                r.trust_tier, TrustTier(str(existing_active["trust_tier"]))
                            )
                        except TrustTierViolationError:
                            stats.supersessions_blocked += 1
                            continue
                        wconn.execute(
                            "UPDATE v3_relationships "
                            "SET evidence = CASE WHEN ? <> '' THEN ? ELSE evidence END, "
                            "    source_chunk_id = CASE WHEN ? <> '' THEN ? ELSE source_chunk_id END, "
                            "    confidence = MIN(confidence + 0.05, 1.0) "
                            "WHERE id = ?",
                            (
                                r.evidence,
                                r.evidence,
                                r.source_chunk_id,
                                r.source_chunk_id,
                                int(existing_active["id"]),
                            ),
                        )
                        stats.relationships_upserted += 1
                        continue

                    wconn.execute(
                        """
                        INSERT INTO v3_relationships (
                            tenant_id, scope_id, source_entity_id, target_entity_id,
                            relation_type, evidence, source_chunk_id, trust_tier,
                            confidence, valid_at, invalid_at, created_at, expired_at,
                            supersedes_id, suppressed
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, 0)
                        """,
                        (
                            tid,
                            sid,
                            src_eid,
                            tgt_eid,
                            r.relation_type,
                            r.evidence,
                            r.source_chunk_id,
                            r.trust_tier.value,
                            float(r.confidence),
                            eff_valid_at,
                            eff_invalid_at,
                            now_iso,
                            target_prev_id,
                        ),
                    )
                    stats.relationships_upserted += 1

                # 5. Explicit fact invalidations.
                for inv in plan.invalidations:
                    frow = wconn.execute(
                        "SELECT id, trust_tier FROM v3_facts "
                        "WHERE id = ? AND tenant_id = ? AND scope_id = ? AND expired_at IS NULL",
                        (inv.fact_id, tid, sid),
                    ).fetchone()
                    if frow is None:
                        continue
                    try:
                        assert_monotonic_supersession(
                            inv.challenger_tier, TrustTier(str(frow["trust_tier"]))
                        )
                    except TrustTierViolationError:
                        stats.supersessions_blocked += 1
                        continue
                    eff_inv = normalize_utc_iso(inv.invalid_at) or now_iso
                    wconn.execute(
                        "UPDATE v3_facts SET expired_at = ?, "
                        "invalid_at = COALESCE(NULLIF(invalid_at, ''), ?) WHERE id = ?",
                        (now_iso, eff_inv, inv.fact_id),
                    )
                    stats.supersessions_applied += 1

                # 6. Hash-chained audit event inside the same transaction.
                audit_payload = dict(plan.audit_payload)
                audit_payload.update(
                    {
                        "entities_upserted": stats.entities_upserted,
                        "facts_upserted": stats.facts_upserted,
                        "relationships_upserted": stats.relationships_upserted,
                        "supersessions_applied": stats.supersessions_applied,
                        "supersessions_blocked": stats.supersessions_blocked,
                    }
                )
                audit_eid = f"aud_{uuid.uuid4().hex[:16]}"
                payload_json = json.dumps(audit_payload, sort_keys=True, separators=(",", ":"))
                prev_row = wconn.execute(
                    "SELECT entry_hash FROM v3_audit_events "
                    "WHERE tenant_id = ? AND scope_id = ? ORDER BY rowid DESC LIMIT 1",
                    (tid, sid),
                ).fetchone()
                prev_hash = str(prev_row["entry_hash"]) if prev_row is not None else ""
                entry_hash = compute_audit_entry_hash(
                    prev_hash=prev_hash,
                    event_id=audit_eid,
                    tenant_id=tid,
                    scope_id=sid,
                    actor_id=plan.worker_id,
                    action="consolidation.batch_completed",
                    target_id=plan.session_id,
                    payload_json=payload_json,
                    created_at=now_iso,
                )
                wconn.execute(
                    """
                    INSERT INTO v3_audit_events (
                        id, tenant_id, scope_id, actor_id, action, target_id,
                        payload_json, prev_hash, entry_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        audit_eid,
                        tid,
                        sid,
                        plan.worker_id,
                        "consolidation.batch_completed",
                        plan.session_id,
                        payload_json,
                        prev_hash,
                        entry_hash,
                        now_iso,
                    ),
                )

                # 7. Fenced queue completion inside the exact same transaction.
                if q_ids:
                    q_ph = ",".join("?" for _ in q_ids)
                    cur = wconn.execute(
                        f"UPDATE v3_consolidation_queue "
                        f"SET status = 'completed', completed_at = ? "
                        f"WHERE id IN ({q_ph}) AND status = 'claimed' AND claimed_by = ?",
                        [now_iso, *q_ids, plan.worker_id],
                    )
                    stats.completed_queue_rows = int(cur.rowcount or 0)
                    if stats.completed_queue_rows != len(q_ids):
                        raise RuntimeError("consolidation_lease_lost_on_commit")

            if stats.facts_upserted > 0 or stats.relationships_upserted > 0:
                self._graph_scopes.add((tid, sid))
            self._write_epoch += 1

        return stats

    async def apply_consolidation_batch(
        self, plan: ConsolidationBatchWritePlan
    ) -> ConsolidationApplyStats:
        return await asyncio.to_thread(self._apply_consolidation_batch_sync, plan)

    def _invalidate_fact_sync(
        self,
        fact_id: int,
        *,
        tenant_id: str,
        scope_id: str,
        challenger_tier: TrustTier,
        invalid_at: str | None,
    ) -> bool:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        now_iso = now_utc_iso()
        eff_invalid = normalize_utc_iso(invalid_at) or now_iso
        with self._write_lock:
            wconn = self._wconn()
            with wconn:
                row = wconn.execute(
                    "SELECT id, trust_tier FROM v3_facts "
                    "WHERE id = ? AND tenant_id = ? AND scope_id = ? AND expired_at IS NULL",
                    (fact_id, tid, sid),
                ).fetchone()
                if row is None:
                    return False
                assert_monotonic_supersession(challenger_tier, TrustTier(str(row["trust_tier"])))
                wconn.execute(
                    "UPDATE v3_facts SET expired_at = ?, invalid_at = COALESCE(NULLIF(invalid_at, ''), ?) "
                    "WHERE id = ?",
                    (now_iso, eff_invalid, fact_id),
                )
            self._write_epoch += 1
        return True

    async def invalidate_fact(
        self,
        fact_id: int,
        *,
        tenant_id: str,
        scope_id: str,
        challenger_tier: TrustTier,
        invalid_at: str | None = None,
    ) -> bool:
        return await asyncio.to_thread(
            self._invalidate_fact_sync,
            fact_id,
            tenant_id=tenant_id,
            scope_id=scope_id,
            challenger_tier=challenger_tier,
            invalid_at=invalid_at,
        )

    def _invalidate_relationship_sync(
        self,
        relationship_id: int,
        *,
        tenant_id: str,
        scope_id: str,
        challenger_tier: TrustTier,
        invalid_at: str | None,
    ) -> bool:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        now_iso = now_utc_iso()
        eff_invalid = normalize_utc_iso(invalid_at) or now_iso
        with self._write_lock:
            wconn = self._wconn()
            with wconn:
                row = wconn.execute(
                    "SELECT id, trust_tier FROM v3_relationships "
                    "WHERE id = ? AND tenant_id = ? AND scope_id = ? AND expired_at IS NULL",
                    (relationship_id, tid, sid),
                ).fetchone()
                if row is None:
                    return False
                assert_monotonic_supersession(challenger_tier, TrustTier(str(row["trust_tier"])))
                wconn.execute(
                    "UPDATE v3_relationships SET expired_at = ?, "
                    "invalid_at = COALESCE(NULLIF(invalid_at, ''), ?) WHERE id = ?",
                    (now_iso, eff_invalid, relationship_id),
                )
            self._write_epoch += 1
        return True

    async def invalidate_relationship(
        self,
        relationship_id: int,
        *,
        tenant_id: str,
        scope_id: str,
        challenger_tier: TrustTier,
        invalid_at: str | None = None,
    ) -> bool:
        return await asyncio.to_thread(
            self._invalidate_relationship_sync,
            relationship_id,
            tenant_id=tenant_id,
            scope_id=scope_id,
            challenger_tier=challenger_tier,
            invalid_at=invalid_at,
        )
