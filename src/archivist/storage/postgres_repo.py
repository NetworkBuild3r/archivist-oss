"""Native PostgreSQL + pgvector implementation of :class:`StorageRepository` (INIT-026/SPEC-013).

Uses 100% native PostgreSQL parameterized SQL (``$1, $2, ...``) directly on
``asyncpg`` connections — zero runtime SQL rewriting, zero ``?`` placeholders,
zero ``'global'`` defaults. Uses native ``pgvector`` cosine distance (``<=>``),
``tsvector`` GIN search, ``CITEXT`` entities, partial unique indexes
(``WHERE expired_at IS NULL``), and ``FOR UPDATE SKIP LOCKED`` for atomic
consolidation batch claiming.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

from archivist.security.trust_tiers import (
    TrustTier,
    TrustTierViolationError,
    assert_monotonic_supersession,
)
from archivist.storage.migrations import apply_postgres_migrations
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

if TYPE_CHECKING:
    import asyncpg as asyncpg_module

logger = logging.getLogger("archivist.postgres_repo")


def _format_pgvector(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(x):.8g}" for x in vec) + "]"


_PG_FTS_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _pg_tsquery_or(query: str) -> str:
    """Build a safe PostgreSQL ``to_tsquery`` OR expression from raw text."""
    seen: set[str] = set()
    tokens: list[str] = []
    for match in _PG_FTS_TOKEN_RE.finditer(query or ""):
        tok = match.group().lower()
        if len(tok) >= 2 and tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    return " | ".join(tokens[:24])


def _extract_needles(text: str) -> list[tuple[str, str]]:
    return extract_storage_needles(text)


def _chunk_from_record(row: Any) -> ChunkRecord:
    return ChunkRecord(
        id=str(row["id"]),
        tenant_id=str(row["tenant_id"]),
        scope_id=str(row["scope_id"]),
        content=str(row["content"]),
        l0=str(row["l0"] or ""),
        l1=str(row["l1"] or ""),
        kind=str(row["kind"] or "fact"),
        tags=tuple(json.loads(row["tags_json"] or "[]")),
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
        quarantine_reasons=tuple(json.loads(row["quarantine_reasons_json"] or "[]")),
        content_hash=str(row["content_hash"] or ""),
        token_count=int(row["token_count"] or 0),
        updated_at=str(row["updated_at"] or ""),
    )


def _entity_from_record(row: Any) -> EntityRecord:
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


def _fact_from_record(row: Any, entity_name: str = "") -> FactRecord:
    keys = set(row.keys())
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
        entity_name=entity_name or (str(row["entity_name"]) if "entity_name" in keys else ""),
    )


def _rel_from_record(row: Any, hop: int = 0) -> RelationshipRecord:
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


def _pg_bitemporal_chunk_clause(
    alias: str,
    *,
    as_of: str | None,
    valid_at: str | None,
    param_idx: int,
) -> tuple[str, list[Any]]:
    as_of_utc = normalize_utc_iso(as_of)
    valid_at_utc = normalize_utc_iso(valid_at)

    if as_of_utc is None and valid_at_utc is None:
        now_iso = now_utc_iso()
        p = f"${param_idx}"
        clause = (
            f"({alias}.superseded_at IS NULL "
            f"AND ({alias}.valid_from = '' OR {alias}.valid_from <= {p}) "
            f"AND ({alias}.valid_to IS NULL OR {alias}.valid_to = '' OR {alias}.valid_to > {p}))"
        )
        return clause, [now_iso]

    if as_of_utc is not None and valid_at_utc is not None:
        p_tx = f"${param_idx}"
        p_val = f"${param_idx + 1}"
        clause = (
            f"({alias}.ingested_at <= {p_tx} "
            f"AND ({alias}.superseded_at IS NULL OR {alias}.superseded_at = '' OR {alias}.superseded_at > {p_tx}) "
            f"AND ({alias}.valid_from = '' OR {alias}.valid_from <= {p_val}) "
            f"AND ({alias}.valid_to IS NULL OR {alias}.valid_to = '' OR {alias}.valid_to > {p_val}))"
        )
        return clause, [as_of_utc, valid_at_utc]

    target = valid_at_utc or as_of_utc
    assert target is not None
    p = f"${param_idx}"
    clause = (
        f"(("
        f"({alias}.valid_from <> '' AND {alias}.valid_from <= {p}) "
        f"AND ({alias}.valid_to IS NULL OR {alias}.valid_to = '' OR {alias}.valid_to > {p})"
        f") OR ("
        f"{alias}.valid_from = '' "
        f"AND {alias}.ingested_at <= {p} "
        f"AND ({alias}.superseded_at IS NULL OR {alias}.superseded_at = '' OR {alias}.superseded_at > {p})"
        f"))"
    )
    return clause, [target]


def _pg_bitemporal_graph_clause(
    alias: str,
    *,
    as_of: str | None,
    valid_at: str | None,
    param_idx: int,
) -> tuple[str, list[Any]]:
    as_of_utc = normalize_utc_iso(as_of)
    valid_at_utc = normalize_utc_iso(valid_at)

    if as_of_utc is None and valid_at_utc is None:
        now_iso = now_utc_iso()
        p = f"${param_idx}"
        clause = (
            f"({alias}.expired_at IS NULL "
            f"AND ({alias}.valid_at IS NULL OR {alias}.valid_at = '' OR {alias}.valid_at <= {p}) "
            f"AND ({alias}.invalid_at IS NULL OR {alias}.invalid_at = '' OR {alias}.invalid_at > {p}))"
        )
        return clause, [now_iso]

    if as_of_utc is not None and valid_at_utc is not None:
        p_tx = f"${param_idx}"
        p_val = f"${param_idx + 1}"
        clause = (
            f"({alias}.created_at <= {p_tx} "
            f"AND ({alias}.expired_at IS NULL OR {alias}.expired_at = '' OR {alias}.expired_at > {p_tx}) "
            f"AND ({alias}.valid_at IS NULL OR {alias}.valid_at = '' OR {alias}.valid_at <= {p_val}) "
            f"AND ({alias}.invalid_at IS NULL OR {alias}.invalid_at = '' OR {alias}.invalid_at > {p_val}))"
        )
        return clause, [as_of_utc, valid_at_utc]

    target = valid_at_utc or as_of_utc
    assert target is not None
    p = f"${param_idx}"
    clause = (
        f"(("
        f"({alias}.valid_at IS NOT NULL AND {alias}.valid_at <> '' AND {alias}.valid_at <= {p}) "
        f"AND ({alias}.invalid_at IS NULL OR {alias}.invalid_at = '' OR {alias}.invalid_at > {p})"
        f") OR ("
        f"({alias}.valid_at IS NULL OR {alias}.valid_at = '') "
        f"AND {alias}.created_at <= {p} "
        f"AND ({alias}.expired_at IS NULL OR {alias}.expired_at = '' OR {alias}.expired_at > {p})"
        f"))"
    )
    return clause, [target]


class PostgresRepository:
    """Native PostgreSQL + pgvector implementation of :class:`StorageRepository`."""

    def __init__(self, *, pool: asyncpg_module.Pool[Any] | None = None) -> None:
        self._pool: asyncpg_module.Pool[Any] | None = pool
        self._owns_pool: bool = pool is None
        self._write_epoch: int = 0

    @property
    def write_epoch(self) -> int:
        """Monotonic write generation incremented on every mutation (INIT-039/SPEC-002)."""
        return self._write_epoch

    async def initialize(
        self,
        dsn: str | None = None,
        *,
        min_size: int = 2,
        max_size: int = 10,
    ) -> list[str]:
        """Connect asyncpg pool (if not injected) and apply versioned Postgres migrations."""
        if self._pool is None:
            if not dsn:
                raise ValueError("dsn is required when PostgresRepository has no injected pool")
            try:
                import asyncpg
            except ImportError as exc:
                raise ImportError(
                    "asyncpg is required for PostgresRepository. Install with: pip install asyncpg"
                ) from exc
            self._pool = await asyncpg.create_pool(dsn, min_size=min_size, max_size=max_size)
            self._owns_pool = True

        async with self._pool.acquire() as conn:
            return await apply_postgres_migrations(conn)

    async def close(self) -> None:
        if self._pool is not None and self._owns_pool:
            await self._pool.close()
        self._pool = None

    def _require_pool(self) -> asyncpg_module.Pool[Any]:
        if self._pool is None:
            raise RuntimeError("PostgresRepository not initialized — call initialize() first")
        return self._pool

    # ------------------------------------------------------------------
    # 1. upsert_chunk
    # ------------------------------------------------------------------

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
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        if not (content or "").strip():
            raise ValueError("content must be non-empty")

        now_iso = now_utc_iso()
        ev_time = normalize_utc_iso(event_time) or now_iso
        v_from = normalize_utc_iso(valid_from) or ev_time
        v_to = normalize_utc_iso(valid_to)
        cid = chunk_id or f"chk_{uuid.uuid4().hex[:12]}"

        def _prep_text_fields() -> tuple[str, str, int, list[tuple[str, str]]]:
            l0_v = l0 or extract_l0_deterministic(content, max_tokens=100)
            l1_v = l1 or extract_l1_query_window(content, "", max_tokens=300)
            tok_c = count_tokens(content)
            ndl = list(needles) if needles is not None else _extract_needles(content)
            return l0_v, l1_v, tok_c, ndl

        l0_val, l1_val, tok_count, needle_items = await asyncio.to_thread(_prep_text_fields)
        tag_list = [str(t).strip() for t in tags if str(t).strip()]
        content_hash = hashlib.sha256(f"{tid}\x00{sid}\x00{content}".encode()).hexdigest()
        q_reasons = [str(r) for r in quarantine_reasons]

        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            existing = await conn.fetchrow(
                "SELECT tenant_id, scope_id, trust_tier, suppressed FROM v3_chunks WHERE id = $1",
                cid,
            )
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
                dup = await conn.fetchrow(
                    "SELECT * FROM v3_chunks "
                    "WHERE tenant_id = $1 AND scope_id = $2 AND content_hash = $3 "
                    "AND suppressed = 0 AND superseded_at IS NULL "
                    "LIMIT 1",
                    tid,
                    sid,
                    content_hash,
                )
                if dup is not None:
                    from dataclasses import replace as _dc_replace

                    return _dc_replace(_chunk_from_record(dup), deduplicated=True)

            if supersedes_id:
                prev = await conn.fetchrow(
                    "SELECT tenant_id, scope_id, trust_tier FROM v3_chunks WHERE id = $1",
                    supersedes_id,
                )
                if prev is not None:
                    if (str(prev["tenant_id"]), str(prev["scope_id"])) != (tid, sid):
                        raise PermissionError(
                            f"Cannot supersede chunk {supersedes_id!r} from another tenant/scope"
                        )
                    assert_monotonic_supersession(trust_tier, TrustTier(str(prev["trust_tier"])))
                await conn.execute(
                    "UPDATE v3_chunks "
                    "SET superseded_at = $1, "
                    "    valid_to = COALESCE(NULLIF(valid_to, ''), $2), "
                    "    updated_at = $3 "
                    "WHERE id = $4 AND tenant_id = $5 AND scope_id = $6 AND superseded_at IS NULL",
                    now_iso,
                    v_from,
                    now_iso,
                    supersedes_id,
                    tid,
                    sid,
                )

            row = await conn.fetchrow(
                """
                INSERT INTO v3_chunks (
                    id, tenant_id, scope_id, content, l0, l1, kind, tags_json,
                    trust_tier, actor_id, source_client, event_time, valid_from,
                    valid_to, ingested_at, superseded_at, supersedes_id,
                    suppressed, suppress_reason, quarantine_reasons_json,
                    content_hash, token_count, updated_at
                ) VALUES (
                    $1, $2, $3, $4, $5, $6, $7, $8,
                    $9, $10, $11, $12, $13,
                    $14, $15, NULL, $16,
                    0, '', $17,
                    $18, $19, $20
                )
                ON CONFLICT (id) DO UPDATE SET
                    content = EXCLUDED.content,
                    l0 = EXCLUDED.l0,
                    l1 = EXCLUDED.l1,
                    kind = EXCLUDED.kind,
                    tags_json = EXCLUDED.tags_json,
                    trust_tier = EXCLUDED.trust_tier,
                    actor_id = EXCLUDED.actor_id,
                    source_client = EXCLUDED.source_client,
                    event_time = EXCLUDED.event_time,
                    valid_from = EXCLUDED.valid_from,
                    valid_to = EXCLUDED.valid_to,
                    superseded_at = NULL,
                    supersedes_id = EXCLUDED.supersedes_id,
                    quarantine_reasons_json = EXCLUDED.quarantine_reasons_json,
                    content_hash = EXCLUDED.content_hash,
                    token_count = EXCLUDED.token_count,
                    updated_at = EXCLUDED.updated_at
                RETURNING *
                """,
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
            )

            await conn.execute("DELETE FROM v3_needles WHERE chunk_id = $1", cid)
            if needle_items:
                snippet = content[:500]
                await conn.executemany(
                    """
                    INSERT INTO v3_needles (
                        token, chunk_id, tenant_id, scope_id, needle_type, chunk_text, ingested_at
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7)
                    ON CONFLICT (tenant_id, scope_id, token, chunk_id) DO UPDATE SET
                        needle_type = EXCLUDED.needle_type,
                        chunk_text = EXCLUDED.chunk_text
                    """,
                    [(tok, cid, tid, sid, ntype, snippet, now_iso) for tok, ntype in needle_items],
                )

            if embedding is not None:
                vec_lit = _format_pgvector(embedding)
                await conn.execute(
                    """
                    INSERT INTO v3_chunk_vectors (
                        chunk_id, tenant_id, scope_id, vector_dim, embedding, updated_at
                    ) VALUES ($1, $2, $3, $4, $5::vector, $6)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        tenant_id = EXCLUDED.tenant_id,
                        scope_id = EXCLUDED.scope_id,
                        vector_dim = EXCLUDED.vector_dim,
                        embedding = EXCLUDED.embedding,
                        updated_at = EXCLUDED.updated_at
                    """,
                    cid,
                    tid,
                    sid,
                    len(embedding),
                    vec_lit,
                    now_iso,
                )
            elif existing is not None:
                await conn.execute("DELETE FROM v3_chunk_vectors WHERE chunk_id = $1", cid)

            # INIT-039/SPEC-002: fold deterministic entity upserts into the same atomic tx.
            if entities and trust_tier != TrustTier.T3_QUARANTINED:
                ent_rows = [
                    (tid, sid, ename.strip(), (etype or "concept").strip(), now_iso, now_iso)
                    for ename, etype in entities
                    if (ename or "").strip()
                ]
                if ent_rows:
                    await conn.executemany(
                        """
                        INSERT INTO v3_entities (
                            tenant_id, scope_id, name, entity_type, mention_count,
                            metadata_json, first_seen, last_seen
                        ) VALUES ($1, $2, $3, $4, 1, '{}', $5, $6)
                        ON CONFLICT (tenant_id, scope_id, name) DO UPDATE SET
                            mention_count = v3_entities.mention_count + 1,
                            last_seen = EXCLUDED.last_seen
                        """,
                        ent_rows,
                    )

        self._write_epoch += 1
        if row is None:
            raise RuntimeError(f"Inserted v3_chunks row {cid!r} not found")
        return _chunk_from_record(row)

    # ------------------------------------------------------------------
    # 2. delete_or_suppress_chunk
    # ------------------------------------------------------------------

    async def delete_or_suppress_chunk(
        self,
        chunk_id: str,
        *,
        tenant_id: str,
        scope_id: str,
        mode: Literal["suppress", "delete"] = "suppress",
        reason: str = "",
    ) -> bool:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        norm_mode = mode.strip().lower()
        if norm_mode not in ("suppress", "delete"):
            raise ValueError(f"mode must be 'suppress' or 'delete', got {mode!r}")

        now_iso = now_utc_iso()
        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            existing = await conn.fetchrow(
                "SELECT id, content, tags_json, suppressed FROM v3_chunks "
                "WHERE id = $1 AND tenant_id = $2 AND scope_id = $3",
                chunk_id,
                tid,
                sid,
            )
            if existing is None:
                return False

            chunk_content = (
                str(existing.get("content") or "")
                if isinstance(existing, dict)
                else str(existing["content"] or "")
            )
            was_active = not bool(
                existing.get("suppressed") if isinstance(existing, dict) else existing["suppressed"]
            )
            raw_tags_str = (
                str(existing.get("tags_json") or "[]")
                if isinstance(existing, dict)
                else str(existing["tags_json"] or "[]")
            )
            try:
                raw_tags = json.loads(raw_tags_str)
                chunk_tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []
            except Exception:
                chunk_tags = []

            fact_rows = await conn.fetch(
                "SELECT DISTINCT entity_id FROM v3_facts "
                "WHERE source_chunk_id = $1 AND tenant_id = $2 AND scope_id = $3",
                chunk_id,
                tid,
                sid,
            )
            rel_rows = await conn.fetch(
                "SELECT source_entity_id, target_entity_id FROM v3_relationships "
                "WHERE source_chunk_id = $1 AND tenant_id = $2 AND scope_id = $3",
                chunk_id,
                tid,
                sid,
            )
            linked_eids: set[int] = {int(r["entity_id"]) for r in fact_rows}
            for r in rel_rows:
                linked_eids.add(int(r["source_entity_id"]))
                linked_eids.add(int(r["target_entity_id"]))

            await conn.execute("DELETE FROM v3_needles WHERE chunk_id = $1", chunk_id)
            await conn.execute("DELETE FROM v3_chunk_vectors WHERE chunk_id = $1", chunk_id)
            if norm_mode == "delete":
                await conn.execute(
                    "UPDATE v3_facts SET suppressed = 1, expired_at = COALESCE(expired_at, $1) "
                    "WHERE source_chunk_id = $2 AND tenant_id = $3 AND scope_id = $4",
                    now_iso,
                    chunk_id,
                    tid,
                    sid,
                )
                await conn.execute(
                    "UPDATE v3_relationships SET suppressed = 1, expired_at = COALESCE(expired_at, $1) "
                    "WHERE source_chunk_id = $2 AND tenant_id = $3 AND scope_id = $4",
                    now_iso,
                    chunk_id,
                    tid,
                    sid,
                )
                await conn.execute(
                    "DELETE FROM v3_chunks WHERE id = $1 AND tenant_id = $2 AND scope_id = $3",
                    chunk_id,
                    tid,
                    sid,
                )
            else:
                await conn.execute(
                    "UPDATE v3_chunks SET suppressed = 1, suppress_reason = $1, updated_at = $2 "
                    "WHERE id = $3 AND tenant_id = $4 AND scope_id = $5",
                    reason or "user_suppressed",
                    now_iso,
                    chunk_id,
                    tid,
                    sid,
                )
                await conn.execute(
                    "UPDATE v3_facts SET suppressed = 1, expired_at = COALESCE(expired_at, $1) "
                    "WHERE source_chunk_id = $2 AND tenant_id = $3 AND scope_id = $4",
                    now_iso,
                    chunk_id,
                    tid,
                    sid,
                )
                await conn.execute(
                    "UPDATE v3_relationships SET suppressed = 1, expired_at = COALESCE(expired_at, $1) "
                    "WHERE source_chunk_id = $2 AND tenant_id = $3 AND scope_id = $4",
                    now_iso,
                    chunk_id,
                    tid,
                    sid,
                )

            # Decrement/prune entities that were created for this forgotten chunk.
            if was_active and chunk_content:
                from archivist.write.pre_extractor import extract_index_entities

                for ent in extract_index_entities(chunk_content, tags=chunk_tags, limit=12):
                    erow = await conn.fetchrow(
                        "SELECT id FROM v3_entities "
                        "WHERE tenant_id = $1 AND scope_id = $2 AND name = $3",
                        tid,
                        sid,
                        ent["name"],
                    )
                    if erow is not None:
                        eid = int(erow["id"])
                        linked_eids.add(eid)
                        await conn.execute(
                            "UPDATE v3_entities SET mention_count = GREATEST(mention_count - 1, 0) "
                            "WHERE id = $1 AND tenant_id = $2 AND scope_id = $3",
                            eid,
                            tid,
                            sid,
                        )

            for eid in linked_eids:
                await conn.execute(
                    "DELETE FROM v3_entities "
                    "WHERE id = $1 AND tenant_id = $2 AND scope_id = $3 "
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
                    eid,
                    tid,
                    sid,
                )

            rem_cnt = await conn.fetchval(
                "SELECT COUNT(*) FROM v3_chunks "
                "WHERE tenant_id = $1 AND scope_id = $2 AND suppressed = 0",
                tid,
                sid,
            )
            if rem_cnt is not None and int(rem_cnt) == 0:
                await conn.execute(
                    "DELETE FROM v3_entities "
                    "WHERE tenant_id = $1 AND scope_id = $2 "
                    "AND NOT EXISTS ("
                    "  SELECT 1 FROM v3_facts f "
                    "  WHERE f.entity_id = v3_entities.id"
                    ") "
                    "AND NOT EXISTS ("
                    "  SELECT 1 FROM v3_relationships r "
                    "  WHERE r.source_entity_id = v3_entities.id "
                    "     OR r.target_entity_id = v3_entities.id"
                    ")",
                    tid,
                    sid,
                )
        self._write_epoch += 1
        return True

    # ------------------------------------------------------------------
    # 3. get_chunk
    # ------------------------------------------------------------------

    async def get_chunk(
        self,
        chunk_id: str,
        *,
        tenant_id: str,
        scope_id: str | None = None,
        include_suppressed: bool = False,
    ) -> ChunkRecord | None:
        tid = (tenant_id or "").strip()
        if not tid:
            raise ValueError("tenant_id must be a non-empty string")
        pool = self._require_pool()
        params: list[Any] = [chunk_id, tid]
        sql = "SELECT * FROM v3_chunks WHERE id = $1 AND tenant_id = $2"
        if scope_id is not None:
            _, sid = validate_tenant_scope(tid, scope_id)
            params.append(sid)
            sql += f" AND scope_id = ${len(params)}"
        if not include_suppressed:
            sql += " AND suppressed = 0"
        async with pool.acquire() as conn:
            row = await conn.fetchrow(sql, *params)
        return _chunk_from_record(row) if row is not None else None

    # ------------------------------------------------------------------
    # 4. search_vector
    # ------------------------------------------------------------------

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
        if limit <= 0:
            return []
        tid, clean_scopes = validate_read_scopes(tenant_id, scopes)
        vec_lit = _format_pgvector(query_vector)
        params: list[Any] = [vec_lit, tid, clean_scopes, len(query_vector)]
        extra_clauses: list[str] = []
        if not include_quarantined:
            extra_clauses.append("c.trust_tier <> 'T3_QUARANTINED'")
        if kind:
            params.append(kind)
            extra_clauses.append(f"c.kind = ${len(params)}")
        bt_sql, bt_params = _pg_bitemporal_chunk_clause(
            "c", as_of=as_of, valid_at=valid_at, param_idx=len(params) + 1
        )
        params.extend(bt_params)
        extra_clauses.append(bt_sql)
        params.append(limit)
        limit_idx = len(params)
        extra_sql = " AND " + " AND ".join(extra_clauses) if extra_clauses else ""

        pool = self._require_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT c.*, (1.0 - (v.embedding <=> $1::vector)) AS sim_score
                FROM v3_chunk_vectors v
                JOIN v3_chunks c ON c.id = v.chunk_id
                WHERE v.tenant_id = $2
                  AND v.scope_id = ANY($3::text[])
                  AND v.vector_dim = $4
                  AND c.tenant_id = $2
                  AND c.scope_id = ANY($3::text[])
                  AND c.suppressed = 0{extra_sql}
                ORDER BY v.embedding <=> $1::vector ASC
                LIMIT ${limit_idx}
                """,
                *params,
            )

        return [
            ChunkHit(
                chunk=_chunk_from_record(r),
                score=round(float(r["sim_score"]), 6),
                channel="vector",
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # 5. search_fts
    # ------------------------------------------------------------------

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
        if limit <= 0:
            return []
        tid, clean_scopes = validate_read_scopes(tenant_id, scopes)
        tsq = _pg_tsquery_or(query)
        if not tsq:
            return []
        params: list[Any] = [tsq, tid, clean_scopes]
        extra_clauses: list[str] = []
        if not include_quarantined:
            extra_clauses.append("c.trust_tier <> 'T3_QUARANTINED'")
        if kind:
            params.append(kind)
            extra_clauses.append(f"c.kind = ${len(params)}")
        bt_sql, bt_params = _pg_bitemporal_chunk_clause(
            "c", as_of=as_of, valid_at=valid_at, param_idx=len(params) + 1
        )
        params.extend(bt_params)
        extra_clauses.append(bt_sql)
        params.append(limit)
        limit_idx = len(params)
        extra_sql = " AND " + " AND ".join(extra_clauses) if extra_clauses else ""

        pool = self._require_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT c.*,
                       GREATEST(
                           ts_rank_cd(c.fts_vector, to_tsquery('english', $1)),
                           ts_rank_cd(c.fts_vector_simple, to_tsquery('simple', $1))
                       ) * 32.0 AS bm25_score
                FROM v3_chunks c
                WHERE c.tenant_id = $2
                  AND c.scope_id = ANY($3::text[])
                  AND c.suppressed = 0{extra_sql}
                  AND (
                      c.fts_vector @@ to_tsquery('english', $1)
                      OR c.fts_vector_simple @@ to_tsquery('simple', $1)
                  )
                ORDER BY bm25_score DESC
                LIMIT ${limit_idx}
                """,
                *params,
            )

        return [
            ChunkHit(
                chunk=_chunk_from_record(r),
                score=round(float(r["bm25_score"]), 6),
                channel="fts",
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # 6. search_needles
    # ------------------------------------------------------------------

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
        if limit <= 0:
            return []
        tid, clean_scopes = validate_read_scopes(tenant_id, scopes)
        clean_tokens = list(dict.fromkeys(str(t).strip() for t in tokens if str(t).strip()))
        if not clean_tokens:
            return []
        params: list[Any] = [tid, clean_scopes, clean_tokens]
        extra_clauses: list[str] = []
        if not include_quarantined:
            extra_clauses.append("c.trust_tier <> 'T3_QUARANTINED'")
        if kind:
            params.append(kind)
            extra_clauses.append(f"c.kind = ${len(params)}")
        bt_sql, bt_params = _pg_bitemporal_chunk_clause(
            "c", as_of=as_of, valid_at=valid_at, param_idx=len(params) + 1
        )
        params.extend(bt_params)
        extra_clauses.append(bt_sql)
        params.append(limit)
        limit_idx = len(params)
        extra_sql = " AND " + " AND ".join(extra_clauses) if extra_clauses else ""

        pool = self._require_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT c.*, COUNT(DISTINCT n.token) AS match_count
                FROM v3_needles n
                JOIN v3_chunks c ON c.id = n.chunk_id
                WHERE n.tenant_id = $1
                  AND n.scope_id = ANY($2::text[])
                  AND n.token = ANY($3::text[])
                  AND c.tenant_id = $1
                  AND c.scope_id = ANY($2::text[])
                  AND c.suppressed = 0{extra_sql}
                GROUP BY c.id
                ORDER BY match_count DESC, c.ingested_at DESC
                LIMIT ${limit_idx}
                """,
                *params,
            )

        denom = float(len(clean_tokens))
        return [
            ChunkHit(
                chunk=_chunk_from_record(r),
                score=round(float(r["match_count"]) / denom, 6),
                channel="needle",
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # 7. upsert_entity
    # ------------------------------------------------------------------

    async def upsert_entity(
        self,
        name: str,
        *,
        tenant_id: str,
        scope_id: str,
        entity_type: str = "concept",
        metadata: dict[str, Any] | None = None,
    ) -> EntityRecord:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("entity name must be non-empty")
        now_iso = now_utc_iso()
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                """
                INSERT INTO v3_entities (
                    tenant_id, scope_id, name, entity_type, mention_count,
                    metadata_json, first_seen, last_seen
                ) VALUES ($1, $2, $3, $4, 1, $5, $6, $7)
                ON CONFLICT (tenant_id, scope_id, name) DO UPDATE SET
                    mention_count = v3_entities.mention_count + 1,
                    entity_type = CASE
                        WHEN EXCLUDED.entity_type <> 'concept' THEN EXCLUDED.entity_type
                        ELSE v3_entities.entity_type
                    END,
                    metadata_json = CASE
                        WHEN EXCLUDED.metadata_json <> '{}' THEN EXCLUDED.metadata_json
                        ELSE v3_entities.metadata_json
                    END,
                    last_seen = EXCLUDED.last_seen
                RETURNING *
                """,
                tid,
                sid,
                clean_name,
                entity_type or "concept",
                meta_json,
                now_iso,
                now_iso,
            )
        self._write_epoch += 1
        if row is None:
            raise RuntimeError(f"Upserted entity {clean_name!r} not found")
        return _entity_from_record(row)

    # ------------------------------------------------------------------
    # 8. upsert_fact
    # ------------------------------------------------------------------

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
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        if not (fact_text or "").strip():
            raise ValueError("fact_text must be non-empty")
        now_iso = now_utc_iso()
        eff_valid_at = normalize_utc_iso(valid_at) if valid_at is not None else now_iso
        eff_invalid_at = normalize_utc_iso(invalid_at)

        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            # INIT-038/SPEC-004 (SECFIND-023): verify entity_id belongs to (tid, sid).
            owner = await conn.fetchrow(
                "SELECT 1 FROM v3_entities WHERE id = $1 AND tenant_id = $2 AND scope_id = $3",
                entity_id,
                tid,
                sid,
            )
            if owner is None:
                raise PermissionError(f"entity_id={entity_id} does not belong to ({tid}, {sid})")

            if supersedes_id is not None:
                prev = await conn.fetchrow(
                    "SELECT id, trust_tier FROM v3_facts "
                    "WHERE id = $1 AND tenant_id = $2 AND scope_id = $3",
                    supersedes_id,
                    tid,
                    sid,
                )
                if prev is None:
                    raise LookupError(f"supersedes_id={supersedes_id} not found in ({tid}, {sid})")
                assert_monotonic_supersession(trust_tier, TrustTier(str(prev["trust_tier"])))
                await conn.execute(
                    "UPDATE v3_facts "
                    "SET expired_at = COALESCE(expired_at, $1), "
                    "    invalid_at = COALESCE(NULLIF(invalid_at, ''), $2) "
                    "WHERE id = $3 AND tenant_id = $4 AND scope_id = $5",
                    now_iso,
                    eff_valid_at,
                    supersedes_id,
                    tid,
                    sid,
                )

            fid = await conn.fetchval(
                """
                INSERT INTO v3_facts (
                    tenant_id, scope_id, entity_id, subject, predicate, object,
                    fact_text, source_chunk_id, trust_tier, confidence,
                    valid_at, invalid_at, created_at, expired_at, supersedes_id, suppressed
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, NULL, $14, 0)
                RETURNING id
                """,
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
            )
            row = await conn.fetchrow(
                "SELECT f.*, e.name AS entity_name "
                "FROM v3_facts f "
                "JOIN v3_entities e ON e.id = f.entity_id "
                "AND e.tenant_id = f.tenant_id AND e.scope_id = f.scope_id "
                "WHERE f.id = $1 AND f.tenant_id = $2 AND f.scope_id = $3",
                fid,
                tid,
                sid,
            )
        self._write_epoch += 1
        if row is None:
            raise RuntimeError(f"Inserted fact {fid} not found")
        return _fact_from_record(row)

    # ------------------------------------------------------------------
    # 9. upsert_relationship
    # ------------------------------------------------------------------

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
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        rel_type = (relation_type or "").strip()
        if not rel_type:
            raise ValueError("relation_type must be non-empty")
        now_iso = now_utc_iso()
        eff_valid_at = normalize_utc_iso(valid_at) if valid_at is not None else now_iso
        eff_invalid_at = normalize_utc_iso(invalid_at)

        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            # INIT-038/SPEC-004 (SECFIND-023): verify both endpoint entities belong to (tid, sid).
            for label, eid in (
                ("source_entity_id", source_entity_id),
                ("target_entity_id", target_entity_id),
            ):
                owner = await conn.fetchrow(
                    "SELECT 1 FROM v3_entities WHERE id = $1 AND tenant_id = $2 AND scope_id = $3",
                    eid,
                    tid,
                    sid,
                )
                if owner is None:
                    raise PermissionError(f"{label}={eid} does not belong to ({tid}, {sid})")

            target_prev_id = supersedes_id
            existing_active = await conn.fetchrow(
                "SELECT id, trust_tier FROM v3_relationships "
                "WHERE tenant_id = $1 AND scope_id = $2 "
                "AND source_entity_id = $3 AND target_entity_id = $4 "
                "AND relation_type = $5 AND expired_at IS NULL AND suppressed = 0",
                tid,
                sid,
                source_entity_id,
                target_entity_id,
                rel_type,
            )

            if target_prev_id is not None:
                prev = await conn.fetchrow(
                    "SELECT id, trust_tier FROM v3_relationships "
                    "WHERE id = $1 AND tenant_id = $2 AND scope_id = $3",
                    target_prev_id,
                    tid,
                    sid,
                )
                if prev is None:
                    raise LookupError(f"supersedes_id={target_prev_id} not found in ({tid}, {sid})")
                assert_monotonic_supersession(trust_tier, TrustTier(str(prev["trust_tier"])))
                await conn.execute(
                    "UPDATE v3_relationships "
                    "SET expired_at = COALESCE(expired_at, $1), "
                    "    invalid_at = COALESCE(NULLIF(invalid_at, ''), $2) "
                    "WHERE id = $3 AND tenant_id = $4 AND scope_id = $5",
                    now_iso,
                    eff_valid_at,
                    target_prev_id,
                    tid,
                    sid,
                )
                if existing_active is not None and int(existing_active["id"]) != target_prev_id:
                    assert_monotonic_supersession(
                        trust_tier, TrustTier(str(existing_active["trust_tier"]))
                    )
                    await conn.execute(
                        "UPDATE v3_relationships "
                        "SET expired_at = $1, invalid_at = COALESCE(NULLIF(invalid_at, ''), $2) "
                        "WHERE id = $3",
                        now_iso,
                        eff_valid_at,
                        int(existing_active["id"]),
                    )
            elif existing_active is not None and supersede_existing:
                assert_monotonic_supersession(
                    trust_tier, TrustTier(str(existing_active["trust_tier"]))
                )
                target_prev_id = int(existing_active["id"])
                await conn.execute(
                    "UPDATE v3_relationships "
                    "SET expired_at = $1, invalid_at = COALESCE(NULLIF(invalid_at, ''), $2) "
                    "WHERE id = $3",
                    now_iso,
                    eff_valid_at,
                    target_prev_id,
                )
            elif existing_active is not None:
                assert_monotonic_supersession(
                    trust_tier, TrustTier(str(existing_active["trust_tier"]))
                )
                rid = int(existing_active["id"])
                await conn.execute(
                    "UPDATE v3_relationships "
                    "SET evidence = CASE WHEN $1 <> '' THEN $1 ELSE evidence END, "
                    "    source_chunk_id = CASE WHEN $2 <> '' THEN $2 ELSE source_chunk_id END, "
                    "    confidence = LEAST(confidence + 0.05, 1.0) "
                    "WHERE id = $3",
                    evidence,
                    source_chunk_id,
                    rid,
                )
                row = await conn.fetchrow(
                    "SELECT r.*, e1.name AS source_name, e2.name AS target_name "
                    "FROM v3_relationships r "
                    "JOIN v3_entities e1 ON e1.id = r.source_entity_id "
                    "AND e1.tenant_id = r.tenant_id AND e1.scope_id = r.scope_id "
                    "JOIN v3_entities e2 ON e2.id = r.target_entity_id "
                    "AND e2.tenant_id = r.tenant_id AND e2.scope_id = r.scope_id "
                    "WHERE r.id = $1 AND r.tenant_id = $2 AND r.scope_id = $3",
                    rid,
                    tid,
                    sid,
                )
                if row is None:
                    raise RuntimeError(f"Updated relationship {rid} not found")
                return _rel_from_record(row)

            rid = await conn.fetchval(
                """
                INSERT INTO v3_relationships (
                    tenant_id, scope_id, source_entity_id, target_entity_id,
                    relation_type, evidence, source_chunk_id, trust_tier,
                    confidence, valid_at, invalid_at, created_at, expired_at,
                    supersedes_id, suppressed
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, NULL, $13, 0)
                RETURNING id
                """,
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
            )
            row = await conn.fetchrow(
                "SELECT r.*, e1.name AS source_name, e2.name AS target_name "
                "FROM v3_relationships r "
                "JOIN v3_entities e1 ON e1.id = r.source_entity_id "
                "AND e1.tenant_id = r.tenant_id AND e1.scope_id = r.scope_id "
                "JOIN v3_entities e2 ON e2.id = r.target_entity_id "
                "AND e2.tenant_id = r.tenant_id AND e2.scope_id = r.scope_id "
                "WHERE r.id = $1 AND r.tenant_id = $2 AND r.scope_id = $3",
                rid,
                tid,
                sid,
            )
        self._write_epoch += 1
        if row is None:
            raise RuntimeError(f"Inserted relationship {rid} not found")
        return _rel_from_record(row)

    # ------------------------------------------------------------------
    # 10. query_graph_neighborhood
    # ------------------------------------------------------------------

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
        tid, clean_scopes = validate_read_scopes(tenant_id, scopes)
        seed_eids: set[int] = {int(e) for e in seed_entity_ids}
        pool = self._require_pool()

        async with pool.acquire() as conn:
            clean_terms = [t.strip() for t in seed_terms if t and len(t.strip()) >= 2][:16]
            for term in clean_terms:
                escaped = escape_like_pattern(term)
                rows = await conn.fetch(
                    "SELECT id FROM v3_entities "
                    "WHERE tenant_id = $1 AND scope_id = ANY($2::text[]) "
                    "AND name ILIKE $3 ESCAPE '\\' "
                    "ORDER BY mention_count DESC LIMIT 5",
                    tid,
                    clean_scopes,
                    f"%{escaped}%",
                )
                for r in rows:
                    seed_eids.add(int(r["id"]))

            seed_trust_sql = "" if include_quarantined else " AND trust_tier <> 'T3_QUARANTINED'"
            clean_cids = [c.strip() for c in seed_chunk_ids if c and c.strip()][:24]
            if clean_cids:
                f_rows = await conn.fetch(
                    "SELECT DISTINCT entity_id FROM v3_facts "
                    "WHERE tenant_id = $1 AND scope_id = ANY($2::text[]) "
                    f"AND source_chunk_id = ANY($3::text[]) AND suppressed = 0{seed_trust_sql}",
                    tid,
                    clean_scopes,
                    clean_cids,
                )
                for r in f_rows:
                    seed_eids.add(int(r["entity_id"]))
                r_rows = await conn.fetch(
                    "SELECT source_entity_id, target_entity_id FROM v3_relationships "
                    "WHERE tenant_id = $1 AND scope_id = ANY($2::text[]) "
                    f"AND source_chunk_id = ANY($3::text[]) AND suppressed = 0{seed_trust_sql}",
                    tid,
                    clean_scopes,
                    clean_cids,
                )
                for r in r_rows:
                    seed_eids.add(int(r["source_entity_id"]))
                    seed_eids.add(int(r["target_entity_id"]))

            if not seed_eids:
                return GraphNeighborhood(entities=[], facts=[], relationships=[])

            visited_eids: set[int] = set()
            frontier: list[int] = sorted(seed_eids)
            facts_by_id: dict[int, FactRecord] = {}
            rels_by_id: dict[int, RelationshipRecord] = {}
            trust_fact_sql = "" if include_quarantined else " AND f.trust_tier <> 'T3_QUARANTINED'"
            trust_rel_sql = "" if include_quarantined else " AND r.trust_tier <> 'T3_QUARANTINED'"

            hops = max(1, min(int(max_hops), 3))
            for hop in range(hops):
                unvisited = [eid for eid in frontier if eid not in visited_eids]
                if not unvisited:
                    break
                visited_eids.update(unvisited)

                f_bt_sql, f_bt_params = _pg_bitemporal_graph_clause(
                    "f", as_of=as_of, valid_at=valid_at, param_idx=4
                )
                f_limit_idx = 4 + len(f_bt_params)
                f_rows = await conn.fetch(
                    f"SELECT f.*, e.name AS entity_name "
                    f"FROM v3_facts f JOIN v3_entities e ON e.id = f.entity_id "
                    f"WHERE f.tenant_id = $1 AND f.scope_id = ANY($2::text[]) "
                    f"AND f.entity_id = ANY($3::int[]) AND f.suppressed = 0 "
                    f"AND {f_bt_sql}{trust_fact_sql} "
                    f"ORDER BY f.confidence DESC, f.created_at DESC LIMIT ${f_limit_idx}",
                    tid,
                    clean_scopes,
                    unvisited,
                    *f_bt_params,
                    limit,
                )
                for fr in f_rows:
                    fid = int(fr["id"])
                    if fid not in facts_by_id:
                        facts_by_id[fid] = _fact_from_record(fr)

                r_bt_sql, r_bt_params = _pg_bitemporal_graph_clause(
                    "r", as_of=as_of, valid_at=valid_at, param_idx=4
                )
                r_limit_idx = 4 + len(r_bt_params)
                r_rows = await conn.fetch(
                    f"SELECT r.*, e1.name AS source_name, e2.name AS target_name "
                    f"FROM v3_relationships r "
                    f"JOIN v3_entities e1 ON e1.id = r.source_entity_id "
                    f"JOIN v3_entities e2 ON e2.id = r.target_entity_id "
                    f"WHERE r.tenant_id = $1 AND r.scope_id = ANY($2::text[]) "
                    f"AND (r.source_entity_id = ANY($3::int[]) OR r.target_entity_id = ANY($3::int[])) "
                    f"AND r.suppressed = 0 "
                    f"AND {r_bt_sql}{trust_rel_sql} "
                    f"ORDER BY r.confidence DESC, r.created_at DESC LIMIT ${r_limit_idx}",
                    tid,
                    clean_scopes,
                    unvisited,
                    *r_bt_params,
                    limit,
                )
                next_frontier: set[int] = set()
                for rr in r_rows:
                    rid = int(rr["id"])
                    if rid not in rels_by_id:
                        rels_by_id[rid] = _rel_from_record(rr, hop=hop)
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
            ent_rows = await conn.fetch(
                "SELECT * FROM v3_entities "
                "WHERE tenant_id = $1 AND scope_id = ANY($2::text[]) AND id = ANY($3::int[]) "
                "ORDER BY mention_count DESC",
                tid,
                clean_scopes,
                all_eids,
            )

        return GraphNeighborhood(
            entities=[_entity_from_record(r) for r in ent_rows],
            facts=list(facts_by_id.values())[:limit],
            relationships=list(rels_by_id.values())[:limit],
        )

    # ------------------------------------------------------------------
    # 11. list_scope_inventory
    # ------------------------------------------------------------------

    async def list_scope_inventory(
        self,
        *,
        tenant_id: str,
        scope_id: str | None = None,
        limit: int = 50,
        include_suppressed: bool = False,
        include_quarantined: bool = False,
    ) -> ScopeInventory:
        tid = (tenant_id or "").strip()
        if not tid:
            raise ValueError("tenant_id must be a non-empty string")
        params: list[Any] = [tid]
        where_parts = ["tenant_id = $1"]
        effective_scope = "*"
        if scope_id is not None:
            _, sid = validate_tenant_scope(tid, scope_id)
            params.append(sid)
            where_parts.append(f"scope_id = ${len(params)}")
            effective_scope = sid
        base_where = " AND ".join(where_parts)
        list_where = base_where + ("" if include_suppressed else " AND suppressed = 0")
        chunk_where = list_where + (
            "" if include_quarantined else " AND trust_tier != 'T3_QUARANTINED'"
        )
        limit_idx = len(params) + 1

        pool = self._require_pool()
        async with pool.acquire() as conn:
            total_chunks = int(
                await conn.fetchval(f"SELECT COUNT(*) FROM v3_chunks WHERE {base_where}", *params)
                or 0
            )
            active_chunks = int(
                await conn.fetchval(
                    f"SELECT COUNT(*) FROM v3_chunks WHERE {base_where} "
                    "AND suppressed = 0 AND superseded_at IS NULL",
                    *params,
                )
                or 0
            )
            quarantined_chunks = int(
                await conn.fetchval(
                    f"SELECT COUNT(*) FROM v3_chunks WHERE {base_where} "
                    "AND suppressed = 0 AND trust_tier = 'T3_QUARANTINED'",
                    *params,
                )
                or 0
            )
            suppressed_chunks = int(
                await conn.fetchval(
                    f"SELECT COUNT(*) FROM v3_chunks WHERE {base_where} AND suppressed = 1",
                    *params,
                )
                or 0
            )
            entity_count = int(
                await conn.fetchval(f"SELECT COUNT(*) FROM v3_entities WHERE {base_where}", *params)
                or 0
            )
            active_facts = int(
                await conn.fetchval(
                    f"SELECT COUNT(*) FROM v3_facts WHERE {base_where} "
                    "AND suppressed = 0 AND expired_at IS NULL",
                    *params,
                )
                or 0
            )
            active_rels = int(
                await conn.fetchval(
                    f"SELECT COUNT(*) FROM v3_relationships WHERE {base_where} "
                    "AND suppressed = 0 AND expired_at IS NULL",
                    *params,
                )
                or 0
            )
            tier_rows = await conn.fetch(
                f"SELECT trust_tier, COUNT(*) AS cnt FROM v3_chunks WHERE {list_where} "
                "GROUP BY trust_tier",
                *params,
            )
            chunk_rows = await conn.fetch(
                f"SELECT * FROM v3_chunks WHERE {chunk_where} "
                f"ORDER BY ingested_at DESC LIMIT ${limit_idx}",
                *params,
                max(1, int(limit)),
            )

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
            chunks=[_chunk_from_record(r) for r in chunk_rows],
        )

    # ------------------------------------------------------------------
    # 12. record_audit_event
    # ------------------------------------------------------------------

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
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        eid = f"aud_{uuid.uuid4().hex[:16]}"
        now_iso = now_utc_iso()
        payload_dict = dict(payload or {})
        payload_json = json.dumps(payload_dict, sort_keys=True, separators=(",", ":"))

        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            # INIT-038/SPEC-004 (SECFIND-023): serialize per-(tenant, scope) audit
            # chain appends across concurrent workers/replicas so prev_hash never forks.
            await conn.execute(
                "SELECT pg_advisory_xact_lock(hashtext($1), hashtext($2))",
                tid,
                sid,
            )
            prev_row = await conn.fetchrow(
                "SELECT entry_hash FROM v3_audit_events "
                "WHERE tenant_id = $1 AND scope_id = $2 "
                "ORDER BY created_at DESC, id DESC LIMIT 1",
                tid,
                sid,
            )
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
            await conn.execute(
                """
                INSERT INTO v3_audit_events (
                    id, tenant_id, scope_id, actor_id, action, target_id,
                    payload_json, prev_hash, entry_hash, created_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                """,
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

    # ------------------------------------------------------------------
    # Consolidation queue & budget helpers (SPEC-014, FOR UPDATE SKIP LOCKED)
    # ------------------------------------------------------------------

    async def enqueue_consolidation(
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
        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO v3_consolidation_queue (
                    id, tenant_id, scope_id, session_id, chunk_id, status, created_at
                ) VALUES ($1, $2, $3, $4, $5, 'pending', $6)
                """,
                qid,
                tid,
                sid,
                session_id,
                chunk_id,
                now_iso,
            )
        return qid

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
            else now_iso
        )
        assert debounce_cutoff is not None
        eff_limit = max(1, int(limit))
        pool = self._require_pool()

        async with pool.acquire() as conn, conn.transaction():
            # Scoped stale-claim reclaim with retry_count increment & failure cap.
            if session_id:
                await conn.execute(
                    """
                    UPDATE v3_consolidation_queue
                    SET retry_count = retry_count + 1,
                        status = CASE WHEN retry_count + 1 >= $1 THEN 'failed' ELSE 'pending' END,
                        error = CASE WHEN retry_count + 1 >= $1 THEN 'claim_lease_expired_max_retries' ELSE error END,
                        claimed_by = '',
                        claimed_at = NULL
                    WHERE tenant_id = $2 AND scope_id = $3 AND session_id = $4
                      AND status = 'claimed' AND claimed_at < $5
                    """,
                    eff_max_retries,
                    tid,
                    sid,
                    session_id,
                    stale_cutoff,
                )
                q_rows = await conn.fetch(
                    """
                    UPDATE v3_consolidation_queue
                    SET status = 'claimed', claimed_by = $1, claimed_at = $2
                    WHERE id IN (
                        SELECT id FROM v3_consolidation_queue
                        WHERE tenant_id = $3 AND scope_id = $4 AND session_id = $5
                          AND status = 'pending' AND created_at <= $6
                        ORDER BY created_at ASC
                        LIMIT $7
                        FOR UPDATE SKIP LOCKED
                    )
                    RETURNING id, chunk_id, session_id
                    """,
                    worker_id,
                    now_iso,
                    tid,
                    sid,
                    session_id,
                    debounce_cutoff,
                    eff_limit,
                )
            else:
                await conn.execute(
                    """
                    UPDATE v3_consolidation_queue
                    SET retry_count = retry_count + 1,
                        status = CASE WHEN retry_count + 1 >= $1 THEN 'failed' ELSE 'pending' END,
                        error = CASE WHEN retry_count + 1 >= $1 THEN 'claim_lease_expired_max_retries' ELSE error END,
                        claimed_by = '',
                        claimed_at = NULL
                    WHERE tenant_id = $2 AND scope_id = $3
                      AND status = 'claimed' AND claimed_at < $4
                    """,
                    eff_max_retries,
                    tid,
                    sid,
                    stale_cutoff,
                )
                # Single-statement CTE picks an uncontended session via FOR UPDATE SKIP LOCKED
                # so concurrent workers claim distinct sessions without starving each other.
                q_rows = await conn.fetch(
                    """
                    WITH candidate_session AS (
                        SELECT session_id
                        FROM v3_consolidation_queue
                        WHERE tenant_id = $3 AND scope_id = $4
                          AND status = 'pending' AND created_at <= $5
                        ORDER BY created_at ASC
                        LIMIT 1
                        FOR UPDATE SKIP LOCKED
                    ),
                    to_claim AS (
                        SELECT q.id
                        FROM v3_consolidation_queue q
                        JOIN candidate_session cs ON cs.session_id = q.session_id
                        WHERE q.tenant_id = $3 AND q.scope_id = $4
                          AND q.status = 'pending' AND q.created_at <= $5
                        ORDER BY q.created_at ASC
                        LIMIT $6
                        FOR UPDATE SKIP LOCKED
                    )
                    UPDATE v3_consolidation_queue q
                    SET status = 'claimed', claimed_by = $1, claimed_at = $2
                    FROM to_claim tc
                    WHERE q.id = tc.id
                    RETURNING q.id, q.chunk_id, q.session_id
                    """,
                    worker_id,
                    now_iso,
                    tid,
                    sid,
                    debounce_cutoff,
                    eff_limit,
                )

            if not q_rows:
                return []

            chunk_ids = [str(r["chunk_id"]) for r in q_rows]
            c_rows = await conn.fetch(
                "SELECT * FROM v3_chunks WHERE id = ANY($1::text[]) AND tenant_id = $2 AND scope_id = $3",
                chunk_ids,
                tid,
                sid,
            )
            by_cid = {str(r["id"]): _chunk_from_record(r) for r in c_rows}

        claimed: list[tuple[str, str, ChunkRecord]] = []
        for qr in q_rows:
            ch = by_cid.get(str(qr["chunk_id"]))
            if ch is not None:
                claimed.append((str(qr["id"]), str(qr["session_id"]), ch))
        return claimed

    async def complete_consolidation_batch(
        self, queue_ids: Sequence[str], *, worker_id: str | None = None
    ) -> int:
        ids = [str(q) for q in queue_ids if q]
        if not ids:
            return 0
        now_iso = now_utc_iso()
        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            if worker_id is not None:
                status = await conn.execute(
                    "UPDATE v3_consolidation_queue SET status = 'completed', completed_at = $1 "
                    "WHERE id = ANY($2::text[]) AND status = 'claimed' AND claimed_by = $3",
                    now_iso,
                    ids,
                    worker_id,
                )
            else:
                status = await conn.execute(
                    "UPDATE v3_consolidation_queue SET status = 'completed', completed_at = $1 "
                    "WHERE id = ANY($2::text[]) AND status = 'claimed'",
                    now_iso,
                    ids,
                )
        try:
            return int(str(status).rsplit(" ", 1)[-1])
        except (ValueError, AttributeError):
            return 0

    async def release_consolidation_batch(
        self,
        queue_ids: Sequence[str],
        *,
        error: str = "",
        max_retries: int = 3,
        worker_id: str | None = None,
        defer: bool = False,
    ) -> int:
        ids = [str(q) for q in queue_ids if q]
        if not ids:
            return 0
        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            if defer:
                if worker_id is not None:
                    status = await conn.execute(
                        """
                        UPDATE v3_consolidation_queue
                        SET status = 'pending',
                            error = $1,
                            claimed_by = '',
                            claimed_at = NULL
                        WHERE id = ANY($2::text[]) AND status = 'claimed' AND claimed_by = $3
                        """,
                        error[:1000],
                        ids,
                        worker_id,
                    )
                else:
                    status = await conn.execute(
                        """
                        UPDATE v3_consolidation_queue
                        SET status = 'pending',
                            error = $1,
                            claimed_by = '',
                            claimed_at = NULL
                        WHERE id = ANY($2::text[]) AND status = 'claimed'
                        """,
                        error[:1000],
                        ids,
                    )
            else:
                if worker_id is not None:
                    status = await conn.execute(
                        """
                        UPDATE v3_consolidation_queue
                        SET retry_count = retry_count + 1,
                            error = $1,
                            status = CASE WHEN retry_count + 1 >= $2 THEN 'failed' ELSE 'pending' END,
                            claimed_by = '',
                            claimed_at = NULL
                        WHERE id = ANY($3::text[]) AND status = 'claimed' AND claimed_by = $4
                        """,
                        error[:1000],
                        max(1, int(max_retries)),
                        ids,
                        worker_id,
                    )
                else:
                    status = await conn.execute(
                        """
                        UPDATE v3_consolidation_queue
                        SET retry_count = retry_count + 1,
                            error = $1,
                            status = CASE WHEN retry_count + 1 >= $2 THEN 'failed' ELSE 'pending' END,
                            claimed_by = '',
                            claimed_at = NULL
                        WHERE id = ANY($3::text[]) AND status = 'claimed'
                        """,
                        error[:1000],
                        max(1, int(max_retries)),
                        ids,
                    )
        try:
            return int(str(status).rsplit(" ", 1)[-1])
        except (ValueError, AttributeError):
            return 0

    async def get_consolidation_usage(
        self,
        *,
        tenant_id: str,
        scope_id: str,
        session_id: str,
        day_utc: str,
    ) -> tuple[int, int]:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        pool = self._require_pool()
        async with pool.acquire() as conn:
            sess_tok = await conn.fetchval(
                "SELECT COALESCE(SUM(tokens_used), 0) FROM v3_consolidation_usage "
                "WHERE day_utc = $1 AND tenant_id = $2 AND scope_id = $3 AND session_id = $4",
                day_utc,
                tid,
                sid,
                session_id,
            )
            day_tok = await conn.fetchval(
                "SELECT COALESCE(SUM(tokens_used), 0) FROM v3_consolidation_usage "
                "WHERE day_utc = $1 AND tenant_id = $2",
                day_utc,
                tid,
            )
        return int(sess_tok or 0), int(day_tok or 0)

    async def record_consolidation_usage(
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
        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO v3_consolidation_usage (
                    day_utc, tenant_id, scope_id, session_id, tokens_used, calls_used, updated_at
                ) VALUES ($1, $2, $3, $4, $5, 1, $6)
                ON CONFLICT (day_utc, tenant_id, scope_id, session_id) DO UPDATE SET
                    tokens_used = v3_consolidation_usage.tokens_used + EXCLUDED.tokens_used,
                    calls_used = v3_consolidation_usage.calls_used + 1,
                    updated_at = EXCLUDED.updated_at
                """,
                day_utc,
                tid,
                sid,
                session_id,
                max(0, int(tokens_used)),
                now_iso,
            )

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
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        now_iso = now_utc_iso()
        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                "SELECT trust_tier, suppressed FROM v3_chunks "
                "WHERE id = $1 AND tenant_id = $2 AND scope_id = $3",
                chunk_id,
                tid,
                sid,
            )
            if row is None or bool(row["suppressed"]):
                return
            if challenger_tier is not None:
                assert_monotonic_supersession(challenger_tier, TrustTier(str(row["trust_tier"])))
            await conn.execute(
                "UPDATE v3_chunks SET l0 = $1, l1 = $2, updated_at = $3 "
                "WHERE id = $4 AND tenant_id = $5 AND scope_id = $6",
                l0,
                l1,
                now_iso,
                chunk_id,
                tid,
                sid,
            )
        self._write_epoch += 1

    async def apply_consolidation_batch(
        self, plan: ConsolidationBatchWritePlan
    ) -> ConsolidationApplyStats:
        """Apply an entire validated consolidation batch inside ONE atomic Postgres transaction."""
        tid, sid = validate_tenant_scope(plan.tenant_id, plan.scope_id)
        now_iso = now_utc_iso()
        stats = ConsolidationApplyStats()
        pool = self._require_pool()

        async with pool.acquire() as conn, conn.transaction():
            q_ids = [str(q) for q in plan.queue_ids if q]
            if q_ids:
                owned = int(
                    await conn.fetchval(
                        "SELECT COUNT(*) FROM v3_consolidation_queue "
                        "WHERE id = ANY($1::text[]) AND status = 'claimed' AND claimed_by = $2",
                        q_ids,
                        plan.worker_id,
                    )
                    or 0
                )
                if owned != len(q_ids):
                    raise RuntimeError(
                        f"consolidation_lease_lost: worker {plan.worker_id!r} owns "
                        f"{owned}/{len(q_ids)} rows"
                    )

            entity_ids: dict[str, int] = {}

            async def _ensure_ent(name: str, entity_type: str = "concept") -> int:
                key = name.lower()
                if key in entity_ids:
                    return entity_ids[key]
                eid_val = await conn.fetchval(
                    """
                    INSERT INTO v3_entities (
                        tenant_id, scope_id, name, entity_type, mention_count,
                        metadata_json, first_seen, last_seen
                    ) VALUES ($1, $2, $3, $4, 1, '{}', $5, $6)
                    ON CONFLICT (tenant_id, scope_id, name) DO UPDATE SET
                        mention_count = v3_entities.mention_count + 1,
                        entity_type = CASE
                            WHEN EXCLUDED.entity_type <> 'concept' THEN EXCLUDED.entity_type
                            ELSE v3_entities.entity_type
                        END,
                        last_seen = EXCLUDED.last_seen
                    RETURNING id
                    """,
                    tid,
                    sid,
                    name,
                    entity_type or "concept",
                    now_iso,
                    now_iso,
                )
                eid = int(eid_val)
                entity_ids[key] = eid
                stats.entities_upserted += 1
                return eid

            # 1. Chunk L0/L1 summaries (strict monotonic trust check).
            for s in plan.summaries:
                crow = await conn.fetchrow(
                    "SELECT trust_tier, suppressed FROM v3_chunks "
                    "WHERE id = $1 AND tenant_id = $2 AND scope_id = $3",
                    s.chunk_id,
                    tid,
                    sid,
                )
                if crow is None or bool(crow["suppressed"]):
                    continue
                try:
                    assert_monotonic_supersession(
                        s.challenger_tier, TrustTier(str(crow["trust_tier"]))
                    )
                except TrustTierViolationError:
                    stats.supersessions_blocked += 1
                    continue
                await conn.execute(
                    "UPDATE v3_chunks SET l0 = $1, l1 = $2, updated_at = $3 "
                    "WHERE id = $4 AND tenant_id = $5 AND scope_id = $6",
                    s.l0,
                    s.l1,
                    now_iso,
                    s.chunk_id,
                    tid,
                    sid,
                )
                stats.summaries_updated += 1

            # 2. Entities.
            for ent in plan.entities:
                await _ensure_ent(ent.name, ent.entity_type)

            # 3. Bi-temporal facts.
            for f in plan.facts:
                eff_valid_at = normalize_utc_iso(f.valid_at) if f.valid_at is not None else now_iso
                eff_invalid_at = normalize_utc_iso(f.invalid_at)
                sup_id = f.supersedes_id
                if sup_id is not None:
                    prev = await conn.fetchrow(
                        "SELECT id, trust_tier FROM v3_facts "
                        "WHERE id = $1 AND tenant_id = $2 AND scope_id = $3",
                        sup_id,
                        tid,
                        sid,
                    )
                    if prev is None:
                        logger.warning("consolidator.skip_missing_supersedes_fact: id=%s", sup_id)
                        stats.supersessions_blocked += 1
                        continue
                    try:
                        assert_monotonic_supersession(
                            f.trust_tier, TrustTier(str(prev["trust_tier"]))
                        )
                    except TrustTierViolationError:
                        stats.supersessions_blocked += 1
                        continue
                    await conn.execute(
                        "UPDATE v3_facts "
                        "SET expired_at = COALESCE(expired_at, $1), "
                        "    invalid_at = COALESCE(NULLIF(invalid_at, ''), $2) "
                        "WHERE id = $3 AND tenant_id = $4 AND scope_id = $5",
                        now_iso,
                        eff_valid_at,
                        sup_id,
                        tid,
                        sid,
                    )
                    stats.supersessions_applied += 1

                eid = await _ensure_ent(f.entity_name)
                await conn.execute(
                    """
                    INSERT INTO v3_facts (
                        tenant_id, scope_id, entity_id, subject, predicate, object,
                        fact_text, source_chunk_id, trust_tier, confidence,
                        valid_at, invalid_at, created_at, expired_at, supersedes_id, suppressed
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, NULL, $14, 0)
                    """,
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
                )
                stats.facts_upserted += 1

            # 4. Bi-temporal relationships.
            for r in plan.relationships:
                eff_valid_at = normalize_utc_iso(r.valid_at) if r.valid_at is not None else now_iso
                eff_invalid_at = normalize_utc_iso(r.invalid_at)
                src_eid = await _ensure_ent(r.source_name)
                tgt_eid = await _ensure_ent(r.target_name)
                existing_active = await conn.fetchrow(
                    "SELECT id, trust_tier FROM v3_relationships "
                    "WHERE tenant_id = $1 AND scope_id = $2 "
                    "AND source_entity_id = $3 AND target_entity_id = $4 "
                    "AND relation_type = $5 AND expired_at IS NULL AND suppressed = 0",
                    tid,
                    sid,
                    src_eid,
                    tgt_eid,
                    r.relation_type,
                )

                target_prev_id = r.supersedes_id
                if target_prev_id is not None:
                    prev_r = await conn.fetchrow(
                        "SELECT id, trust_tier FROM v3_relationships "
                        "WHERE id = $1 AND tenant_id = $2 AND scope_id = $3",
                        target_prev_id,
                        tid,
                        sid,
                    )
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
                    await conn.execute(
                        "UPDATE v3_relationships "
                        "SET expired_at = COALESCE(expired_at, $1), "
                        "    invalid_at = COALESCE(NULLIF(invalid_at, ''), $2) "
                        "WHERE id = $3 AND tenant_id = $4 AND scope_id = $5",
                        now_iso,
                        eff_valid_at,
                        target_prev_id,
                        tid,
                        sid,
                    )
                    if existing_active is not None and int(existing_active["id"]) != target_prev_id:
                        await conn.execute(
                            "UPDATE v3_relationships "
                            "SET expired_at = $1, invalid_at = COALESCE(NULLIF(invalid_at, ''), $2) "
                            "WHERE id = $3",
                            now_iso,
                            eff_valid_at,
                            int(existing_active["id"]),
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
                    await conn.execute(
                        "UPDATE v3_relationships "
                        "SET expired_at = $1, invalid_at = COALESCE(NULLIF(invalid_at, ''), $2) "
                        "WHERE id = $3",
                        now_iso,
                        eff_valid_at,
                        target_prev_id,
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
                    await conn.execute(
                        "UPDATE v3_relationships "
                        "SET evidence = CASE WHEN $1 <> '' THEN $1 ELSE evidence END, "
                        "    source_chunk_id = CASE WHEN $2 <> '' THEN $2 ELSE source_chunk_id END, "
                        "    confidence = LEAST(confidence + 0.05, 1.0) "
                        "WHERE id = $3",
                        r.evidence,
                        r.source_chunk_id,
                        int(existing_active["id"]),
                    )
                    stats.relationships_upserted += 1
                    continue

                await conn.execute(
                    """
                    INSERT INTO v3_relationships (
                        tenant_id, scope_id, source_entity_id, target_entity_id,
                        relation_type, evidence, source_chunk_id, trust_tier,
                        confidence, valid_at, invalid_at, created_at, expired_at,
                        supersedes_id, suppressed
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, NULL, $13, 0)
                    """,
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
                )
                stats.relationships_upserted += 1

            # 5. Explicit fact invalidations.
            for inv in plan.invalidations:
                frow = await conn.fetchrow(
                    "SELECT id, trust_tier FROM v3_facts "
                    "WHERE id = $1 AND tenant_id = $2 AND scope_id = $3 AND expired_at IS NULL",
                    inv.fact_id,
                    tid,
                    sid,
                )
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
                await conn.execute(
                    "UPDATE v3_facts SET expired_at = $1, "
                    "invalid_at = COALESCE(NULLIF(invalid_at, ''), $2) WHERE id = $3",
                    now_iso,
                    eff_inv,
                    inv.fact_id,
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
            # INIT-038/SPEC-004 (SECFIND-023): serialize per-(tenant, scope) audit
            # chain appends before reading prev_hash.
            await conn.execute(
                "SELECT pg_advisory_xact_lock(hashtext($1), hashtext($2))",
                tid,
                sid,
            )
            prev_row = await conn.fetchrow(
                "SELECT entry_hash FROM v3_audit_events "
                "WHERE tenant_id = $1 AND scope_id = $2 "
                "ORDER BY created_at DESC, id DESC LIMIT 1",
                tid,
                sid,
            )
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
            await conn.execute(
                """
                INSERT INTO v3_audit_events (
                    id, tenant_id, scope_id, actor_id, action, target_id,
                    payload_json, prev_hash, entry_hash, created_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                """,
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
            )

            # 7. Fenced queue completion inside the same transaction.
            if q_ids:
                status = await conn.execute(
                    "UPDATE v3_consolidation_queue SET status = 'completed', completed_at = $1 "
                    "WHERE id = ANY($2::text[]) AND status = 'claimed' AND claimed_by = $3",
                    now_iso,
                    q_ids,
                    plan.worker_id,
                )
                try:
                    stats.completed_queue_rows = int(str(status).rsplit(" ", 1)[-1])
                except (ValueError, AttributeError):
                    stats.completed_queue_rows = 0
                if stats.completed_queue_rows != len(q_ids):
                    raise RuntimeError("consolidation_lease_lost_on_commit")

        self._write_epoch += 1
        return stats

    async def invalidate_fact(
        self,
        fact_id: int,
        *,
        tenant_id: str,
        scope_id: str,
        challenger_tier: TrustTier,
        invalid_at: str | None = None,
    ) -> bool:
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        now_iso = now_utc_iso()
        eff_invalid = normalize_utc_iso(invalid_at) or now_iso
        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                "SELECT id, trust_tier FROM v3_facts "
                "WHERE id = $1 AND tenant_id = $2 AND scope_id = $3 AND expired_at IS NULL",
                fact_id,
                tid,
                sid,
            )
            if row is None:
                return False
            assert_monotonic_supersession(challenger_tier, TrustTier(str(row["trust_tier"])))
            await conn.execute(
                "UPDATE v3_facts SET expired_at = $1, "
                "invalid_at = COALESCE(NULLIF(invalid_at, ''), $2) WHERE id = $3",
                now_iso,
                eff_invalid,
                fact_id,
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
        tid, sid = validate_tenant_scope(tenant_id, scope_id)
        now_iso = now_utc_iso()
        eff_invalid = normalize_utc_iso(invalid_at) or now_iso
        pool = self._require_pool()
        async with pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                "SELECT id, trust_tier FROM v3_relationships "
                "WHERE id = $1 AND tenant_id = $2 AND scope_id = $3 AND expired_at IS NULL",
                relationship_id,
                tid,
                sid,
            )
            if row is None:
                return False
            assert_monotonic_supersession(challenger_tier, TrustTier(str(row["trust_tier"])))
            await conn.execute(
                "UPDATE v3_relationships SET expired_at = $1, "
                "invalid_at = COALESCE(NULLIF(invalid_at, ''), $2) WHERE id = $3",
                now_iso,
                eff_invalid,
                relationship_id,
            )
        self._write_epoch += 1
        return True
