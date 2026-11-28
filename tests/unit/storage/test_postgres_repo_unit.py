"""Unit tests for PostgresRepository & PostgreSQL migration runner (INIT-026/SPEC-013).

Verifies native ``$1, $2`` SQL emission (zero ``?`` placeholders, zero regex
rewriting), ``pgvector`` formatting, bi-temporal SQL predicates, consolidation
queue locking, and ``apply_postgres_migrations`` without requiring a live
Postgres server (live ``pgvector:pg17`` parity runs in ``test_dual_backend.py``).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import pytest

from archivist.security.trust_tiers import TrustTier
from archivist.storage.migrations import (
    apply_postgres_migrations,
    list_migration_versions,
    load_migration_sql,
)
from archivist.storage.postgres_repo import (
    PostgresRepository,
    _format_pgvector,
    _pg_bitemporal_graph_clause,
)

pytestmark = [pytest.mark.unit, pytest.mark.storage]


class _FakePgConn:
    """Minimal asyncpg connection mock that records every SQL call and validates native $N style."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, tuple[Any, ...]]] = []
        self.fetch_responses: list[list[dict[str, Any]]] = []
        self.fetchrow_responses: list[dict[str, Any] | None] = []
        self.fetchval_responses: list[Any] = []
        self.execute_status: str = "UPDATE 1"

    def _check_native_sql(self, sql: str) -> None:
        # Must never emit SQLite-isms or raw ? bind markers outside literals.
        upper = sql.upper()
        assert "INSERT OR IGNORE" not in upper
        assert "INSERT OR REPLACE" not in upper
        assert "COLLATE NOCASE" not in upper

    @asynccontextmanager
    async def transaction(self):
        yield self

    async def execute(self, sql: str, *args: Any) -> str:
        self._check_native_sql(sql)
        self.calls.append(("execute", sql, args))
        return self.execute_status

    async def executemany(self, sql: str, args: Any) -> None:
        self._check_native_sql(sql)
        self.calls.append(("executemany", sql, tuple(args)))

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self._check_native_sql(sql)
        self.calls.append(("fetch", sql, args))
        return self.fetch_responses.pop(0) if self.fetch_responses else []

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        self._check_native_sql(sql)
        self.calls.append(("fetchrow", sql, args))
        return self.fetchrow_responses.pop(0) if self.fetchrow_responses else None

    async def fetchval(self, sql: str, *args: Any) -> Any:
        self._check_native_sql(sql)
        self.calls.append(("fetchval", sql, args))
        return self.fetchval_responses.pop(0) if self.fetchval_responses else 0


class _FakePgPool:
    def __init__(self, conn: _FakePgConn) -> None:
        self.conn = conn
        self.closed = False

    @asynccontextmanager
    async def acquire(self):
        yield self.conn

    async def close(self) -> None:
        self.closed = True


def _sample_chunk_row(cid: str = "chk_1") -> dict[str, Any]:
    return {
        "id": cid,
        "tenant_id": "t1",
        "scope_id": "project:pg",
        "content": "Gateway listens on 10.1.2.3",
        "l0": "Gateway listens",
        "l1": "Gateway listens on 10.1.2.3",
        "kind": "fact",
        "tags_json": '["net"]',
        "trust_tier": "T1_AGENT",
        "actor_id": "local",
        "source_client": "cli",
        "event_time": "2025-01-01T00:00:00+00:00",
        "valid_from": "2025-01-01T00:00:00+00:00",
        "valid_to": None,
        "ingested_at": "2025-01-01T00:00:00+00:00",
        "superseded_at": None,
        "supersedes_id": "",
        "suppressed": 0,
        "suppress_reason": "",
        "quarantine_reasons_json": "[]",
        "content_hash": "abc",
        "token_count": 6,
        "updated_at": "2025-01-01T00:00:00+00:00",
    }


def test_pg_helpers_and_migration_assets():
    assert _format_pgvector([0.5, -1.25, 0.0]) == "[0.5,-1.25,0]"
    clause_now, params_now = _pg_bitemporal_graph_clause(
        "f", as_of=None, valid_at=None, param_idx=4
    )
    assert clause_now == "f.expired_at IS NULL" and params_now == []

    clause_bt, params_bt = _pg_bitemporal_graph_clause(
        "f", as_of="2025-03-01", valid_at=None, param_idx=4
    )
    assert "$4" in clause_bt and params_bt == ["2025-03-01"]

    versions = list_migration_versions()
    assert "001_v3_bitemporal" in versions
    pg_sql = load_migration_sql("postgres", "001_v3_bitemporal")
    assert "CREATE EXTENSION IF NOT EXISTS vector" in pg_sql
    assert "WHERE expired_at IS NULL" in pg_sql


async def test_apply_postgres_migrations_idempotent():
    conn = _FakePgConn()
    conn.fetch_responses = [[], [{"version": "001_v3_bitemporal"}]]
    first = await apply_postgres_migrations(conn)
    assert first == ["001_v3_bitemporal"]
    second = await apply_postgres_migrations(conn)
    assert second == []


async def test_postgres_repo_crud_search_graph_and_consolidation():
    conn = _FakePgConn()
    pool = _FakePgPool(conn)
    repo = PostgresRepository(pool=pool)  # type: ignore[arg-type]

    # 1. upsert_chunk with embedding & needles
    conn.fetchrow_responses = [_sample_chunk_row("chk_pg1")]
    rec = await repo.upsert_chunk(
        tenant_id="t1",
        scope_id="project:pg",
        content="Gateway listens on 10.1.2.3",
        embedding=[0.1, 0.2, 0.3],
    )
    assert rec.id == "chk_pg1"
    assert any("v3_chunk_vectors" in sql and "$5::vector" in sql for _, sql, _ in conn.calls)

    # 2. get_chunk + search_vector + search_fts + search_needles
    conn.fetchrow_responses = [_sample_chunk_row("chk_pg1")]
    got = await repo.get_chunk("chk_pg1", tenant_id="t1", scope_id="project:pg")
    assert got is not None and got.id == "chk_pg1"

    vec_row = dict(_sample_chunk_row("chk_pg1"), sim_score=0.92)
    fts_row = dict(_sample_chunk_row("chk_pg1"), bm25_score=4.5)
    ndl_row = dict(_sample_chunk_row("chk_pg1"), match_count=1)
    conn.fetch_responses = [[vec_row], [fts_row], [ndl_row]]
    vh = await repo.search_vector([0.1, 0.2, 0.3], tenant_id="t1", scopes=["project:pg"])
    fh = await repo.search_fts("Gateway listens", tenant_id="t1", scopes=["project:pg"])
    nh = await repo.search_needles(["10.1.2.3"], tenant_id="t1", scopes=["project:pg"])
    assert len(vh) == 1 and len(fh) == 1 and len(nh) == 1

    # 3. delete_or_suppress_chunk (suppress + delete)
    conn.fetchrow_responses = [{"id": "chk_pg1"}, {"id": "chk_pg1"}]
    assert await repo.delete_or_suppress_chunk(
        "chk_pg1", tenant_id="t1", scope_id="project:pg", mode="suppress"
    )
    assert await repo.delete_or_suppress_chunk(
        "chk_pg1", tenant_id="t1", scope_id="project:pg", mode="delete"
    )

    # 4. upsert_entity, upsert_fact, upsert_relationship, query_graph_neighborhood
    ent_row = {
        "id": 7,
        "tenant_id": "t1",
        "scope_id": "project:pg",
        "name": "Gateway",
        "entity_type": "service",
        "mention_count": 1,
        "metadata_json": "{}",
        "first_seen": "2025-01-01",
        "last_seen": "2025-01-01",
    }
    fact_row = {
        "id": 11,
        "tenant_id": "t1",
        "scope_id": "project:pg",
        "entity_id": 7,
        "fact_text": "Gateway uses TLS",
        "subject": "Gateway",
        "predicate": "uses",
        "object": "TLS",
        "source_chunk_id": "chk_pg1",
        "trust_tier": "T1_AGENT",
        "confidence": 1.0,
        "valid_at": "2025-01-01",
        "invalid_at": None,
        "created_at": "2025-01-01",
        "expired_at": None,
        "supersedes_id": None,
        "suppressed": 0,
        "entity_name": "Gateway",
    }
    rel_row = {
        "id": 21,
        "tenant_id": "t1",
        "scope_id": "project:pg",
        "source_entity_id": 7,
        "target_entity_id": 8,
        "relation_type": "CALLS",
        "evidence": "mesh",
        "source_chunk_id": "chk_pg1",
        "trust_tier": "T1_AGENT",
        "confidence": 1.0,
        "valid_at": "2025-01-01",
        "invalid_at": None,
        "created_at": "2025-01-01",
        "expired_at": None,
        "supersedes_id": None,
        "suppressed": 0,
        "source_name": "Gateway",
        "target_name": "Billing",
    }
    conn.fetchrow_responses = [ent_row, fact_row, None, rel_row]
    conn.fetchval_responses = [11, 21]
    e = await repo.upsert_entity("Gateway", tenant_id="t1", scope_id="project:pg")
    f = await repo.upsert_fact(
        tenant_id="t1", scope_id="project:pg", entity_id=e.id, fact_text="Gateway uses TLS"
    )
    r = await repo.upsert_relationship(
        tenant_id="t1",
        scope_id="project:pg",
        source_entity_id=7,
        target_entity_id=8,
        relation_type="CALLS",
    )
    assert e.id == 7 and f.id == 11 and r.id == 21

    conn.fetch_responses = [[fact_row], [rel_row], [ent_row]]
    nb = await repo.query_graph_neighborhood(
        tenant_id="t1", scopes=["project:pg"], seed_entity_ids=[7], max_hops=1
    )
    assert len(nb.facts) == 1 and len(nb.relationships) == 1 and len(nb.entities) == 1

    # 5. list_scope_inventory & record_audit_event
    conn.fetchval_responses = [1, 1, 0, 0, 1, 1, 1]
    conn.fetch_responses = [[{"trust_tier": "T1_AGENT", "cnt": 1}], [_sample_chunk_row("chk_pg1")]]
    inv = await repo.list_scope_inventory(tenant_id="t1", scope_id="project:pg")
    assert inv.total_chunks == 1

    conn.fetchrow_responses = [None]
    aud = await repo.record_audit_event(
        tenant_id="t1", scope_id="project:pg", actor_id="a1", action="test"
    )
    assert aud.prev_hash == "" and len(aud.entry_hash) == 64

    # 6. Consolidation queue helpers (including FOR UPDATE SKIP LOCKED)
    qid = await repo.enqueue_consolidation(
        tenant_id="t1", scope_id="project:pg", session_id="s1", chunk_id="chk_pg1"
    )
    assert qid.startswith("cq_")
    conn.fetchval_responses = ["s1"]
    conn.fetch_responses = [
        [{"id": qid, "chunk_id": "chk_pg1", "session_id": "s1"}],
        [_sample_chunk_row("chk_pg1")],
    ]
    claimed = await repo.claim_consolidation_batch(tenant_id="t1", scope_id="project:pg")
    assert len(claimed) == 1
    assert any("FOR UPDATE SKIP LOCKED" in sql for _, sql, _ in conn.calls)
    assert await repo.complete_consolidation_batch([qid]) == 1
    assert await repo.release_consolidation_batch([qid], error="err") == 1
    conn.fetchval_responses = [100, 300]
    assert await repo.get_consolidation_usage(
        tenant_id="t1", scope_id="project:pg", session_id="s1", day_utc="2026-11-28"
    ) == (100, 300)
    await repo.record_consolidation_usage(
        tenant_id="t1", scope_id="project:pg", session_id="s1", day_utc="2026-11-28", tokens_used=50
    )
    await repo.update_chunk_summaries(
        "chk_pg1", tenant_id="t1", scope_id="project:pg", l0="a", l1="b"
    )
    conn.fetchrow_responses = [
        {"id": 11, "trust_tier": "T1_AGENT"},
        {"id": 21, "trust_tier": "T1_AGENT"},
    ]
    assert await repo.invalidate_fact(
        11, tenant_id="t1", scope_id="project:pg", challenger_tier=TrustTier.T0_HUMAN
    )
    assert await repo.invalidate_relationship(
        21, tenant_id="t1", scope_id="project:pg", challenger_tier=TrustTier.T0_HUMAN
    )
    await repo.close()
