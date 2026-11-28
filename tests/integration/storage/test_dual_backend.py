"""Dual-backend parametrized tests — run the same operations against both
SQLite and PostgreSQL.

These tests verify that high-level graph functions (upsert_entity, add_fact,
search_entities, needle registry) produce identical results regardless of which
backend is active.

The ``sqlite`` parametrize variant runs unconditionally (uses the existing
``async_pool`` fixture).  The ``postgres`` variant is **skipped** unless
``POSTGRES_TEST_DSN`` is set, so CI never blocks on a missing Postgres server.

Usage::

    # SQLite only (always available)
    pytest tests/integration/storage/test_dual_backend.py -v -k sqlite

    # Both backends
    POSTGRES_TEST_DSN="postgresql://user:pw@localhost/archivist_test" \\
        pytest tests/integration/storage/test_dual_backend.py -v
"""

from __future__ import annotations

import os

import pytest

POSTGRES_DSN = os.getenv("POSTGRES_TEST_DSN", "")

pytestmark = [pytest.mark.integration, pytest.mark.storage]

# ---------------------------------------------------------------------------
# Dual-backend fixture
# ---------------------------------------------------------------------------


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param(
            "postgres",
            marks=pytest.mark.skipif(
                not POSTGRES_DSN,
                reason="POSTGRES_TEST_DSN not set — skipping Postgres dual-backend tests",
            ),
        ),
    ]
)
async def dual_pool(request, tmp_path, monkeypatch):
    """Yield a pool connected to either SQLite or Postgres.

    Patches ``archivist.storage.sqlite_pool.pool`` for the duration of the
    test so all high-level graph functions use the right backend.  Resets
    schema guards and marks the needle-registry guard as applied so
    schema_guard() never fires mid-test.

    For SQLite, creates a fresh in-memory database with the full schema.
    For Postgres, applies schema_postgres.sql and cleans up test-scoped rows
    after each test.
    """
    from archivist.storage import graph as _graph
    from archivist.storage import sqlite_pool as _sp

    original_pool = _sp.pool

    def _reset_guards():
        from archivist.core import audit as _audit
        from archivist.core import hotness as _hotness
        from archivist.lifecycle import curator_queue as _cq

        for mod in (_graph, _audit, _hotness, _cq):
            for attr in dir(mod):
                obj = getattr(mod, attr, None)
                if hasattr(obj, "reset") and callable(obj.reset):
                    obj.reset()
        if hasattr(_graph, "_ensure_needle_registry"):
            _graph._ensure_needle_registry.applied = True  # type: ignore[attr-defined]

    if request.param == "sqlite":
        from tests.fixtures.schema import build_schema

        p = _sp.SQLitePool()
        db_path = str(tmp_path / "dual.db")
        await p.initialize(db_path)
        async with p.write() as conn:
            await build_schema(conn)

        monkeypatch.setattr(_sp, "pool", p)
        monkeypatch.setattr("archivist.core.config.SQLITE_PATH", db_path)
        monkeypatch.setattr("archivist.storage.graph.SQLITE_PATH", db_path)
        monkeypatch.setattr("archivist.core.config.GRAPH_BACKEND", "sqlite")
        _reset_guards()

        yield p, "sqlite"

        monkeypatch.setattr(_sp, "pool", original_pool)
        await p.close()

    else:  # postgres
        pytest.importorskip("asyncpg")
        from pathlib import Path

        from archivist.storage.asyncpg_backend import AsyncpgGraphBackend

        backend = AsyncpgGraphBackend()
        await backend.initialize(POSTGRES_DSN, min_size=2, max_size=5)

        schema_sql = (
            Path(__file__).parents[3] / "src/archivist/storage/schema_postgres.sql"
        ).read_text()
        await backend.execute_ddl(schema_sql)

        monkeypatch.setattr(_sp, "pool", backend)
        monkeypatch.setattr("archivist.core.config.GRAPH_BACKEND", "postgres")
        _reset_guards()

        try:
            yield backend, "postgres"
        finally:
            async with backend.write() as conn:
                await conn.execute("DELETE FROM relationships WHERE namespace = 'dual_test'")
                await conn.execute("DELETE FROM needle_registry WHERE namespace = 'dual_test'")
                await conn.execute("DELETE FROM memory_chunks WHERE namespace = 'dual_test'")
                await conn.execute("DELETE FROM facts WHERE namespace = 'dual_test'")
                await conn.execute("DELETE FROM entities WHERE namespace = 'dual_test'")
                await conn.execute("DELETE FROM audit_log WHERE namespace = 'dual_test'")
                await conn.execute("DELETE FROM retrieval_logs WHERE namespace = 'dual_test'")
                await conn.execute("DELETE FROM memory_points WHERE memory_id LIKE 'dual-%'")
                await conn.execute(
                    "DELETE FROM memory_hotness "
                    "WHERE memory_id LIKE 'dual-%' OR memory_id LIKE 'hot-mem-%'"
                )
                await conn.execute("DELETE FROM outbox WHERE payload LIKE '%dual-%'")
                await conn.execute("DELETE FROM curator_queue WHERE payload LIKE '%\"dual_test\"%'")
                await conn.execute(
                    "DELETE FROM curator_state WHERE key LIKE 'dual_%' OR key LIKE 'rc_key_%'"
                )

            monkeypatch.setattr(_sp, "pool", original_pool)
            await backend.close()


# ---------------------------------------------------------------------------
# upsert_entity
# ---------------------------------------------------------------------------


async def test_dual_upsert_entity_returns_positive_int(dual_pool):
    """upsert_entity() returns a positive integer ID on both backends."""
    _pool, backend_name = dual_pool
    from archivist.storage.graph import upsert_entity

    eid = await upsert_entity("DualTestEntity", "tool", namespace="dual_test")
    assert isinstance(eid, int), f"[{backend_name}] expected int, got {type(eid)}"
    assert eid > 0, f"[{backend_name}] expected positive ID, got {eid}"


async def test_dual_upsert_entity_idempotent(dual_pool):
    """upsert_entity() returns the same ID on repeated calls."""
    _pool, backend_name = dual_pool
    from archivist.storage.graph import upsert_entity

    eid1 = await upsert_entity("IdempotentDual", "service", namespace="dual_test")
    eid2 = await upsert_entity("IdempotentDual", "service", namespace="dual_test")
    assert eid1 == eid2, f"[{backend_name}] IDs diverged: {eid1} vs {eid2}"


async def test_dual_upsert_entity_mention_count(dual_pool):
    """Repeated upsert_entity() increments mention_count."""
    pool, backend_name = dual_pool
    from archivist.storage.graph import upsert_entity

    eid = await upsert_entity("MentionDual", "tool", namespace="dual_test")
    await upsert_entity("MentionDual", "tool", namespace="dual_test")

    async with pool.read() as conn:
        rows = await conn.fetchall("SELECT mention_count FROM entities WHERE id = ?", (eid,))
    assert rows[0]["mention_count"] == 2, f"[{backend_name}] mention_count wrong"


# ---------------------------------------------------------------------------
# add_fact
# ---------------------------------------------------------------------------


async def test_dual_add_fact_returns_positive_int(dual_pool):
    """add_fact() returns a positive integer ID on both backends."""
    _pool, backend_name = dual_pool
    from archivist.storage.graph import add_fact, upsert_entity

    eid = await upsert_entity("FactDual", "tool", namespace="dual_test")
    fid = await add_fact(eid, "dual backend fact", namespace="dual_test")
    assert isinstance(fid, int), f"[{backend_name}] expected int, got {type(fid)}"
    assert fid > 0, f"[{backend_name}] expected positive ID"


async def test_dual_add_fact_ids_unique(dual_pool):
    """Each add_fact() call returns a distinct ID."""
    _pool, backend_name = dual_pool
    from archivist.storage.graph import add_fact, upsert_entity

    eid = await upsert_entity("FactUniqueDual", "service", namespace="dual_test")
    fid1 = await add_fact(eid, "fact one dual", namespace="dual_test")
    fid2 = await add_fact(eid, "fact two dual", namespace="dual_test")
    assert fid1 != fid2, f"[{backend_name}] fact IDs must be unique"


async def test_dual_add_fact_retrievable(dual_pool):
    """Facts stored by add_fact() are retrievable via get_entity_facts()."""
    _pool, backend_name = dual_pool
    from archivist.storage.graph import add_fact, get_entity_facts, upsert_entity

    eid = await upsert_entity("FactRtDual", "tool", namespace="dual_test")
    await add_fact(eid, "dual backend retrieval test fact", namespace="dual_test")

    facts = await get_entity_facts(eid)
    assert len(facts) >= 1, f"[{backend_name}] no facts returned"
    assert any("dual" in f["fact_text"].lower() for f in facts), (
        f"[{backend_name}] fact text not found"
    )


# ---------------------------------------------------------------------------
# search_entities
# ---------------------------------------------------------------------------


async def test_dual_search_entities(dual_pool):
    """search_entities() finds entities by name on both backends."""
    _pool, backend_name = dual_pool
    from archivist.storage.graph import search_entities, upsert_entity

    await upsert_entity("SearchDualEnt", "tool", namespace="dual_test")
    results = await search_entities("SearchDualEnt", namespace="dual_test")
    assert len(results) >= 1, f"[{backend_name}] no search results"


async def test_dual_search_entities_case_insensitive(dual_pool):
    """search_entities() is case-insensitive on both backends."""
    _pool, backend_name = dual_pool
    from archivist.storage.graph import search_entities, upsert_entity

    await upsert_entity("CaseDualEnt", "tool", namespace="dual_test")
    results = await search_entities("casedualent", namespace="dual_test")
    assert len(results) >= 1, f"[{backend_name}] case-insensitive search failed"


# ---------------------------------------------------------------------------
# needle registry
# ---------------------------------------------------------------------------


async def test_dual_needle_register_and_lookup(dual_pool):
    """register_needle_tokens() + lookup_needle_tokens() works on both backends."""
    _pool, backend_name = dual_pool
    from archivist.storage.graph import lookup_needle_tokens, register_needle_tokens

    memory_id = "dual-needle-001"
    text = "Deploy service to 10.1.2.3 at 08:00 UTC"
    await register_needle_tokens(memory_id, text, namespace="dual_test")

    results = await lookup_needle_tokens("10.1.2.3", namespace="dual_test")
    assert any(r.get("memory_id") == memory_id for r in results), (
        f"[{backend_name}] needle token not found in lookup"
    )


async def test_dual_needle_upsert_idempotent(dual_pool):
    """Registering the same tokens twice is idempotent on both backends."""
    _pool, backend_name = dual_pool
    from archivist.storage.graph import register_needle_tokens

    memory_id = "dual-needle-002"
    text = "cron_job_at_midnight on server-42"
    # Must not raise on the second call (INSERT OR REPLACE / ON CONFLICT DO UPDATE)
    await register_needle_tokens(memory_id, text, namespace="dual_test")
    await register_needle_tokens(memory_id, text, namespace="dual_test")


# ---------------------------------------------------------------------------
# fetchval interface
# ---------------------------------------------------------------------------


async def test_dual_fetchval_returns_scalar(dual_pool):
    """fetchval() returns a scalar value on both backends via RETURNING id."""
    pool, backend_name = dual_pool

    if backend_name == "sqlite":
        # SQLite does not support RETURNING in all versions; use a SELECT scalar instead
        async with pool.write() as conn:
            await conn.execute(
                "INSERT INTO curator_state (key, value) VALUES (?, ?)", ("dual_fetchval_key", "42")
            )
        async with pool.read() as conn:
            val = await conn.fetchval(
                "SELECT value FROM curator_state WHERE key = ?", ("dual_fetchval_key",)
            )
        assert val == "42", f"[{backend_name}] fetchval wrong: {val!r}"
    else:
        async with pool.write() as conn:
            new_id = await conn.fetchval(
                "INSERT INTO entities "
                "(name, entity_type, first_seen, last_seen, namespace) "
                "VALUES (?, ?, ?, ?, ?) RETURNING id",
                ("FetchvalDual", "tool", "2026-01-01T00:00:00", "2026-01-01T00:00:00", "dual_test"),
            )
        assert new_id is not None, f"[{backend_name}] fetchval returned None"
        assert isinstance(new_id, int), f"[{backend_name}] fetchval not int: {type(new_id)}"


# ---------------------------------------------------------------------------
# DML rowcount
# ---------------------------------------------------------------------------


async def test_dual_dml_rowcount(dual_pool):
    """DML cursor.rowcount returns the number of affected rows on both backends."""
    pool, backend_name = dual_pool

    async with pool.write() as conn:
        await conn.execute(
            "INSERT INTO curator_state (key, value) VALUES (?, ?)",
            (f"rc_key_{backend_name}", "hello"),
        )
        cur = await conn.execute(
            "UPDATE curator_state SET value = ? WHERE key = ?",
            ("world", f"rc_key_{backend_name}"),
        )
    assert cur.rowcount == 1, f"[{backend_name}] expected rowcount 1, got {cur.rowcount}"


async def test_dual_dml_rowcount_zero_on_no_match(dual_pool):
    """DELETE with no matching rows returns rowcount == 0 on both backends."""
    pool, backend_name = dual_pool

    async with pool.write() as conn:
        cur = await conn.execute(
            "DELETE FROM curator_state WHERE key = ?",
            (f"no_such_key_{backend_name}_xyz",),
        )
    assert cur.rowcount == 0, f"[{backend_name}] expected rowcount 0, got {cur.rowcount}"


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------


async def test_dual_audit_log_roundtrip(dual_pool):
    """log_memory_event() + get_audit_trail() work on both backends."""
    pool, backend_name = dual_pool

    from archivist.core.audit import get_audit_trail, log_memory_event

    mid = f"mem-audit-{backend_name}"
    await log_memory_event(
        agent_id="test-agent",
        action="create",
        memory_id=mid,
        namespace="dual_test",
        text_hash="abc123",
        version=1,
        metadata={"src": "dual_test"},
    )
    entries = await get_audit_trail(mid)
    assert len(entries) == 1, f"[{backend_name}] expected 1 audit entry, got {len(entries)}"
    assert entries[0]["action"] == "create"
    assert entries[0]["agent_id"] == "test-agent"


# ---------------------------------------------------------------------------
# Retrieval log
# ---------------------------------------------------------------------------


async def test_dual_retrieval_log_roundtrip(dual_pool):
    """log_retrieval() + get_retrieval_logs() work on both backends."""
    import os

    pool, backend_name = dual_pool

    os.environ["TRAJECTORY_EXPORT_ENABLED"] = "1"
    try:
        from archivist.retrieval.retrieval_log import get_retrieval_logs, log_retrieval

        lid = await log_retrieval(
            agent_id=f"agent-{backend_name}",
            query="dual test query",
            namespace="dual_test",
            tier="l2",
            memory_type="",
            retrieval_trace={"hits": 5},
            result_count=5,
            cache_hit=False,
            duration_ms=42,
        )
        assert lid, f"[{backend_name}] log_retrieval returned empty id"

        logs = await get_retrieval_logs(agent_id=f"agent-{backend_name}", limit=10)
        assert len(logs) >= 1, f"[{backend_name}] expected at least 1 log, got {len(logs)}"
        assert logs[0]["query"] == "dual test query"
        assert logs[0]["duration_ms"] == 42
        assert logs[0]["cache_hit"] is False
    finally:
        os.environ.pop("TRAJECTORY_EXPORT_ENABLED", None)


# ---------------------------------------------------------------------------
# Hotness
# ---------------------------------------------------------------------------


async def test_dual_hotness_batch_update(dual_pool):
    """batch_update_hotness() runs without error and get_hotness_scores() returns data."""
    pool, backend_name = dual_pool

    # Insert a retrieval log so batch_update has something to aggregate
    import os

    from archivist.core.hotness import batch_update_hotness, get_hotness_scores

    os.environ["TRAJECTORY_EXPORT_ENABLED"] = "1"
    try:
        from archivist.retrieval.retrieval_log import log_retrieval

        mid = f"hot-mem-{backend_name}"
        await log_retrieval(
            agent_id="hotness-agent",
            query="hotness query",
            namespace="dual_test",
            tier="l2",
            memory_type="",
            retrieval_trace={"result_ids": [mid]},
            result_count=1,
            cache_hit=False,
            duration_ms=10,
        )
    finally:
        os.environ.pop("TRAJECTORY_EXPORT_ENABLED", None)

    updated = await batch_update_hotness()
    assert isinstance(updated, int), f"[{backend_name}] batch_update_hotness returned non-int"

    scores = await get_hotness_scores([mid])
    # Score may be 0 if the memory wasn't logged in time; just verify no crash
    assert isinstance(scores, dict), f"[{backend_name}] get_hotness_scores returned non-dict"


# ---------------------------------------------------------------------------
# Phase 1: tier/importance columns in memory_chunks
# ---------------------------------------------------------------------------


async def test_dual_upsert_fts_chunk_tier_columns(dual_pool):
    """upsert_fts_chunk persists importance and tier_label on both backends."""
    backend, backend_name = dual_pool

    from archivist.storage.graph import upsert_fts_chunk

    qid = f"tier-test-{backend_name}"
    await upsert_fts_chunk(
        qdrant_id=qid,
        text="Phase 1 tier test",
        file_path=f"test/{backend_name}",
        chunk_index=0,
        namespace="dual_test",
        importance=0.8,
        tier_label="l1",
    )

    async with backend.read() as conn:
        row = await conn.fetchone(
            "SELECT importance, tier_label FROM memory_chunks WHERE qdrant_id = ?",
            (qid,),
        )

    assert row is not None, f"[{backend_name}] memory_chunks row not found"
    assert float(row["importance"]) == pytest.approx(0.8), (
        f"[{backend_name}] importance mismatch: {row['importance']}"
    )
    assert row["tier_label"] == "l1", f"[{backend_name}] tier_label mismatch: {row['tier_label']}"

    # Cleanup
    async with backend.write() as conn:
        await conn.execute("DELETE FROM memory_chunks WHERE qdrant_id = ?", (qid,))


async def test_dual_upsert_fts_chunk_defaults(dual_pool):
    """upsert_fts_chunk stores safe defaults when importance/tier_label are omitted."""
    backend, backend_name = dual_pool

    from archivist.storage.graph import upsert_fts_chunk

    qid = f"tier-default-{backend_name}"
    await upsert_fts_chunk(
        qdrant_id=qid,
        text="default tier test",
        file_path=f"test/{backend_name}",
        chunk_index=1,
        namespace="dual_test",
    )

    async with backend.read() as conn:
        row = await conn.fetchone(
            "SELECT importance, tier_label, decay_rate FROM memory_chunks WHERE qdrant_id = ?",
            (qid,),
        )

    assert row is not None, f"[{backend_name}] memory_chunks row not found"
    assert float(row["importance"]) == pytest.approx(0.5), (
        f"[{backend_name}] default importance should be 0.5"
    )
    assert row["tier_label"] == "l2", f"[{backend_name}] default tier_label should be 'l2'"
    assert float(row["decay_rate"]) == pytest.approx(0.0), (
        f"[{backend_name}] default decay_rate should be 0.0"
    )

    # Cleanup
    async with backend.write() as conn:
        await conn.execute("DELETE FROM memory_chunks WHERE qdrant_id = ?", (qid,))


# ---------------------------------------------------------------------------
# FTS search, suppression filter, relationships & delete cascade parity
# ---------------------------------------------------------------------------


async def test_dual_fts_search_and_suppression_filter(dual_pool):
    """search_fts returns active rows and hides suppressed rows on both backends."""
    backend, backend_name = dual_pool
    from archivist.storage.graph import (
        delete_fts_chunks_batch,
        search_fts,
        upsert_fts_chunk,
    )

    active_id = f"fts-dual-active-{backend_name}"
    suppressed_id = f"fts-dual-suppressed-{backend_name}"

    await upsert_fts_chunk(
        qdrant_id=active_id,
        text="xylophone telemetry pipeline active record",
        file_path=f"dual/{backend_name}/active.md",
        chunk_index=0,
        namespace="dual_test",
    )
    await upsert_fts_chunk(
        qdrant_id=suppressed_id,
        text="xylophone telemetry pipeline suppressed record",
        file_path=f"dual/{backend_name}/suppressed.md",
        chunk_index=0,
        namespace="dual_test",
    )
    async with backend.write() as conn:
        await conn.execute(
            "UPDATE memory_chunks SET is_suppressed = 1 WHERE qdrant_id = ?",
            (suppressed_id,),
        )

    results = await search_fts("xylophone telemetry", namespace="dual_test")
    ids = {r["qdrant_id"] for r in results}
    assert active_id in ids, f"[{backend_name}] active chunk missing from FTS results"
    assert suppressed_id not in ids, f"[{backend_name}] suppressed chunk leaked into FTS results"

    await delete_fts_chunks_batch([active_id, suppressed_id])
    after = await search_fts("xylophone telemetry", namespace="dual_test")
    after_ids = {r["qdrant_id"] for r in after}
    assert active_id not in after_ids, f"[{backend_name}] deleted chunk still present in FTS"


async def test_dual_relationship_upsert_parity(dual_pool):
    """add_relationship persists edges identically on SQLite and Postgres."""
    backend, backend_name = dual_pool
    from archivist.storage.graph import add_relationship, upsert_entity

    src = await upsert_entity(f"RelSrcDual_{backend_name}", "service", namespace="dual_test")
    tgt = await upsert_entity(f"RelTgtDual_{backend_name}", "service", namespace="dual_test")
    await add_relationship(
        src,
        tgt,
        "depends_on",
        "service dependency",
        namespace="dual_test",
    )

    async with backend.read() as conn:
        rows = await conn.fetchall(
            "SELECT relation_type FROM relationships "
            "WHERE source_entity_id = ? AND target_entity_id = ?",
            (src, tgt),
        )
    assert len(rows) >= 1, f"[{backend_name}] relationship row not found"
    assert rows[0]["relation_type"] == "depends_on"


async def test_dual_curator_queue_atomic_claim_parity(dual_pool):
    """Concurrent curator_queue.drain() calls claim each pending op at most once on both backends."""
    import asyncio

    from archivist.lifecycle import curator_queue

    backend, backend_name = dual_pool
    enqueued_ids: list[str] = []
    for idx in range(6):
        op_id = await curator_queue.enqueue(
            "skip_store",
            {"namespace": "dual_test", "backend": backend_name, "idx": idx},
        )
        enqueued_ids.append(op_id)

    # Overlap two concurrent drains: SQLite serializes via pool.write();
    # Postgres uses UPDATE ... FOR UPDATE SKIP LOCKED ... RETURNING.
    drain_a, drain_b = await asyncio.gather(
        curator_queue.drain(limit=10),
        curator_queue.drain(limit=10),
    )

    claimed_ids = [item["id"] for item in (*drain_a, *drain_b) if item["id"] in enqueued_ids]
    assert len(claimed_ids) == len(enqueued_ids), (
        f"[{backend_name}] expected every op claimed exactly once: "
        f"claimed={claimed_ids}, expected={enqueued_ids}"
    )
    assert set(claimed_ids) == set(enqueued_ids)
    assert all(
        item["status"] == "applied" for item in (*drain_a, *drain_b) if item["id"] in enqueued_ids
    )

    # Subsequent drain must find nothing left to claim.
    drain_c = await curator_queue.drain(limit=10)
    assert not any(item["id"] in enqueued_ids for item in drain_c)

    placeholders = ",".join("?" for _ in enqueued_ids)
    async with backend.read() as conn:
        rows = await conn.fetchall(
            f"SELECT id, status, applied_at FROM curator_queue WHERE id IN ({placeholders})",
            enqueued_ids,
        )
    assert len(rows) == len(enqueued_ids)
    for row in rows:
        assert row["status"] == "applied", f"[{backend_name}] op {row['id']} not applied"
        assert row["applied_at"], f"[{backend_name}] op {row['id']} missing applied_at"


async def test_dual_delete_memory_cascade_parity(dual_pool, monkeypatch):
    """delete_memory_complete cascades FTS, needles, facts, hotness, outbox & audit on both backends."""
    from datetime import UTC, datetime

    from archivist.lifecycle import memory_lifecycle as ml
    from archivist.storage.graph import (
        add_fact,
        lookup_needle_tokens,
        register_needle_tokens,
        search_fts,
        upsert_entity,
        upsert_fts_chunk,
    )

    backend, backend_name = dual_pool
    mem_id = f"dual-cascade-{backend_name}"
    needle = f"DUAL-CASC-{backend_name.upper()}-9001"

    await upsert_fts_chunk(
        qdrant_id=mem_id,
        text=f"Cascade parity test memory {needle} for dual backend deletion",
        file_path=f"dual/{backend_name}/cascade.md",
        chunk_index=0,
        namespace="dual_test",
    )
    await register_needle_tokens(
        mem_id,
        f"Cascade parity test memory {needle} for dual backend deletion",
        namespace="dual_test",
    )
    eid = await upsert_entity(f"CascadeEntity_{backend_name}", "service", namespace="dual_test")
    fid = await add_fact(
        eid,
        "status",
        f"linked to {mem_id}",
        namespace="dual_test",
        memory_id=mem_id,
    )
    now_iso = datetime.now(UTC).isoformat()
    async with backend.write() as conn:
        await conn.execute(
            "INSERT INTO memory_hotness (memory_id, score, retrieval_count, updated_at) "
            "VALUES (?, ?, ?, ?)",
            (mem_id, 0.75, 3, now_iso),
        )

    class _StubQdrant:
        def scroll(self, **kwargs):
            return [], None

        def count(self, **kwargs):
            class _Cnt:
                count = 0

            return _Cnt()

        def delete(self, **kwargs):
            return None

    monkeypatch.setattr(ml, "qdrant_client", lambda: _StubQdrant())
    monkeypatch.setattr("archivist.core.config.OUTBOX_ENABLED", True)

    result = await ml.delete_memory_complete(mem_id, namespace="dual_test")
    assert result.failed_steps == [], f"[{backend_name}] unexpected failed_steps: {result}"
    assert result.fts_entries >= 1, f"[{backend_name}] expected FTS entry deleted"
    assert result.registry_tokens >= 1, f"[{backend_name}] expected needle token deleted"
    assert result.entity_facts >= 1, f"[{backend_name}] expected entity fact deactivated"
    assert result.memory_hotness >= 1, f"[{backend_name}] expected hotness row deleted"

    # Verify post-cascade state across all affected tables.
    fts_after = await search_fts("cascade parity dual backend", namespace="dual_test")
    assert all(r["qdrant_id"] != mem_id for r in fts_after)
    assert await lookup_needle_tokens(needle, namespace="dual_test") == []

    async with backend.read() as conn:
        fact_row = await conn.fetchone("SELECT is_active FROM facts WHERE id = ?", (fid,))
        assert fact_row is not None and fact_row["is_active"] == 0

        hot_row = await conn.fetchone(
            "SELECT memory_id FROM memory_hotness WHERE memory_id = ?",
            (mem_id,),
        )
        assert hot_row is None

        outbox_rows = await conn.fetchall(
            "SELECT event_type, status, payload FROM outbox WHERE payload LIKE ?",
            (f"%{mem_id}%",),
        )
        assert any(r["event_type"] == "qdrant_delete" for r in outbox_rows), (
            f"[{backend_name}] expected qdrant_delete outbox row"
        )

        audit_rows = await conn.fetchall(
            "SELECT action FROM audit_log WHERE memory_id = ? AND namespace = 'dual_test'",
            (mem_id,),
        )
        assert any(r["action"] == "delete" for r in audit_rows), (
            f"[{backend_name}] expected delete audit_log entry"
        )


# ---------------------------------------------------------------------------
# INIT-026 / SPEC-013: StorageRepository dual-backend parity (SQLite + Postgres)
# ---------------------------------------------------------------------------


def _unit_vec(seed: int, dim: int = 8) -> list[float]:
    import math

    raw = [math.sin((seed + 1) * (i + 1) * 1.37) for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [x / norm for x in raw]


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param(
            "postgres",
            marks=pytest.mark.skipif(
                not POSTGRES_DSN,
                reason="POSTGRES_TEST_DSN not set — skipping Postgres StorageRepository tests",
            ),
        ),
    ]
)
async def dual_repo(request, tmp_path):
    """Yield a StorageRepository (SqliteRepository or PostgresRepository)."""
    if request.param == "sqlite":
        from archivist.storage.sqlite_repo import SqliteRepository

        repo = SqliteRepository(tmp_path / "v3_repo.db", vector_dim=8)
        await repo.initialize()
        try:
            yield repo, "sqlite"
        finally:
            await repo.close()
    else:
        pytest.importorskip("asyncpg")
        from archivist.storage.postgres_repo import PostgresRepository

        repo = PostgresRepository()
        await repo.initialize(POSTGRES_DSN, min_size=1, max_size=4)
        try:
            yield repo, "postgres"
        finally:
            pool = repo._require_pool()
            async with pool.acquire() as conn:
                await conn.execute(
                    "DELETE FROM v3_consolidation_queue WHERE tenant_id = $1", "dual_repo_tenant"
                )
                await conn.execute(
                    "DELETE FROM v3_consolidation_usage WHERE tenant_id = $1", "dual_repo_tenant"
                )
                await conn.execute(
                    "DELETE FROM v3_audit_events WHERE tenant_id = $1", "dual_repo_tenant"
                )
                await conn.execute(
                    "DELETE FROM v3_relationships WHERE tenant_id = $1", "dual_repo_tenant"
                )
                await conn.execute("DELETE FROM v3_facts WHERE tenant_id = $1", "dual_repo_tenant")
                await conn.execute(
                    "DELETE FROM v3_entities WHERE tenant_id = $1", "dual_repo_tenant"
                )
                await conn.execute(
                    "DELETE FROM v3_needles WHERE tenant_id = $1", "dual_repo_tenant"
                )
                await conn.execute(
                    "DELETE FROM v3_chunk_vectors WHERE tenant_id = $1", "dual_repo_tenant"
                )
                await conn.execute("DELETE FROM v3_chunks WHERE tenant_id = $1", "dual_repo_tenant")
            await repo.close()


async def test_dual_repo_rejects_global_sentinel_and_empty_scope(dual_repo):
    """SPEC-013: both backends reject bare 'global' and empty tenant/scope."""
    repo, backend_name = dual_repo
    with pytest.raises(ValueError, match="global"):
        await repo.upsert_chunk(tenant_id="dual_repo_tenant", scope_id="global", content="bad")
    with pytest.raises(ValueError, match="tenant_id"):
        await repo.upsert_chunk(tenant_id="", scope_id="project:alpha", content="bad")
    with pytest.raises(ValueError, match="global"):
        await repo.search_fts("hello", tenant_id="dual_repo_tenant", scopes=["global"])
    assert backend_name in ("sqlite", "postgres")


async def test_dual_repo_chunks_search_and_suppression_parity(dual_repo):
    """Chunk upsert, vector/FTS/needle search, and suppress/delete match identically."""
    from archivist.security.trust_tiers import TrustTier

    repo, backend_name = dual_repo
    tenant = "dual_repo_tenant"
    scope = "project:parity"
    v_keep = _unit_vec(1)
    v_drop = _unit_vec(2)
    v_quar = _unit_vec(3)

    c_keep = await repo.upsert_chunk(
        tenant_id=tenant,
        scope_id=scope,
        content="Gateway endpoint 10.42.0.99 uses TLSv1.3 cipher suite for billing service.",
        embedding=v_keep,
        kind="fact",
        tags=("infra", "tls"),
        trust_tier=TrustTier.T0_HUMAN,
        valid_from="2025-01-01T00:00:00+00:00",
    )
    c_drop = await repo.upsert_chunk(
        tenant_id=tenant,
        scope_id=scope,
        content="Deprecated legacy endpoint 10.42.0.88 scheduled for suppression.",
        embedding=v_drop,
        kind="fact",
        trust_tier=TrustTier.T1_AGENT,
        valid_from="2025-01-01T00:00:00+00:00",
    )
    c_quar = await repo.upsert_chunk(
        tenant_id=tenant,
        scope_id=scope,
        content="Quarantined untrusted endpoint 10.42.0.77 injection note.",
        embedding=v_quar,
        kind="fact",
        trust_tier=TrustTier.T3_QUARANTINED,
        quarantine_reasons=("prompt_injection",),
    )

    assert (await repo.get_chunk(c_keep.id, tenant_id=tenant, scope_id=scope)) is not None

    # Vector + FTS + Needle recall all find c_keep and exclude T3_QUARANTINED by default.
    vec_hits = await repo.search_vector(v_keep, tenant_id=tenant, scopes=[scope], limit=10)
    assert any(h.chunk.id == c_keep.id for h in vec_hits), f"[{backend_name}] missing vector hit"
    assert all(h.chunk.id != c_quar.id for h in vec_hits), f"[{backend_name}] leaked T3 in vector"

    fts_hits = await repo.search_fts("Gateway billing TLSv1.3", tenant_id=tenant, scopes=[scope])
    assert any(h.chunk.id == c_keep.id for h in fts_hits), f"[{backend_name}] missing FTS hit"
    assert all(h.chunk.id != c_quar.id for h in fts_hits), f"[{backend_name}] leaked T3 in FTS"

    needle_hits = await repo.search_needles(["10.42.0.99"], tenant_id=tenant, scopes=[scope])
    assert [h.chunk.id for h in needle_hits] == [c_keep.id]

    # Suppress c_drop: must vanish from get_chunk, vector, FTS, and needles.
    assert await repo.delete_or_suppress_chunk(
        c_drop.id, tenant_id=tenant, scope_id=scope, mode="suppress", reason="stale"
    )
    assert await repo.get_chunk(c_drop.id, tenant_id=tenant, scope_id=scope) is None
    assert (
        await repo.get_chunk(c_drop.id, tenant_id=tenant, scope_id=scope, include_suppressed=True)
    ) is not None
    assert all(
        h.chunk.id != c_drop.id
        for h in await repo.search_vector(v_drop, tenant_id=tenant, scopes=[scope], limit=10)
    )
    assert all(
        h.chunk.id != c_drop.id
        for h in await repo.search_fts(
            "Deprecated legacy endpoint", tenant_id=tenant, scopes=[scope]
        )
    )
    assert await repo.search_needles(["10.42.0.88"], tenant_id=tenant, scopes=[scope]) == []

    # Inventory & hash-chained audit events.
    inv = await repo.list_scope_inventory(tenant_id=tenant, scope_id=scope)
    assert inv.total_chunks == 3
    assert inv.suppressed_chunks == 1
    assert inv.quarantined_chunks == 1

    ev1 = await repo.record_audit_event(
        tenant_id=tenant,
        scope_id=scope,
        actor_id="tester",
        action="chunk.upsert",
        target_id=c_keep.id,
    )
    ev2 = await repo.record_audit_event(
        tenant_id=tenant,
        scope_id=scope,
        actor_id="tester",
        action="chunk.suppress",
        target_id=c_drop.id,
    )
    assert ev2.prev_hash == ev1.entry_hash
    assert ev2.entry_hash != ev1.entry_hash


async def test_dual_repo_bitemporal_graph_supersession_and_trust_monotonicity(dual_repo):
    """Bi-temporal facts/edges, as_of travel, partial unique index, and T0 monotonicity."""
    from archivist.security.trust_tiers import TrustTier, TrustTierViolationError

    repo, backend_name = dual_repo
    tenant = "dual_repo_tenant"
    scope = "project:bitemporal"

    svc = await repo.upsert_entity(
        "PaymentService", tenant_id=tenant, scope_id=scope, entity_type="service"
    )
    db_v1 = await repo.upsert_entity(
        "Postgres15", tenant_id=tenant, scope_id=scope, entity_type="database"
    )
    db_v2 = await repo.upsert_entity(
        "Postgres17", tenant_id=tenant, scope_id=scope, entity_type="database"
    )

    # T1 fact valid from Jan 2025, superseded by T0 fact valid from Jun 2025.
    f1 = await repo.upsert_fact(
        tenant_id=tenant,
        scope_id=scope,
        entity_id=svc.id,
        fact_text="PaymentService runs on Postgres15",
        trust_tier=TrustTier.T1_AGENT,
        valid_at="2025-01-01T00:00:00+00:00",
    )
    f2 = await repo.upsert_fact(
        tenant_id=tenant,
        scope_id=scope,
        entity_id=svc.id,
        fact_text="PaymentService migrated to Postgres17",
        trust_tier=TrustTier.T0_HUMAN,
        valid_at="2025-06-01T00:00:00+00:00",
        supersedes_id=f1.id,
    )
    assert f2.supersedes_id == f1.id

    # Monotonic trust guard: T2 cannot supersede T0 fact.
    with pytest.raises(TrustTierViolationError):
        await repo.upsert_fact(
            tenant_id=tenant,
            scope_id=scope,
            entity_id=svc.id,
            fact_text="Downgraded rumor",
            trust_tier=TrustTier.T2_EXTERNAL,
            supersedes_id=f2.id,
        )

    # Active query (as_of=None) sees ONLY f2; historical query as_of=2025-03-15 sees ONLY f1.
    cur_nb = await repo.query_graph_neighborhood(
        tenant_id=tenant, scopes=[scope], seed_entity_ids=[svc.id], max_hops=2
    )
    assert [f.id for f in cur_nb.facts] == [f2.id], f"[{backend_name}] active facts mismatch"

    hist_nb = await repo.query_graph_neighborhood(
        tenant_id=tenant,
        scopes=[scope],
        seed_entity_ids=[svc.id],
        max_hops=2,
        as_of="2025-03-15T00:00:00+00:00",
    )
    assert [f.id for f in hist_nb.facts] == [f1.id], f"[{backend_name}] historical facts mismatch"

    # Relationship supersession with identical (source, target, relation_type) proves
    # partial unique index (WHERE expired_at IS NULL) works on both SQLite and Postgres.
    r1 = await repo.upsert_relationship(
        tenant_id=tenant,
        scope_id=scope,
        source_entity_id=svc.id,
        target_entity_id=db_v1.id,
        relation_type="USES_DB",
        evidence="v1 config",
        trust_tier=TrustTier.T1_AGENT,
        valid_at="2025-01-01T00:00:00+00:00",
    )
    r2 = await repo.upsert_relationship(
        tenant_id=tenant,
        scope_id=scope,
        source_entity_id=svc.id,
        target_entity_id=db_v1.id,
        relation_type="USES_DB",
        evidence="v1 config upgraded",
        trust_tier=TrustTier.T0_HUMAN,
        valid_at="2025-06-01T00:00:00+00:00",
        supersede_existing=True,
    )
    assert r2.supersedes_id == r1.id
    r3 = await repo.upsert_relationship(
        tenant_id=tenant,
        scope_id=scope,
        source_entity_id=svc.id,
        target_entity_id=db_v2.id,
        relation_type="USES_DB",
        evidence="pg17 cutover",
        trust_tier=TrustTier.T0_HUMAN,
        valid_at="2025-06-01T00:00:00+00:00",
    )
    assert r3.target_name == "Postgres17"

    nb_active = await repo.query_graph_neighborhood(
        tenant_id=tenant, scopes=[scope], seed_entity_ids=[svc.id], max_hops=1
    )
    active_rel_ids = {r.id for r in nb_active.relationships}
    assert r1.id not in active_rel_ids
    assert {r2.id, r3.id}.issubset(active_rel_ids)


async def test_dual_repo_consolidation_queue_and_hard_delete_parity(dual_repo):
    """Consolidation queue claim/release/complete, usage budgets, invalidations, and delete mode."""
    from archivist.security.trust_tiers import TrustTier

    repo, backend_name = dual_repo
    tenant = "dual_repo_tenant"
    scope = "project:cons_parity"

    ch = await repo.upsert_chunk(
        tenant_id=tenant,
        scope_id=scope,
        content="Queue test chunk for dual backend parity.",
        trust_tier=TrustTier.T1_AGENT,
    )
    qid = await repo.enqueue_consolidation(
        tenant_id=tenant, scope_id=scope, session_id="s-dual", chunk_id=ch.id
    )
    assert qid.startswith("cq_")

    claimed = await repo.claim_consolidation_batch(
        tenant_id=tenant, scope_id=scope, worker_id="w1", limit=5
    )
    assert len(claimed) == 1
    assert claimed[0][0] == qid

    # Release back to pending, then reclaim and complete.
    assert await repo.release_consolidation_batch([qid], error="retry", max_retries=3) == 1
    reclaimed = await repo.claim_consolidation_batch(
        tenant_id=tenant, scope_id=scope, worker_id="w2", limit=5
    )
    assert [c[0] for c in reclaimed] == [qid]
    assert await repo.complete_consolidation_batch([qid]) == 1

    # Usage accounting & summary update.
    await repo.record_consolidation_usage(
        tenant_id=tenant, scope_id=scope, session_id="s-dual", day_utc="2026-11-28", tokens_used=250
    )
    sess_tok, day_tok = await repo.get_consolidation_usage(
        tenant_id=tenant, scope_id=scope, session_id="s-dual", day_utc="2026-11-28"
    )
    assert sess_tok >= 250 and day_tok >= 250, f"[{backend_name}] usage mismatch"

    await repo.update_chunk_summaries(
        ch.id, tenant_id=tenant, scope_id=scope, l0="Short L0", l1="Longer L1 summary"
    )
    refreshed = await repo.get_chunk(ch.id, tenant_id=tenant, scope_id=scope)
    assert refreshed is not None and refreshed.l0 == "Short L0"

    # Fact & relationship invalidation + hard delete.
    e1 = await repo.upsert_entity("SvcA", tenant_id=tenant, scope_id=scope)
    e2 = await repo.upsert_entity("SvcB", tenant_id=tenant, scope_id=scope)
    f = await repo.upsert_fact(
        tenant_id=tenant, scope_id=scope, entity_id=e1.id, fact_text="SvcA active"
    )
    r = await repo.upsert_relationship(
        tenant_id=tenant,
        scope_id=scope,
        source_entity_id=e1.id,
        target_entity_id=e2.id,
        relation_type="CALLS",
    )
    assert await repo.invalidate_fact(
        f.id, tenant_id=tenant, scope_id=scope, challenger_tier=TrustTier.T0_HUMAN
    )
    assert await repo.invalidate_relationship(
        r.id, tenant_id=tenant, scope_id=scope, challenger_tier=TrustTier.T0_HUMAN
    )

    assert await repo.delete_or_suppress_chunk(
        ch.id, tenant_id=tenant, scope_id=scope, mode="delete"
    )
    assert (
        await repo.get_chunk(ch.id, tenant_id=tenant, scope_id=scope, include_suppressed=True)
        is None
    )


async def test_dual_repo_audit_security_and_atomicity_parity(dual_repo):
    """Dual-backend parity for C-1, H-2, H-3, H-4, H-5, H-6, M-2, M-5 (SQLite + pgvector:pg17)."""
    import math
    import uuid

    from archivist.security.trust_tiers import TrustTier, TrustTierViolationError
    from archivist.storage.repository import (
        ConsolidationBatchWritePlan,
        ConsolidationEntityWrite,
        ConsolidationFactWrite,
        ConsolidationSummaryWrite,
    )

    repo, backend_name = dual_repo
    run_id = uuid.uuid4().hex[:8]
    tenant_a = f"dual_sec_a_{run_id}"
    tenant_b = f"dual_sec_b_{run_id}"
    scope = f"project:audit_parity_{run_id}"

    # C-1: Cross-tenant chunk hijack & suppressed resurrection blocked on both backends.
    orig = await repo.upsert_chunk(
        chunk_id=f"dual_c1_{backend_name}_{run_id}",
        tenant_id=tenant_a,
        scope_id=scope,
        content=f"Tenant A secret /etc/archivist/dual_{run_id}.yaml",
        trust_tier=TrustTier.T0_HUMAN,
    )
    with pytest.raises(PermissionError):
        await repo.upsert_chunk(
            chunk_id=orig.id,
            tenant_id=tenant_b,
            scope_id=scope,
            content="Tenant B hijack",
            trust_tier=TrustTier.T2_EXTERNAL,
        )

    # M-2: POSIX filepath needle match on both backends.
    ndl_hits = await repo.search_needles(
        [f"/etc/archivist/dual_{run_id}.yaml"], tenant_id=tenant_a, scopes=[scope]
    )
    assert [h.chunk.id for h in ndl_hits] == [orig.id], f"[{backend_name}] filepath needle failed"

    # H-3: Expired valid_to excluded on default query & UTC Z/+00:00 exact boundary parity.
    exp_token = f"DualExpiredToken_{backend_name}_{run_id}"
    c_exp = await repo.upsert_chunk(
        tenant_id=tenant_a,
        scope_id=scope,
        content=exp_token,
        valid_from="2020-01-01T00:00:00Z",
        valid_to="2021-01-01T00:00:00Z",
        trust_tier=TrustTier.T0_HUMAN,
    )
    assert await repo.search_fts(exp_token, tenant_id=tenant_a, scopes=[scope]) == []
    hist = await repo.search_fts(
        exp_token,
        tenant_id=tenant_a,
        scopes=[scope],
        as_of="2020-06-01T00:00:00+00:00",
    )
    assert [h.chunk.id for h in hist] == [c_exp.id]

    # H-2: 36 T3_QUARANTINED distractors never starve active T0_HUMAN in vector/FTS/needle.
    raw = [math.sin(0.5 + i * 0.3) for i in range(8)]
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    vec = [v / norm for v in raw]
    scope_h2 = f"project:h2_parity_{run_id}"
    h2_marker = f"dual_h2_marker_{run_id}"
    for i in range(36):
        await repo.upsert_chunk(
            tenant_id=tenant_a,
            scope_id=scope_h2,
            content=f"Quarantined flood {i} {h2_marker} 10.77.66.55",
            embedding=vec,
            trust_tier=TrustTier.T3_QUARANTINED,
        )
    t0_h2 = await repo.upsert_chunk(
        tenant_id=tenant_a,
        scope_id=scope_h2,
        content=f"Active T0 truth {h2_marker} 10.77.66.55",
        embedding=vec,
        trust_tier=TrustTier.T0_HUMAN,
    )
    assert [
        h.chunk.id
        for h in await repo.search_vector(vec, tenant_id=tenant_a, scopes=[scope_h2], limit=3)
    ] == [t0_h2.id]
    assert [
        h.chunk.id
        for h in await repo.search_fts(h2_marker, tenant_id=tenant_a, scopes=[scope_h2], limit=3)
    ] == [t0_h2.id]

    # H-6: Suppressed relationship can be recreated cleanly by lower tier without zombie conflict.
    e1 = await repo.upsert_entity(f"DualSvcA_{run_id}", tenant_id=tenant_a, scope_id=scope)
    e2 = await repo.upsert_entity(f"DualSvcB_{run_id}", tenant_id=tenant_a, scope_id=scope)
    c_rel = await repo.upsert_chunk(
        tenant_id=tenant_a,
        scope_id=scope,
        content="DualSvcA calls DualSvcB",
        trust_tier=TrustTier.T0_HUMAN,
    )
    r1 = await repo.upsert_relationship(
        tenant_id=tenant_a,
        scope_id=scope,
        source_entity_id=e1.id,
        target_entity_id=e2.id,
        relation_type="DUAL_CALLS",
        source_chunk_id=c_rel.id,
        trust_tier=TrustTier.T0_HUMAN,
    )
    assert await repo.delete_or_suppress_chunk(
        c_rel.id, tenant_id=tenant_a, scope_id=scope, mode="suppress"
    )
    r2 = await repo.upsert_relationship(
        tenant_id=tenant_a,
        scope_id=scope,
        source_entity_id=e1.id,
        target_entity_id=e2.id,
        relation_type="DUAL_CALLS",
        trust_tier=TrustTier.T1_AGENT,
    )
    assert r2.id != r1.id and r2.suppressed is False

    # H-4 + H-5: Atomic apply_consolidation_batch rollback + lease fencing on both backends.
    qid = await repo.enqueue_consolidation(
        tenant_id=tenant_a, scope_id=scope, session_id=f"s-atom-{run_id}", chunk_id=orig.id
    )
    claimed = await repo.claim_consolidation_batch(
        tenant_id=tenant_a, scope_id=scope, worker_id="w-owner", limit=5
    )
    assert [row[0] for row in claimed] == [qid]
    assert await repo.complete_consolidation_batch([qid], worker_id="w-wrong") == 0

    rb_ent = f"DualRollbackEnt_{run_id}"
    bad_plan = ConsolidationBatchWritePlan(
        tenant_id=tenant_a,
        scope_id=scope,
        session_id=f"s-atom-{run_id}",
        worker_id="w-wrong",
        queue_ids=(qid,),
        entities=(ConsolidationEntityWrite(name=rb_ent, entity_type="service"),),
        facts=(
            ConsolidationFactWrite(
                entity_name=rb_ent,
                fact_text="Must rollback",
                trust_tier=TrustTier.T2_EXTERNAL,
            ),
        ),
        summaries=(
            ConsolidationSummaryWrite(
                chunk_id=orig.id,
                l0="Blocked T2 summary",
                l1="Blocked T2 summary",
                challenger_tier=TrustTier.T2_EXTERNAL,
            ),
        ),
    )
    with pytest.raises(RuntimeError, match="consolidation_lease_lost"):
        await repo.apply_consolidation_batch(bad_plan)

    nb_rb = await repo.query_graph_neighborhood(
        tenant_id=tenant_a, scopes=[scope], seed_terms=[rb_ent]
    )
    assert nb_rb.entities == [] and nb_rb.facts == []

    # Direct update_chunk_summaries also blocks T2 -> T0 downgrade on both backends!
    with pytest.raises(TrustTierViolationError):
        await repo.update_chunk_summaries(
            orig.id,
            tenant_id=tenant_a,
            scope_id=scope,
            l0="Blocked",
            l1="Blocked",
            challenger_tier=TrustTier.T2_EXTERNAL,
        )
    assert await repo.release_consolidation_batch([qid], worker_id="w-owner", defer=True) == 1
