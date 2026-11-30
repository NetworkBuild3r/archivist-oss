"""Tests for the transactional outbox — unit, integration, and chaos scenarios.

Test coverage map (from Phase 3 plan):

Unit tests
----------
- test_event_type_serialization            EventType round-trip JSON
- test_outbox_event_payload_json           OutboxEvent.payload_json() compact output
- test_transaction_commit_writes_outbox    MemoryTransaction clean exit → outbox rows
- test_transaction_rollback_no_outbox      Exception inside transaction → no outbox rows
- test_outbox_processor_applies_pending    drain() → VectorBackend mock called, status 'applied'
- test_outbox_retry_on_transient_failure   First drain fails, second drain succeeds
- test_outbox_dead_letter_after_max        Always fails → status='dead', delete_failures row
- test_vector_backend_protocol_conforms    isinstance(QdrantVectorBackend(...), VectorBackend)
- test_enqueue_noop_when_disabled         enqueue_* no-ops when OUTBOX_ENABLED=False

Integration tests (require async_pool)
---------------------------------------
- test_transaction_enqueues_and_drains    Full cycle: enqueue → drain → backend called
- test_delete_outbox_atomicity            Enqueue QDRANT_DELETE → drain → delete called
- test_transaction_rollback_on_exception  Exception in txn body → zero outbox rows in DB

Chaos tests
-----------
- test_crash_before_drain_then_resume     Write txn, crash before drain, resume drain
- test_mid_drain_crash_idempotent         Event stuck in 'processing' → re-drain picks up
- test_concurrent_drains_safe             Two concurrent drains never double-apply
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import aiosqlite
import pytest

pytestmark = [pytest.mark.integration, pytest.mark.storage]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _init_outbox_schema(conn: aiosqlite.Connection) -> None:
    """Create the outbox + memory_points tables used by tests."""
    await conn.executescript("""
        CREATE TABLE IF NOT EXISTS outbox (
            id           TEXT PRIMARY KEY,
            event_type   TEXT NOT NULL,
            payload      TEXT NOT NULL,
            status       TEXT NOT NULL DEFAULT 'pending',
            retry_count  INTEGER NOT NULL DEFAULT 0,
            last_attempt TEXT,
            created_at   TEXT NOT NULL,
            error        TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_outbox_status ON outbox(status, created_at);

        CREATE TABLE IF NOT EXISTS memory_points (
            memory_id   TEXT NOT NULL,
            qdrant_id   TEXT NOT NULL,
            point_type  TEXT NOT NULL DEFAULT 'primary',
            created_at  TEXT NOT NULL,
            PRIMARY KEY (memory_id, qdrant_id)
        );

        CREATE TABLE IF NOT EXISTS delete_failures (
            id          TEXT PRIMARY KEY,
            memory_id   TEXT NOT NULL,
            qdrant_ids  TEXT NOT NULL,
            error       TEXT NOT NULL,
            created_at  TEXT NOT NULL,
            resolved_at TEXT
        );
    """)
    await conn.commit()


async def _count_outbox(conn: aiosqlite.Connection, status: str | None = None) -> int:
    if status:
        cur = await conn.execute("SELECT COUNT(*) FROM outbox WHERE status=?", (status,))
    else:
        cur = await conn.execute("SELECT COUNT(*) FROM outbox")
    row = await cur.fetchone()
    return row[0]


# ---------------------------------------------------------------------------
# Unit tests (no async_pool required — use direct aiosqlite)
# ---------------------------------------------------------------------------


def test_event_type_serialization():
    """EventType values round-trip through JSON without loss."""
    from archivist.storage.outbox import EventType

    for et in EventType:
        serialised = json.dumps(et.value)
        recovered = EventType(json.loads(serialised))
        assert recovered == et


def test_outbox_event_payload_json():
    """OutboxEvent.payload_json() produces compact JSON with no extra whitespace."""
    from archivist.storage.outbox import EventType, OutboxEvent

    ev = OutboxEvent(
        event_type=EventType.QDRANT_UPSERT,
        payload={"collection": "col", "points": [], "memory_id": "abc"},
    )
    raw = ev.payload_json()
    assert isinstance(raw, str)
    parsed = json.loads(raw)
    assert parsed["collection"] == "col"
    # Compact: no trailing spaces in simple values
    assert " " not in raw.split(":")[0]


def test_vector_backend_protocol_conforms():
    """QdrantVectorBackend satisfies the VectorBackend Protocol at runtime."""
    from archivist.storage.backends import QdrantVectorBackend, VectorBackend

    fake_client = MagicMock()
    backend = QdrantVectorBackend(fake_client)
    assert isinstance(backend, VectorBackend)


def test_enqueue_noop_when_disabled():
    """When OUTBOX_ENABLED=False, enqueue_* calls do not accumulate events."""
    from archivist.storage.transaction import MemoryTransaction

    txn = MemoryTransaction(enabled=False)
    txn.enqueue_qdrant_upsert("col", [], memory_id="x")
    txn.enqueue_qdrant_delete("col", ["id1"], memory_id="x")
    txn.enqueue_qdrant_delete_filter("col", {}, memory_id="x")
    txn.enqueue_qdrant_set_payload("col", {}, [], memory_id="x")
    assert txn._events == []


def test_enqueue_accumulates_when_enabled():
    """When OUTBOX_ENABLED=True, enqueue_* calls add events to the queue."""
    from archivist.storage.outbox import EventType
    from archivist.storage.transaction import MemoryTransaction

    txn = MemoryTransaction(enabled=True)
    txn.enqueue_qdrant_upsert("col", [], memory_id="x")
    txn.enqueue_qdrant_delete("col", ["id1"], memory_id="x")
    assert len(txn._events) == 2
    assert txn._events[0].event_type == EventType.QDRANT_UPSERT
    assert txn._events[1].event_type == EventType.QDRANT_DELETE


def test_memory_transaction_defaults_to_outbox_enabled(monkeypatch):
    """MemoryTransaction() without enabled= follows OUTBOX_ENABLED (default True).

    INIT-001/SPEC-004 — ac-1: default settings yield outbox-enabled writes.
    """
    import archivist.core.config as cfg
    from archivist.storage.transaction import MemoryTransaction

    monkeypatch.setattr(cfg, "OUTBOX_ENABLED", True)
    txn = MemoryTransaction()
    assert txn._enabled is True
    txn.enqueue_qdrant_upsert("col", [], memory_id="default-on")
    assert len(txn._events) == 1


def test_legacy_inline_warns_once_per_process(caplog, monkeypatch):
    """Legacy inline path emits a single deprecation warning per process.

    INIT-001/SPEC-004 — ac-4.
    """
    import logging

    from archivist.storage import outbox as outbox_mod

    monkeypatch.setattr(outbox_mod, "_legacy_inline_warned", False)
    outbox_mod.reset_legacy_inline_warning_for_tests()

    with caplog.at_level(logging.WARNING, logger="archivist.outbox"):
        outbox_mod.warn_legacy_inline_qdrant_once()
        outbox_mod.warn_legacy_inline_qdrant_once()
        outbox_mod.warn_legacy_inline_qdrant_once()

    matching = [r for r in caplog.records if "deprecated legacy inline Qdrant" in r.getMessage()]
    assert len(matching) == 1
    assert "INIT-001/SPEC-004" in matching[0].getMessage()


# ---------------------------------------------------------------------------
# Integration tests (require async_pool fixture with outbox schema)
# ---------------------------------------------------------------------------


@pytest.fixture
async def outbox_pool(async_pool, tmp_path):
    """Extend the async_pool fixture with outbox + memory_points tables."""
    conn = async_pool._conn
    await _init_outbox_schema(conn)
    return async_pool


async def test_transaction_commit_writes_outbox(outbox_pool):
    """Clean MemoryTransaction exit → outbox rows committed with status='pending'."""
    from archivist.storage.transaction import MemoryTransaction

    async with MemoryTransaction(enabled=True) as txn:
        txn.enqueue_qdrant_upsert("col", [], memory_id="mem1")
        txn.enqueue_qdrant_delete("col", ["id1"], memory_id="mem1")

    async with outbox_pool.read() as conn:
        count = await _count_outbox(conn, "pending")
    assert count == 2


async def test_transaction_rollback_no_outbox(outbox_pool):
    """Exception inside MemoryTransaction body → zero outbox rows."""
    from archivist.storage.transaction import MemoryTransaction

    with pytest.raises(ValueError, match="boom"):
        async with MemoryTransaction(enabled=True) as txn:
            txn.enqueue_qdrant_upsert("col", [], memory_id="mem2")
            raise ValueError("boom")

    async with outbox_pool.read() as conn:
        count = await _count_outbox(conn)
    assert count == 0


async def test_transaction_rollback_on_exception(outbox_pool):
    """Explicit exception in txn body rolls back both SQL and outbox inserts."""
    from archivist.storage.transaction import MemoryTransaction

    with pytest.raises(RuntimeError):
        async with MemoryTransaction(enabled=True) as txn:
            await txn.execute(
                "INSERT INTO memory_points (memory_id, qdrant_id, point_type, created_at) VALUES (?, ?, ?, ?)",
                ("m1", "q1", "primary", "2026-01-01"),
            )
            txn.enqueue_qdrant_delete("col", ["q1"], memory_id="m1")
            raise RuntimeError("mid-transaction crash")

    async with outbox_pool.read() as conn:
        mp_cur = await conn.execute("SELECT COUNT(*) FROM memory_points")
        mp_count = (await mp_cur.fetchone())[0]
        ob_count = await _count_outbox(conn)
    assert mp_count == 0
    assert ob_count == 0


async def test_outbox_processor_applies_pending(outbox_pool, monkeypatch):
    """OutboxProcessor.drain() calls the VectorBackend and marks events 'applied'."""
    from archivist.storage.outbox import OutboxProcessor
    from archivist.storage.transaction import MemoryTransaction

    # Arrange: enqueue one event
    async with MemoryTransaction(enabled=True) as txn:
        txn.enqueue_qdrant_delete("test_col", ["id-abc"], memory_id="mem3")

    # Mock VectorBackend
    mock_backend = MagicMock()
    mock_backend.delete = AsyncMock(return_value=None)

    import archivist.core.config as _cfg

    monkeypatch.setattr(_cfg, "OUTBOX_MAX_RETRIES", 5)
    monkeypatch.setattr(_cfg, "OUTBOX_BATCH_SIZE", 50)

    processor = OutboxProcessor(mock_backend)
    n = await processor.drain()

    assert n == 1
    mock_backend.delete.assert_called_once_with("test_col", ["id-abc"])

    async with outbox_pool.read() as conn:
        count = await _count_outbox(conn, "applied")
    assert count == 1


async def test_outbox_retry_on_transient_failure(outbox_pool, monkeypatch):
    """VectorBackend raises once → event retried, second drain succeeds."""
    from archivist.storage.outbox import OutboxProcessor
    from archivist.storage.transaction import MemoryTransaction

    async with MemoryTransaction(enabled=True) as txn:
        txn.enqueue_qdrant_delete("col", ["id-retry"], memory_id="mem4")

    call_count = 0

    async def _delete_side_effect(collection, ids):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ConnectionError("transient 503")

    mock_backend = MagicMock()
    mock_backend.delete = AsyncMock(side_effect=_delete_side_effect)

    import archivist.core.config as _cfg

    monkeypatch.setattr(_cfg, "OUTBOX_MAX_RETRIES", 5)
    monkeypatch.setattr(_cfg, "OUTBOX_BATCH_SIZE", 50)

    processor = OutboxProcessor(mock_backend)

    # First drain: fails, event reset to pending with retry_count=1
    n1 = await processor.drain()
    assert n1 == 0

    async with outbox_pool.read() as conn:
        cur = await conn.execute("SELECT retry_count, status FROM outbox")
        row = await cur.fetchone()
    assert row[0] == 1
    assert row[1] == "pending"

    # Second drain: back-off timestamp must be in the past — manipulate directly
    conn = outbox_pool._conn
    await conn.execute("UPDATE outbox SET last_attempt='2000-01-01T00:00:00+00:00'")
    await conn.commit()

    n2 = await processor.drain()
    assert n2 == 1
    assert call_count == 2


async def test_outbox_dead_letter_after_max_retries(outbox_pool, monkeypatch):
    """After OUTBOX_MAX_RETRIES failures, status='dead' and delete_failures row written."""
    import archivist.core.config as _cfg
    from archivist.storage.outbox import OutboxProcessor
    from archivist.storage.transaction import MemoryTransaction

    monkeypatch.setattr(_cfg, "OUTBOX_MAX_RETRIES", 2)
    monkeypatch.setattr(_cfg, "OUTBOX_BATCH_SIZE", 50)

    async with MemoryTransaction(enabled=True) as txn:
        txn.enqueue_qdrant_delete("col", ["id-dead"], memory_id="mem5")

    mock_backend = MagicMock()
    mock_backend.delete = AsyncMock(side_effect=ConnectionError("always fails"))

    processor = OutboxProcessor(mock_backend)

    # Two drains are needed to exhaust OUTBOX_MAX_RETRIES=2 (retry_count hits 2 on drain 2)
    for _ in range(3):
        # Reset last_attempt to force immediate retry on still-pending rows
        conn = outbox_pool._conn
        await conn.execute(
            "UPDATE outbox SET last_attempt='2000-01-01T00:00:00+00:00' WHERE status='pending'"
        )
        await conn.commit()
        await processor.drain()

    async with outbox_pool.read() as conn:
        ob_cur = await conn.execute("SELECT status, retry_count FROM outbox")
        ob_row = await ob_cur.fetchone()
        df_cur = await conn.execute("SELECT COUNT(*) FROM delete_failures")
        df_count = (await df_cur.fetchone())[0]

    assert ob_row[0] == "dead"
    assert df_count == 1


# ---------------------------------------------------------------------------
# Chaos tests
# ---------------------------------------------------------------------------


async def test_crash_before_drain_then_resume(outbox_pool, monkeypatch):
    """Write txn succeeds, drain never runs → event survives; drain picks it up.

    Simulates process crash between SQLite commit and Qdrant apply.
    """
    import archivist.core.config as _cfg
    from archivist.storage.outbox import OutboxProcessor
    from archivist.storage.transaction import MemoryTransaction

    monkeypatch.setattr(_cfg, "OUTBOX_MAX_RETRIES", 5)
    monkeypatch.setattr(_cfg, "OUTBOX_BATCH_SIZE", 50)

    # Step 1: commit transaction (Qdrant write never happens — simulated crash)
    async with MemoryTransaction(enabled=True) as txn:
        txn.enqueue_qdrant_delete("col", ["orphan-id"], memory_id="mem6")

    # Verify event persisted
    async with outbox_pool.read() as conn:
        count = await _count_outbox(conn, "pending")
    assert count == 1

    # Step 2: process restarts, drain picks up the surviving event
    mock_backend = MagicMock()
    mock_backend.delete = AsyncMock(return_value=None)

    processor = OutboxProcessor(mock_backend)
    n = await processor.drain()

    assert n == 1
    mock_backend.delete.assert_called_once_with("col", ["orphan-id"])

    async with outbox_pool.read() as conn:
        count = await _count_outbox(conn, "applied")
    assert count == 1


async def test_mid_drain_crash_idempotent(outbox_pool, monkeypatch):
    """Event stuck in 'processing' after a crash → re-drain skips it (processing guard).

    In production the stuck 'processing' event would need a watchdog to reset
    it back to 'pending' after a TTL.  This test verifies the processor does
    NOT double-apply events that are already in 'processing' state.
    """
    import archivist.core.config as _cfg
    from archivist.storage.outbox import OutboxProcessor

    monkeypatch.setattr(_cfg, "OUTBOX_MAX_RETRIES", 5)
    monkeypatch.setattr(_cfg, "OUTBOX_BATCH_SIZE", 50)

    # Manually insert an event in 'processing' state (simulating a crash mid-drain)
    from datetime import UTC, datetime

    conn = outbox_pool._conn
    await conn.execute(
        """INSERT INTO outbox (id, event_type, payload, status, retry_count, created_at)
           VALUES ('stuck-event', 'qdrant_delete',
                   '{"collection":"col","ids":["s1"],"memory_id":"m"}',
                   'processing', 0, ?)""",
        (datetime.now(UTC).isoformat(),),
    )
    await conn.commit()

    mock_backend = MagicMock()
    mock_backend.delete = AsyncMock(return_value=None)

    processor = OutboxProcessor(mock_backend)
    n = await processor.drain()

    # Processor should find zero 'pending' rows → 0 applied, backend not called
    assert n == 0
    mock_backend.delete.assert_not_called()


async def test_concurrent_drains_safe(outbox_pool, monkeypatch):
    """Two concurrent drain calls never double-apply the same event.

    The 'processing' status claim is atomic — the second drain sees 0 pending.
    """
    import archivist.core.config as _cfg
    from archivist.storage.outbox import OutboxProcessor
    from archivist.storage.transaction import MemoryTransaction

    monkeypatch.setattr(_cfg, "OUTBOX_MAX_RETRIES", 5)
    monkeypatch.setattr(_cfg, "OUTBOX_BATCH_SIZE", 50)

    async with MemoryTransaction(enabled=True) as txn:
        txn.enqueue_qdrant_delete("col", ["concurrent-id"], memory_id="mem7")

    apply_count = 0

    async def _counted_delete(collection, ids):
        nonlocal apply_count
        apply_count += 1
        await asyncio.sleep(0)  # yield to let the other drain run

    mock_backend = MagicMock()
    mock_backend.delete = AsyncMock(side_effect=_counted_delete)

    processor = OutboxProcessor(mock_backend)
    results = await asyncio.gather(
        processor.drain(),
        processor.drain(),
    )

    # One drain applies 1 event, the other finds 0 (event already 'processing')
    assert sum(results) == 1
    assert apply_count == 1


# ---------------------------------------------------------------------------
# Phase 3 enterprise hardening tests
# ---------------------------------------------------------------------------


async def test_sweep_orphaned_processing_recovers_stuck_events(outbox_pool, monkeypatch):
    """_sweep_orphaned_processing() resets orphaned 'processing' rows to 'pending'.

    Inserts a row with status='processing' and last_attempt 120 seconds ago,
    verifying that the orphan sweep resets it and a subsequent drain applies it.
    """
    import archivist.core.config as _cfg
    from archivist.storage.outbox import OutboxProcessor

    monkeypatch.setattr(_cfg, "OUTBOX_ORPHAN_TIMEOUT_SECONDS", 60)
    monkeypatch.setattr(_cfg, "OUTBOX_BATCH_SIZE", 50)
    monkeypatch.setattr(_cfg, "OUTBOX_MAX_RETRIES", 5)

    from datetime import UTC, datetime, timedelta

    stale_attempt = (datetime.now(UTC) - timedelta(seconds=120)).isoformat()

    conn = outbox_pool._conn
    await conn.execute(
        """INSERT INTO outbox (id, event_type, payload, status, retry_count, last_attempt, created_at)
           VALUES ('orphan-1', 'qdrant_delete',
                   '{"collection":"col","ids":["x1"],"memory_id":"m1"}',
                   'processing', 0, ?, ?)""",
        (stale_attempt, stale_attempt),
    )
    await conn.commit()

    mock_backend = MagicMock()
    mock_backend.delete = AsyncMock(return_value=None)

    processor = OutboxProcessor(mock_backend)
    recovered = await processor._sweep_orphaned_processing()
    assert recovered == 1

    # After sweep, the row must be 'pending' with retry_count bumped (counts as a failure cycle).
    async with outbox_pool.read() as c:
        cur = await c.execute("SELECT status, retry_count FROM outbox WHERE id='orphan-1'")
        row = await cur.fetchone()
    assert row[0] == "pending"
    assert row[1] == 1

    # A subsequent drain must now apply it
    n = await processor.drain()
    assert n == 1
    mock_backend.delete.assert_called_once()


async def test_sweep_does_not_touch_recently_claimed_events(outbox_pool, monkeypatch):
    """Orphan sweep leaves 'processing' rows younger than the timeout alone."""
    import archivist.core.config as _cfg
    from archivist.storage.outbox import OutboxProcessor

    monkeypatch.setattr(_cfg, "OUTBOX_ORPHAN_TIMEOUT_SECONDS", 60)

    from datetime import UTC, datetime, timedelta

    recent_attempt = (datetime.now(UTC) - timedelta(seconds=5)).isoformat()

    conn = outbox_pool._conn
    await conn.execute(
        """INSERT INTO outbox (id, event_type, payload, status, retry_count, last_attempt, created_at)
           VALUES ('recent-1', 'qdrant_delete',
                   '{"collection":"col","ids":["y1"],"memory_id":"m2"}',
                   'processing', 0, ?, ?)""",
        (recent_attempt, recent_attempt),
    )
    await conn.commit()

    processor = OutboxProcessor(MagicMock())
    recovered = await processor._sweep_orphaned_processing()
    assert recovered == 0

    async with outbox_pool.read() as c:
        cur = await c.execute("SELECT status FROM outbox WHERE id='recent-1'")
        row = await cur.fetchone()
    assert row[0] == "processing"


async def test_prune_applied_deletes_old_rows(outbox_pool, monkeypatch):
    """_prune_applied() removes 'applied' rows older than OUTBOX_RETENTION_DAYS."""
    import archivist.core.config as _cfg
    from archivist.storage.outbox import OutboxProcessor

    monkeypatch.setattr(_cfg, "OUTBOX_RETENTION_DAYS", 7)

    from datetime import UTC, datetime, timedelta

    old_attempt = (datetime.now(UTC) - timedelta(days=10)).isoformat()

    conn = outbox_pool._conn
    await conn.execute(
        """INSERT INTO outbox (id, event_type, payload, status, retry_count, last_attempt, created_at)
           VALUES ('old-applied', 'qdrant_delete',
                   '{"collection":"col","ids":[],"memory_id":"m3"}',
                   'applied', 0, ?, ?)""",
        (old_attempt, old_attempt),
    )
    await conn.commit()

    processor = OutboxProcessor(MagicMock())
    pruned = await processor._prune_applied()
    assert pruned == 1

    async with outbox_pool.read() as c:
        count = await _count_outbox(c, "applied")
    assert count == 0


async def test_prune_preserves_recent_applied(outbox_pool, monkeypatch):
    """_prune_applied() leaves 'applied' rows within the retention window alone."""
    import archivist.core.config as _cfg
    from archivist.storage.outbox import OutboxProcessor

    monkeypatch.setattr(_cfg, "OUTBOX_RETENTION_DAYS", 7)

    from datetime import UTC, datetime, timedelta

    recent_attempt = (datetime.now(UTC) - timedelta(days=1)).isoformat()

    conn = outbox_pool._conn
    await conn.execute(
        """INSERT INTO outbox (id, event_type, payload, status, retry_count, last_attempt, created_at)
           VALUES ('fresh-applied', 'qdrant_delete',
                   '{"collection":"col","ids":[],"memory_id":"m4"}',
                   'applied', 0, ?, ?)""",
        (recent_attempt, recent_attempt),
    )
    await conn.commit()

    processor = OutboxProcessor(MagicMock())
    pruned = await processor._prune_applied()
    assert pruned == 0

    async with outbox_pool.read() as c:
        count = await _count_outbox(c, "applied")
    assert count == 1


async def test_drain_emits_applied_metric(outbox_pool, monkeypatch):
    """drain() increments OUTBOX_APPLIED_TOTAL for each successfully applied event."""
    import archivist.core.config as _cfg
    import archivist.core.metrics as m
    from archivist.storage.outbox import OutboxProcessor
    from archivist.storage.transaction import MemoryTransaction

    monkeypatch.setattr(_cfg, "OUTBOX_MAX_RETRIES", 5)
    monkeypatch.setattr(_cfg, "OUTBOX_BATCH_SIZE", 50)
    monkeypatch.setattr(_cfg, "OUTBOX_ORPHAN_SWEEP_EVERY_N", 1000)
    monkeypatch.setattr(_cfg, "METRICS_ENABLED", True)

    async with MemoryTransaction(enabled=True) as txn:
        txn.enqueue_qdrant_delete("col", ["metric-id"], memory_id="mmetric")

    mock_backend = MagicMock()
    mock_backend.delete = AsyncMock(return_value=None)

    before = m._counters[m.OUTBOX_APPLIED_TOTAL]

    processor = OutboxProcessor(mock_backend)
    n = await processor.drain()
    assert n == 1

    after = m._counters[m.OUTBOX_APPLIED_TOTAL]
    assert after == before + 1.0


async def test_mid_drain_crash_recovery_via_sweep(outbox_pool, monkeypatch):
    """Extend the mid-drain crash test: orphan sweep on next drain recovers the event.

    This test replaces the original TODO comment in test_mid_drain_crash_idempotent —
    after the sweep, the event is applied successfully.
    """
    import archivist.core.config as _cfg
    from archivist.storage.outbox import OutboxProcessor

    monkeypatch.setattr(_cfg, "OUTBOX_MAX_RETRIES", 5)
    monkeypatch.setattr(_cfg, "OUTBOX_BATCH_SIZE", 50)
    monkeypatch.setattr(_cfg, "OUTBOX_ORPHAN_TIMEOUT_SECONDS", 60)
    # Force sweep to run on every drain cycle for this test
    monkeypatch.setattr(_cfg, "OUTBOX_ORPHAN_SWEEP_EVERY_N", 1)
    monkeypatch.setattr(_cfg, "OUTBOX_RETENTION_DAYS", 7)

    from datetime import UTC, datetime, timedelta

    stale = (datetime.now(UTC) - timedelta(seconds=120)).isoformat()
    conn = outbox_pool._conn
    await conn.execute(
        """INSERT INTO outbox (id, event_type, payload, status, retry_count, last_attempt, created_at)
           VALUES ('crash-event', 'qdrant_delete',
                   '{"collection":"col","ids":["c1"],"memory_id":"mcrash"}',
                   'processing', 0, ?, ?)""",
        (stale, stale),
    )
    await conn.commit()

    mock_backend = MagicMock()
    mock_backend.delete = AsyncMock(return_value=None)

    processor = OutboxProcessor(mock_backend)

    # First drain: sweep runs, recovers the event, then drains it
    n = await processor.drain()
    assert n == 1
    mock_backend.delete.assert_called_once_with("col", ["c1"])

    async with outbox_pool.read() as c:
        cur = await c.execute("SELECT status FROM outbox WHERE id='crash-event'")
        row = await cur.fetchone()
    assert row[0] == "applied"


async def test_outbox_gauges_update_live_on_enqueue_processing_and_drain(outbox_pool, monkeypatch):
    """archivist_outbox_pending reflects pending + processing live without waiting for 30s tick."""
    import archivist.core.config as _cfg
    import archivist.core.metrics as m
    from archivist.storage.outbox import OutboxProcessor
    from archivist.storage.transaction import MemoryTransaction

    monkeypatch.setattr(_cfg, "OUTBOX_MAX_RETRIES", 5)
    monkeypatch.setattr(_cfg, "OUTBOX_BATCH_SIZE", 50)
    monkeypatch.setattr(_cfg, "OUTBOX_ORPHAN_SWEEP_EVERY_N", 1000)
    monkeypatch.setattr(_cfg, "METRICS_ENABLED", True)

    m.gauge_set(m.OUTBOX_PENDING, 0.0)
    m.gauge_set(m.OUTBOX_LAG_SECONDS, 0.0)

    # 1. Enqueue immediately updates archivist_outbox_pending > 0.
    async with MemoryTransaction(enabled=True) as txn:
        txn.enqueue_qdrant_delete("col", ["live-id-1"], memory_id="mlive1")

    assert m._gauges[m.OUTBOX_PENDING] == 1.0
    assert m._gauges[m.OUTBOX_LAG_SECONDS] >= 0.0

    # 2. A row currently 'processing' is ALSO counted in archivist_outbox_pending.
    async with outbox_pool.write() as c:
        await c.execute("UPDATE outbox SET status='processing' WHERE status='pending'")
    await m.refresh_outbox_gauges_async()
    assert m._gauges[m.OUTBOX_PENDING] == 1.0

    # Reset back to pending and drain -> gauge snaps immediately to 0.0.
    async with outbox_pool.write() as c:
        await c.execute("UPDATE outbox SET status='pending' WHERE status='processing'")

    mock_backend = MagicMock()
    mock_backend.delete = AsyncMock(return_value=None)
    processor = OutboxProcessor(mock_backend)
    assert await processor.drain() == 1
    assert m._gauges[m.OUTBOX_PENDING] == 0.0
    assert m._gauges[m.OUTBOX_LAG_SECONDS] == 0.0


async def test_outbox_drain_loop_wakes_immediately_on_enqueue(outbox_pool, monkeypatch):
    """MemoryTransaction commit wakes OutboxProcessor.drain_loop without waiting OUTBOX_DRAIN_INTERVAL."""
    import asyncio
    import time

    import archivist.core.config as _cfg
    from archivist.storage.outbox import OutboxProcessor, set_processor
    from archivist.storage.transaction import MemoryTransaction

    monkeypatch.setattr(_cfg, "OUTBOX_DRAIN_INTERVAL", 30)
    monkeypatch.setattr(_cfg, "OUTBOX_BATCH_SIZE", 50)
    monkeypatch.setattr(_cfg, "OUTBOX_MAX_RETRIES", 5)
    monkeypatch.setattr(_cfg, "OUTBOX_ORPHAN_SWEEP_EVERY_N", 1000)

    applied_event = asyncio.Event()

    async def _fake_delete(_col, _ids):
        applied_event.set()

    mock_backend = MagicMock()
    mock_backend.delete = AsyncMock(side_effect=_fake_delete)
    processor = OutboxProcessor(mock_backend)
    set_processor(processor)

    loop_task = asyncio.create_task(processor.drain_loop())
    try:
        # Let drain_loop settle into its wait().
        await asyncio.sleep(0.05)

        t0 = time.monotonic()
        async with MemoryTransaction(enabled=True) as txn:
            txn.enqueue_qdrant_delete("col", ["wake-1"], memory_id="mwake1")

        # Must wake and apply far faster than the 30s OUTBOX_DRAIN_INTERVAL.
        await asyncio.wait_for(applied_event.wait(), timeout=2.0)
        assert (time.monotonic() - t0) < 2.0
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task
        set_processor(None)  # type: ignore[arg-type]


async def test_soft_delete_cancels_pending_outbox_upsert_and_handles_qdrant_404(
    outbox_pool, monkeypatch
):
    """Rapid store -> soft_delete cancels pending outbox upsert and handles Qdrant 404 cleanly."""
    from unittest.mock import patch

    from qdrant_client.http.exceptions import UnexpectedResponse
    from qdrant_client.models import PointStruct

    import archivist.core.config as _cfg
    import archivist.core.metrics as m
    from archivist.lifecycle.memory_lifecycle import soft_delete_memory
    from archivist.storage.outbox import OutboxProcessor
    from archivist.storage.transaction import MemoryTransaction

    monkeypatch.setattr(_cfg, "OUTBOX_ENABLED", True)
    monkeypatch.setattr(_cfg, "METRICS_ENABLED", True)
    monkeypatch.setattr(_cfg, "OUTBOX_BATCH_SIZE", 50)
    monkeypatch.setattr(_cfg, "OUTBOX_MAX_RETRIES", 5)
    monkeypatch.setattr(_cfg, "OUTBOX_ORPHAN_SWEEP_EVERY_N", 1000)

    mid = "11111111-1111-1111-1111-111111111111"
    async with MemoryTransaction(enabled=True) as txn:
        txn.enqueue_qdrant_upsert(
            "test-coll",
            [PointStruct(id=mid, vector=[0.1, 0.2], payload={"text": "hello", "namespace": "ns"})],
            memory_id=mid,
        )

    assert m._gauges[m.OUTBOX_PENDING] == 1.0

    # Qdrant returns 404 because the outbox worker has not flushed the point yet.
    not_found = UnexpectedResponse(
        status_code=404,
        reason_phrase="Not Found",
        content=b'{"status":{"error":"Not found"}}',
        headers={},
    )
    mock_client = MagicMock()

    def _set_payload_side_effect(*, collection_name, payload, points):
        if points == [mid]:
            raise not_found
        return None

    mock_client.set_payload.side_effect = _set_payload_side_effect

    with (
        patch("archivist.lifecycle.memory_lifecycle.qdrant_client", return_value=mock_client),
        patch("archivist.lifecycle.memory_lifecycle.collection_for", return_value="test-coll"),
        patch("archivist.lifecycle.memory_lifecycle.curator_queue") as mock_cq,
        patch("archivist.lifecycle.memory_lifecycle.log_memory_event", new_callable=AsyncMock),
        patch(
            "archivist.lifecycle.memory_lifecycle.set_fts_excluded_batch", new_callable=AsyncMock
        ),
    ):
        mock_cq.enqueue = AsyncMock(return_value="op-cancel")
        res = await soft_delete_memory(mid, "ns")

    assert res["status"] == "soft_delete_initiated"
    assert m._gauges[m.OUTBOX_PENDING] == 0.0

    # Outbox worker must NOT resurrect the cancelled memory when it drains later.
    mock_backend = MagicMock()
    mock_backend.upsert = AsyncMock(return_value=None)
    processor = OutboxProcessor(mock_backend)
    assert await processor.drain() == 0
    mock_backend.upsert.assert_not_called()


async def test_soft_delete_enqueues_tombstone_when_upsert_is_processing(outbox_pool, monkeypatch):
    """If an upsert is mid-flight ('processing'), soft_delete tolerates 404 and enqueues deleted=True."""
    from unittest.mock import patch

    from qdrant_client.http.exceptions import UnexpectedResponse
    from qdrant_client.models import PointStruct

    import archivist.core.config as _cfg
    from archivist.lifecycle.memory_lifecycle import soft_delete_memory
    from archivist.storage.transaction import MemoryTransaction

    monkeypatch.setattr(_cfg, "OUTBOX_ENABLED", True)

    mid = "22222222-2222-2222-2222-222222222222"
    async with MemoryTransaction(enabled=True) as txn:
        txn.enqueue_qdrant_upsert(
            "test-coll",
            [PointStruct(id=mid, vector=[0.1, 0.2], payload={"text": "in-flight"})],
            memory_id=mid,
        )

    # Simulate OutboxProcessor having claimed the row ('processing').
    async with outbox_pool.write() as c:
        await c.execute("UPDATE outbox SET status='processing' WHERE status='pending'")

    not_found = UnexpectedResponse(
        status_code=404,
        reason_phrase="Not Found",
        content=b'{"status":{"error":"Not found"}}',
        headers={},
    )
    mock_client = MagicMock()
    mock_client.set_payload.side_effect = lambda **kw: (
        (_ for _ in ()).throw(not_found) if kw.get("points") == [mid] else None
    )

    with (
        patch("archivist.lifecycle.memory_lifecycle.qdrant_client", return_value=mock_client),
        patch("archivist.lifecycle.memory_lifecycle.collection_for", return_value="test-coll"),
        patch("archivist.lifecycle.memory_lifecycle.curator_queue") as mock_cq,
        patch("archivist.lifecycle.memory_lifecycle.log_memory_event", new_callable=AsyncMock),
        patch(
            "archivist.lifecycle.memory_lifecycle.set_fts_excluded_batch", new_callable=AsyncMock
        ),
    ):
        mock_cq.enqueue = AsyncMock(return_value="op-inflight")
        res = await soft_delete_memory(mid, "ns")

    assert res["status"] == "soft_delete_initiated"

    # Verify a follow-up QDRANT_SET_PAYLOAD tombstone was enqueued.
    async with outbox_pool.read() as c:
        rows = await c.fetchall(
            "SELECT event_type, payload FROM outbox WHERE status='pending' AND event_type='qdrant_set_payload'"
        )
    assert len(rows) == 1
    payload = json.loads(rows[0]["payload"])
    assert payload["ids"] == [mid]
    assert payload["payload"] == {"deleted": True}


async def test_outbox_helper_edge_cases_and_metrics_disabled(outbox_pool, monkeypatch):
    """Cover _upsert_payload_matches_memory variants, empty memory_id, and METRICS_ENABLED=False."""
    import archivist.core.config as _cfg
    import archivist.core.metrics as m
    from archivist.storage.outbox import (
        _upsert_payload_matches_memory,
        cancel_pending_outbox_upserts,
    )

    assert _upsert_payload_matches_memory("", "m1") is False
    assert _upsert_payload_matches_memory("{}", "") is False
    assert _upsert_payload_matches_memory("{not-json-m1", "m1") is False
    assert _upsert_payload_matches_memory(12345, "m1") is False
    assert _upsert_payload_matches_memory({"points": [{"id": "m1"}]}, "m1") is True
    assert (
        _upsert_payload_matches_memory(
            {"points": ["skip", {"id": "child", "payload": {"parent_id": "m1"}}]}, "m1"
        )
        is True
    )
    assert _upsert_payload_matches_memory({"points": [{"id": "other"}]}, "m1") is False

    assert await cancel_pending_outbox_upserts("") == (0, False)

    # Metrics disabled short-circuits without touching gauges.
    monkeypatch.setattr(_cfg, "METRICS_ENABLED", True)
    m.gauge_set(m.OUTBOX_PENDING, 7.0)
    monkeypatch.setattr(_cfg, "METRICS_ENABLED", False)
    await m.refresh_outbox_gauges_async()
    assert m._gauges[m.OUTBOX_PENDING] == 7.0

    # Metrics enabled handles naive and invalid timestamps cleanly.
    monkeypatch.setattr(_cfg, "METRICS_ENABLED", True)
    async with outbox_pool.write() as c:
        await c.execute(
            """INSERT INTO outbox (id, event_type, payload, status, retry_count, last_attempt, created_at)
               VALUES ('naive-ts', 'qdrant_delete', '{}', 'pending', 0, NULL, '2026-01-01T00:00:00'),
                      ('bad-ts', 'qdrant_delete', '{}', 'pending', 0, NULL, 'not-a-timestamp')"""
        )
    await m.refresh_outbox_gauges_async()
    assert m._gauges[m.OUTBOX_PENDING] == 2.0
    assert m._gauges[m.OUTBOX_LAG_SECONDS] > 0.0
