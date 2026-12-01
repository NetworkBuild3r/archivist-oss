"""Transactional outbox for Archivist cross-store writes (Phase 3).

Architecture
------------
Every Qdrant mutation that must be atomic with a SQLite write is first
serialised as a JSON *outbox event* and committed to the ``outbox`` table
inside the same ``pool.write()`` transaction that persists the SQLite
artefacts.  A lightweight background task (``OutboxProcessor``) then drains
the table, applies each event to Qdrant idempotently, and marks it
``applied``.

This converts a two-phase write with an unrecoverable crash window into:

    1. **Single SQLite commit** — SQLite artefacts + outbox rows land
       atomically.  If this commit fails, nothing is written anywhere.
    2. **Async background apply** — Qdrant is updated independently, with
       exponential-backoff retry.  If the process crashes between step 1 and
       step 2, the outbox row survives and the next drain picks it up.

Event flow
----------
``pending`` → (processor claims) → ``processing``
             → (Qdrant call succeeds) → ``applied``
             → (Qdrant call fails, retries < max) → ``pending`` (backoff)
             → (retries == max) → ``dead`` + ``delete_failures`` audit row

Crash safety (Phase 3 enterprise hardening)
-------------------------------------------
A periodic ``_sweep_orphaned_processing()`` call resets any rows that have
been stuck in ``processing`` longer than ``OUTBOX_ORPHAN_TIMEOUT_SECONDS``
(default 60 s) back to ``pending``.  This recovers from process crashes that
occur between the batch-claim UPDATE and the ``_mark_applied`` / ``_mark_dead``
call.

Usage (for ``MemoryTransaction`` — not called by application code directly)::

    processor = OutboxProcessor(vector_backend)
    await processor.drain()        # called from drain_loop()
    await processor.drain_loop()   # runs forever, called from app/main.py
"""

from __future__ import annotations

import asyncio
import enum
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import archivist.core.metrics as m

logger = logging.getLogger("archivist.outbox")


# ---------------------------------------------------------------------------
# Event types
# ---------------------------------------------------------------------------


class EventType(str, enum.Enum):
    """Qdrant operation types stored in the outbox.

    Each variant maps to a specific ``VectorBackend`` method.  The string
    value is persisted to the database — **do not rename existing values**.
    """

    QDRANT_UPSERT = "qdrant_upsert"
    """Upsert one or more ``PointStruct`` objects into a collection."""

    QDRANT_DELETE = "qdrant_delete"
    """Delete points by a list of IDs from a collection."""

    QDRANT_DELETE_FILTER = "qdrant_delete_filter"
    """Delete all points matching a Qdrant ``Filter`` expression."""

    QDRANT_SET_PAYLOAD = "qdrant_set_payload"
    """Set payload fields on a list of points."""


# ---------------------------------------------------------------------------
# Event dataclass
# ---------------------------------------------------------------------------


@dataclass
class OutboxEvent:
    """An outbox event ready to be persisted to the ``outbox`` table.

    Attributes:
        event_type: The operation to apply to the vector backend.
        payload: JSON-serialisable dict; schema depends on *event_type*.
            ``QDRANT_UPSERT``   → ``{"collection": str, "points": [PointStruct.dict(), ...]}``
            ``QDRANT_DELETE``   → ``{"collection": str, "ids": [str, ...]}``
            ``QDRANT_DELETE_FILTER`` → ``{"collection": str, "filter": Filter.dict()}``
            ``QDRANT_SET_PAYLOAD``   → ``{"collection": str, "payload": dict, "ids": [str, ...]}``
        id: UUID v4, auto-generated.
        created_at: ISO 8601 UTC timestamp, auto-generated.
    """

    event_type: EventType
    payload: dict[str, Any]
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def payload_json(self) -> str:
        """Return *payload* as a compact JSON string for DB storage."""
        return json.dumps(self.payload, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Outbox processor
# ---------------------------------------------------------------------------


class OutboxProcessor:
    """Background task that drains the ``outbox`` table and applies events.

    The processor polls ``outbox`` for ``pending`` rows on every
    ``OUTBOX_DRAIN_INTERVAL``-second tick.  Each batch is limited to
    ``OUTBOX_BATCH_SIZE`` rows to bound individual drain latency.  Events are
    marked ``processing`` before the Qdrant call so that concurrent drain
    calls never double-apply an event.

    Crash safety
    ------------
    ``_sweep_orphaned_processing()`` periodically resets rows that have been
    stuck in ``processing`` longer than ``OUTBOX_ORPHAN_TIMEOUT_SECONDS`` back
    to ``pending``.  This handles the crash window between the batch-claim
    UPDATE and ``_mark_applied`` / ``_mark_dead``.  The sweep runs on startup
    (drain cycle 0) and every ``OUTBOX_ORPHAN_SWEEP_EVERY_N`` cycles thereafter.

    Retention
    ---------
    ``_prune_applied()`` deletes ``applied`` rows older than
    ``OUTBOX_RETENTION_DAYS`` days to keep the table small.  It runs on the
    same cadence as the orphan sweep.

    Idempotency
    -----------
    * ``QDRANT_UPSERT`` — Qdrant upserts are idempotent by point ID.
    * ``QDRANT_DELETE`` — Delete of an already-deleted point returns success.
    * ``QDRANT_DELETE_FILTER`` — Safe to replay; already-deleted points are
      no-ops.
    * ``QDRANT_SET_PAYLOAD`` — Idempotent (last write wins).

    Args:
        vector_backend: A ``VectorBackend`` implementation.  Typically a
            ``QdrantVectorBackend`` instance.
    """

    def __init__(self, vector_backend: Any) -> None:
        self._backend = vector_backend
        self._drain_cycle: int = 0
        self._last_claimed: int = 0
        self._wakeup: asyncio.Event | None = None

    def notify_enqueued(self) -> None:
        """Wake ``drain_loop()`` immediately when new outbox rows commit."""
        if self._wakeup is not None:
            self._wakeup.set()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def drain(self) -> int:
        """Fetch and process up to ``OUTBOX_BATCH_SIZE`` pending events.

        On every ``OUTBOX_ORPHAN_SWEEP_EVERY_N``-th call (and on the first
        call), runs ``_sweep_orphaned_processing()`` and ``_prune_applied()``
        before draining.

        Returns:
            Number of events successfully applied in this drain cycle.
        """
        from archivist.core.config import (
            OUTBOX_BATCH_SIZE,
            OUTBOX_MAX_RETRIES,
            OUTBOX_ORPHAN_SWEEP_EVERY_N,
        )
        from archivist.storage.sqlite_pool import pool

        t0 = time.monotonic()

        if self._drain_cycle % OUTBOX_ORPHAN_SWEEP_EVERY_N == 0:
            recovered = await self._sweep_orphaned_processing()
            pruned = await self._prune_applied()
            if recovered:
                logger.warning(
                    "outbox.sweep: recovered %d orphaned 'processing' events",
                    recovered,
                    extra={"recovered": recovered, "drain_cycle": self._drain_cycle},
                )
            if pruned:
                logger.info(
                    "outbox.prune: deleted %d expired 'applied' rows",
                    pruned,
                    extra={"pruned": pruned, "drain_cycle": self._drain_cycle},
                )

        self._drain_cycle += 1

        now_iso = datetime.now(UTC).isoformat()
        # Back-off: only retry events whose last_attempt is far enough in the
        # past.  We compute the threshold inside the SQL query via a fixed
        # drift; the OutboxProcessor handles precise per-event back-off by
        # comparing last_attempt locally.
        async with pool.write() as conn:
            cursor = await conn.execute(
                """
                SELECT id, event_type, payload, retry_count, last_attempt
                FROM outbox
                WHERE status = 'pending'
                  AND (last_attempt IS NULL OR last_attempt < ?)
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (now_iso, OUTBOX_BATCH_SIZE),
            )
            rows: list[Any] = list(await cursor.fetchall())

            if not rows:
                self._last_claimed = 0
                elapsed_ms = (time.monotonic() - t0) * 1000
                m.observe(m.OUTBOX_DRAIN_DURATION, elapsed_ms)
                await m.refresh_outbox_gauges_async()
                return 0

            self._last_claimed = len(rows)
            # Claim the batch atomically — set status='processing'.
            ids = [r[0] for r in rows]
            placeholders = ",".join("?" * len(ids))
            await conn.execute(
                f"UPDATE outbox SET status='processing', last_attempt=? WHERE id IN ({placeholders})",
                [now_iso, *ids],
            )

        # Parse claimed rows first so corrupt JSON dead-letters immediately and
        # consecutive same-collection QDRANT_DELETE / QDRANT_UPSERT events can
        # be coalesced into batched Qdrant RPCs (INIT-032/SPEC-003).
        parsed_events: list[tuple[str, EventType, dict[str, Any], int]] = []
        applied = 0
        applied_ids: list[str] = []
        dead_count = 0
        for row in rows:
            event_id = row[0]
            retry_count = row[3] or 0
            try:
                parsed_payload = json.loads(row[2])
                evt_type = EventType(row[1])
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                logger.error(
                    "outbox.drain: corrupt JSON payload — dead-lettering immediately",
                    extra={"event_id": event_id, "event_type": row[1], "error": str(exc)},
                )
                await self._mark_dead(
                    event_id,
                    payload={},
                    error=f"invalid payload JSON: {exc}",
                )
                dead_count += 1
                m.inc(m.OUTBOX_DEAD_LETTER_TOTAL)
                continue
            if not isinstance(parsed_payload, dict):
                await self._mark_dead(
                    event_id,
                    payload={},
                    error="invalid payload JSON: expected object",
                )
                dead_count += 1
                m.inc(m.OUTBOX_DEAD_LETTER_TOTAL)
                continue
            parsed_events.append((event_id, evt_type, parsed_payload, retry_count))

        async def _apply_one(
            event_id: str, evt_type: EventType, parsed_payload: dict[str, Any], retry_count: int
        ) -> None:
            nonlocal applied, dead_count
            try:
                await self._apply_event(
                    event_id=event_id,
                    event_type=evt_type,
                    payload=parsed_payload,
                )
                applied_ids.append(event_id)
                applied += 1
                m.inc(m.OUTBOX_APPLIED_TOTAL)
            except Exception as exc:
                new_retry = retry_count + 1
                logger.warning(
                    "outbox.drain: event failed",
                    extra={
                        "event_id": event_id,
                        "event_type": evt_type.value,
                        "attempt": new_retry,
                        "error": str(exc),
                    },
                )
                if new_retry >= OUTBOX_MAX_RETRIES:
                    await self._mark_dead(
                        event_id,
                        payload=parsed_payload,
                        error=str(exc),
                    )
                    dead_count += 1
                    m.inc(m.OUTBOX_DEAD_LETTER_TOTAL)
                else:
                    backoff = min(2**new_retry * 0.5, 60.0)
                    next_attempt = datetime.fromtimestamp(
                        datetime.now(UTC).timestamp() + backoff, tz=UTC
                    ).isoformat()
                    await self._mark_failed(event_id, str(exc), new_retry, next_attempt)

        # Coalesce consecutive same-collection QDRANT_DELETE or non-deferred
        # QDRANT_UPSERT runs into single batched Qdrant HTTP calls; on any batch
        # error, fall back to per-event replay to preserve exact dead-letter isolation.
        idx = 0
        n_events = len(parsed_events)
        while idx < n_events:
            event_id, evt_type, parsed_payload, retry_count = parsed_events[idx]
            col = parsed_payload.get("collection")
            if (
                evt_type == EventType.QDRANT_DELETE
                and col
                and isinstance(parsed_payload.get("ids"), list)
                and parsed_payload.get("ids")
                and idx + 1 < n_events
                and parsed_events[idx + 1][1] == EventType.QDRANT_DELETE
                and parsed_events[idx + 1][2].get("collection") == col
                and parsed_events[idx + 1][2].get("ids")
            ):
                run = []
                combined_ids: list[str] = []
                while (
                    idx < n_events
                    and parsed_events[idx][1] == EventType.QDRANT_DELETE
                    and parsed_events[idx][2].get("collection") == col
                    and isinstance(parsed_events[idx][2].get("ids"), list)
                    and parsed_events[idx][2].get("ids")
                    and len(combined_ids) < 500
                ):
                    run.append(parsed_events[idx])
                    combined_ids.extend(parsed_events[idx][2]["ids"])
                    idx += 1
                try:
                    await self._backend.delete(col, combined_ids)
                    for eid, _, _, _ in run:
                        applied_ids.append(eid)
                        applied += 1
                        m.inc(m.OUTBOX_APPLIED_TOTAL)
                except Exception:
                    for item in run:
                        await _apply_one(*item)
                continue

            if (
                evt_type == EventType.QDRANT_UPSERT
                and col
                and not parsed_payload.get("embed_deferred")
                and isinstance(parsed_payload.get("points"), list)
                and parsed_payload.get("points")
                and idx + 1 < n_events
                and parsed_events[idx + 1][1] == EventType.QDRANT_UPSERT
                and parsed_events[idx + 1][2].get("collection") == col
                and not parsed_events[idx + 1][2].get("embed_deferred")
                and parsed_events[idx + 1][2].get("points")
            ):
                run = []
                combined_raw: list[dict[str, Any]] = []
                while (
                    idx < n_events
                    and parsed_events[idx][1] == EventType.QDRANT_UPSERT
                    and parsed_events[idx][2].get("collection") == col
                    and not parsed_events[idx][2].get("embed_deferred")
                    and isinstance(parsed_events[idx][2].get("points"), list)
                    and parsed_events[idx][2].get("points")
                    and (not run or len(combined_raw) + len(parsed_events[idx][2]["points"]) <= 400)
                ):
                    run.append(parsed_events[idx])
                    combined_raw.extend(parsed_events[idx][2]["points"])
                    idx += 1
                try:
                    from qdrant_client.models import PointStruct

                    _assert_upsert_namespace_safe(col, combined_raw)
                    pts = [
                        PointStruct(
                            id=p["id"],
                            vector=p["vector"],
                            payload=p.get("payload"),
                        )
                        for p in combined_raw
                    ]
                    await self._backend.upsert(col, pts)
                    for eid, _, _, _ in run:
                        applied_ids.append(eid)
                        applied += 1
                        m.inc(m.OUTBOX_APPLIED_TOTAL)
                except Exception:
                    for item in run:
                        await _apply_one(*item)
                continue

            await _apply_one(event_id, evt_type, parsed_payload, retry_count)
            idx += 1

        if applied_ids:
            await self._mark_applied_batch(applied_ids)

        elapsed_ms = (time.monotonic() - t0) * 1000
        m.observe(m.OUTBOX_DRAIN_DURATION, elapsed_ms)
        await m.refresh_outbox_gauges_async()

        if applied or dead_count:
            logger.info(
                "outbox.drain_complete",
                extra={
                    "applied": applied,
                    "dead": dead_count,
                    "batch_size": len(rows),
                    "duration_ms": round(elapsed_ms, 2),
                    "drain_cycle": self._drain_cycle,
                },
            )

        return applied

    async def drain_loop(self) -> None:
        """Run ``drain()`` forever, waking immediately on enqueue or on fallback tick.

        Designed to be started as an ``asyncio.create_task`` during app
        startup.  Logs but does not re-raise exceptions so the loop never
        silently dies.
        """
        from archivist.core.config import OUTBOX_BATCH_SIZE, OUTBOX_DRAIN_INTERVAL

        if self._wakeup is None:
            self._wakeup = asyncio.Event()

        logger.info(
            "OutboxProcessor drain loop started",
            extra={"interval_seconds": OUTBOX_DRAIN_INTERVAL},
        )
        while True:
            self._wakeup.clear()
            try:
                await self.drain()
            except Exception as exc:
                logger.error(
                    "outbox.drain_loop unhandled error",
                    extra={"error": str(exc)},
                    exc_info=True,
                )
            if self._last_claimed >= OUTBOX_BATCH_SIZE:
                # Full batch drained — continue immediately without sleeping
                # OUTBOX_DRAIN_INTERVAL so burst writes catch up fast.
                await asyncio.sleep(0)
                continue
            try:
                await asyncio.wait_for(self._wakeup.wait(), timeout=OUTBOX_DRAIN_INTERVAL)
                # Brief coalesce window so concurrent burst writes batch together
                # instead of contending one-by-one on the SQLite write lock.
                await asyncio.sleep(0.015)
            except TimeoutError:
                pass

    async def _sweep_orphaned_processing(self) -> int:
        """Reset events stuck in 'processing' past the orphan timeout to 'pending'.

        A process crash between the batch-claim UPDATE (``status='processing'``)
        and ``_mark_applied`` / ``_mark_dead`` leaves rows permanently orphaned
        because ``drain()`` only queries ``WHERE status='pending'``.  This
        method recovers those rows by resetting them after
        ``OUTBOX_ORPHAN_TIMEOUT_SECONDS`` have elapsed since ``last_attempt``.

        Each recovery increments ``retry_count`` so that events that repeatedly
        become stuck (e.g. persistent Qdrant failures after requeue) still
        advance toward ``OUTBOX_MAX_RETRIES`` and can be dead-lettered.

        Returns:
            Number of orphaned events reset to 'pending'.
        """
        from archivist.core.config import OUTBOX_ORPHAN_TIMEOUT_SECONDS
        from archivist.storage.sqlite_pool import pool

        cutoff = (datetime.now(UTC) - timedelta(seconds=OUTBOX_ORPHAN_TIMEOUT_SECONDS)).isoformat()

        async with pool.write() as conn:
            cursor = await conn.execute(
                """
                SELECT id FROM outbox
                WHERE status = 'processing'
                  AND last_attempt < ?
                """,
                (cutoff,),
            )
            stuck: list[Any] = list(await cursor.fetchall())
            if not stuck:
                return 0

            ids = [r[0] for r in stuck]
            placeholders = ",".join("?" * len(ids))
            now_iso = datetime.now(UTC).isoformat()
            await conn.execute(
                f"""
                UPDATE outbox
                SET status = 'pending',
                    retry_count = retry_count + 1,
                    last_attempt = ?,
                    error = 'recovered by orphan sweep'
                WHERE id IN ({placeholders})
                """,
                [now_iso, *ids],
            )

        recovered = len(stuck)
        m.inc(m.OUTBOX_RECOVERY_COUNT, value=recovered)
        for row in stuck:
            logger.warning(
                "outbox.sweep: recovered orphaned event",
                extra={"event_id": row[0], "orphan_timeout_seconds": OUTBOX_ORPHAN_TIMEOUT_SECONDS},
            )
        return recovered

    async def _prune_applied(self) -> int:
        """Delete 'applied' outbox rows older than ``OUTBOX_RETENTION_DAYS``.

        Pruning is capped at 1 000 rows per call to bound write-lock hold time.
        If more rows are eligible they will be cleaned up on subsequent sweeps.

        Returns:
            Number of rows deleted.
        """
        from archivist.core.config import OUTBOX_RETENTION_DAYS
        from archivist.storage.sqlite_pool import pool

        cutoff = (datetime.now(UTC) - timedelta(days=OUTBOX_RETENTION_DAYS)).isoformat()

        async with pool.write() as conn:
            # Use a sub-select with LIMIT so we never hold the write lock for
            # an unbounded DELETE on a large table.
            cursor = await conn.execute(
                """
                DELETE FROM outbox
                WHERE id IN (
                    SELECT id FROM outbox
                    WHERE status = 'applied'
                      AND last_attempt < ?
                    LIMIT 1000
                )
                """,
                (cutoff,),
            )
            pruned = cursor.rowcount or 0

        if pruned:
            m.inc(m.OUTBOX_PRUNED_TOTAL, value=pruned)
        return pruned

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _apply_event(
        self,
        event_id: str,
        event_type: EventType,
        payload: dict[str, Any],
    ) -> None:
        """Route *event_type* to the appropriate ``VectorBackend`` call.

        Args:
            event_id: Outbox row UUID (for logging only).
            event_type: The operation to perform.
            payload: Decoded JSON payload from the outbox row.

        Raises:
            ValueError: If *event_type* is unrecognised.
            Any exception raised by the vector backend is propagated.
        """
        collection = payload["collection"]

        if event_type == EventType.QDRANT_UPSERT:
            from qdrant_client.models import PointStruct

            raw_points: list[dict[str, Any]] = payload["points"]
            # INIT-005/SPEC-005: fill deferred embeds before upsert (never log vectors).
            if payload.get("embed_deferred"):
                raw_points = await _fill_deferred_upsert_vectors(
                    collection=collection,
                    points=raw_points,
                    embed_inputs=payload.get("embed_inputs") or {},
                )
            else:
                _assert_upsert_namespace_safe(collection, raw_points)
            points = [
                PointStruct(
                    id=p["id"],
                    vector=p["vector"],
                    payload=p.get("payload"),
                )
                for p in raw_points
            ]
            await self._backend.upsert(collection, points)

        elif event_type == EventType.QDRANT_DELETE:
            ids: list[str] = payload["ids"]
            await self._backend.delete(collection, ids)

        elif event_type == EventType.QDRANT_DELETE_FILTER:
            from qdrant_client.models import Filter

            filt = Filter(**payload["filter"])
            await self._backend.delete_by_filter(collection, filt)

        elif event_type == EventType.QDRANT_SET_PAYLOAD:
            await self._backend.set_payload(
                collection,
                payload["payload"],
                payload["ids"],
            )

        else:
            raise ValueError(f"Unknown EventType: {event_type!r}")

        logger.debug("outbox._apply_event: %s %s applied", event_type, event_id)

    async def _mark_applied_batch(self, event_ids: list[str]) -> None:
        """Set ``status='applied'`` and clear large vector payloads in one write lock.

        INIT-032/SPEC-003: clearing ``payload`` to ``''`` on applied rows avoids
        retaining multi-hundred-kilobyte embedding JSON blobs in SQLite/WAL for
        ``OUTBOX_RETENTION_DAYS``, while batching eliminates per-row write commits.
        """
        if not event_ids:
            return
        from archivist.storage.sqlite_pool import pool

        now_iso = datetime.now(UTC).isoformat()
        placeholders = ",".join("?" * len(event_ids))
        async with pool.write() as conn:
            await conn.execute(
                f"UPDATE outbox SET status='applied', payload='', last_attempt=? "
                f"WHERE id IN ({placeholders})",
                [now_iso, *event_ids],
            )

    async def _mark_applied(self, event_id: str) -> None:
        """Set status='applied' for *event_id*."""
        await self._mark_applied_batch([event_id])

    async def _mark_failed(
        self,
        event_id: str,
        error: str,
        retry_count: int,
        next_attempt: str,
    ) -> None:
        """Reset status to 'pending' with updated retry_count and last_attempt.

        The next drain will skip this event until ``last_attempt`` is in the
        past (exponential back-off).
        """
        from archivist.storage.sqlite_pool import pool

        async with pool.write() as conn:
            await conn.execute(
                """
                UPDATE outbox
                SET status='pending',
                    retry_count=?,
                    last_attempt=?,
                    error=?
                WHERE id=?
                """,
                (retry_count, next_attempt, error[:2000], event_id),
            )

    async def _mark_dead(
        self,
        event_id: str,
        payload: dict[str, Any],
        error: str,
    ) -> None:
        """Set status='dead' and write an audit row to ``delete_failures``.

        The ``delete_failures`` table is the permanent audit log introduced in
        Phase 2.  Writing here preserves the existing failure-inspection UX.

        Args:
            event_id: Outbox row UUID.
            payload: Decoded payload (used to extract qdrant_ids for audit row).
            error: Last error message.
        """
        from archivist.storage.sqlite_pool import pool

        now_iso = datetime.now(UTC).isoformat()

        # Extract qdrant_ids for the audit row (best-effort).
        qdrant_ids: list[str] = payload.get("ids", [])
        memory_id: str = payload.get("memory_id", event_id)

        async with pool.write() as conn:
            await conn.execute(
                "UPDATE outbox SET status='dead', error=?, last_attempt=? WHERE id=?",
                (error[:2000], now_iso, event_id),
            )
            if qdrant_ids:
                df_id = str(uuid.uuid4())
                await conn.execute(
                    """
                    INSERT INTO delete_failures
                        (id, memory_id, qdrant_ids, error, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    (
                        df_id,
                        memory_id,
                        json.dumps(qdrant_ids),
                        f"outbox dead-letter after max retries: {error[:500]}",
                        now_iso,
                    ),
                )
        logger.error(
            "outbox._mark_dead: event %s moved to dead-letter (memory_id=%s, ids=%s)",
            event_id,
            memory_id,
            qdrant_ids[:5],
        )


# ---------------------------------------------------------------------------
# Embed-deferred upsert fill (INIT-005/SPEC-005)
# ---------------------------------------------------------------------------


def _assert_upsert_namespace_safe(
    collection: str,
    points: list[dict[str, Any]],
) -> None:
    """Reject upserts whose point namespace does not map to *collection*.

    Drain must never apply vectors across namespaces when sharding is on
    (INIT-005/SPEC-005 security). In single-collection mode the outbox
    ``collection`` field is authoritative (tests/stubs may name it); skip.
    """
    from archivist.core.config import NAMESPACE_SHARDING_ENABLED, SINGLE_COLLECTION_MODE
    from archivist.storage.collection_router import collection_for

    if not NAMESPACE_SHARDING_ENABLED or SINGLE_COLLECTION_MODE:
        return

    for p in points:
        ns = str((p.get("payload") or {}).get("namespace") or "")
        expected = collection_for(ns)
        if expected != collection:
            raise ValueError(
                "outbox upsert namespace/collection mismatch: "
                f"point_namespace={ns!r} maps_to={expected!r} "
                f"event_collection={collection!r}"
            )


async def _fill_deferred_upsert_vectors(
    *,
    collection: str,
    points: list[dict[str, Any]],
    embed_inputs: dict[str, str],
) -> list[dict[str, Any]]:
    """Embed deferred point texts, then return points with vectors filled.

    Does not log embed inputs or vectors. Namespace/collection mismatch fails closed.
    """
    from archivist.features.embeddings import embed_batch

    _assert_upsert_namespace_safe(collection, points)

    if not embed_inputs:
        raise ValueError("embed_deferred upsert missing embed_inputs")

    need_ids: list[str] = []
    need_texts: list[str] = []
    filled: list[dict[str, Any]] = []
    for p in points:
        pid = str(p["id"])
        vec = p.get("vector")
        if isinstance(vec, list) and len(vec) > 0:
            filled.append(p)
            continue
        text = embed_inputs.get(pid)
        if not text:
            raise ValueError(f"embed_deferred missing embed_input for point {pid}")
        need_ids.append(pid)
        need_texts.append(text)
        filled.append(p)

    if need_texts:
        t0 = time.monotonic()
        vectors = await embed_batch(need_texts)
        if len(vectors) != len(need_ids):
            raise ValueError(
                f"embed_batch size mismatch: got {len(vectors)} for {len(need_ids)} points"
            )
        by_id = dict(zip(need_ids, vectors, strict=True))
        for p in filled:
            pid = str(p["id"])
            if pid in by_id:
                p["vector"] = by_id[pid]
        # Observability only — counts / duration; never vectors or fact text.
        m.observe(m.STORE_EMBED_MS, (time.monotonic() - t0) * 1000)
        logger.info(
            "outbox.embed_deferred_filled",
            extra={
                "collection": collection,
                "point_count": len(need_ids),
                "duration_ms": round((time.monotonic() - t0) * 1000, 1),
            },
        )

    return filled


# ---------------------------------------------------------------------------
# Legacy inline-path deprecation (INIT-001/SPEC-004)
# ---------------------------------------------------------------------------

_legacy_inline_warned: bool = False


def warn_legacy_inline_qdrant_once() -> None:
    """Log a single process-wide deprecation warning for inline Qdrant writes.

    Call from every ``OUTBOX_ENABLED=false`` branch that still applies Qdrant
    mutations synchronously. Emits at most once per process so log volume stays
    bounded during the deprecation window (INIT-001/SPEC-004).
    """
    global _legacy_inline_warned
    if _legacy_inline_warned:
        return
    _legacy_inline_warned = True
    logger.warning(
        "OUTBOX_ENABLED=false uses the deprecated legacy inline Qdrant write path; "
        "set OUTBOX_ENABLED=true (the default) for durable transactional writes, "
        "or keep OUTBOX_ENABLED=false explicitly during the deprecation window "
        "(INIT-001/SPEC-004)"
    )


def reset_legacy_inline_warning_for_tests() -> None:
    """Reset the once-per-process guard — test-only helper."""
    global _legacy_inline_warned
    _legacy_inline_warned = False


# ---------------------------------------------------------------------------
# Module-level processor singleton (lazy — set by main.py after startup)
# ---------------------------------------------------------------------------

_processor: OutboxProcessor | None = None


def get_processor() -> OutboxProcessor | None:
    """Return the module-level ``OutboxProcessor`` singleton, or ``None``."""
    return _processor


def set_processor(processor: OutboxProcessor) -> None:
    """Register the module-level singleton.  Called once from ``app/main.py``."""
    global _processor
    _processor = processor


def notify_outbox_enqueued() -> None:
    """Wake the module-level ``OutboxProcessor`` singleton (no-op if unset)."""
    if _processor is not None:
        _processor.notify_enqueued()


def _upsert_payload_matches_memory(payload_raw: Any, memory_id: str) -> bool:
    """Return True if a ``qdrant_upsert`` outbox payload belongs to *memory_id*."""
    if not memory_id or not payload_raw:
        return False
    if isinstance(payload_raw, str):
        if memory_id not in payload_raw:
            return False
        try:
            parsed = json.loads(payload_raw)
        except (json.JSONDecodeError, TypeError):
            return False
    elif isinstance(payload_raw, dict):
        parsed = payload_raw
    else:
        return False

    if parsed.get("memory_id") == memory_id:
        return True
    for pt in parsed.get("points") or ():
        if not isinstance(pt, dict):
            continue
        if pt.get("id") == memory_id:
            return True
        pt_payload = pt.get("payload")
        if isinstance(pt_payload, dict) and pt_payload.get("parent_id") == memory_id:
            return True
    return False


async def cancel_pending_outbox_upserts(memory_id: str) -> tuple[int, bool]:
    """Cancel ``pending`` Qdrant upserts for *memory_id* and detect in-flight ones.

    Used by ``soft_delete_memory`` so a rapid ``store -> delete`` never:
      1. Fails with a spurious Qdrant HTTP 404 when the point has not been
         flushed from the outbox yet, or
      2. Resurrects a soft-deleted memory when the outbox drains later.

    Best-effort when the DB pool is not initialized (e.g. mocked unit tests):
    returns ``(0, False)`` cleanly.

    Returns:
        ``(cancelled_pending_count, has_processing_upsert)``
    """
    if not memory_id:
        return 0, False

    try:
        from archivist.storage.sqlite_pool import pool

        async with pool.read() as conn:
            rows = await conn.fetchall(
                """
                SELECT id, status, payload
                FROM outbox
                WHERE event_type = ?
                  AND status IN ('pending', 'processing')
                """,
                (EventType.QDRANT_UPSERT.value,),
            )
    except Exception as exc:
        logger.debug("outbox.cancel_pending_outbox_upserts read skipped: %s", exc)
        return 0, False

    matched_pending: list[str] = []
    matched_processing: list[str] = []
    for row in rows:
        if not _upsert_payload_matches_memory(row["payload"], memory_id):
            continue
        if row["status"] == "pending":
            matched_pending.append(str(row["id"]))
        elif row["status"] == "processing":
            matched_processing.append(str(row["id"]))

    if not matched_pending and not matched_processing:
        return 0, False

    cancelled = 0
    has_processing = bool(matched_processing)
    if matched_pending:
        now_iso = datetime.now(UTC).isoformat()
        placeholders = ",".join("?" * len(matched_pending))
        try:
            async with pool.write() as conn:
                cursor = await conn.execute(
                    f"""
                    UPDATE outbox
                    SET status = 'applied',
                        last_attempt = ?,
                        error = 'cancelled by soft_delete'
                    WHERE id IN ({placeholders})
                      AND status = 'pending'
                    """,
                    [now_iso, *matched_pending],
                )
                cancelled = cursor.rowcount or 0
                if cancelled < len(matched_pending):
                    # A previously pending row may have transitioned to
                    # 'processing' between read and write — re-check atomically.
                    check_rows = await conn.fetchall(
                        f"SELECT status FROM outbox WHERE id IN ({placeholders})",
                        matched_pending,
                    )
                    if any(r["status"] == "processing" for r in check_rows):
                        has_processing = True
        except Exception as exc:
            logger.warning(
                "outbox.cancel_pending_outbox_upserts write failed for %s: %s",
                memory_id,
                exc,
            )

    if cancelled:
        logger.info(
            "outbox.cancelled_pending_upserts",
            extra={
                "memory_id": memory_id,
                "cancelled": cancelled,
                "has_processing": has_processing,
            },
        )
        await m.refresh_outbox_gauges_async()

    return cancelled, has_processing
