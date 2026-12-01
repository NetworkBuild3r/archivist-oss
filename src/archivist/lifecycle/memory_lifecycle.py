"""Unified delete and archive functions for memories and all derived artifacts.

Every code path that removes or archives a memory MUST go through this module.
Adding a new artifact type to the write pipeline requires adding a corresponding
cleanup step here and registering it in ``cascade.py``'s orphan sweeper.
"""

import asyncio
import logging
import sqlite3
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import aiosqlite
from qdrant_client.models import FieldCondition, Filter, MatchValue

if TYPE_CHECKING:
    pass

import archivist.core.metrics as m
import archivist.lifecycle.curator_queue as curator_queue
from archivist.core.audit import log_memory_event
from archivist.lifecycle.cascade import (
    PartialDeletionError,
    _qdrant_delete,
    _qdrant_set_payload,
    _scroll_all,
)
from archivist.storage.collection_router import collection_for
from archivist.storage.graph import (
    delete_fts_chunks_batch,
    delete_hotness,
    delete_memory_points,
    delete_needle_tokens_batch,
    lookup_memory_points,
    set_fts_excluded_batch,
)
from archivist.storage.qdrant import qdrant_client
from archivist.storage.structured_facts import delete_structured_facts

logger = logging.getLogger("archivist.memory_lifecycle")


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class DeleteResult:
    """Counts of artifacts removed per type."""

    memory_id: str = ""
    qdrant_primary: int = 0
    qdrant_reverse_hyde: int = 0
    qdrant_micro_chunks: int = 0
    fts_entries: int = 0
    registry_tokens: int = 0
    entity_facts: int = 0
    memory_hotness: int = 0
    failed_steps: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return (
            self.qdrant_primary
            + self.qdrant_reverse_hyde
            + self.qdrant_micro_chunks
            + self.fts_entries
            + self.registry_tokens
            + self.entity_facts
            + self.memory_hotness
        )


@dataclass
class ArchiveResult:
    """Per-step success flags for archive operations."""

    memory_id: str = ""
    primary_archived: bool = False
    reverse_hyde_archived: bool = False
    micro_chunks_archived: bool = False
    failed_steps: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(
            [
                self.primary_archived,
                self.reverse_hyde_archived,
                self.micro_chunks_archived,
            ]
        )


# ---------------------------------------------------------------------------
# Delete helpers
# ---------------------------------------------------------------------------


async def _resolve_child_ids(
    memory_id: str,
    client,
    col: str,
    failed_steps: list[str],
) -> tuple[list[str], list[str]]:
    """Return (micro_ids, hyde_ids) for a given memory.

    Tries the SQLite ``memory_points`` table first (O(1), no Qdrant round-trip).
    Falls back to paginated Qdrant scroll for legacy memories that pre-date the
    ``memory_points`` write path.
    """
    mp_rows = await lookup_memory_points(memory_id)
    if mp_rows:
        micro_ids = [r["qdrant_id"] for r in mp_rows if r["point_type"] == "micro_chunk"]
        hyde_ids = [
            r["qdrant_id"]
            for r in mp_rows
            if r["point_type"] not in ("primary", "micro_chunk") and r["qdrant_id"] != memory_id
        ]
        logger.debug(
            "delete.child_lookup from memory_points: micro=%d derived=%d",
            len(micro_ids),
            len(hyde_ids),
        )
        return micro_ids, hyde_ids

    micro_ids = await asyncio.to_thread(
        _scroll_all,
        client,
        col,
        Filter(must=[FieldCondition(key="parent_id", match=MatchValue(value=memory_id))]),
        "scroll_micro_chunks",
        memory_id,
        failed_steps,
    )
    hyde_ids = await asyncio.to_thread(
        _scroll_all,
        client,
        col,
        Filter(must=[FieldCondition(key="source_memory_id", match=MatchValue(value=memory_id))]),
        "scroll_reverse_hyde",
        memory_id,
        failed_steps,
    )
    return micro_ids, hyde_ids


async def _delete_qdrant_points(
    memory_id: str,
    micro_ids: list[str],
    hyde_ids: list[str],
    client,
    col: str,
    failed_steps: list[str],
    txn: Any = None,
) -> tuple[int, int, int]:
    """Delete primary + child Qdrant points.  Returns (primary, hyde, micro) counts.

    When ``OUTBOX_ENABLED=True``, the Qdrant deletes are enqueued in the outbox
    table atomically with the SQLite artefact cleanup in ``delete_memory_complete``.
    Pass an open ``MemoryTransaction`` via *txn* so both writes share one commit.

    When ``OUTBOX_ENABLED=False`` (opt-out during the INIT-001/SPEC-004
    deprecation window), behaviour is identical to Phase 2 (synchronous delete
    with retry, failures appended to *failed_steps*).
    """
    from archivist.core.config import OUTBOX_ENABLED

    if OUTBOX_ENABLED:
        # Enqueue outbox events.  The actual Qdrant calls happen asynchronously
        # via OutboxProcessor.  Return approximate counts so result metrics are
        # still populated.
        all_ids = [memory_id] + hyde_ids + micro_ids
        if txn is not None:
            txn.enqueue_qdrant_delete(col, all_ids, memory_id=memory_id)
        else:
            from archivist.storage.transaction import MemoryTransaction

            async with MemoryTransaction() as _txn:
                _txn.enqueue_qdrant_delete(col, all_ids, memory_id=memory_id)
        return 1, len(hyde_ids), len(micro_ids)

    # Legacy synchronous path (OUTBOX_ENABLED=False) — deprecated INIT-001/SPEC-004.
    from archivist.storage.outbox import warn_legacy_inline_qdrant_once

    warn_legacy_inline_qdrant_once()
    primary_count = await _qdrant_delete(
        client,
        col,
        [memory_id],
        "qdrant_primary",
        memory_id,
        failed_steps,
    )

    all_child_ids = hyde_ids + micro_ids
    if all_child_ids:
        await _qdrant_delete(
            client,
            col,
            all_child_ids,
            "qdrant_children",
            memory_id,
            failed_steps,
        )

    return primary_count, len(hyde_ids), len(micro_ids)


async def _delete_sqlite_artifacts(
    memory_id: str,
    all_ids: list[str],
    failed_steps: list[str],
    txn: Any = None,
) -> tuple[int, int, int]:
    """Delete FTS, needle registry, and entity facts rows.  Returns (fts, needle, facts) counts.

    Each step is independently try/excepted so a failure in one does not block
    the others.

    Args:
        txn: Optional open ``MemoryTransaction``.  When provided, ``txn.conn``
            is threaded through to ``delete_fts_chunks_batch``,
            ``delete_needle_tokens_batch``, and
            ``_delete_entity_facts_for_memory`` so all three SQLite cleanup
            steps and the outbox event land in one atomic commit — making
            this helper genuinely reusable from ``delete_memory_complete``'s
            ``OUTBOX_ENABLED`` branch instead of that branch duplicating
            these same three try/except blocks inline (INIT-022/SPEC-004,
            `M4`). When ``None`` (default) each helper acquires its own
            ``pool.write()`` lock (legacy/non-outbox behaviour).
    """
    conn: aiosqlite.Connection | None = txn.conn if txn is not None else None

    fts_count = 0
    try:
        fts_count = await delete_fts_chunks_batch(all_ids, conn=conn)
    except (sqlite3.Error, OSError) as e:
        logger.error("cascade.fts_batch failed for %s: %s", memory_id, e)
        failed_steps.append("fts_batch")

    needle_count = 0
    try:
        needle_count = await delete_needle_tokens_batch(all_ids, conn=conn)
    except (sqlite3.Error, OSError) as e:
        logger.error("cascade.needle_batch failed for %s: %s", memory_id, e)
        failed_steps.append("needle_batch")

    facts_count = 0
    try:
        facts_count = await _delete_entity_facts_for_memory(memory_id, conn=conn)
    except (sqlite3.Error, OSError) as e:
        logger.error("cascade.entity_facts failed for %s: %s", memory_id, e)
        failed_steps.append("entity_facts")

    return fts_count, needle_count, facts_count


async def _delete_best_effort_rows(memory_id: str) -> int:
    """Delete memory_hotness and memory_points rows (best-effort, logged at DEBUG on miss).

    Returns count from memory_hotness deletion (0 if the row was absent).
    """
    hotness_count = 0
    try:
        hotness_count = await delete_hotness(memory_id)
    except Exception as e:
        logger.debug("cascade.memory_hotness skipped for %s: %s", memory_id, e)

    try:
        await delete_memory_points(memory_id)
    except Exception as e:
        logger.debug("cascade.memory_points cleanup skipped for %s: %s", memory_id, e)

    try:
        await delete_structured_facts(memory_id)
    except Exception as e:
        logger.debug("cascade.memory_structured_facts cleanup skipped for %s: %s", memory_id, e)

    return hotness_count


async def _finalize_delete(
    result: DeleteResult,
    namespace: str,
    col: str,
) -> None:
    """Emit metrics, structured log, audit entry, and raise PartialDeletionError if needed.

    All observability and error-gate logic in one place.  Must be the last step
    in the delete orchestrator.
    """
    m.inc(m.DELETE_COMPLETE, {"namespace": namespace})

    logger.info(
        "memory.deleted_complete",
        extra={
            "memory_id": result.memory_id,
            "namespace": namespace,
            "collection": col,
            "qdrant_primary": result.qdrant_primary,
            "qdrant_reverse_hyde": result.qdrant_reverse_hyde,
            "qdrant_micro_chunks": result.qdrant_micro_chunks,
            "fts_entries": result.fts_entries,
            "registry_tokens": result.registry_tokens,
            "entity_facts": result.entity_facts,
            "memory_hotness": result.memory_hotness,
            "failed_steps": result.failed_steps,
            "total_artifacts": result.total,
        },
    )

    metadata = asdict(result)
    metadata["result_type"] = "delete"
    await log_memory_event(
        agent_id="system",
        action="delete",
        memory_id=result.memory_id,
        namespace=namespace,
        text_hash="",
        metadata=metadata,
    )

    _critical = {"qdrant_primary", "qdrant_children"}
    if _critical & set(result.failed_steps):
        raise PartialDeletionError(result)
    if result.failed_steps:
        logger.warning(
            "delete_cascade partial failure for %s: %s",
            result.memory_id,
            result.failed_steps,
        )


# ---------------------------------------------------------------------------
# Archive helpers
# ---------------------------------------------------------------------------


async def _archive_qdrant_points(
    memory_id: str,
    client,
    col: str,
    failed_steps: list[str],
) -> ArchiveResult:
    """Set archived=True on primary + child Qdrant points.  Returns partial ArchiveResult.

    Failures are recorded into the caller-supplied *failed_steps* list; the
    returned ``ArchiveResult.failed_steps`` is the same list object.
    """
    result = ArchiveResult(memory_id=memory_id, failed_steps=failed_steps)
    payload = {"archived": True}

    result.primary_archived = await asyncio.to_thread(
        _qdrant_set_payload,
        client,
        col,
        payload,
        [memory_id],
        "archive_primary",
        memory_id,
        failed_steps,
    )

    result.reverse_hyde_archived = await asyncio.to_thread(
        _qdrant_set_payload,
        client,
        col,
        payload,
        Filter(must=[FieldCondition(key="source_memory_id", match=MatchValue(value=memory_id))]),
        "archive_reverse_hyde",
        memory_id,
        failed_steps,
    )

    result.micro_chunks_archived = await asyncio.to_thread(
        _qdrant_set_payload,
        client,
        col,
        payload,
        Filter(must=[FieldCondition(key="parent_id", match=MatchValue(value=memory_id))]),
        "archive_micro_chunks",
        memory_id,
        failed_steps,
    )

    return result


async def _archive_fts_rows(
    memory_id: str,
    micro_ids: list[str],
    hyde_ids: list[str],
) -> None:
    """Mark all FTS5 rows for a memory and its children as excluded (best-effort)."""
    all_ids = [memory_id] + micro_ids + hyde_ids
    try:
        await set_fts_excluded_batch(all_ids, 1)
    except Exception as e:
        logger.warning("archive.fts_excluded failed for %s: %s", memory_id, e)


async def _finalize_archive(
    result: ArchiveResult,
    namespace: str,
    col: str,
) -> None:
    """Emit metrics, structured log, and audit entry for an archive operation."""
    m.inc(m.ARCHIVE_COMPLETE, {"namespace": namespace})

    logger.info(
        "memory.archived_complete",
        extra={
            "memory_id": result.memory_id,
            "namespace": namespace,
            "collection": col,
            "primary": result.primary_archived,
            "reverse_hyde": result.reverse_hyde_archived,
            "micro_chunks": result.micro_chunks_archived,
            "failed_steps": result.failed_steps,
        },
    )

    metadata = asdict(result)
    metadata["result_type"] = "archive"
    await log_memory_event(
        agent_id="system",
        action="archive",
        memory_id=result.memory_id,
        namespace=namespace,
        text_hash="",
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# SQLite entity-facts helper (synchronous, called via asyncio.to_thread)
# ---------------------------------------------------------------------------


async def _delete_entity_facts_for_memory(
    memory_id: str,
    conn: aiosqlite.Connection | None = None,
) -> int:
    """Soft-deactivate entity facts linked to *memory_id*.

    Primary path: exact match on the ``memory_id`` column (indexed, O(log n)).
    Fallback path: LIKE match on ``source_file`` for pre-migration rows where
    ``memory_id`` is still empty.  Once all rows are backfilled the fallback
    becomes a no-op.

    Args:
        conn: Optional open ``aiosqlite.Connection`` (e.g. from a
            ``MemoryTransaction``).  When provided, the UPDATE statements
            join the caller's transaction instead of acquiring a new
            ``pool.write()`` lock. When ``None`` (default) a fresh write-lock
            is acquired from the pool (INIT-022/SPEC-004, `M4`).

    Returns count of soft-deactivated facts.
    """

    async def _run(c: Any) -> int:
        try:
            cur = await c.execute(
                "UPDATE facts SET is_active = 0 WHERE memory_id = ? AND is_active = 1",
                (memory_id,),
            )
            deactivated = cur.rowcount

            cur2 = await c.execute(
                "UPDATE facts SET is_active = 0 "
                "WHERE source_file LIKE ? AND is_active = 1 AND memory_id = ''",
                (f"%{memory_id}%",),
            )
            deactivated += cur2.rowcount

            return deactivated
        except Exception as e:
            logger.warning(
                "delete_entity_facts failed for memory %s: %s",
                memory_id,
                e,
            )
            return 0

    if conn is not None:
        return await _run(conn)

    from archivist.storage.sqlite_pool import pool

    async with pool.write() as c:
        return await _run(c)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def delete_memory_complete(
    memory_id: str,
    namespace: str,
    *,
    collection: str | None = None,
) -> DeleteResult:
    """Delete a memory and ALL derived artifacts.

    This is the ONLY function that should delete memories.

    Args:
        memory_id: The Qdrant point ID of the primary memory.
        namespace: The namespace for collection routing.
        collection: Override collection name (if known). Defaults to
                    ``collection_for(namespace)``.

    Returns:
        DeleteResult with counts of deleted artifacts per type.

    Raises:
        PartialDeletionError: If the primary Qdrant point delete fails or
            more than two cascade steps fail.
    """
    from archivist.core.config import OUTBOX_ENABLED

    col = collection or collection_for(namespace)
    client = qdrant_client()
    result = DeleteResult(memory_id=memory_id)

    micro_ids, hyde_ids = await _resolve_child_ids(memory_id, client, col, result.failed_steps)
    all_ids = [memory_id] + hyde_ids + micro_ids

    if OUTBOX_ENABLED:
        # Atomically enqueue the Qdrant-delete event AND clean up all SQLite
        # artefacts (FTS, needle registry, memory_points) inside a single
        # pool.write() transaction.  A crash mid-way rolls everything back —
        # no orphaned outbox row without the corresponding SQLite cleanup, and
        # no SQLite cleanup without the outbox row.
        from archivist.storage.transaction import MemoryTransaction

        async with MemoryTransaction() as txn:
            txn.enqueue_qdrant_delete(col, all_ids, memory_id=memory_id)

            # SQLite cleanup — reuses the same helper as the legacy path
            # below, passing this transaction's connection through so all
            # three steps and the outbox enqueue above commit together
            # (INIT-022/SPEC-004, `M4`; previously duplicated inline here).
            (
                fts_count,
                needle_count,
                facts_count,
            ) = await _delete_sqlite_artifacts(memory_id, all_ids, result.failed_steps, txn=txn)

        result.qdrant_primary = 1
        result.qdrant_reverse_hyde = len(hyde_ids)
        result.qdrant_micro_chunks = len(micro_ids)
        result.fts_entries = fts_count
        result.registry_tokens = needle_count
        result.entity_facts = facts_count
    else:
        # Legacy path: synchronous Qdrant deletes then independent SQLite steps
        # (deprecated INIT-001/SPEC-004 — warn once inside _delete_qdrant_points).
        (
            result.qdrant_primary,
            result.qdrant_reverse_hyde,
            result.qdrant_micro_chunks,
        ) = await _delete_qdrant_points(
            memory_id, micro_ids, hyde_ids, client, col, result.failed_steps
        )

        (
            result.fts_entries,
            result.registry_tokens,
            result.entity_facts,
        ) = await _delete_sqlite_artifacts(memory_id, all_ids, result.failed_steps)

    result.memory_hotness = await _delete_best_effort_rows(memory_id)

    await _finalize_delete(result, namespace, col)
    return result


async def archive_memory_complete(
    memory_id: str,
    namespace: str,
    *,
    collection: str | None = None,
) -> ArchiveResult:
    """Set archived=True on a memory and ALL derived Qdrant points.

    Archives: primary point + reverse HyDE + micro-chunks.
    Also marks all related FTS5 rows as excluded so archived memories no longer
    appear in BM25/FTS keyword search.

    Returns ArchiveResult with per-step success flags.
    """
    col = collection or collection_for(namespace)
    client = qdrant_client()
    failed_steps: list[str] = []

    micro_ids, hyde_ids = await _resolve_child_ids(memory_id, client, col, failed_steps)

    result = await _archive_qdrant_points(memory_id, client, col, failed_steps)
    await _archive_fts_rows(memory_id, micro_ids, hyde_ids)
    await _finalize_archive(result, namespace, col)
    return result


async def soft_delete_memory(memory_id: str, namespace: str) -> dict:
    """Mark a memory as deleted and enqueue a background hard-cascade.

    Hot path (~5 ms, non-blocking):
      1. Set ``deleted=True`` on the primary Qdrant point and all child points
         (micro-chunks, reverse HyDE) so they disappear from vector search
         immediately.
      2. Mark the primary FTS entry (and any discovered child entries) as
         excluded so the memory disappears from BM25 search immediately.
      3. Enqueue a ``delete_memory`` job in ``curator_queue`` for the full
         hard-cascade (run by the background drain loop).
      4. Log to ``audit_log`` with status ``"soft_delete_initiated"``.

    Returns a dict with ``{"status": "soft_delete_initiated", "op_id": ...}``.

    Raises:
        RuntimeError: If the primary Qdrant ``set_payload`` call fails (critical).
    """
    col = collection_for(namespace)
    client = qdrant_client()
    failed_steps: list[str] = []
    deleted_payload = {"deleted": True}

    # 0. Verify Qdrant point namespace ownership before any destructive mutation
    # or outbox cancellation (INIT-037/SPEC-003, SECFIND-003).
    try:
        retrieved = await asyncio.to_thread(
            client.retrieve,
            collection_name=col,
            ids=[memory_id],
            with_payload=True,
        )
    except Exception:
        retrieved = []
    if isinstance(retrieved, list) and retrieved:
        pt_payload = getattr(retrieved[0], "payload", None) or {}
        if isinstance(pt_payload, dict):
            pt_ns = str(pt_payload.get("namespace") or "").strip()
            if pt_ns and pt_ns != namespace:
                raise PermissionError(
                    f"Memory '{memory_id}' belongs to namespace '{pt_ns}', not '{namespace}'"
                )

    # 1. Cancel any pending outbox upserts for this memory_id so the outbox
    # worker cannot resurrect a soft-deleted memory and so a Qdrant 404 (for a
    # point that had not yet been flushed from outbox) is handled cleanly.
    from archivist.storage.outbox import cancel_pending_outbox_upserts

    cancelled_outbox, has_inflight_outbox = await cancel_pending_outbox_upserts(memory_id)

    # 1a-1b. Resolve child IDs in O(1) via memory_points when available (INIT-032/SPEC-003)
    # so we can mark primary + children deleted by exact point ID in one Qdrant call and
    # immediately hide child passage chunks from FTS5 BM25, avoiding two full-collection
    # Qdrant Filter payload scans on every delete under high churn.
    known_child_ids: list[str] = []
    has_point_registry = False
    try:
        mp_rows = await lookup_memory_points(memory_id)
        if mp_rows:
            has_point_registry = True
            known_child_ids = [
                str(r["qdrant_id"])
                for r in mp_rows
                if r.get("qdrant_id") and str(r["qdrant_id"]) != memory_id
            ]
    except Exception as _mp_err:
        logger.debug("soft_delete.memory_points lookup skipped for %s: %s", memory_id, _mp_err)

    primary_and_children = [memory_id, *known_child_ids]

    # 1a. Mark primary point (plus known children when registered) as deleted in Qdrant.
    await asyncio.to_thread(
        _qdrant_set_payload,
        client,
        col,
        deleted_payload,
        primary_and_children if has_point_registry else [memory_id],
        "soft_delete_primary",
        memory_id,
        failed_steps,
        allow_not_found=bool(cancelled_outbox or has_inflight_outbox),
    )
    if "soft_delete_primary" in failed_steps:
        raise RuntimeError(f"soft_delete_memory: primary Qdrant set_payload failed for {memory_id}")

    # If an upsert for this memory_id was mid-flight ('processing') in the outbox
    # worker when soft_delete ran, enqueue a follow-up set_payload tombstone so
    # the point is marked deleted immediately after the in-flight upsert lands.
    if has_inflight_outbox:
        try:
            from archivist.storage.transaction import MemoryTransaction

            async with MemoryTransaction() as txn:
                txn.enqueue_qdrant_set_payload(
                    collection=col,
                    payload=deleted_payload,
                    ids=primary_and_children,
                    memory_id=memory_id,
                )
        except Exception as _ob_err:
            logger.debug(
                "soft_delete.inflight_tombstone_enqueue failed for %s: %s",
                memory_id,
                _ob_err,
            )

    # 1b. Legacy fallback: when no memory_points rows exist (pre-Phase-2 memories),
    # mark child points via Qdrant filter scan.
    if not has_point_registry:
        await asyncio.to_thread(
            _qdrant_set_payload,
            client,
            col,
            deleted_payload,
            Filter(must=[FieldCondition(key="parent_id", match=MatchValue(value=memory_id))]),
            "soft_delete_micro_chunks",
            memory_id,
            failed_steps,
        )
        await asyncio.to_thread(
            _qdrant_set_payload,
            client,
            col,
            deleted_payload,
            Filter(
                must=[FieldCondition(key="source_memory_id", match=MatchValue(value=memory_id))]
            ),
            "soft_delete_reverse_hyde",
            memory_id,
            failed_steps,
        )

    # 2. Exclude primary + all known child FTS entries immediately so deleted
    # passage/micro chunks never pollute or slow down BM25 queries before the
    # background hard-cascade runs (INIT-032/SPEC-003).
    try:
        await set_fts_excluded_batch(primary_and_children, 1)
    except Exception as e:
        logger.warning("soft_delete.fts_excluded failed for %s: %s", memory_id, e)

    # 2b. Purge any lazy-cached structured facts immediately so tombstoned
    # memories never leak cached preferences or events into graph_facts
    # (INIT-035/SPEC-004).
    try:
        await delete_structured_facts(memory_id)
    except Exception as e:
        logger.debug("soft_delete.structured_facts cleanup skipped for %s: %s", memory_id, e)

    # 3. Enqueue the background hard-cascade.
    op_id = await curator_queue.enqueue(
        "delete_memory",
        {"memory_ids": [memory_id], "namespace": namespace},
    )

    # 4. Audit log.
    await log_memory_event(
        agent_id="system",
        action="soft_delete",
        memory_id=memory_id,
        namespace=namespace,
        text_hash="",
        metadata={
            "op_id": op_id,
            "failed_steps": failed_steps,
            "status": "soft_delete_initiated",
        },
    )

    m.inc(m.SOFT_DELETE_INITIATED, {"namespace": namespace})

    logger.info(
        "memory.soft_deleted",
        extra={
            "memory_id": memory_id,
            "namespace": namespace,
            "op_id": op_id,
            "failed_steps": failed_steps,
        },
    )

    return {"status": "soft_delete_initiated", "op_id": op_id}
