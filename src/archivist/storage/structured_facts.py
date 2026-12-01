"""Per-memory structured facts & user-preference lazy cache (INIT-035/SPEC-004).

Stores verbatim-verified structured facts (events with resolved ISO dates,
user preferences, state changes, and entities) keyed strictly by ``memory_id``.

Security & isolation invariants:
- Never queried globally without an explicit list of already-RBAC-authorized
  ``memory_id`` values from Archivist's retrieval pipeline.
- Every row carries ``memory_id``, ``namespace``, ``agent_id``, ``actor_id``,
  ``sensitivity``, and ``verbatim_quote`` for provenance auditing.
- Cascade-deleted on both ``soft_delete_memory`` and hard-delete
  (``delete_memory_complete``) via :func:`delete_structured_facts`.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from archivist.storage.graph_schema import _BATCH_CHUNK, schema_guard

logger = logging.getLogger("archivist.structured_facts")

EXTRACTOR_VERSION = "v1"

_VALID_FACT_TYPES = frozenset({"event", "preference", "state", "entity"})

_ensure_structured_facts_schema = schema_guard(
    """
    CREATE TABLE IF NOT EXISTS memory_structured_facts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        memory_id TEXT NOT NULL,
        namespace TEXT NOT NULL DEFAULT 'default',
        agent_id TEXT NOT NULL DEFAULT '',
        actor_id TEXT NOT NULL DEFAULT '',
        sensitivity TEXT NOT NULL DEFAULT '',
        fact_type TEXT NOT NULL,
        statement TEXT NOT NULL,
        event_date_iso TEXT NOT NULL DEFAULT '',
        session_date_iso TEXT NOT NULL DEFAULT '',
        verbatim_quote TEXT NOT NULL DEFAULT '',
        extractor_version TEXT NOT NULL DEFAULT 'v1',
        created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_msf_memory_id
        ON memory_structured_facts(memory_id);
    CREATE INDEX IF NOT EXISTS idx_msf_ns_mem
        ON memory_structured_facts(namespace, memory_id);

    CREATE TABLE IF NOT EXISTS memory_structured_facts_meta (
        memory_id TEXT PRIMARY KEY,
        namespace TEXT NOT NULL DEFAULT 'default',
        extractor_version TEXT NOT NULL DEFAULT 'v1',
        fact_count INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_msf_meta_ns
        ON memory_structured_facts_meta(namespace);
    """
)


async def get_structured_facts_batch(
    memory_ids: list[str],
    *,
    namespace: str = "",
    extractor_version: str = EXTRACTOR_VERSION,
) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    """Load cached structured facts for an authorized list of ``memory_ids``.

    Returns ``(facts_by_memory_id, cached_memory_ids)`` where
    ``cached_memory_ids`` contains every ``memory_id`` in *memory_ids* that has
    already been processed for *extractor_version* (including sessions that
    legitimately yielded 0 facts, preventing repeated LLM calls).
    """
    clean_ids = [str(mid).strip() for mid in memory_ids if str(mid).strip()]
    if not clean_ids:
        return {}, set()

    from archivist.storage.sqlite_pool import pool

    facts_by_id: dict[str, list[dict[str, Any]]] = {}
    cached_ids: set[str] = set()

    try:
        _ensure_structured_facts_schema()
        async with pool.read() as conn:
            for i in range(0, len(clean_ids), _BATCH_CHUNK):
                chunk = clean_ids[i : i + _BATCH_CHUNK]
                placeholders = ",".join("?" for _ in chunk)

                meta_params: list[Any] = [*chunk, extractor_version]
                meta_sql = (
                    "SELECT memory_id FROM memory_structured_facts_meta "
                    f"WHERE memory_id IN ({placeholders}) AND extractor_version = ?"
                )
                if namespace:
                    meta_sql += " AND namespace = ?"
                    meta_params.append(namespace)
                meta_rows = await (await conn.execute(meta_sql, tuple(meta_params))).fetchall()
                for row in meta_rows:
                    cached_ids.add(str(row["memory_id"]))

                fact_params: list[Any] = [*chunk, extractor_version]
                fact_sql = (
                    "SELECT memory_id, namespace, agent_id, actor_id, sensitivity, "
                    "fact_type, statement, event_date_iso, session_date_iso, "
                    "verbatim_quote, extractor_version, created_at "
                    "FROM memory_structured_facts "
                    f"WHERE memory_id IN ({placeholders}) AND extractor_version = ?"
                )
                if namespace:
                    fact_sql += " AND namespace = ?"
                    fact_params.append(namespace)
                fact_sql += " ORDER BY id ASC"
                fact_rows = await (await conn.execute(fact_sql, tuple(fact_params))).fetchall()
                for row in fact_rows:
                    d = dict(row)
                    mid = str(d["memory_id"])
                    facts_by_id.setdefault(mid, []).append(d)
    except Exception as e:
        if "no such table" not in str(e).lower():
            logger.warning("get_structured_facts_batch failed: %s", e)
        return {}, set()

    return facts_by_id, cached_ids


async def save_structured_facts(
    memory_id: str,
    facts: list[dict[str, Any]],
    *,
    namespace: str = "default",
    agent_id: str = "",
    actor_id: str = "",
    sensitivity: str = "",
    session_date_iso: str = "",
    extractor_version: str = EXTRACTOR_VERSION,
) -> int:
    """Persist verified structured facts for *memory_id* atomically.

    Replaces any prior rows for *(memory_id, extractor_version)* and records a
    marker in ``memory_structured_facts_meta`` even when *facts* is empty so
    subsequent reads skip re-extraction.
    """
    mid = str(memory_id or "").strip()
    if not mid:
        return 0

    from archivist.storage.sqlite_pool import pool

    now = datetime.now(UTC).isoformat()
    ns = str(namespace or "default")
    sanitized_rows: list[tuple[Any, ...]] = []
    for fact in facts:
        if not isinstance(fact, dict):
            continue
        ftype = str(fact.get("fact_type") or "state").strip().lower()
        if ftype not in _VALID_FACT_TYPES:
            ftype = "state"
        stmt = str(fact.get("statement") or "").strip()
        if not stmt:
            continue
        ev_date = str(fact.get("event_date_iso") or "").strip()
        sess_date = str(fact.get("session_date_iso") or session_date_iso or "").strip()
        quote = str(fact.get("verbatim_quote") or "").strip()
        sanitized_rows.append(
            (
                mid,
                ns,
                str(agent_id or ""),
                str(actor_id or ""),
                str(sensitivity or ""),
                ftype,
                stmt,
                ev_date,
                sess_date,
                quote,
                extractor_version,
                now,
            )
        )

    try:
        _ensure_structured_facts_schema()
        async with pool.write() as conn:
            await conn.execute(
                "DELETE FROM memory_structured_facts WHERE memory_id = ? AND extractor_version = ?",
                (mid, extractor_version),
            )
            if sanitized_rows:
                await conn.executemany(
                    "INSERT INTO memory_structured_facts ("
                    "memory_id, namespace, agent_id, actor_id, sensitivity, "
                    "fact_type, statement, event_date_iso, session_date_iso, "
                    "verbatim_quote, extractor_version, created_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    sanitized_rows,
                )
            await conn.execute(
                "INSERT INTO memory_structured_facts_meta "
                "(memory_id, namespace, extractor_version, fact_count, created_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT (memory_id) DO UPDATE SET "
                "namespace = excluded.namespace, "
                "extractor_version = excluded.extractor_version, "
                "fact_count = excluded.fact_count, "
                "created_at = excluded.created_at",
                (mid, ns, extractor_version, len(sanitized_rows), now),
            )
        return len(sanitized_rows)
    except Exception as e:
        logger.warning("save_structured_facts failed for %s: %s", mid, e)
        return 0


async def delete_structured_facts(memory_id: str) -> int:
    """Remove all structured-fact cache rows for *memory_id*.

    Called by both ``soft_delete_memory`` and hard-delete cascade cleanup.
    Silently returns ``0`` if the tables have not been created yet.
    """
    mid = str(memory_id or "").strip()
    if not mid:
        return 0

    from archivist.storage.sqlite_pool import pool

    try:
        async with pool.write() as conn:
            cur = await conn.execute(
                "DELETE FROM memory_structured_facts WHERE memory_id = ?",
                (mid,),
            )
            await conn.execute(
                "DELETE FROM memory_structured_facts_meta WHERE memory_id = ?",
                (mid,),
            )
            return int(cur.rowcount or 0)
    except Exception as e:
        if "no such table" in str(e).lower():
            return 0
        logger.warning("delete_structured_facts failed for %s: %s", mid, e)
        return 0
