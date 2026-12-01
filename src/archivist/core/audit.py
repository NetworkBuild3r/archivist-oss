"""Immutable audit logging for all memory operations."""

import asyncio
import json
import logging
import uuid
from datetime import UTC, datetime

from archivist.storage.graph import schema_guard

logger = logging.getLogger("archivist.audit")

_ensure_audit_schema = schema_guard("""
    CREATE TABLE IF NOT EXISTS audit_log (
        id TEXT PRIMARY KEY,
        timestamp TEXT NOT NULL,
        agent_id TEXT NOT NULL,
        action TEXT NOT NULL,
        memory_id TEXT,
        namespace TEXT,
        text_hash TEXT,
        version INTEGER,
        metadata TEXT DEFAULT '{}'
    );
    CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_log(timestamp);
    CREATE INDEX IF NOT EXISTS idx_audit_agent ON audit_log(agent_id);
    CREATE INDEX IF NOT EXISTS idx_audit_memory ON audit_log(memory_id);
    CREATE INDEX IF NOT EXISTS idx_audit_namespace ON audit_log(namespace);
""")


async def _ensure_audit_schema_async() -> None:
    """Run ``_ensure_audit_schema`` off the event loop when not yet applied."""
    if not getattr(_ensure_audit_schema, "applied", False):
        await asyncio.to_thread(_ensure_audit_schema)


async def log_memory_event(
    agent_id: str,
    action: str,
    memory_id: str,
    namespace: str,
    text_hash: str,
    version: int = 0,
    metadata: dict | None = None,
    *,
    conn=None,
):
    """Append an immutable entry to the audit log.

    When *conn* is provided (e.g. an open ``MemoryTransaction`` connection),
    the insert runs inside the caller's existing transaction instead of
    acquiring a separate SQLite write lock (INIT-034/SPEC-003).
    """
    from archivist.storage.sqlite_pool import pool

    if conn is None:
        await _ensure_audit_schema_async()
    entry_id = str(uuid.uuid4())
    now = datetime.now(UTC).isoformat()
    meta_json = json.dumps(metadata or {})
    params = (
        entry_id,
        now,
        agent_id,
        action,
        memory_id,
        namespace,
        text_hash,
        version,
        meta_json,
    )
    sql = """INSERT INTO audit_log (id, timestamp, agent_id, action, memory_id, namespace, text_hash, version, metadata)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"""

    try:
        if conn is not None:
            await conn.execute(sql, params)
        else:
            async with pool.write() as _conn:
                await _conn.execute(sql, params)
    except Exception as e:
        logger.error("Failed to write audit log: %s", e)


async def get_audit_trail(memory_id: str, limit: int = 50) -> list[dict]:
    """Query audit log for a specific memory ID."""
    from archivist.storage.sqlite_pool import pool

    await _ensure_audit_schema_async()
    async with pool.read() as conn:
        rows = await conn.fetchall(
            "SELECT * FROM audit_log WHERE memory_id = ? ORDER BY timestamp DESC LIMIT ?",
            (memory_id, limit),
        )
    return [dict(r) for r in rows]


async def get_agent_activity(agent_id: str, limit: int = 50) -> list[dict]:
    """Query audit log for agent activity."""
    from archivist.storage.sqlite_pool import pool

    await _ensure_audit_schema_async()
    async with pool.read() as conn:
        if agent_id:
            rows = await conn.fetchall(
                "SELECT * FROM audit_log WHERE agent_id = ? ORDER BY timestamp DESC LIMIT ?",
                (agent_id, limit),
            )
        else:
            rows = await conn.fetchall(
                "SELECT * FROM audit_log ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            )
    return [dict(r) for r in rows]
