"""Namespace memory inventory — counts by memory_type, top entities, fleet tips flag.

Used by Stage 0 memory awareness (v1.6). Cached per namespace with TTL;
invalidated alongside hot_cache on namespace writes.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

logger = logging.getLogger("archivist.inventory")

INVENTORY_TTL_SECONDS = 60
_INVENTORY_CACHE_MAX = 256

_lock = threading.Lock()
_cache: dict[str, tuple[float, NamespaceInventory]] = {}


@dataclass(frozen=True)
class NamespaceInventory:
    namespace: str
    total_memories: int
    by_type: dict[str, int]
    top_entities: list[str]
    has_fleet_tips: bool
    cached_at: float


def invalidate(namespace: str) -> None:
    """Drop cached inventory for one namespace (empty string clears default bucket)."""
    with _lock:
        _cache.pop(namespace, None)
    try:
        import archivist.retrieval.query_classifier as query_classifier

        query_classifier.invalidate_cache(namespace)
    except Exception as exc:
        logger.debug(
            "inventory.invalidate: query_classifier cache invalidation failed for %s: %s",
            namespace,
            exc,
        )


def invalidate_all() -> None:
    with _lock:
        _cache.clear()
    try:
        import archivist.retrieval.query_classifier as query_classifier

        query_classifier.invalidate_all_cache()
    except Exception as exc:
        logger.debug(
            "inventory.invalidate_all: query_classifier cache invalidation failed: %s", exc
        )


async def _fetch_top_entities(conn, namespace: str, limit: int = 10) -> list[str]:
    """Entity names linked to this namespace via facts + memory_chunks file paths."""
    if not namespace:
        return []
    try:
        rows = await conn.fetchall(
            """
            SELECT DISTINCT e.name, e.mention_count
            FROM entities e
            JOIN facts f ON f.entity_id = e.id
                AND f.is_active = 1
                AND COALESCE(f.is_suppressed, 0) = 0
                AND f.namespace = ?
                AND f.source_file <> ''
            JOIN memory_chunks mc ON mc.file_path = f.source_file
                AND mc.namespace = ?
                AND COALESCE(mc.is_excluded, 0) = 0
                AND COALESCE(mc.is_suppressed, 0) = 0
            WHERE e.namespace = ?
            ORDER BY e.mention_count DESC
            LIMIT ?
            """,
            (namespace, namespace, namespace, limit),
        )
        if rows:
            return [r["name"] for r in rows]
    except Exception as e:
        logger.debug("Top entities query failed for %s: %s", namespace, e)

    try:
        rows = await conn.fetchall(
            """
            SELECT name, mention_count FROM entities
            WHERE mention_count >= 2 AND namespace = ?
            ORDER BY mention_count DESC
            LIMIT ?
            """,
            (namespace, limit),
        )
        return [r["name"] for r in rows]
    except Exception as e:
        logger.debug("Top entities fallback failed: %s", e)
        return []


async def _fetch_inventory(namespace: str) -> NamespaceInventory:
    from archivist.storage.sqlite_pool import pool

    async with pool.read() as conn:
        by_type: dict[str, int] = {}
        if namespace:
            rows = await conn.fetchall(
                """
                SELECT memory_type, COUNT(*) AS cnt
                FROM memory_chunks
                WHERE namespace = ?
                  AND COALESCE(is_excluded, 0) = 0
                  AND COALESCE(is_suppressed, 0) = 0
                GROUP BY memory_type
                """,
                (namespace,),
            )
        else:
            rows = await conn.fetchall(
                """
                SELECT memory_type, COUNT(*) AS cnt
                FROM memory_chunks
                WHERE COALESCE(is_excluded, 0) = 0
                  AND COALESCE(is_suppressed, 0) = 0
                GROUP BY memory_type
                """
            )
        for row in rows:
            by_type[row["memory_type"] or "general"] = row["cnt"]

        total = sum(by_type.values())
        top_entities = await _fetch_top_entities(conn, namespace, limit=10)

        has_fleet = False
        try:
            tip_row = await conn.fetchone(
                "SELECT COUNT(*) AS c FROM tips WHERE agent_id = 'fleet' AND archived = 0"
            )
            has_fleet = bool(tip_row is not None and tip_row["c"] and tip_row["c"] > 0)
        except Exception as exc:
            logger.debug("inventory: fleet tips check failed: %s", exc)

    return NamespaceInventory(
        namespace=namespace,
        total_memories=total,
        by_type=by_type,
        top_entities=top_entities,
        has_fleet_tips=has_fleet,
        cached_at=time.monotonic(),
    )


async def get_inventory(namespace: str) -> NamespaceInventory:
    """Return inventory for namespace, using TTL cache."""
    now = time.monotonic()
    with _lock:
        hit = _cache.get(namespace)
        if hit is not None:
            ts, inv = hit
            if now - ts <= INVENTORY_TTL_SECONDS:
                return inv
    fresh = await _fetch_inventory(namespace)
    with _lock:
        _cache[namespace] = (now, fresh)
        if len(_cache) > _INVENTORY_CACHE_MAX:
            expired = [k for k, (ts, _) in _cache.items() if now - ts > INVENTORY_TTL_SECONDS]
            for k in expired:
                del _cache[k]
            if len(_cache) > _INVENTORY_CACHE_MAX:
                oldest = sorted(_cache.items(), key=lambda kv: kv[1][0])
                for k, _ in oldest[: len(oldest) // 2]:
                    del _cache[k]
    return fresh
