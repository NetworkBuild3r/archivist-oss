"""Prometheus-compatible metrics for Archivist.

Exposes counters, histograms, and gauges via GET /metrics in the standard
text exposition format. No external dependency required — pure-Python
implementation that any Prometheus scraper can consume.

Histograms use pre-aggregated bucket counters (not raw sample lists) so
memory is O(buckets × label-sets) regardless of request volume.

When ``METRICS_ENABLED`` is false (see ``config``), recording is a no-op and
``render()`` returns an empty string.
"""

import asyncio
import logging
import sqlite3
import threading
from collections import defaultdict
from datetime import UTC, datetime

_lock = threading.Lock()

logger = logging.getLogger("archivist.metrics")

# ── Counters ─────────────────────────────────────────────────────────────────
_counters: dict[str, float] = defaultdict(float)

# ── Histograms (pre-aggregated bucket counts) ───────────────────────────────────
# Default buckets: latency in milliseconds (existing metrics).
_HISTOGRAM_BUCKETS_MS = [5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, float("inf")]
# Search result counts (number of items in ``sources``).
_SEARCH_RESULT_BUCKETS = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, float("inf")]

_histogram_buckets: dict[str, list[int]] = {}
# Parallel to _histogram_buckets keys: which bucket boundaries apply (ms vs result counts).
_histogram_layout: dict[str, list[float]] = {}
_histogram_counts: dict[str, int] = {}
_histogram_sums: dict[str, float] = {}


def _boundaries_for(name: str) -> list[float]:
    """Histogram bucket upper bounds for ``name`` (latency ms vs search result cardinality)."""
    if name == "archivist_search_results":
        return _SEARCH_RESULT_BUCKETS
    return _HISTOGRAM_BUCKETS_MS


# ── Gauges ───────────────────────────────────────────────────────────────────
_gauges: dict[str, float] = {}


def _metrics_enabled() -> bool:
    # Import inside the function avoids import cycles (config imports no metrics).
    from archivist.core.config import METRICS_ENABLED

    return METRICS_ENABLED


def inc(name: str, labels: dict | None = None, value: float = 1.0):
    """Increment a counter."""
    if not _metrics_enabled():
        return
    key = _key(name, labels)
    with _lock:
        _counters[key] += value


def observe(name: str, value: float, labels: dict | None = None):
    """Record a histogram observation (O(buckets), constant memory)."""
    if not _metrics_enabled():
        return
    boundaries = _boundaries_for(name)
    key = _key(name, labels)
    with _lock:
        buckets = _histogram_buckets.get(key)
        if buckets is None:
            buckets = [0] * len(boundaries)
            _histogram_buckets[key] = buckets
            _histogram_layout[key] = boundaries
            _histogram_counts[key] = 0
            _histogram_sums[key] = 0.0
        else:
            boundaries = _histogram_layout[key]
        # Store non-cumulative per-bucket counts; render() computes cumulative sums once.
        for i, boundary in enumerate(boundaries):
            if value <= boundary:
                buckets[i] += 1
                break
        _histogram_counts[key] = _histogram_counts.get(key, 0) + 1
        _histogram_sums[key] = _histogram_sums.get(key, 0.0) + value


def gauge_set(name: str, value: float, labels: dict | None = None):
    """Set a gauge to an absolute value."""
    if not _metrics_enabled():
        return
    key = _key(name, labels)
    with _lock:
        _gauges[key] = value


def gauge_inc(name: str, labels: dict | None = None, value: float = 1.0):
    if not _metrics_enabled():
        return
    key = _key(name, labels)
    with _lock:
        _gauges[key] = _gauges.get(key, 0) + value


def _key(name: str, labels: dict | None) -> str:
    if not labels:
        return name
    label_str = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
    return f"{name}{{{label_str}}}"


def render() -> str:
    """Render all metrics in Prometheus text exposition format."""
    if not _metrics_enabled():
        return ""
    lines = []
    seen_names: set[str] = set()

    with _lock:
        for key, val in sorted(_counters.items()):
            base = key.split("{")[0]
            if base not in seen_names:
                lines.append(f"# TYPE {base} counter")
                seen_names.add(base)
            lines.append(f"{key} {val}")

        for key, val in sorted(_gauges.items()):
            base = key.split("{")[0]
            if base not in seen_names:
                lines.append(f"# TYPE {base} gauge")
                seen_names.add(base)
            lines.append(f"{key} {val}")

        for key, buckets in sorted(_histogram_buckets.items()):
            base = key.split("{")[0]
            if base not in seen_names:
                lines.append(f"# TYPE {base} histogram")
                seen_names.add(base)
            label_part = key[len(base) :]
            boundaries = _histogram_layout[key]
            cumulative = 0
            for i, boundary in enumerate(boundaries):
                cumulative += buckets[i]
                le_label = "+Inf" if boundary == float("inf") else str(boundary)
                if label_part:
                    inner = label_part[1:-1]
                    lines.append(f'{base}_bucket{{{inner},le="{le_label}"}} {cumulative}')
                else:
                    lines.append(f'{base}_bucket{{le="{le_label}"}} {cumulative}')
            count_val = _histogram_counts.get(key, cumulative)
            sum_val = _histogram_sums.get(key, 0.0)
            lines.append(f"{base}_count{label_part} {count_val}")
            lines.append(f"{base}_sum{label_part} {sum_val}")

    lines.append("")
    return "\n".join(lines)


def collect_storage_gauges_tick() -> None:
    """Update storage and availability gauges (blocking; run via asyncio.to_thread).

    Called from ``run_storage_gauges_loop`` so sync Qdrant/file-I/O work never blocks
    the event loop.  When ``GRAPH_BACKEND=postgres`` the SQLite file-size and outbox
    gauges are skipped here; they are collected asynchronously by
    ``_collect_db_gauges_async`` on the same loop iteration.
    """
    if not _metrics_enabled():
        return

    import os

    from archivist.core.config import GRAPH_BACKEND, SQLITE_PATH

    _is_postgres = (GRAPH_BACKEND or "sqlite").lower() == "postgres"

    # SQLite: file size, SELECT 1 liveness, and per-namespace live memory count.
    # Skipped when Postgres is active (no local file, pool is async).
    if not _is_postgres:
        try:
            if os.path.isfile(SQLITE_PATH):
                gauge_set(SQLITE_SIZE_BYTES, float(os.path.getsize(SQLITE_PATH)))
        except OSError:
            pass

        try:
            from archivist.storage.graph import get_db

            conn = get_db()
            try:
                conn.execute("SELECT 1").fetchone()
                gauge_set(SQLITE_AVAILABLE, 1.0)
                try:
                    cur = conn.execute(
                        """
                        WITH ranked AS (
                          SELECT memory_id, namespace, action,
                            ROW_NUMBER() OVER (PARTITION BY memory_id ORDER BY timestamp DESC) AS rn
                          FROM audit_log
                          WHERE memory_id IS NOT NULL AND TRIM(memory_id) != ''
                        )
                        SELECT COALESCE(NULLIF(TRIM(namespace), ''), '_default') AS ns,
                               COUNT(*) AS cnt
                        FROM ranked
                        WHERE rn = 1 AND action != 'delete'
                        GROUP BY ns
                        """
                    )
                    for row in cur.fetchall():
                        ns = str(row[0] or "_default")
                        gauge_set(TOTAL_MEMORIES, float(row[1]), {"namespace": ns})
                except sqlite3.OperationalError as e:
                    if "no such table" not in str(e).lower():
                        logger.debug("metrics audit_log query: %s", e)
            finally:
                conn.close()
        except Exception as e:
            logger.debug("metrics sqlite gauges: %s", e)
            gauge_set(SQLITE_AVAILABLE, 0.0)

    # Qdrant: points_count per collection.
    try:
        import archivist.core.health as health
        from archivist.storage.qdrant import qdrant_client

        st = health.all_status()
        q_entry = st.get("qdrant")
        if q_entry is not None:
            gauge_set(QDRANT_AVAILABLE, 1.0 if q_entry.get("healthy") else 0.0)
        client = qdrant_client()
        cols = client.get_collections().collections
        if q_entry is None:
            gauge_set(QDRANT_AVAILABLE, 1.0)
        for c in cols:
            try:
                info = client.get_collection(c.name)
                pts = float(info.points_count or 0)
            except Exception:
                pts = 0.0
            gauge_set(QDRANT_VECTORS_TOTAL, pts, {"collection": c.name})
    except Exception:
        gauge_set(QDRANT_AVAILABLE, 0.0)

    # Subsystem health: emit SUBSYSTEM_HEALTHY gauge for every registered subsystem.
    try:
        import archivist.core.health as _health

        for _name, _entry in _health.all_status().items():
            gauge_set(
                SUBSYSTEM_HEALTHY, 1.0 if _entry.get("healthy") else 0.0, {"subsystem": _name}
            )
    except Exception as e:
        logger.debug("metrics subsystem health gauges: %s", e)

    # Postgres pool size — only when GRAPH_BACKEND=postgres.
    try:
        if _is_postgres:
            from archivist.storage import sqlite_pool as _pool_mod

            _backend = _pool_mod.pool
            _pg_pool = getattr(_backend, "_pool", None)
            if _pg_pool is not None:
                try:
                    gauge_set(PG_POOL_SIZE, float(_pg_pool.get_size()))
                except Exception as exc:
                    logger.debug("metrics pg pool get_size failed: %s", exc)
    except Exception as e:
        logger.debug("metrics pg pool size: %s", e)


async def refresh_outbox_gauges_async() -> None:
    """Refresh ``archivist_outbox_pending``, ``dead``, and ``lag_seconds`` immediately.

    Called by ``MemoryTransaction.__aexit__`` on enqueue, ``OutboxProcessor.drain``
    after each drain cycle, ``cancel_pending_outbox_upserts`` on soft-delete, and
    the periodic ``run_storage_gauges_loop``.

    Counts BOTH ``'pending'`` and ``'processing'`` rows as in-flight pending work so
    callers scraping ``/metrics`` never observe a false ``0`` while a claimed batch
    is still being upserted into Qdrant. Uses ``idx_outbox_status(status, created_at)``
    directly without scanning ``'applied'`` history.
    """
    if not _metrics_enabled():
        return

    try:
        from archivist.storage.sqlite_pool import pool

        async with pool.read() as conn:
            rows = await conn.fetchall(
                """
                SELECT status, COUNT(*) AS cnt, MIN(created_at) AS oldest_ts
                FROM outbox
                WHERE status IN ('pending', 'processing', 'dead')
                GROUP BY status
                """
            )
    except Exception as e:
        logger.debug("metrics refresh_outbox_gauges_async: %s", e)
        return

    status_counts: dict[str, int] = {}
    oldest_candidates: list[datetime] = []
    for r in rows:
        st = r["status"]
        status_counts[st] = int(r["cnt"] or 0)
        if st in ("pending", "processing") and r["oldest_ts"]:
            try:
                dt = datetime.fromisoformat(str(r["oldest_ts"]))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                oldest_candidates.append(dt)
            except ValueError:
                pass

    in_flight = status_counts.get("pending", 0) + status_counts.get("processing", 0)
    gauge_set(OUTBOX_PENDING, float(in_flight))
    gauge_set(OUTBOX_DEAD, float(status_counts.get("dead", 0)))

    if oldest_candidates:
        lag = (datetime.now(UTC) - min(oldest_candidates)).total_seconds()
        gauge_set(OUTBOX_LAG_SECONDS, max(0.0, lag))
    else:
        gauge_set(OUTBOX_LAG_SECONDS, 0.0)


async def _collect_db_gauges_async() -> None:
    """Collect outbox and memory-count gauges via the async pool.

    Works for both SQLite and Postgres backends; called from ``run_storage_gauges_loop``
    in the same loop iteration as ``collect_storage_gauges_tick``.
    """
    if not _metrics_enabled():
        return

    await refresh_outbox_gauges_async()

    try:
        from archivist.core.config import GRAPH_BACKEND
        from archivist.storage.sqlite_pool import pool

        async with pool.read() as conn:
            # Per-namespace live memory count — Postgres path only
            # (SQLite path is handled synchronously in collect_storage_gauges_tick).
            if (GRAPH_BACKEND or "sqlite").lower() == "postgres":
                try:
                    rows2 = await conn.fetchall(
                        """
                        WITH ranked AS (
                          SELECT memory_id, namespace, action,
                            ROW_NUMBER() OVER (PARTITION BY memory_id ORDER BY timestamp DESC) AS rn
                          FROM audit_log
                          WHERE memory_id IS NOT NULL AND TRIM(memory_id) != ''
                        )
                        SELECT COALESCE(NULLIF(TRIM(namespace), ''), '_default') AS ns,
                               COUNT(*) AS cnt
                        FROM ranked
                        WHERE rn = 1 AND action != 'delete'
                        GROUP BY ns
                        """
                    )
                    for row in rows2:
                        ns = str(row["ns"] or "_default")
                        gauge_set(TOTAL_MEMORIES, float(row["cnt"]), {"namespace": ns})
                    gauge_set(SQLITE_AVAILABLE, 1.0)
                except Exception as e:
                    logger.debug("metrics pg memory-count gauges: %s", e)
    except Exception as e:
        logger.debug("metrics _collect_db_gauges_async: %s", e)


async def run_storage_gauges_loop(interval_seconds: float) -> None:
    """Background task: refresh storage gauges periodically (first tick runs immediately)."""
    from archivist.core.config import METRICS_ENABLED

    # Floor avoids tight loops if env is mis-set too low.
    interval = max(5.0, float(interval_seconds))
    while True:
        if METRICS_ENABLED:
            try:
                await asyncio.gather(
                    asyncio.to_thread(collect_storage_gauges_tick),
                    _collect_db_gauges_async(),
                    return_exceptions=True,
                )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning("Storage gauge collection failed: %s", e)
        try:
            await asyncio.sleep(interval)
        except asyncio.CancelledError:
            raise


# ── Convenience metric names ─────────────────────────────────────────────────

SEARCH_TOTAL = "archivist_search_total"
SEARCH_DURATION = "archivist_search_duration_ms"
SEARCH_RESULTS = "archivist_search_results"
STORE_TOTAL = "archivist_store_total"
STORE_CONFLICT = "archivist_store_conflict_total"
CACHE_HIT = "archivist_cache_hit_total"
CACHE_MISS = "archivist_cache_miss_total"
WEBHOOK_FIRE = "archivist_webhook_fire_total"
WEBHOOK_FAIL = "archivist_webhook_fail_total"
INDEX_CHUNKS = "archivist_index_chunks_total"
LLM_CALL = "archivist_llm_call_total"
LLM_DURATION = "archivist_llm_duration_ms"
LLM_ERROR = "archivist_llm_error_total"

# ── Curator intelligence (v1.0) ────────────────────────────────────────────────
CURATOR_QUEUE_DEPTH = "archivist_curator_queue_depth"
CURATOR_DEDUP_DECISION = "archivist_curator_dedup_decisions_total"
CURATOR_TIP_CONSOLIDATIONS = "archivist_curator_tip_consolidations_total"
CURATOR_LLM_CALLS = "archivist_curator_llm_calls_total"
CURATOR_DRAIN_DURATION = "archivist_curator_drain_duration_ms"

# ── MCP tool observability (v1.10) ───────────────────────────────────────────
TOOL_DURATION = "archivist_mcp_tool_duration_ms"
TOOL_ERRORS = "archivist_mcp_tool_errors_total"
EMBED_DURATION = "archivist_embed_duration_ms"
QDRANT_QUERY_DURATION = "archivist_qdrant_query_duration_ms"
INVALIDATE_DURATION = "archivist_invalidate_duration_ms"
INVALIDATE_COUNT = "archivist_invalidate_count_total"
CURATOR_CYCLE_DURATION = "archivist_curator_cycle_duration_ms"
DELETE_COMPLETE = "archivist_delete_complete_total"
ARCHIVE_COMPLETE = "archivist_archive_complete_total"
SOFT_DELETE_INITIATED = "archivist_soft_delete_initiated_total"

# ── Needle retrieval telemetry (v1.11) ───────────────────────────────────────
NEEDLE_REGISTRY_HITS = "archivist_needle_registry_hits_total"
NEEDLE_REGISTRY_STALE = "archivist_needle_registry_stale_total"
MICRO_CHUNK_HITS = "archivist_micro_chunk_hits_total"

# ── Cascade / orphan sweeper (v1.11) ───────────────────────────────────────
ORPHAN_SWEEP = "archivist_orphan_sweep_cleaned_total"

# ── Storage / health gauges + normalized names (v1.11) ─────────────────────
TOTAL_MEMORIES = "archivist_total_memories"
SQLITE_SIZE_BYTES = "archivist_sqlite_size_bytes"
QDRANT_VECTORS_TOTAL = "archivist_qdrant_vectors_total"
QDRANT_AVAILABLE = "archivist_qdrant_available"
SQLITE_AVAILABLE = "archivist_sqlite_available"

EMBED_CACHE_HIT = "archivist_embed_cache_hit_total"
EMBED_CACHE_MISS = "archivist_embed_cache_miss_total"
HYDE_DURATION = "archivist_hyde_duration_ms"
REVERSE_HYDE_DURATION = "archivist_reverse_hyde_duration_ms"
QUERY_EXPANSION_DURATION = "archivist_query_expansion_duration_ms"

# ── SQLite async pool observability (v1.12) ──────────────────────────────────
SQLITE_POOL_ACQUIRE_MS = "archivist_sqlite_pool_acquire_ms"
SQLITE_POOL_WRITE_ERRORS = "archivist_sqlite_pool_write_errors_total"

# ── Transactional outbox observability (Phase 3 enterprise hardening) ─────────
OUTBOX_PENDING = "archivist_outbox_pending"
"""Gauge: current count of outbox rows with status='pending'."""
OUTBOX_DEAD = "archivist_outbox_dead"
"""Gauge: current count of outbox rows with status='dead'."""
OUTBOX_LAG_SECONDS = "archivist_outbox_lag_seconds"
"""Gauge: age in seconds of the oldest pending outbox row (0 when queue empty).

INIT-005/SPEC-002 / ADR-005 GR-LAG-001: this is the coach-path **searchable-vector
lag** instrumentation hook. Pending outbox age bounds how long a durable store
ack may wait before Qdrant (and deferred embed, when enabled) makes the memory
vector-searchable. Scraped via ``GET /metrics``; refreshed by
``_collect_db_gauges_async``. Alias: ``SEARCHABLE_LAG_SECONDS``.
"""
SEARCHABLE_LAG_SECONDS = OUTBOX_LAG_SECONDS
"""Alias for ``OUTBOX_LAG_SECONDS`` — searchable-lag SLO surface (INIT-005/SPEC-002)."""
OUTBOX_DRAIN_DURATION = "archivist_outbox_drain_duration_ms"
"""Histogram: wall-clock time per drain() call in milliseconds."""
OUTBOX_APPLIED_TOTAL = "archivist_outbox_applied_total"
"""Counter: cumulative events successfully applied to Qdrant."""
OUTBOX_DEAD_LETTER_TOTAL = "archivist_outbox_dead_letter_total"
"""Counter: cumulative events moved to dead-letter status."""
OUTBOX_RECOVERY_COUNT = "archivist_outbox_recovery_total"
"""Counter: cumulative 'processing' events recovered by the orphan sweep."""
OUTBOX_PRUNED_TOTAL = "archivist_outbox_pruned_total"
"""Counter: cumulative 'applied' rows deleted by retention pruning."""

# ── PostgreSQL backend pool observability (Phase 5) ───────────────────────────
PG_POOL_ACQUIRE_MS = "archivist_pg_pool_acquire_ms"
"""Histogram: time to acquire a connection from the asyncpg pool (ms)."""
PG_POOL_QUERY_MS = "archivist_pg_pool_query_ms"
"""Histogram: per-query execution time inside the asyncpg pool (ms)."""
PG_POOL_ERRORS_TOTAL = "archivist_pg_pool_errors_total"
"""Counter: cumulative connection/query errors from the asyncpg pool."""
PG_POOL_SIZE = "archivist_pg_pool_size"
"""Gauge: current total size of the asyncpg connection pool."""

# ── FTS subsystem observability (Phase 5, backend-labelled) ───────────────────
FTS_SEARCH_DURATION_MS = "archivist_fts_search_duration_ms"
"""Histogram: FTS search latency in ms, label backend=sqlite|postgres."""
FTS_SEARCH_TOTAL = "archivist_fts_search_total"
"""Counter: FTS search calls, label backend=sqlite|postgres."""
FTS_UPSERT_TOTAL = "archivist_fts_upsert_total"
"""Counter: FTS chunk upsert calls, label backend=sqlite|postgres."""
FTS_UPSERT_ERRORS_TOTAL = "archivist_fts_upsert_errors_total"
"""Counter: FTS chunk upsert failures, label backend=sqlite|postgres."""

# ── Write pipeline observability ──────────────────────────────────────────────
INDEX_DURATION_MS = "archivist_index_duration_ms"
"""Histogram: wall-clock time for index builds (ms).

Covers compressed namespace index rebuilds (``archivist_index`` /
``build_namespace_index``) and other full-index wall clocks. Coach-path
baselines: INIT-004/SPEC-001.
"""
STORE_EMBED_MS = "archivist_store_embed_duration_ms"
"""Histogram: primary store ``embed_text`` stage duration (ms).

INIT-005/SPEC-002: also surfaced on store success JSON as
``stage_timings.embed_ms``. Numeric only — never log memory text.
"""
STORE_CONFLICT_MS = "archivist_store_conflict_duration_ms"
"""Histogram: optional store conflict-check stage duration (ms).

INIT-005/SPEC-002: optional ``stage_timings.conflict_ms`` on store success.
"""

# ── Curator per-phase observability ───────────────────────────────────────────
CURATOR_EXTRACT_MS = "archivist_curator_extract_duration_ms"
"""Histogram: time spent in the knowledge-extraction phase of each curator cycle (ms)."""
CURATOR_DECAY_MS = "archivist_curator_decay_duration_ms"
"""Histogram: time spent in the fact-decay phase of each curator cycle (ms)."""

# ── Subsystem health as a Prometheus gauge ────────────────────────────────────
SUBSYSTEM_HEALTHY = "archivist_subsystem_healthy"
"""Gauge: 1.0 if the named subsystem is healthy, 0.0 otherwise. Label: subsystem."""

# ── Zero-trust multi-agent auth observability (INIT-028/SPEC-006) ─────────────
AUTH_REQUESTS_TOTAL = "archivist_auth_requests_total"
"""Counter: authenticated requests (bounded labels: method, role, outcome)."""
AUTH_DENIALS_TOTAL = "archivist_auth_denials_total"
"""Counter: authentication/delegation denials (bounded label: reason)."""
AUTH_MUTATIONS_TOTAL = "archivist_auth_mutations_total"
"""Counter: auth mutations (bounded labels: action, actor_role)."""
AUTH_LEGACY_COMPAT_TOTAL = "archivist_auth_legacy_compat_total"
"""Counter: requests served via legacy ARCHIVIST_API_KEY in hybrid mode (label: scope)."""
AUTH_CACHE_HITS_TOTAL = "archivist_auth_cache_hits_total"
"""Counter: in-memory credential verification cache hits."""
AUTH_CACHE_MISSES_TOTAL = "archivist_auth_cache_misses_total"
"""Counter: in-memory credential verification cache misses."""
