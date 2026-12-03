"""Archivist main entrypoint — starts MCP server, file watcher, curator loop, and initial index."""

import asyncio
import hmac
import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

# Eagerly load anyio's asyncio backend at module import time so the first
# StreamableHTTPSessionManager / anyio.Lock() / task-group call never stalls
# the live event loop with a synchronous lazy import (~35-70ms cold).
import anyio._backends._asyncio  # noqa: F401
from mcp.server.sse import SseServerTransport
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.middleware import Middleware
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from watchfiles import Change, awatch

import archivist.core.health as health
from archivist import __version__
from archivist.app.admin_observability import handle_audit, handle_lineage
from archivist.app.auth_routes import AUTH_ROUTES
from archivist.app.handlers.scope_resolver import reset_request_context, set_request_context
from archivist.app.mcp_server import server
from archivist.core import metrics as m
from archivist.core.config import (
    ARCHIVIST_ADMIN_API_KEY,
    ARCHIVIST_API_KEY,
    ARCHIVIST_AUTH_MODE,
    ARCHIVIST_HOST,
    ARCHIVIST_INVALIDATION_EXPORT_PATH,
    BM25_ENABLED,
    CURATOR_INTERVAL_MINUTES,
    CURATOR_QUEUE_DRAIN_INTERVAL,
    GRAPH_BACKEND,
    MCP_PORT,
    MCP_SSE_ENABLED,
    MEMORY_ROOT,
    METRICS_AUTH_EXEMPT,
    METRICS_COLLECT_INTERVAL_SECONDS,
    METRICS_ENABLED,
    NAMESPACES_CONFIG_PATH,
    OUTBOX_ENABLED,
    QDRANT_COLLECTION,
    QDRANT_HNSW_EF_CONSTRUCT,
    QDRANT_HNSW_M,
    QDRANT_URL,
    RERANKER_ENABLED,
    VECTOR_DIM,
)
from archivist.core.observability import reset_request_id, set_request_id_from_scope
from archivist.core.rbac import load_config as load_rbac_config
from archivist.lifecycle.curator import curator_loop
from archivist.lifecycle.curator_queue import drain as drain_curator_queue
from archivist.security.auth_service import (
    AuthError,
    classify_ingress,
    get_auth_service,
    is_archivist_token,
    redact_archivist_tokens,
)
from archivist.security.trust_tiers import RequestContext
from archivist.storage.graph import init_schema_async
from archivist.storage.qdrant import qdrant_client
from archivist.write.indexer import delete_file_points, full_index, index_file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("archivist")


def ensure_qdrant_collection():
    """Create or migrate the Qdrant collection to the target vector dimension.

    Retries until Qdrant accepts connections (Docker Compose may start archivist
    before qdrant is listening; avoids brittle image-specific healthchecks).
    """
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, HnswConfigDiff, PayloadSchemaType, VectorParams

    deadline = time.monotonic() + 120
    last_err: Exception | None = None
    client: QdrantClient | None = None
    collections: list[str] = []
    while time.monotonic() < deadline:
        try:
            client = qdrant_client()
            collections = [c.name for c in client.get_collections().collections]
            break
        except Exception as e:
            last_err = e
            logger.warning("Waiting for Qdrant at %s: %s — retrying in 2s", QDRANT_URL, e)
            time.sleep(2)
    else:
        health.register(
            "qdrant", healthy=False, detail=f"Qdrant not reachable after 120s: {last_err}"
        )
        raise RuntimeError(f"Qdrant not reachable at {QDRANT_URL} after 120s") from last_err

    assert client is not None

    needs_create = QDRANT_COLLECTION not in collections

    if not needs_create:
        info = client.get_collection(QDRANT_COLLECTION)
        current_dim = info.config.params.vectors.size
        if current_dim != VECTOR_DIM:
            logger.warning(
                "Collection '%s' has %d-dim vectors but target is %d-dim — recreating",
                QDRANT_COLLECTION,
                current_dim,
                VECTOR_DIM,
            )
            client.delete_collection(QDRANT_COLLECTION)
            needs_create = True
        else:
            logger.info(
                "Qdrant collection '%s' exists: %d points (%d-dim)",
                QDRANT_COLLECTION,
                info.points_count,
                current_dim,
            )

    if needs_create:
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
            hnsw_config=HnswConfigDiff(
                m=QDRANT_HNSW_M,
                ef_construct=QDRANT_HNSW_EF_CONSTRUCT,
            ),
        )
        logger.info(
            "Created Qdrant collection '%s' (%d-dim, HNSW m=%d ef_construct=%d)",
            QDRANT_COLLECTION,
            VECTOR_DIM,
            QDRANT_HNSW_M,
            QDRANT_HNSW_EF_CONSTRUCT,
        )

        for field, schema in [
            ("agent_id", PayloadSchemaType.KEYWORD),
            ("file_path", PayloadSchemaType.KEYWORD),
            ("file_type", PayloadSchemaType.KEYWORD),
            ("team", PayloadSchemaType.KEYWORD),
            ("date", PayloadSchemaType.KEYWORD),
            ("namespace", PayloadSchemaType.KEYWORD),
            ("version", PayloadSchemaType.INTEGER),
            ("ttl_expires_at", PayloadSchemaType.INTEGER),
            ("consistency_level", PayloadSchemaType.KEYWORD),
            ("checksum", PayloadSchemaType.KEYWORD),
            ("parent_id", PayloadSchemaType.KEYWORD),
            ("is_parent", PayloadSchemaType.BOOL),
            ("importance_score", PayloadSchemaType.FLOAT),
            ("memory_type", PayloadSchemaType.KEYWORD),
            ("retention_class", PayloadSchemaType.KEYWORD),
            ("topic", PayloadSchemaType.KEYWORD),
            ("thought_type", PayloadSchemaType.KEYWORD),
            ("text", PayloadSchemaType.TEXT),
            # Phase 6: provenance & actor-aware memory
            ("actor_id", PayloadSchemaType.KEYWORD),
            ("actor_type", PayloadSchemaType.KEYWORD),
            # confidence is stored on payload but not indexed here;
            # the cross-encoder reranker handles ranking, not Qdrant filters.
            # A FLOAT range index may be added later for MIN_FACT_CONFIDENCE filtering.
        ]:
            client.create_payload_index(
                collection_name=QDRANT_COLLECTION,
                field_name=field,
                field_schema=schema,
            )
        logger.info("Created payload indexes for %s", QDRANT_COLLECTION)

    health.register("qdrant", healthy=True)


async def file_watcher():
    """Watch MEMORY_ROOT for .md file changes and re-index them."""
    if not os.path.isdir(MEMORY_ROOT):
        logger.warning("MEMORY_ROOT %s does not exist — file watcher disabled", MEMORY_ROOT)
        return
    logger.info("File watcher started on %s", MEMORY_ROOT)
    async for changes in awatch(MEMORY_ROOT):
        for change_type, path in changes:
            if not path.endswith(".md"):
                continue
            if change_type in (Change.added, Change.modified):
                try:
                    await index_file(path)
                except Exception as e:
                    logger.error("Watcher index failed for %s: %s", path, e)
            elif change_type == Change.deleted:
                try:
                    await delete_file_points(path)
                except Exception as e:
                    logger.error("Watcher delete failed for %s: %s", path, e)


_CRITICAL_SUBSYSTEMS = frozenset({"qdrant", "postgres", "embeddings"})


async def handle_health(_request):
    statuses = health.all_status()
    overall = "healthy"
    if any(not v.get("healthy", True) for k, v in statuses.items() if k in _CRITICAL_SUBSYSTEMS):
        overall = "degraded"
    return JSONResponse(
        {
            "status": overall,
            "service": "archivist",
            "version": __version__,
            "subsystems": statuses,
            "timestamp": datetime.now(UTC).isoformat(),
        },
        status_code=200 if overall == "healthy" else 503,
    )


def _append_invalidation_export(path: str, payload: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()


async def handle_invalidate(_request):
    """Endpoint to delete expired memories (TTL-based)."""
    from archivist.core.config import is_qdrant_enabled

    if not is_qdrant_enabled():
        return JSONResponse({"invalidated": 0, "qdrant": "disabled"})

    from qdrant_client.models import FieldCondition, Filter, Range

    import archivist.core.metrics as met

    t0 = time.monotonic()
    now_ts = int(time.time())
    client = qdrant_client()

    try:
        expired = await asyncio.to_thread(
            client.scroll,
            collection_name=QDRANT_COLLECTION,
            scroll_filter=Filter(
                must=[FieldCondition(key="ttl_expires_at", range=Range(lte=now_ts, gt=0))]
            ),
            limit=1000,
            with_payload=True,
        )

        points = expired[0]
        point_ids = [p.id for p in points]
        sample = [str(x) for x in point_ids[:5]]
        sample_ns = []
        for p in points[:5]:
            pl = getattr(p, "payload", None) or {}
            sample_ns.append(str(pl.get("namespace", "") or ""))

        if point_ids:
            from archivist.lifecycle.memory_lifecycle import delete_memory_complete

            for pid in points:
                pl = getattr(pid, "payload", None) or {}
                ns = str(pl.get("namespace", "") or "")
                await delete_memory_complete(str(pid.id), ns)
        dur_ms = round((time.monotonic() - t0) * 1000, 1)
        n = len(point_ids)
        met.observe(met.INVALIDATE_DURATION, dur_ms)
        met.inc(met.INVALIDATE_COUNT, value=float(n))

        logger.info(
            "invalidation.complete count=%d duration_ms=%.1f sample_ids=%s sample_namespaces=%s",
            n,
            dur_ms,
            sample,
            sample_ns,
        )

        if ARCHIVIST_INVALIDATION_EXPORT_PATH:
            try:
                line = {
                    "ts": datetime.now(UTC).isoformat(),
                    "count": n,
                    "duration_ms": dur_ms,
                    "sample_ids": sample,
                    "sample_namespaces": sample_ns,
                    "reason": "ttl_expired",
                }
                await asyncio.to_thread(
                    _append_invalidation_export, ARCHIVIST_INVALIDATION_EXPORT_PATH, line
                )
            except OSError as ex:
                logger.warning("invalidation export append failed: %s", ex)

        return JSONResponse({"invalidated": n})
    except Exception as e:
        logger.error("Invalidation failed: %s", e)
        return JSONResponse({"error": str(e)}, status_code=500)


_background_tasks: list[asyncio.Task] = []


def _log_task_exception(task: asyncio.Task):
    """Callback for background tasks — logs unhandled exceptions instead of silently dropping them."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.exception("Background task %r crashed", task.get_name(), exc_info=exc)


def _warn_if_no_access_control() -> None:
    """Log a loud, operator-visible warning if the server has zero access control.

    Fires when BOTH ``ARCHIVIST_API_KEY`` and ``NAMESPACES_CONFIG_PATH`` are
    unset — i.e. every MCP tool call is open to any caller that can reach this
    port. If ``ARCHIVIST_ADMIN_API_KEY`` is set alone, still warns loudly that
    ``/mcp`` has no access control (INIT-014/SPEC-001, INIT-023/SPEC-003).
    """
    if not ARCHIVIST_API_KEY and not NAMESPACES_CONFIG_PATH:
        if not ARCHIVIST_ADMIN_API_KEY:
            logger.critical(
                "SECURITY: starting with NO ACCESS CONTROL — both ARCHIVIST_API_KEY and "
                "NAMESPACES_CONFIG_PATH are unset. Every MCP tool call and every "
                "/admin/* route is open to any caller that can reach this port. This is "
                "expected for local/single-operator use; set ARCHIVIST_API_KEY and/or "
                "NAMESPACES_CONFIG_PATH before exposing this server to any shared or "
                "untrusted network."
            )
        else:
            logger.critical(
                "SECURITY: starting with NO MCP ACCESS CONTROL — ARCHIVIST_ADMIN_API_KEY "
                "protects /admin/* and /debug/config, but both ARCHIVIST_API_KEY and "
                "NAMESPACES_CONFIG_PATH are unset so every /mcp tool call is open to any "
                "caller that can reach this port. Set ARCHIVIST_API_KEY and/or "
                "NAMESPACES_CONFIG_PATH before exposing this server to any shared or "
                "untrusted network."
            )


async def _startup():
    """Run on app startup: init DB, load RBAC, ensure Qdrant collection, start background tasks."""
    import archivist.storage.sqlite_pool as _pool_module
    from archivist.storage.backend_factory import create_graph_backend

    logger.info("Archivist v%s starting up...", __version__)
    logger.info(
        "MCP transport: streamable_http (POST /mcp)%s",
        " + legacy SSE (/mcp/sse, /mcp/messages/)"
        if MCP_SSE_ENABLED
        else " [SSE disabled — set MCP_SSE_ENABLED=true to enable legacy SSE]",
    )

    # Create and initialize the graph backend (SQLite or PostgreSQL) based on
    # GRAPH_BACKEND config.  The returned backend is injected into the
    # sqlite_pool module singleton so all existing pool.write()/read() callers
    # continue to work without any changes.
    backend = await create_graph_backend()
    _pool_module.pool = backend  # type: ignore[assignment]
    logger.info("Graph backend initialized (%s)", backend.__class__.__name__)

    await init_schema_async()
    logger.info("Graph schema initialized")

    load_rbac_config()
    logger.info("RBAC config loaded")

    _warn_if_no_access_control()

    from archivist.core.config import is_qdrant_enabled

    v3_repo_enabled = os.environ.get("ARCHIVIST_V3_REPOSITORY_ENABLED", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if v3_repo_enabled and not is_qdrant_enabled(QDRANT_URL):
        from archivist.app.handlers.v3_coding import get_storage_repository

        await get_storage_repository()
        health.register("storage", healthy=True, detail="v3_repository_http")
        logger.info("Archivist v3 HTTP repository mode active (Qdrant skipped)")
        return

    ensure_qdrant_collection()

    # Initialise the OutboxProcessor singleton and register it globally so that
    # MemoryTransaction can locate it (optional — the transaction does not call
    # the processor directly, but having the singleton available helps tests).
    from archivist.core.config import OUTBOX_ENABLED
    from archivist.storage.backends import QdrantVectorBackend
    from archivist.storage.outbox import OutboxProcessor, set_processor

    _outbox_processor = OutboxProcessor(QdrantVectorBackend(qdrant_client()))
    set_processor(_outbox_processor)

    background_tasks_spec = [
        (run_initial_index(), "initial_index"),
        (file_watcher(), "file_watcher"),
        (curator_loop(), "curator_loop"),
        (curator_queue_drain_loop(), "curator_queue_drain"),
        (_outbox_processor.drain_loop(), "outbox_drain"),
    ]
    if not OUTBOX_ENABLED:
        logger.warning(
            "OUTBOX_ENABLED=false — OutboxProcessor drain loop started but hot-path "
            "writes use the deprecated legacy inline Qdrant path; set "
            "OUTBOX_ENABLED=true (default) for durable transactional writes, or keep "
            "false explicitly during the deprecation window (INIT-001/SPEC-004)"
        )
    for coro, name in background_tasks_spec:
        t = asyncio.create_task(coro, name=name)
        t.add_done_callback(_log_task_exception)
        _background_tasks.append(t)
    # Periodic SQLite/Qdrant gauge refresh (disk size, point counts, availability).
    if METRICS_ENABLED:
        from archivist.core.metrics import run_storage_gauges_loop

        sg = asyncio.create_task(
            run_storage_gauges_loop(METRICS_COLLECT_INTERVAL_SECONDS),
            name="storage_gauges",
        )
        sg.add_done_callback(_log_task_exception)
        _background_tasks.append(sg)
    logger.info("Background tasks started: %s", [t.get_name() for t in _background_tasks])


@asynccontextmanager
async def lifespan(_app: Starlette):
    """Starlette ≥0.37 lifespan (replaces deprecated on_startup / on_shutdown)."""
    try:
        global streamable_http_session_manager
        streamable_http_session_manager = _create_streamable_http_session_manager()
        async with streamable_http_session_manager.run():
            await _startup()
            try:
                yield
            finally:
                import archivist.storage.sqlite_pool as _pool_module

                for t in _background_tasks:
                    if not t.done():
                        t.cancel()
                if _background_tasks:
                    await asyncio.gather(*_background_tasks, return_exceptions=True)
                _background_tasks.clear()
                await _pool_module.pool.close()
                logger.info("Graph backend closed (%s)", _pool_module.pool.__class__.__name__)

                from archivist.app.handlers import v3_coding as _v3_coding

                if _v3_coding._STORAGE_REPO is not None:
                    await _v3_coding._STORAGE_REPO.close()
                    _v3_coding.set_storage_repository(None)

                # Close the module-level embeddings/LLM httpx.AsyncClient singletons
                # so graceful shutdown doesn't leak pooled sockets (INIT-022/SPEC-007, M6).
                from archivist.features.embeddings import aclose_embed_client
                from archivist.features.llm import aclose_llm_client
                from archivist.retrieval.cognitive_assist import aclose_assist_client

                await aclose_embed_client()
                await aclose_llm_client()
                await aclose_assist_client()
                logger.info("HTTP clients closed (embeddings, llm, cognitive_assist)")
    finally:
        streamable_http_session_manager = None


async def curator_queue_drain_loop():
    """Periodically drain the curator write-ahead queue.

    INIT-032/SPEC-003: when a full batch is drained (backlog remaining), yield
    briefly and immediately drain the next batch instead of sleeping the full
    ``CURATOR_QUEUE_DRAIN_INTERVAL`` (30s) so hard-delete cascades keep pace
    under sustained write/delete churn.
    """
    batch_limit = 50
    logger.info("Curator queue drain loop started (interval: %ds)", CURATOR_QUEUE_DRAIN_INTERVAL)
    while True:
        drained_full_batch = False
        try:
            applied = await drain_curator_queue(limit=batch_limit)
            if applied:
                logger.info("Curator queue: drained %d operations", len(applied))
                drained_full_batch = len(applied) >= batch_limit
        except Exception as e:
            logger.error("Curator queue drain error: %s", e)
        await asyncio.sleep(0.05 if drained_full_batch else CURATOR_QUEUE_DRAIN_INTERVAL)


async def run_initial_index():
    """Run initial index in background so health endpoint is available immediately."""
    try:
        total = await full_index()
        logger.info("Initial index complete: %d chunks", total)
    except Exception as e:
        logger.error("Initial index failed: %s", e)


sse_transport = SseServerTransport("/mcp/messages/") if MCP_SSE_ENABLED else None
streamable_http_session_manager: StreamableHTTPSessionManager | None = None


def _create_streamable_http_session_manager() -> StreamableHTTPSessionManager:
    """Create a fresh Streamable HTTP session manager for each app lifespan."""
    return StreamableHTTPSessionManager(server, json_response=True)


class SseASGIApp:
    async def __call__(self, scope, receive, send):
        token = set_request_id_from_scope(scope)
        try:
            if sse_transport is None:
                raise RuntimeError("SSE transport is disabled (MCP_SSE_ENABLED=false)")
            async with sse_transport.connect_sse(scope, receive, send) as streams:
                await server.run(streams[0], streams[1], server.create_initialization_options())
        finally:
            reset_request_id(token)


class StreamableHTTPASGIApp:
    async def __call__(self, scope, receive, send):
        token = set_request_id_from_scope(scope)
        try:
            manager = streamable_http_session_manager
            if manager is None:
                raise RuntimeError("Streamable HTTP session manager is not initialized")
            await manager.handle_request(scope, receive, send)
        finally:
            reset_request_id(token)


sse_app = SseASGIApp()
streamable_http_app = StreamableHTTPASGIApp()


class ArchivistAuthMiddleware:
    """Pure ASGI authentication middleware (zero BaseHTTPMiddleware task-group overhead).

    GET /health is always open. GET /metrics is open when METRICS_AUTH_EXEMPT is true
    so in-cluster Prometheus can scrape without the MCP API key.

    Auth precedence (first match wins):
      1. Authorization: Bearer <actual-key>
      2. X-API-Key: <actual-key>

    A third, historical case is explicitly rejected rather than accepted: OpenClaw
    <=v2026.4.8 does not interpolate env vars inside the headers config object, so it
    can send the literal, un-interpolated string ``Bearer ${ARCHIVIST_API_KEY}``. That
    string used to be treated as a valid credential — a public, universal auth bypass,
    since the placeholder is documented in this open-source file. It is now always
    rejected (401); the diagnostic warning is still logged so the OpenClaw-specific
    misconfiguration remains easy to spot in server logs (INIT-014/SPEC-001).
    """

    # Literal un-interpolated placeholder sent by OpenClaw when env-var
    # substitution is not applied to the mcp.servers headers object. Detected so we
    # can log a helpful diagnostic — it is never accepted as a credential.
    _OPENCLAW_PLACEHOLDER = "Bearer ${ARCHIVIST_API_KEY}"

    def __init__(self, app) -> None:
        self.app = app

    @staticmethod
    def _is_admin_path(path: str) -> bool:
        norm = path.rstrip("/") or "/"
        return norm == "/debug/config" or norm == "/admin" or norm.startswith("/admin/")

    @staticmethod
    def _extract_token(auth: str, xkey: str) -> str:
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return xkey.strip()

    @staticmethod
    def _matches_key(auth: str, xkey: str, expected: str) -> bool:
        if not expected:
            return False
        # Encode to UTF-8 bytes before hmac.compare_digest so non-ASCII latin-1
        # HTTP header bytes cleanly evaluate to False (401) instead of TypeError (500).
        expected_bearer = f"Bearer {expected}".encode()
        expected_bytes = expected.encode()
        return hmac.compare_digest(auth.encode(), expected_bearer) or hmac.compare_digest(
            xkey.encode(), expected_bytes
        )

    def _warn_openclaw_placeholder(self, client_host: str) -> None:
        logger.warning(
            "auth.uninterpolated_placeholder: client sent literal "
            "'Bearer ${ARCHIVIST_API_KEY}' instead of the resolved key — "
            "request rejected; fix client env-var interpolation or switch to "
            "X-API-Key header",
            extra={"client": client_host},
        )

    async def _authenticate(
        self, path: str, headers: Headers, client_host: str
    ) -> tuple[RequestContext | None, JSONResponse | None]:
        """Validate HTTP request credentials; returns ``(ctx, error_response)``."""
        if path == "/health":
            return None, None
        if METRICS_AUTH_EXEMPT and path == "/metrics":
            return None, None
        # Single-use enrollment token exchange authenticates via arch_en_ token inside route.
        if path.rstrip("/") == "/auth/enroll":
            return None, None

        auth_mode = (ARCHIVIST_AUTH_MODE or "legacy").strip().lower()
        auth = headers.get("authorization", "")
        xkey = headers.get("x-api-key", "")
        raw_token = self._extract_token(auth, xkey)
        ingress = classify_ingress(client_host, headers)
        is_admin = self._is_admin_path(path)

        # 1. Per-principal Archivist bearer token (arch_ag_ / arch_ad_) — valid in all modes.
        if is_archivist_token(raw_token):
            service = get_auth_service()
            try:
                ctx = await service.verify_bearer_token(
                    raw_token,
                    ingress=ingress,
                    source_client=client_host,
                )
            except AuthError as exc:
                return None, JSONResponse(
                    {
                        "error": exc.code,
                        "detail": redact_archivist_tokens(exc.message),
                    },
                    status_code=exc.http_status,
                )
            if is_admin and not ctx.is_owner:
                return None, JSONResponse(
                    {"error": "forbidden", "detail": "owner role required"},
                    status_code=403,
                )
            return ctx, None

        # 2. HMAC-SHA256 signed gateway human assertion (T0_HUMAN) — valid in all modes.
        gw_subject = headers.get("x-archivist-human-subject", "").strip()
        gw_ts = headers.get("x-archivist-human-timestamp", "").strip()
        gw_sig = headers.get("x-archivist-human-sig", "").strip()
        if gw_subject or gw_ts or gw_sig:
            service = get_auth_service()
            try:
                ctx = await service.verify_gateway_human_assertion(
                    subject=gw_subject,
                    timestamp=gw_ts,
                    signature=gw_sig,
                    source_client="oauth-gateway",
                )
            except AuthError as exc:
                return None, JSONResponse(
                    {
                        "error": exc.code,
                        "detail": redact_archivist_tokens(exc.message),
                    },
                    status_code=exc.http_status,
                )
            if is_admin and not ctx.is_owner:
                return None, JSONResponse(
                    {"error": "forbidden", "detail": "owner role required"},
                    status_code=403,
                )
            return ctx, None

        # 3. Strict mode rejects all legacy shared API keys & unauthenticated requests.
        if auth_mode == "strict":
            if auth == self._OPENCLAW_PLACEHOLDER:
                self._warn_openclaw_placeholder(client_host)
            return None, JSONResponse(
                {
                    "error": "unauthorized",
                    "code": "zero_trust_credential_required",
                },
                status_code=401,
            )

        # 4. Legacy / Hybrid fallback to ARCHIVIST_ADMIN_API_KEY / ARCHIVIST_API_KEY.
        # Scope split for /admin/* and /debug/config (INIT-023/SPEC-003, INIT-037/SPEC-004):
        # ARCHIVIST_API_KEY is NEVER promoted to role="owner" on admin routes.
        if is_admin and ARCHIVIST_ADMIN_API_KEY:
            if self._matches_key(auth, xkey, ARCHIVIST_ADMIN_API_KEY):
                if auth_mode == "hybrid":
                    m.inc(m.AUTH_LEGACY_COMPAT_TOTAL, {"scope": "admin"})
                    logger.info("auth.legacy_compat_used path=%s scope=admin", path)
                return (
                    RequestContext(
                        principal_id="legacy-admin",
                        actor_type="verified_human",
                        tenant_id="default",
                        source_client=client_host,
                        role="owner",
                        auth_method="legacy_api_key",
                    ),
                    None,
                )
            if ARCHIVIST_API_KEY and self._matches_key(auth, xkey, ARCHIVIST_API_KEY):
                return None, JSONResponse(
                    {"error": "forbidden", "detail": "admin scope required"},
                    status_code=403,
                )
            if auth == self._OPENCLAW_PLACEHOLDER:
                self._warn_openclaw_placeholder(client_host)
            return None, JSONResponse({"error": "unauthorized"}, status_code=401)

        # 4b. Allow ARCHIVIST_ADMIN_API_KEY on /metrics when METRICS_AUTH_EXEMPT=false
        # (an admin credential should never have less observability access than a worker key).
        if path == "/metrics" and ARCHIVIST_ADMIN_API_KEY:
            if self._matches_key(auth, xkey, ARCHIVIST_ADMIN_API_KEY):
                if auth_mode == "hybrid":
                    m.inc(m.AUTH_LEGACY_COMPAT_TOTAL, {"scope": "admin"})
                    logger.info("auth.legacy_compat_used path=%s scope=admin", path)
                return (
                    RequestContext(
                        principal_id="legacy-admin",
                        actor_type="verified_human",
                        tenant_id="default",
                        source_client=client_host,
                        role="owner",
                        auth_method="legacy_api_key",
                    ),
                    None,
                )
            if not ARCHIVIST_API_KEY:
                if auth == self._OPENCLAW_PLACEHOLDER:
                    self._warn_openclaw_placeholder(client_host)
                return None, JSONResponse({"error": "unauthorized"}, status_code=401)

        if not ARCHIVIST_API_KEY:
            if auth_mode == "hybrid":
                return None, JSONResponse({"error": "unauthorized"}, status_code=401)
            return None, None

        ok = self._matches_key(auth, xkey, ARCHIVIST_API_KEY)
        if not ok and auth == self._OPENCLAW_PLACEHOLDER:
            self._warn_openclaw_placeholder(client_host)
        if not ok:
            return None, JSONResponse({"error": "unauthorized"}, status_code=401)

        if is_admin:
            return None, JSONResponse(
                {
                    "error": "forbidden",
                    "detail": (
                        "admin scope required: configure ARCHIVIST_ADMIN_API_KEY or "
                        "authenticate with an owner credential"
                    ),
                },
                status_code=403,
            )

        if auth_mode == "hybrid":
            m.inc(m.AUTH_LEGACY_COMPAT_TOTAL, {"scope": "mcp"})
            logger.info("auth.legacy_compat_used path=%s scope=mcp", path)
        return (
            RequestContext(
                principal_id="legacy-api-key",
                actor_type="verified_agent",
                tenant_id="default",
                source_client=client_host,
                role="legacy",
                auth_method="legacy_api_key",
            ),
            None,
        )

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        client = scope.get("client")
        client_host = str(client[0]) if client else "http"
        ctx, err = await self._authenticate(path, Headers(scope=scope), client_host)
        if err is not None:
            await err(scope, receive, send)
            return
        if ctx is None:
            await self.app(scope, receive, send)
            return

        scope.setdefault("state", {})["request_context"] = ctx
        token = set_request_context(ctx)
        try:
            await self.app(scope, receive, send)
        finally:
            reset_request_context(token)

    async def dispatch(self, request, call_next):
        """Compatibility shim for direct unit tests invoking ``middleware.dispatch``."""
        client_host = str(getattr(request.client, "host", "http"))
        ctx, err = await self._authenticate(request.url.path, request.headers, client_host)
        if err is not None:
            return err
        if ctx is None:
            return await call_next(request)
        request.state.request_context = ctx
        token = set_request_context(ctx)
        try:
            return await call_next(request)
        finally:
            reset_request_context(token)


async def handle_retrieval_export(request):
    """REST endpoint for retrieval log export (dashboard/debugging)."""
    from archivist.retrieval.retrieval_log import get_retrieval_logs, get_retrieval_stats

    params = request.query_params
    if params.get("stats") == "true":
        try:
            window_days = int(params.get("window_days", "7"))
        except ValueError:
            return JSONResponse({"error": "invalid window_days parameter"}, status_code=400)
        stats = await get_retrieval_stats(
            agent_id=params.get("agent_id", ""),
            window_days=window_days,
        )
        return JSONResponse(stats)
    try:
        limit = int(params.get("limit", "50"))
    except ValueError:
        return JSONResponse({"error": "invalid limit parameter"}, status_code=400)
    logs = await get_retrieval_logs(
        agent_id=params.get("agent_id", ""),
        limit=limit,
        since=params.get("since", ""),
    )
    return JSONResponse({"logs": logs, "count": len(logs)})


async def handle_metrics(_request):
    """Prometheus text exposition (same port as MCP). 404 when METRICS_ENABLED is false."""
    if not METRICS_ENABLED:
        return Response(status_code=404)
    return PlainTextResponse(m.render(), media_type="text/plain; version=0.0.4; charset=utf-8")


async def handle_debug_config(_request):
    """Runtime config snapshot — non-secret feature flags and operational settings.

    Requires API key authentication (not auth-exempt). Returns a curated
    view of active configuration for runtime inspection without exposing
    secrets such as ``ARCHIVIST_API_KEY`` or ``DATABASE_URL``.
    """
    return JSONResponse(
        {
            "graph_backend": GRAPH_BACKEND or "sqlite",
            "metrics_enabled": METRICS_ENABLED,
            "bm25_enabled": BM25_ENABLED,
            "outbox_enabled": OUTBOX_ENABLED,
            "reranker_enabled": RERANKER_ENABLED,
            "curator_interval_minutes": CURATOR_INTERVAL_MINUTES,
            "qdrant_collection": QDRANT_COLLECTION,
            "vector_dim": VECTOR_DIM,
            "timestamp": datetime.now(UTC).isoformat(),
        }
    )


async def handle_dashboard(request):
    """Health dashboard JSON."""
    from archivist.app.dashboard import batch_heuristic, build_dashboard

    params = request.query_params
    try:
        window = int(params.get("window_days", "7"))
    except ValueError:
        return JSONResponse({"error": "invalid window_days parameter"}, status_code=400)
    if params.get("batch") == "true":
        return JSONResponse(await batch_heuristic(window))
    return JSONResponse(await build_dashboard(window))


async def handle_namespace_index(request):
    """Plain-text per-agent memory index (same output as archivist_index MCP tool).

    Used by CronJobs to write MEMORY_INDEX.md on agent NFS workspaces.
    Query: agent_id (required).
    """
    agent_id = request.query_params.get("agent_id", "").strip()
    if not agent_id:
        return PlainTextResponse("missing agent_id query parameter", status_code=400)
    from archivist.core.rbac import get_namespace_for_agent
    from archivist.storage.compressed_index import build_namespace_index

    namespace = get_namespace_for_agent(agent_id)
    text = await build_namespace_index(namespace, agent_ids=[agent_id])
    return PlainTextResponse(text, media_type="text/markdown; charset=utf-8")


# ── Backup / restore admin endpoints ─────────────────────────────────────────


async def handle_backup_create(request):
    """POST /admin/backup — create a memory snapshot."""
    from archivist.storage.backup_manager import create_snapshot, prune_snapshots

    label = request.query_params.get("label", "")
    try:
        result = await asyncio.to_thread(create_snapshot, label=label)
        await asyncio.to_thread(prune_snapshots)
        return JSONResponse(result)
    except Exception:
        logger.exception("Backup creation failed")
        return JSONResponse(
            {"error": "internal_error", "message": "Backup creation failed"},
            status_code=500,
        )


async def handle_backup_list(_request):
    """GET /admin/backups — list available snapshots."""
    from archivist.storage.backup_manager import list_snapshots

    snapshots = await asyncio.to_thread(list_snapshots)
    return JSONResponse({"snapshots": snapshots, "count": len(snapshots)})


async def handle_backup_restore(request):
    """POST /admin/restore — restore from a snapshot."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "JSON body required with snapshot_id"}, status_code=400)

    snapshot_id = body.get("snapshot_id", "").strip()
    if not snapshot_id:
        return JSONResponse({"error": "snapshot_id is required"}, status_code=400)

    target = body.get("target", "all")
    if target not in ("all", "qdrant", "sqlite"):
        return JSONResponse(
            {"error": "target must be 'all', 'qdrant', or 'sqlite'"}, status_code=400
        )

    from archivist.storage.backup_manager import SnapshotPathError, restore_snapshot

    try:
        # Offloaded off the event loop (fixes H5); the running loop is
        # captured here — before dispatch — and handed to restore_snapshot()
        # so its SQLite path can schedule the write-lock-guarded restore back
        # onto it from the worker thread (INIT-022/SPEC-002, fixes C2).
        loop = asyncio.get_running_loop()
        result = await asyncio.to_thread(restore_snapshot, snapshot_id, target=target, loop=loop)
        return JSONResponse(result)
    except FileNotFoundError:
        return JSONResponse({"error": "snapshot not found"}, status_code=404)
    except SnapshotPathError:
        return JSONResponse({"error": "invalid snapshot_id"}, status_code=400)
    except ValueError:
        return JSONResponse({"error": "restore conflict or invalid request"}, status_code=409)
    except Exception:
        logger.exception("Restore failed")
        return JSONResponse(
            {"error": "internal_error", "message": "Restore failed"},
            status_code=500,
        )


async def handle_backup_delete(request):
    """DELETE /admin/backup/{snapshot_id} — delete a specific snapshot."""
    snapshot_id = request.path_params.get("snapshot_id", "").strip()
    if not snapshot_id:
        return JSONResponse({"error": "snapshot_id required"}, status_code=400)

    from archivist.storage.backup_manager import SnapshotPathError, delete_snapshot

    try:
        if await asyncio.to_thread(delete_snapshot, snapshot_id):
            return JSONResponse({"deleted": snapshot_id})
    except SnapshotPathError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return JSONResponse({"error": "snapshot not found"}, status_code=404)


async def handle_agent_export(request):
    """POST /admin/export-agent — export all memories for a single agent."""
    agent_id = request.query_params.get("agent_id", "").strip()
    if not agent_id:
        return JSONResponse({"error": "agent_id query parameter required"}, status_code=400)

    from archivist.storage.backup_manager import export_agent

    try:
        loop = asyncio.get_running_loop()
        result = await asyncio.to_thread(export_agent, agent_id, loop=loop)
        return JSONResponse(result)
    except Exception:
        logger.exception("Agent export failed")
        return JSONResponse(
            {"error": "internal_error", "message": "Agent export failed"},
            status_code=500,
        )


async def handle_agent_import(request):
    """POST /admin/import-agent — import agent memories from NDJSON file."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "JSON body required with file path"}, status_code=400)

    ndjson_path = body.get("file", "").strip()
    if not ndjson_path:
        return JSONResponse({"error": "file path is required"}, status_code=400)

    dry_run = body.get("dry_run", False)

    from archivist.storage.backup_manager import SnapshotPathError, import_agent

    try:
        loop = asyncio.get_running_loop()
        result = await asyncio.to_thread(import_agent, ndjson_path, dry_run=dry_run, loop=loop)
        return JSONResponse(result)
    except SnapshotPathError:
        return JSONResponse({"error": "invalid import file path"}, status_code=400)
    except FileNotFoundError:
        return JSONResponse({"error": "import file not found"}, status_code=404)
    except Exception:
        logger.exception("Agent import failed")
        return JSONResponse(
            {"error": "internal_error", "message": "Agent import failed"},
            status_code=500,
        )


_sse_routes = (
    [
        Route("/mcp/sse", endpoint=sse_app, methods=["GET"]),
        Mount("/mcp/messages/", app=sse_transport.handle_post_message),
    ]
    if MCP_SSE_ENABLED and sse_transport is not None
    else []
)

# INIT-013/SPEC-002 — Diff #8 billboard static assets
_ADMIN_UI_DIR = Path(__file__).resolve().parent / "static" / "admin_ui"

app = Starlette(
    routes=[
        Route("/health", handle_health),
        Route("/metrics", handle_metrics),
        Route("/debug/config", handle_debug_config),
        Route("/admin/invalidate", handle_invalidate, methods=["POST"]),
        Route("/admin/retrieval-logs", handle_retrieval_export),
        Route("/admin/dashboard", handle_dashboard),
        Route("/admin/lineage", handle_lineage, methods=["GET"]),
        Route("/admin/audit", handle_audit, methods=["GET"]),
        Route("/admin/namespace-index", handle_namespace_index, methods=["GET"]),
        Route("/admin/backup", handle_backup_create, methods=["POST"]),
        Route("/admin/backups", handle_backup_list, methods=["GET"]),
        Route("/admin/restore", handle_backup_restore, methods=["POST"]),
        Route("/admin/backup/{snapshot_id}", handle_backup_delete, methods=["DELETE"]),
        Route("/admin/export-agent", handle_agent_export, methods=["POST"]),
        Route("/admin/import-agent", handle_agent_import, methods=["POST"]),
        *AUTH_ROUTES,
        Mount(
            "/admin/ui", app=StaticFiles(directory=str(_ADMIN_UI_DIR), html=True), name="admin_ui"
        ),
        Route("/mcp", endpoint=streamable_http_app, methods=["GET", "POST", "DELETE"]),
        *_sse_routes,
    ],
    middleware=[Middleware(ArchivistAuthMiddleware)],
    lifespan=lifespan,
)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=ARCHIVIST_HOST, port=MCP_PORT)
