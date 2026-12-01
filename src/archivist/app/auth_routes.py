"""HTTP routes for zero-trust agent enrollment, key rotation, and admin auth management (INIT-028/SPEC-004).

All secret tokens returned by ``/auth/enroll``, ``/auth/rotate``, and
``/admin/auth/principals/{id}/tokens`` are returned **once** over the response
body and never logged (see :func:`redact_archivist_tokens`).
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import deque
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from archivist.app.handlers.scope_resolver import get_request_context
from archivist.security.auth_service import (
    AuthError,
    classify_ingress,
    get_auth_service,
    redact_archivist_tokens,
)
from archivist.security.trust_tiers import RequestContext

logger = logging.getLogger("archivist.auth.routes")


# ---------------------------------------------------------------------------
# Sliding-window rate limiter for /auth/enroll & /auth/rotate (INIT-037/SPEC-004)
# ---------------------------------------------------------------------------

AUTH_ENROLL_RATE_LIMIT = int(os.environ.get("ARCHIVIST_AUTH_ENROLL_RATE_LIMIT", "20"))
AUTH_ENROLL_IP_CEILING = int(os.environ.get("ARCHIVIST_AUTH_ENROLL_IP_CEILING", "300"))
AUTH_ENROLL_TOKEN_RATE_LIMIT = int(os.environ.get("ARCHIVIST_AUTH_ENROLL_TOKEN_RATE_LIMIT", "5"))
AUTH_ROTATE_RATE_LIMIT = int(os.environ.get("ARCHIVIST_AUTH_ROTATE_RATE_LIMIT", "10"))
AUTH_RATE_WINDOW_SECONDS = float(os.environ.get("ARCHIVIST_AUTH_RATE_WINDOW_SECONDS", "60"))


class _SlidingWindowRateLimiter:
    """Bounded in-memory sliding-window rate limiter (per-IP / per-credential)."""

    def __init__(self, *, max_keys: int = 10_000) -> None:
        self._max_keys = max_keys
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def is_limited(self, key: str, *, limit: int, window_seconds: float) -> tuple[bool, int]:
        """Check whether *key* is currently at/above *limit* without recording an event."""
        if limit <= 0 or window_seconds <= 0:
            return False, 0
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            dq = self._buckets.get(key)
            if not dq:
                return False, 0
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, math.ceil(dq[0] + window_seconds - now))
                return True, retry_after
            return False, 0

    def record(self, key: str, *, window_seconds: float) -> None:
        """Record a single event against *key*."""
        if window_seconds <= 0:
            return
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            if len(self._buckets) >= self._max_keys and key not in self._buckets:
                stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
                for k in stale:
                    del self._buckets[k]
                if len(self._buckets) >= self._max_keys:
                    oldest_key = next(iter(self._buckets))
                    del self._buckets[oldest_key]
            dq = self._buckets.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            dq.append(now)

    def check_and_record(self, key: str, *, limit: int, window_seconds: float) -> tuple[bool, int]:
        if limit <= 0 or window_seconds <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            if len(self._buckets) >= self._max_keys and key not in self._buckets:
                # Evict stale buckets first to keep memory strictly bounded.
                stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
                for k in stale:
                    del self._buckets[k]
                if len(self._buckets) >= self._max_keys:
                    oldest_key = next(iter(self._buckets))
                    del self._buckets[oldest_key]
            dq = self._buckets.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, math.ceil(dq[0] + window_seconds - now))
                return False, retry_after
            dq.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


_AUTH_RATE_LIMITER = _SlidingWindowRateLimiter()


def reset_auth_rate_limiter() -> None:
    """Clear in-memory auth endpoint rate-limit state (for tests)."""
    _AUTH_RATE_LIMITER.reset()


def _client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return str(request.client.host)
    return "unknown"


def _extract_ingress(request: Request) -> str:
    return classify_ingress(_client_ip(request), request.headers)


def _extract_bearer(request: Request) -> str:
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-api-key", "").strip()


def _ctx_from_request(request: Request) -> RequestContext:
    state_ctx = getattr(request.state, "request_context", None)
    if isinstance(state_ctx, RequestContext):
        return state_ctx
    return get_request_context()


def _auth_error_response(exc: AuthError) -> JSONResponse:
    return JSONResponse(
        {
            "error": exc.code,
            "detail": redact_archivist_tokens(exc.message),
        },
        status_code=exc.http_status,
    )


async def handle_auth_enroll(request: Request) -> JSONResponse:
    """POST /auth/enroll — atomically exchange a 1-time ``arch_en_`` token for an ``arch_ag_`` key.

    Rate-limiting strategy:
    - High per-IP ceiling (``AUTH_ENROLL_IP_CEILING``, default 300/min) allows large
      corporate NAT/proxy rollouts while still capping raw request floods.
    - Failed/invalid attempts are strictly bounded per IP (``AUTH_ENROLL_RATE_LIMIT``,
      default 20/min) AND per token hash (``AUTH_ENROLL_TOKEN_RATE_LIMIT``, default 5/min).
    - Valid one-time tokens (256-bit cryptographic entropy) are NOT blocked by prior
      junk calls from the same shared office/proxy IP.
    """
    import hashlib

    ip = _client_ip(request)
    # 1. Hard per-IP flood ceiling (supports 200+ concurrent corporate NAT enrollments)
    ip_ceiling = max(AUTH_ENROLL_IP_CEILING, AUTH_ENROLL_RATE_LIMIT)
    all_ok, all_retry = _AUTH_RATE_LIMITER.check_and_record(
        f"enroll:ip_all:{ip}",
        limit=ip_ceiling,
        window_seconds=AUTH_RATE_WINDOW_SECONDS,
    )
    if not all_ok:
        return JSONResponse(
            {
                "error": "rate_limited",
                "detail": "Too many enrollment attempts; retry later.",
            },
            status_code=429,
            headers={"Retry-After": str(all_retry)},
        )

    fail_key = f"enroll:ip_fail:{ip}"
    ip_fail_limited, fail_retry = _AUTH_RATE_LIMITER.is_limited(
        fail_key,
        limit=AUTH_ENROLL_RATE_LIMIT,
        window_seconds=AUTH_RATE_WINDOW_SECONDS,
    )

    body: dict[str, Any] = {}
    try:
        raw_body = await request.body()
        if raw_body:
            parsed = await request.json()
            if isinstance(parsed, dict):
                body = parsed
    except Exception:
        _AUTH_RATE_LIMITER.record(fail_key, window_seconds=AUTH_RATE_WINDOW_SECONDS)
        if ip_fail_limited:
            return JSONResponse(
                {
                    "error": "rate_limited",
                    "detail": "Too many enrollment attempts; retry later.",
                },
                status_code=429,
                headers={"Retry-After": str(fail_retry)},
            )
        return JSONResponse(
            {"error": "invalid_json", "detail": "Expected JSON object"}, status_code=400
        )

    enroll_token = str(body.get("enrollment_token") or body.get("token") or "").strip()
    if not enroll_token:
        enroll_token = _extract_bearer(request)

    if not enroll_token:
        _AUTH_RATE_LIMITER.record(fail_key, window_seconds=AUTH_RATE_WINDOW_SECONDS)
        if ip_fail_limited:
            return JSONResponse(
                {
                    "error": "rate_limited",
                    "detail": "Too many enrollment attempts; retry later.",
                },
                status_code=429,
                headers={"Retry-After": str(fail_retry)},
            )
        return JSONResponse(
            {
                "error": "missing_enrollment_token",
                "detail": "Provide enrollment_token in JSON body or Authorization header",
            },
            status_code=400,
        )

    # 2. Per-token-hash throttle to prevent repeated replay of a single token
    tok_digest = hashlib.sha256(enroll_token.encode("utf-8")).hexdigest()[:16]
    tok_ok, tok_retry = _AUTH_RATE_LIMITER.check_and_record(
        f"enroll:tok:{tok_digest}",
        limit=AUTH_ENROLL_TOKEN_RATE_LIMIT,
        window_seconds=AUTH_RATE_WINDOW_SECONDS,
    )
    if not tok_ok:
        return JSONResponse(
            {
                "error": "rate_limited",
                "detail": "Too many enrollment attempts for this token; retry later.",
            },
            status_code=429,
            headers={"Retry-After": str(tok_retry)},
        )

    service = get_auth_service()
    try:
        principal, cred, raw_agent_token = await service.exchange_enrollment_token(
            enroll_token,
            ingress=_extract_ingress(request),
        )
    except AuthError as exc:
        _AUTH_RATE_LIMITER.record(fail_key, window_seconds=AUTH_RATE_WINDOW_SECONDS)
        if ip_fail_limited:
            return JSONResponse(
                {
                    "error": "rate_limited",
                    "detail": "Too many enrollment attempts; retry later.",
                },
                status_code=429,
                headers={"Retry-After": str(fail_retry)},
            )
        return _auth_error_response(exc)

    return JSONResponse(
        {
            "principal_id": principal.id,
            "display_name": principal.display_name,
            "role": principal.role,
            "credential_id": cred.id,
            "key_prefix": cred.key_prefix,
            "token": raw_agent_token,
            "allow_external": cred.allow_external,
            "namespace_ceiling": list(cred.namespace_ceiling),
            "expires_at": cred.expires_at,
        },
        status_code=201,
    )


async def handle_auth_rotate(request: Request) -> JSONResponse:
    """POST /auth/rotate — self-rotate the caller's active bearer credential."""
    ip = _client_ip(request)
    ip_ok, retry_after = _AUTH_RATE_LIMITER.check_and_record(
        f"rotate:ip:{ip}",
        limit=AUTH_ROTATE_RATE_LIMIT,
        window_seconds=AUTH_RATE_WINDOW_SECONDS,
    )
    if not ip_ok:
        return JSONResponse(
            {
                "error": "rate_limited",
                "detail": "Too many credential rotation attempts; retry later.",
            },
            status_code=429,
            headers={"Retry-After": str(retry_after)},
        )

    ctx = _ctx_from_request(request)
    if not ctx.credential_id:
        return JSONResponse(
            {
                "error": "rotation_requires_credential",
                "detail": "Authenticate with an active arch_ag_ or arch_ad_ bearer credential",
            },
            status_code=401,
        )

    cred_ok, cred_retry = _AUTH_RATE_LIMITER.check_and_record(
        f"rotate:cred:{ctx.credential_id}",
        limit=AUTH_ROTATE_RATE_LIMIT,
        window_seconds=AUTH_RATE_WINDOW_SECONDS,
    )
    if not cred_ok:
        return JSONResponse(
            {
                "error": "rate_limited",
                "detail": "Too many credential rotation attempts; retry later.",
            },
            status_code=429,
            headers={"Retry-After": str(cred_retry)},
        )

    grace_seconds = 600
    try:
        raw_body = await request.body()
        if raw_body:
            parsed = await request.json()
            if isinstance(parsed, dict) and "grace_seconds" in parsed:
                grace_seconds = int(parsed["grace_seconds"])
    except Exception:
        return JSONResponse(
            {"error": "invalid_request", "detail": "Invalid grace_seconds"}, status_code=400
        )

    service = get_auth_service()
    try:
        new_cred, raw_new_token = await service.rotate_credential(
            ctx,
            grace_seconds=grace_seconds,
        )
    except AuthError as exc:
        return _auth_error_response(exc)

    return JSONResponse(
        {
            "principal_id": new_cred.principal_id,
            "credential_id": new_cred.id,
            "key_prefix": new_cred.key_prefix,
            "token": raw_new_token,
            "rotated_from_id": new_cred.rotated_from_id,
            "expires_at": new_cred.expires_at,
            "note": "Prior credential will be revoked immediately upon first use of this new token (or when grace window expires).",
        },
        status_code=200,
    )


def _ensure_owner_ctx(request: Request) -> RequestContext | JSONResponse:
    ctx = _ctx_from_request(request)
    if ctx.is_owner:
        return ctx
    return JSONResponse(
        {"error": "forbidden", "detail": "Owner role required for /admin/auth endpoints"},
        status_code=403,
    )


async def handle_admin_list_principals(request: Request) -> JSONResponse:
    """GET /admin/auth/principals — list registered principals."""
    ctx_or_err = _ensure_owner_ctx(request)
    if isinstance(ctx_or_err, JSONResponse):
        return ctx_or_err
    include_revoked = request.query_params.get("include_revoked", "").lower() in (
        "1",
        "true",
        "yes",
    )
    parent_id = request.query_params.get("parent_principal_id") or None
    service = get_auth_service()
    principals = await service.repo.list_principals(
        parent_principal_id=parent_id,
        include_revoked=include_revoked,
    )
    return JSONResponse(
        {
            "principals": [
                {
                    "id": p.id,
                    "display_name": p.display_name,
                    "principal_type": p.principal_type,
                    "role": p.role,
                    "parent_principal_id": p.parent_principal_id,
                    "tenant_id": p.tenant_id,
                    "default_namespace": p.default_namespace,
                    "status": p.status,
                    "created_at": p.created_at,
                    "revoked_at": p.revoked_at,
                }
                for p in principals
            ],
            "count": len(principals),
        }
    )


async def handle_admin_create_principal(request: Request) -> JSONResponse:
    """POST /admin/auth/principals — create a principal (and optionally issue an enrollment token)."""
    ctx_or_err = _ensure_owner_ctx(request)
    if isinstance(ctx_or_err, JSONResponse):
        return ctx_or_err
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("body must be object")
    except Exception:
        return JSONResponse({"error": "invalid_json"}, status_code=400)

    principal_id = str(body.get("principal_id") or body.get("id") or "").strip()
    if not principal_id:
        return JSONResponse({"error": "principal_id is required"}, status_code=400)

    service = get_auth_service()
    try:
        principal, enroll, raw_enroll, grants = await service.create_enrollment(
            ctx_or_err,
            target_principal_id=principal_id,
            display_name=body.get("display_name") or principal_id,
            role=str(body.get("role") or "worker_agent"),
            principal_type=str(body.get("principal_type") or "agent"),
            default_namespace=str(body.get("default_namespace") or ""),
            initial_grants=body.get("initial_grants") or (),
            namespace_ceiling=body.get("namespace_ceiling") or (),
            allow_external=bool(body.get("allow_external", False)),
            enroll_ttl_s=int(body.get("enroll_ttl_s", 900)),
            credential_ttl_days=body.get("credential_ttl_days"),
            idle_timeout_days=body.get("idle_timeout_days"),
        )
    except AuthError as exc:
        return _auth_error_response(exc)

    return JSONResponse(
        {
            "principal_id": principal.id,
            "role": principal.role,
            "enrollment_id": enroll.id,
            "enrollment_token": raw_enroll,
            "enrollment_expires_at": enroll.expires_at,
            "initial_grants": [
                {
                    "id": g.id,
                    "namespace_pattern": g.namespace_pattern,
                    "permissions": list(g.permissions),
                    "expires_at": g.expires_at,
                }
                for g in grants
            ],
        },
        status_code=201,
    )


async def handle_admin_inspect_principal(request: Request) -> JSONResponse:
    """GET /admin/auth/principals/{principal_id} — inspect a principal (secret-free)."""
    ctx_or_err = _ensure_owner_ctx(request)
    if isinstance(ctx_or_err, JSONResponse):
        return ctx_or_err
    principal_id = request.path_params.get("principal_id", "").strip()
    service = get_auth_service()
    try:
        info = await service.inspect_access(ctx_or_err, target_principal_id=principal_id)
    except AuthError as exc:
        return _auth_error_response(exc)
    return JSONResponse(info)


async def handle_admin_mint_token(request: Request) -> JSONResponse:
    """POST /admin/auth/principals/{principal_id}/tokens — mint a bearer credential."""
    ctx_or_err = _ensure_owner_ctx(request)
    if isinstance(ctx_or_err, JSONResponse):
        return ctx_or_err
    principal_id = request.path_params.get("principal_id", "").strip()
    body: dict[str, Any] = {}
    try:
        raw_body = await request.body()
        if raw_body:
            parsed = await request.json()
            if isinstance(parsed, dict):
                body = parsed
    except Exception:
        return JSONResponse({"error": "invalid_json"}, status_code=400)

    service = get_auth_service()
    try:
        principal, cred, raw_token = await service.mint_credential(
            ctx_or_err,
            principal_id=principal_id,
            display_name=body.get("display_name"),
            role=str(body.get("role") or "worker_agent"),
            token_kind=str(body.get("token_kind") or "agent"),
            ttl_days=body.get("ttl_days"),
            idle_timeout_days=body.get("idle_timeout_days"),
            allow_external=bool(body.get("allow_external", False)),
            namespace_ceiling=body.get("namespace_ceiling") or (),
            scopes=body.get("scopes") or ("mcp",),
        )
    except AuthError as exc:
        return _auth_error_response(exc)

    return JSONResponse(
        {
            "principal_id": principal.id,
            "role": principal.role,
            "credential_id": cred.id,
            "key_prefix": cred.key_prefix,
            "token": raw_token,
            "allow_external": cred.allow_external,
            "namespace_ceiling": list(cred.namespace_ceiling),
            "expires_at": cred.expires_at,
        },
        status_code=201,
    )


async def handle_admin_revoke_principal(request: Request) -> JSONResponse:
    """POST /admin/auth/principals/{principal_id}/revoke — revoke principal (+ optional cascade)."""
    ctx_or_err = _ensure_owner_ctx(request)
    if isinstance(ctx_or_err, JSONResponse):
        return ctx_or_err
    principal_id = request.path_params.get("principal_id", "").strip()
    body: dict[str, Any] = {}
    try:
        raw_body = await request.body()
        if raw_body:
            parsed = await request.json()
            if isinstance(parsed, dict):
                body = parsed
    except Exception:
        return JSONResponse({"error": "invalid_json"}, status_code=400)

    service = get_auth_service()
    try:
        result = await service.revoke_principal(
            ctx_or_err,
            target_principal_id=principal_id,
            cascade=bool(body.get("cascade", False)),
            reason=str(body.get("reason") or ""),
        )
    except AuthError as exc:
        return _auth_error_response(exc)

    return JSONResponse(
        {
            "target_principal_id": result.target_principal_id,
            "revoked_principals": list(result.revoked_principals),
            "revoked_credentials_count": result.revoked_credentials_count,
            "revoked_enrollment_tokens_count": result.revoked_enrollment_tokens_count,
            "revoked_grants_count": result.revoked_grants_count,
        }
    )


async def handle_admin_create_grant(request: Request) -> JSONResponse:
    """POST /admin/auth/grants — grant dynamic namespace access to a principal."""
    ctx_or_err = _ensure_owner_ctx(request)
    if isinstance(ctx_or_err, JSONResponse):
        return ctx_or_err
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("object required")
    except Exception:
        return JSONResponse({"error": "invalid_json"}, status_code=400)

    service = get_auth_service()
    try:
        grant = await service.grant_namespace(
            ctx_or_err,
            target_principal_id=str(body.get("principal_id") or "").strip(),
            namespace_pattern=str(
                body.get("namespace_pattern") or body.get("namespace") or ""
            ).strip(),
            permissions=body.get("permissions") or ("read",),
            ttl_days=body.get("ttl_days"),
            delegatable=bool(body.get("delegatable", False)),
            reason=str(body.get("reason") or ""),
        )
    except AuthError as exc:
        return _auth_error_response(exc)

    return JSONResponse(
        {
            "id": grant.id,
            "principal_id": grant.principal_id,
            "namespace_pattern": grant.namespace_pattern,
            "permissions": list(grant.permissions),
            "delegatable": grant.delegatable,
            "delegation_depth": grant.delegation_depth,
            "expires_at": grant.expires_at,
        },
        status_code=201,
    )


async def handle_admin_revoke_grant(request: Request) -> JSONResponse:
    """DELETE /admin/auth/grants/{grant_id} — revoke a dynamic namespace grant."""
    ctx_or_err = _ensure_owner_ctx(request)
    if isinstance(ctx_or_err, JSONResponse):
        return ctx_or_err
    grant_id = request.path_params.get("grant_id", "").strip()
    service = get_auth_service()
    try:
        revoked = await service.revoke_namespace_grant(ctx_or_err, grant_id=grant_id)
    except AuthError as exc:
        return _auth_error_response(exc)
    if not revoked:
        return JSONResponse({"error": "grant_not_found"}, status_code=404)
    return JSONResponse({"revoked": grant_id})


async def handle_admin_auth_audit(request: Request) -> JSONResponse:
    """GET /admin/auth/audit — inspect recent zero-trust auth audit log entries."""
    ctx_or_err = _ensure_owner_ctx(request)
    if isinstance(ctx_or_err, JSONResponse):
        return ctx_or_err
    actor = request.query_params.get("actor_principal_id") or None
    action = request.query_params.get("action") or None
    try:
        limit = max(1, min(500, int(request.query_params.get("limit", "100"))))
    except ValueError:
        return JSONResponse({"error": "invalid_limit"}, status_code=400)
    service = get_auth_service()
    entries = await service.repo.list_audit_entries(
        actor_principal_id=actor,
        action=action,
        limit=limit,
    )
    return JSONResponse(
        {
            "entries": [
                {
                    "id": e.id,
                    "actor_principal_id": e.actor_principal_id,
                    "credential_id": e.credential_id,
                    "action": e.action,
                    "target_principal_id": e.target_principal_id,
                    "namespace": e.namespace,
                    "outcome": e.outcome,
                    "detail": e.detail,
                    "created_at": e.created_at,
                }
                for e in entries
            ],
            "count": len(entries),
        }
    )


AUTH_ROUTES: list[Route] = [
    Route("/auth/enroll", handle_auth_enroll, methods=["POST"]),
    Route("/auth/rotate", handle_auth_rotate, methods=["POST"]),
    Route("/admin/auth/principals", handle_admin_list_principals, methods=["GET"]),
    Route("/admin/auth/principals", handle_admin_create_principal, methods=["POST"]),
    Route("/admin/auth/principals/{principal_id}", handle_admin_inspect_principal, methods=["GET"]),
    Route(
        "/admin/auth/principals/{principal_id}/tokens", handle_admin_mint_token, methods=["POST"]
    ),
    Route(
        "/admin/auth/principals/{principal_id}/revoke",
        handle_admin_revoke_principal,
        methods=["POST"],
    ),
    Route("/admin/auth/grants", handle_admin_create_grant, methods=["POST"]),
    Route("/admin/auth/grants/{grant_id}", handle_admin_revoke_grant, methods=["DELETE"]),
    Route("/admin/auth/audit", handle_admin_auth_audit, methods=["GET"]),
]
