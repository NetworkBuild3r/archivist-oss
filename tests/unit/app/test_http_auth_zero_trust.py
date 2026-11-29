"""HTTP middleware, auth routes & strict MCP identity binding tests (INIT-028/SPEC-004)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest

pytestmark = [pytest.mark.unit]
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.routing import Route

from archivist.app import main as app_main
from archivist.app.auth_routes import AUTH_ROUTES
from archivist.app.handlers._common import check_caller_identity_binding, resolve_caller
from archivist.app.handlers.scope_resolver import (
    get_request_context,
    reset_request_context,
    set_request_context,
)
from archivist.security.auth_service import (
    AuthService,
    set_auth_service,
    sign_gateway_human_assertion,
)
from archivist.security.trust_tiers import RequestContext, TrustTier
from archivist.storage.auth_repo import SqliteAuthRepository


def _build_test_app() -> Starlette:
    async def handle_echo_ctx(_request):
        ctx = get_request_context()
        return JSONResponse(
            {
                "principal_id": ctx.principal_id,
                "role": ctx.role,
                "auth_method": ctx.auth_method,
                "trust_tier": ctx.trust_tier.value,
                "credential_id": ctx.credential_id,
            }
        )

    async def handle_health(_request):
        return JSONResponse({"status": "healthy"})

    async def handle_admin_ping(_request):
        return JSONResponse({"admin": True})

    return Starlette(
        routes=[
            Route("/health", handle_health),
            Route("/mcp/echo", handle_echo_ctx),
            Route("/admin/ping", handle_admin_ping),
            *AUTH_ROUTES,
        ],
        middleware=[Middleware(app_main.ArchivistAuthMiddleware)],
    )


@pytest.fixture
async def wired_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AuthService:
    repo = SqliteAuthRepository(tmp_path / "http_auth.db")
    await repo.initialize()
    svc = AuthService(
        repo=repo,
        cache_ttl_s=30.0,
        gateway_hmac_secret="gw-test-secret",
    )
    set_auth_service(svc)
    monkeypatch.setattr(app_main, "ARCHIVIST_API_KEY", "legacy-shared-secret")
    monkeypatch.setattr(app_main, "ARCHIVIST_ADMIN_API_KEY", "legacy-admin-secret")
    monkeypatch.setattr(app_main, "ARCHIVIST_AUTH_MODE", "strict")
    try:
        yield svc
    finally:
        set_auth_service(None)


async def test_strict_mode_rejects_legacy_keys_and_accepts_zero_trust(
    wired_auth: AuthService,
) -> None:
    app = _build_test_app()
    _, _, owner_token = await wired_auth.bootstrap_owner(
        principal_id="owner@ibhacked.us", allow_external=True
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Health stays open
        r = await client.get("/health")
        assert r.status_code == 200

        # Legacy key rejected in strict mode
        r = await client.get("/mcp/echo", headers={"Authorization": "Bearer legacy-shared-secret"})
        assert r.status_code == 401

        # OpenClaw placeholder rejected
        r = await client.get("/mcp/echo", headers={"Authorization": "Bearer ${ARCHIVIST_API_KEY}"})
        assert r.status_code == 401

        # Owner admin token works on both /mcp and /admin/auth/*
        r = await client.get("/mcp/echo", headers={"Authorization": f"Bearer {owner_token}"})
        assert r.status_code == 200
        body = r.json()
        assert body["principal_id"] == "owner@ibhacked.us"
        assert body["role"] == "owner"
        assert body["trust_tier"] == TrustTier.T0_HUMAN.value

        # Owner enrolls worker via REST admin API
        r = await client.post(
            "/admin/auth/principals",
            headers={"Authorization": f"Bearer {owner_token}"},
            json={
                "principal_id": "worker-http",
                "role": "worker_agent",
                "allow_external": False,
                "initial_grants": [
                    {"namespace_pattern": "team-a", "permissions": ["read", "write"]}
                ],
            },
        )
        assert r.status_code == 201
        enroll_token = r.json()["enrollment_token"]
        assert enroll_token.startswith("arch_en_")

        # Worker exchanges 1-time enrollment token via POST /auth/enroll (no auth header needed)
        r = await client.post("/auth/enroll", json={"enrollment_token": enroll_token})
        assert r.status_code == 201
        worker_token = r.json()["token"]
        assert worker_token.startswith("arch_ag_")

        # Replay fails
        r = await client.post("/auth/enroll", json={"enrollment_token": enroll_token})
        assert r.status_code == 401

        # Worker works over internal ingress
        r = await client.get("/mcp/echo", headers={"Authorization": f"Bearer {worker_token}"})
        assert r.status_code == 200
        assert r.json()["principal_id"] == "worker-http"

        # Worker blocked over external ingress because allow_external=False
        r = await client.get(
            "/mcp/echo",
            headers={
                "Authorization": f"Bearer {worker_token}",
                "X-Archivist-Ingress": "external",
            },
        )
        assert r.status_code == 403

        # Worker forbidden on /admin/*
        r = await client.get(
            "/admin/auth/principals",
            headers={"Authorization": f"Bearer {worker_token}"},
        )
        assert r.status_code == 403

        # Worker self-rotates via POST /auth/rotate
        r = await client.post(
            "/auth/rotate",
            headers={"Authorization": f"Bearer {worker_token}"},
            json={"grace_seconds": 600},
        )
        assert r.status_code == 200
        rotated_token = r.json()["token"]

        # First use of rotated token immediately revokes old token
        r = await client.get("/mcp/echo", headers={"Authorization": f"Bearer {rotated_token}"})
        assert r.status_code == 200
        r = await client.get("/mcp/echo", headers={"Authorization": f"Bearer {worker_token}"})
        assert r.status_code == 401


async def test_gateway_hmac_human_and_hybrid_mode(
    wired_auth: AuthService, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_test_app()
    transport = httpx.ASGITransport(app=app)
    ts = str(int(time.time()))
    sig = sign_gateway_human_assertion("brian@ibhacked.us", ts, "gw-test-secret")

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Signed gateway human assertion works in strict mode -> T0_HUMAN
        r = await client.get(
            "/mcp/echo",
            headers={
                "X-Archivist-Human-Subject": "brian@ibhacked.us",
                "X-Archivist-Human-Timestamp": ts,
                "X-Archivist-Human-Sig": sig,
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert data["principal_id"] == "brian@ibhacked.us"
        assert data["trust_tier"] == TrustTier.T0_HUMAN.value
        assert data["auth_method"] == "gateway_human"

        # Hybrid mode accepts legacy key alongside zero-trust
        monkeypatch.setattr(app_main, "ARCHIVIST_AUTH_MODE", "hybrid")
        r = await client.get("/mcp/echo", headers={"Authorization": "Bearer legacy-shared-secret"})
        assert r.status_code == 200
        assert r.json()["auth_method"] == "legacy_api_key"

        # Admin scope split preserved in hybrid mode
        r = await client.get(
            "/admin/ping", headers={"Authorization": "Bearer legacy-shared-secret"}
        )
        assert r.status_code == 403
        r = await client.get("/admin/ping", headers={"Authorization": "Bearer legacy-admin-secret"})
        assert r.status_code == 200


def test_strict_mcp_identity_binding_rejects_spoofing() -> None:
    ctx = RequestContext(
        principal_id="worker-a",
        actor_type="verified_agent",
        role="worker_agent",
        auth_method="agent_key",
    )
    tok = set_request_context(ctx)
    try:
        # Omitted agent_id resolves to verified principal_id
        assert resolve_caller({}) == "worker-a"
        assert check_caller_identity_binding({}) is None
        assert check_caller_identity_binding({"agent_id": "worker-a"}) is None

        # Mismatched agent_id or caller_agent_id rejected with identity_mismatch
        err = check_caller_identity_binding({"agent_id": "worker-b"})
        assert err is not None
        payload = json.loads(err[0].text)
        assert payload["error"] == "identity_mismatch"

        err2 = check_caller_identity_binding({"caller_agent_id": "owner"})
        assert err2 is not None
        assert json.loads(err2[0].text)["error"] == "identity_mismatch"
    finally:
        reset_request_context(tok)
