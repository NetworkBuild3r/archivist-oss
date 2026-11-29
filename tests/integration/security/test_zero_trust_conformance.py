"""End-to-end adversarial conformance & hybrid gateway coexistence suite (INIT-028/SPEC-006)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest

pytestmark = [pytest.mark.integration]
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

from archivist.app import main as app_main
from archivist.app.auth_routes import AUTH_ROUTES
from archivist.app.handlers._registry import dispatch_tool, get_all_tools
from archivist.app.handlers.scope_resolver import get_request_context
from archivist.core import config as core_config
from archivist.core import metrics as m
from archivist.core import rbac
from archivist.security.auth_service import (
    AuthService,
    RevokedPrincipalError,
    set_auth_service,
)
from archivist.security.gateway_contract import route_gateway_request_headers
from archivist.security.trust_tiers import TrustTier
from archivist.storage.auth_repo import SqliteAuthRepository


def _build_conformance_app() -> Starlette:
    async def handle_mcp_probe(request):
        body = await request.json()
        op = body.get("op")
        ctx = get_request_context()
        if op == "list_tools":
            return JSONResponse(
                {
                    "principal_id": ctx.principal_id,
                    "role": ctx.role,
                    "trust_tier": ctx.trust_tier.value,
                    "tools": [t.name for t in get_all_tools("coding")],
                }
            )
        if op == "call_tool":
            res = await dispatch_tool(body["name"], body.get("arguments", {}))
            return JSONResponse(json.loads(res[0].text))
        if op == "check_rbac":
            pol = rbac.check_access(ctx.principal_id, body["action"], body["namespace"])
            return JSONResponse(
                {
                    "allowed": pol.allowed,
                    "reason": pol.reason,
                    "similar_namespaces": pol.similar_namespaces,
                    "hint": pol.hint,
                }
            )
        return JSONResponse({"error": "unknown_op"}, status_code=400)

    async def handle_metrics(_request):
        return PlainTextResponse(m.render(), media_type="text/plain; version=0.0.4; charset=utf-8")

    return Starlette(
        routes=[
            Route("/mcp", handle_mcp_probe, methods=["POST"]),
            Route("/metrics", handle_metrics, methods=["GET"]),
            *AUTH_ROUTES,
        ],
        middleware=[Middleware(app_main.ArchivistAuthMiddleware)],
    )


async def test_single_url_hybrid_gateway_coexistence_and_adversarial_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify OAuth human + scoped LongMemEval/Head/Worker agents coexist on one URL under strict mode."""
    rbac.load_config("")
    repo = SqliteAuthRepository(tmp_path / "conformance.db")
    await repo.initialize()
    gw_secret = "conformance-gateway-hmac-secret"
    svc = AuthService(
        repo=repo,
        cache_ttl_s=30.0,
        gateway_hmac_secret=gw_secret,
        head_grant_max_ttl_days=30,
        head_rate_limit_per_hour=10,
    )
    set_auth_service(svc)
    monkeypatch.setattr(app_main, "ARCHIVIST_AUTH_MODE", "strict")
    monkeypatch.setattr(app_main, "ARCHIVIST_API_KEY", "legacy-should-be-blocked")
    monkeypatch.setattr(app_main, "METRICS_AUTH_EXEMPT", True)
    monkeypatch.setattr(core_config, "METRICS_ENABLED", True)

    try:
        # 1. Bootstrap owner, head_agent, internal k8s pod, and external LongMemEval runner
        _, _, owner_raw = await svc.bootstrap_owner(
            principal_id="brian@ibhacked.us", allow_external=True
        )
        owner_ctx = await svc.verify_bearer_token(owner_raw, ingress="external")

        _, _, head_raw = await svc.mint_credential(
            owner_ctx,
            principal_id="head-orchestrator",
            role="head_agent",
            allow_external=True,
        )
        await svc.grant_namespace(
            owner_ctx,
            target_principal_id="head-orchestrator",
            namespace_pattern="proj-alpha-*",
            permissions=("read", "write"),
            delegatable=True,
            reason="delegatable project pool",
        )
        await svc.grant_namespace(
            owner_ctx,
            target_principal_id="head-orchestrator",
            namespace_pattern="owner-vault",
            permissions=("read",),
            delegatable=False,
            reason="strictly non-delegatable",
        )

        _, _, k8s_pod_raw = await svc.mint_credential(
            owner_ctx,
            principal_id="k8s-internal-pod",
            role="worker_agent",
            allow_external=False,
        )
        _, _, lme_raw = await svc.mint_credential(
            owner_ctx,
            principal_id="longmemeval-bench",
            role="service",
            ttl_days=1,
            allow_external=True,
            namespace_ceiling=("lme-bench-*",),
        )
        await svc.grant_namespace(
            owner_ctx,
            target_principal_id="longmemeval-bench",
            namespace_pattern="lme-bench-*",
            permissions=("read", "write", "delete"),
            ttl_days=1,
        )

        app = _build_conformance_app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://mcp-archivist"
        ) as client:
            # --- A. Interactive Cursor OAuth human via Hybrid Gateway ---
            mode, gw_headers = route_gateway_request_headers(
                {"Authorization": "Bearer google-oauth-token-xyz"},
                verified_oauth_subject="brian@ibhacked.us",
                gateway_hmac_secret=gw_secret,
                timestamp=int(time.time()),
            )
            assert mode == "oauth_human"
            assert "Authorization" not in gw_headers

            r = await client.post("/mcp", headers=gw_headers, json={"op": "list_tools"})
            assert r.status_code == 200
            human_data = r.json()
            assert human_data["principal_id"] == "brian@ibhacked.us"
            assert human_data["role"] == "owner"
            assert human_data["trust_tier"] == TrustTier.T0_HUMAN.value
            assert "archivist_access" in human_data["tools"]

            # --- B. External LongMemEval service token on SAME /mcp URL ---
            mode, lme_headers = route_gateway_request_headers(
                {
                    "Authorization": f"Bearer {lme_raw}",
                    # Attacker tries injecting spoofed human header alongside agent token -> MUST BE STRIPPED!
                    "X-Archivist-Human-Subject": "brian@ibhacked.us",
                }
            )
            assert mode == "agent_passthrough"
            assert "X-Archivist-Human-Subject" not in lme_headers
            assert lme_headers["X-Archivist-Ingress"] == "external"

            # LongMemEval can access lme-bench-run1 but NOT owner-vault or proj-alpha-1
            r = await client.post(
                "/mcp",
                headers=lme_headers,
                json={"op": "check_rbac", "action": "write", "namespace": "lme-bench-run1"},
            )
            assert r.status_code == 200
            assert r.json()["allowed"] is True

            r = await client.post(
                "/mcp",
                headers=lme_headers,
                json={"op": "check_rbac", "action": "read", "namespace": "owner-vault"},
            )
            assert r.status_code == 200
            assert r.json()["allowed"] is False
            assert r.json()["similar_namespaces"] == []

            # --- C. Leaked internal K8s pod token blocked over external ingress (403) ---
            _, k8s_ext_headers = route_gateway_request_headers(
                {"Authorization": f"Bearer {k8s_pod_raw}"},
                ingress="external",
            )
            r = await client.post("/mcp", headers=k8s_ext_headers, json={"op": "list_tools"})
            assert r.status_code == 403
            assert r.json()["error"] == "external_ingress_forbidden"

            # --- D. Head Agent enrolls worker via MCP tool + prompt-injection containment ---
            _, head_headers = route_gateway_request_headers(
                {"Authorization": f"Bearer {head_raw}"},
                ingress="external",
            )
            r = await client.post(
                "/mcp",
                headers=head_headers,
                json={
                    "op": "call_tool",
                    "name": "archivist_access",
                    "arguments": {
                        "action": "enroll",
                        "target_principal_id": "worker-sub-1",
                        "role": "worker_agent",
                        "allow_external": True,
                        "params": {
                            "initial_grants": [
                                {
                                    "namespace_pattern": "proj-alpha-docs",
                                    "permissions": ["read", "write"],
                                    "ttl_days": 7,
                                }
                            ],
                        },
                    },
                },
            )
            assert r.status_code == 200
            enroll_tok = r.json()["enrollment_token"]

            # Prompt-injected Head Agent tries to share non-delegatable owner-vault -> DENIED
            r = await client.post(
                "/mcp",
                headers=head_headers,
                json={
                    "op": "call_tool",
                    "name": "archivist_access",
                    "arguments": {
                        "action": "grant",
                        "target_principal_id": "worker-sub-1",
                        "namespace_pattern": "owner-vault",
                        "permissions": ["read"],
                        "ttl_days": 7,
                    },
                },
            )
            assert r.status_code == 200
            assert r.json()["error"] == "namespace_not_delegatable"

            # Worker exchanges 1-time invite at POST /auth/enroll
            r = await client.post(
                "/auth/enroll",
                headers={"X-Archivist-Ingress": "external"},
                json={"enrollment_token": enroll_tok},
            )
            assert r.status_code == 201
            worker_raw = r.json()["token"]
            _, worker_headers = route_gateway_request_headers(
                {"Authorization": f"Bearer {worker_raw}"},
                ingress="external",
            )

            # Worker spoofs agent_id="brian@ibhacked.us" -> identity_mismatch!
            r = await client.post(
                "/mcp",
                headers=worker_headers,
                json={
                    "op": "call_tool",
                    "name": "archivist_access",
                    "arguments": {"action": "inspect", "agent_id": "brian@ibhacked.us"},
                },
            )
            assert r.status_code == 200
            assert r.json()["error"] == "identity_mismatch"

            # Worker attempts hidden delegation tool directly -> delegation_denied!
            r = await client.post(
                "/mcp",
                headers=worker_headers,
                json={
                    "op": "call_tool",
                    "name": "archivist_access",
                    "arguments": {
                        "action": "grant",
                        "target_principal_id": "worker-sub-1",
                        "namespace_pattern": "proj-alpha-docs",
                        "permissions": ["read"],
                    },
                },
            )
            assert r.status_code == 200
            assert r.json()["error"] == "delegation_denied"

            # --- E. Owner cascade-revokes compromised Head Agent -> kills Head + Worker instantly ---
            r = await client.post(
                "/admin/auth/principals/head-orchestrator/revoke",
                headers={"Authorization": f"Bearer {owner_raw}"},
                json={"cascade": True, "reason": "incident drill"},
            )
            assert r.status_code == 200
            assert set(r.json()["revoked_principals"]) == {"head-orchestrator", "worker-sub-1"}

            # Both head and worker immediately rejected with 401
            r = await client.post("/mcp", headers=head_headers, json={"op": "list_tools"})
            assert r.status_code == 401
            r = await client.post("/mcp", headers=worker_headers, json={"op": "list_tools"})
            assert r.status_code == 401

            # --- F. Prometheus /metrics exposes bounded auth telemetry & zero leaked tokens ---
            r = await client.get("/metrics")
            assert r.status_code == 200
            metrics_text = r.text
            assert "archivist_auth_requests_total" in metrics_text
            assert "archivist_auth_denials_total" in metrics_text
            assert "archivist_auth_mutations_total" in metrics_text
            assert "archivist_auth_cache_misses_total" in metrics_text
            assert owner_raw not in metrics_text
            assert worker_raw not in metrics_text
            assert lme_raw not in metrics_text
    finally:
        set_auth_service(None)


async def test_two_instance_cache_invalidation_evicts_immediately(tmp_path: Path) -> None:
    """Two AuthService replicas sharing an invalidation signal evict revoked credentials immediately."""
    db_path = tmp_path / "two_instance.db"
    repo_a = SqliteAuthRepository(db_path)
    repo_b = SqliteAuthRepository(db_path)
    await repo_a.initialize()
    await repo_b.initialize()

    svc_a = AuthService(repo=repo_a, cache_ttl_s=300.0)
    svc_b = AuthService(repo=repo_b, cache_ttl_s=300.0)

    # Simulate Postgres LISTEN/NOTIFY fanout from repo_a -> svc_b
    repo_a.register_invalidation_callback(svc_b._on_repo_invalidation)

    _, _, owner_raw = await svc_a.bootstrap_owner(principal_id="owner-cluster")
    owner_ctx = await svc_a.verify_bearer_token(owner_raw)
    _, _, worker_raw = await svc_a.mint_credential(
        owner_ctx, principal_id="worker-cluster", role="worker_agent"
    )

    # Warm svc_b's 300-second cache
    ctx_b1 = await svc_b.verify_bearer_token(worker_raw)
    assert ctx_b1.principal_id == "worker-cluster"
    assert svc_b.cache_stats["entries"] == 1

    # Revoke on svc_a -> triggers fanout callback -> svc_b cache immediately evicted!
    await svc_a.revoke_principal(owner_ctx, target_principal_id="worker-cluster", cascade=True)
    assert svc_b.cache_stats["entries"] == 0

    with pytest.raises(RevokedPrincipalError):
        await svc_b.verify_bearer_token(worker_raw)


async def test_longmemeval_remote_client_with_scoped_agent_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify LongMemEval RemoteArchivistClient authenticates cleanly via scoped arch_ag_ token."""
    from benchmarks.academic.longmemeval.remote_client import (
        RemoteArchivistClient,
        RemoteArchivistConfig,
    )

    repo = SqliteAuthRepository(tmp_path / "lme_remote.db")
    await repo.initialize()
    svc = AuthService(repo=repo, cache_ttl_s=30.0)
    set_auth_service(svc)
    monkeypatch.setattr(app_main, "ARCHIVIST_AUTH_MODE", "strict")

    try:
        _, _, owner_raw = await svc.bootstrap_owner(principal_id="owner@ibhacked.us")
        owner_ctx = await svc.verify_bearer_token(owner_raw)
        _, _, lme_raw = await svc.mint_credential(
            owner_ctx,
            principal_id="longmemeval-bench",
            role="service",
            ttl_days=1,
            allow_external=True,
            namespace_ceiling=("lme-bench-*",),
        )

        async def handle_health(_request):
            return JSONResponse({"status": "healthy", "version": "test"})

        async def handle_mcp_rpc(request):
            ctx = get_request_context()
            rpc = await request.json()
            method = rpc.get("method")
            req_id = rpc.get("id")
            if method == "initialize":
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "archivist", "version": "test"},
                        },
                    },
                    headers={"Mcp-Session-Id": "sess-lme-1"},
                )
            if method == "notifications/initialized":
                return JSONResponse({}, status_code=202)
            if method == "tools/call":
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps(
                                        {
                                            "principal_id": ctx.principal_id,
                                            "role": ctx.role,
                                            "auth_method": ctx.auth_method,
                                        }
                                    ),
                                }
                            ]
                        },
                    }
                )
            return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": {}})

        app = Starlette(
            routes=[
                Route("/health", handle_health, methods=["GET"]),
                Route("/mcp", handle_mcp_rpc, methods=["POST", "GET", "DELETE"]),
            ],
            middleware=[Middleware(app_main.ArchivistAuthMiddleware)],
        )

        cfg = RemoteArchivistConfig(
            base_url_sanitized="http://mcp-archivist.local",
            api_key=lme_raw,
            agent_id="longmemeval-bench",
        )
        client = RemoteArchivistClient(cfg, transport=httpx.ASGITransport(app=app))
        try:
            health = await client.check_health()
            assert health["status"] == "healthy"

            async with client.session() as sess:
                result = await sess.call_tool("archivist_namespaces", {})
                assert result["principal_id"] == "longmemeval-bench"
                assert result["role"] == "service"
                assert result["auth_method"] == "agent_key"
        finally:
            await client.aclose()
    finally:
        set_auth_service(None)
