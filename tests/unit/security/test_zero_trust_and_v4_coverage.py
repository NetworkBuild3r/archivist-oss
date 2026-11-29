"""Comprehensive unit tests for auth CLI, HTTP admin routes, PostgresAuthRepository & fleet v4 dispatch."""

from __future__ import annotations

import argparse
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp.types import TextContent
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.routing import Route

from archivist.app import main as app_main
from archivist.app.auth_routes import AUTH_ROUTES
from archivist.app.handlers import v4_consolidated as v4
from archivist.app.handlers.scope_resolver import reset_request_context, set_request_context
from archivist.cli.auth_cmd import run_auth_cli
from archivist.core import config as core_config
from archivist.security.auth_service import AuthService, set_auth_service
from archivist.security.trust_tiers import RequestContext
from archivist.storage.auth_repo import (
    PostgresAuthRepository,
    SqliteAuthRepository,
    get_auth_repository,
    set_auth_repository,
)

pytestmark = [pytest.mark.unit]


# ---------------------------------------------------------------------------
# 1. CLI: archivist auth <init-owner|mint-token|enroll|grant|revoke|inspect>
# ---------------------------------------------------------------------------


def test_auth_cli_full_lifecycle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "cli_auth.db"

    # Missing / unknown actions
    assert run_auth_cli(argparse.Namespace(auth_action=None)) == 2
    assert run_auth_cli(argparse.Namespace(auth_action="bogus", db=db)) == 2

    # 1. init-owner
    rc = run_auth_cli(
        argparse.Namespace(
            auth_action="init-owner",
            db=db,
            principal_id="owner-cli",
            display_name="Owner CLI",
            allow_external=False,
            ttl_days=90,
        )
    )
    assert rc == 0
    owner_out = json.loads(capsys.readouterr().out)
    assert owner_out["token"].startswith("arch_ad_")

    # 2. mint-token for head agent
    rc = run_auth_cli(
        argparse.Namespace(
            auth_action="mint-token",
            db=db,
            actor="owner-cli",
            principal_id="head-cli",
            display_name="Head CLI",
            role="head_agent",
            token_kind="agent",
            ttl_days=30,
            idle_timeout_days=7,
            allow_external=False,
            ceiling="proj-*",
        )
    )
    assert rc == 0
    head_out = json.loads(capsys.readouterr().out)
    assert head_out["token"].startswith("arch_ag_")
    assert head_out["namespace_ceiling"] == ["proj-*"]

    # 3. grant namespace to head
    rc = run_auth_cli(
        argparse.Namespace(
            auth_action="grant",
            db=db,
            actor="owner-cli",
            principal_id="head-cli",
            namespace="proj-alpha",
            permissions="read,write",
            ttl_days=14,
            delegatable=True,
            reason="cli grant test",
        )
    )
    assert rc == 0
    grant_out = json.loads(capsys.readouterr().out)
    assert grant_out["namespace_pattern"] == "proj-alpha"
    assert grant_out["delegatable"] is True

    # 4. inspect head
    rc = run_auth_cli(
        argparse.Namespace(
            auth_action="inspect",
            db=db,
            actor="owner-cli",
            principal_id="head-cli",
        )
    )
    assert rc == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["principal_id"] == "head-cli"

    # 5. enroll (error path on bogus token returns 1 with redacted JSON)
    rc = run_auth_cli(
        argparse.Namespace(
            auth_action="enroll",
            db=db,
            token="arch_en_invalid_token_value_12345",
            url=None,
            external=False,
        )
    )
    assert rc == 1
    err_out = json.loads(capsys.readouterr().out)
    assert "error" in err_out
    assert "arch_en_invalid_token_value_12345" not in json.dumps(err_out)

    # 6. revoke head with cascade
    rc = run_auth_cli(
        argparse.Namespace(
            auth_action="revoke",
            db=db,
            actor="owner-cli",
            principal_id="head-cli",
            cascade=True,
            reason="cli teardown",
        )
    )
    assert rc == 0
    rev_out = json.loads(capsys.readouterr().out)
    assert "head-cli" in rev_out["revoked_principals"]

    # Revoked actor fails cleanly
    rc = run_auth_cli(
        argparse.Namespace(
            auth_action="inspect",
            db=db,
            actor="head-cli",
            principal_id=None,
        )
    )
    assert rc == 1
    capsys.readouterr()


def test_auth_cli_remote_enroll_and_repo_singleton(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class _FakeResp:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {"principal_id": "w1", "token": "arch_ag_ok"}

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: _FakeResp())
    rc = run_auth_cli(
        argparse.Namespace(
            auth_action="enroll",
            token="arch_en_dummy",
            url="https://archivist.example.com",
        )
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["principal_id"] == "w1"

    # Singleton getter/setter
    prev = None
    try:
        set_auth_repository(None)
        monkeypatch.setenv("ARCHIVIST_AUTH_DB_PATH", str(tmp_path / "singleton.db"))
        repo = get_auth_repository()
        assert isinstance(repo, SqliteAuthRepository)
        prev = repo
    finally:
        set_auth_repository(None)
        assert prev is not None


# ---------------------------------------------------------------------------
# 2. HTTP Admin & Auth Routes Coverage (/admin/auth/*, error branches)
# ---------------------------------------------------------------------------


async def test_http_admin_auth_routes_complete_surface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = SqliteAuthRepository(tmp_path / "routes_full.db")
    await repo.initialize()
    svc = AuthService(repo=repo, cache_ttl_s=30.0)
    set_auth_service(svc)
    monkeypatch.setattr(core_config, "ARCHIVIST_AUTH_MODE", "strict")
    monkeypatch.setattr(core_config, "ARCHIVIST_API_KEY", "")
    monkeypatch.setattr(core_config, "ARCHIVIST_ADMIN_API_KEY", "")

    _, _, owner_token = await svc.bootstrap_owner(principal_id="owner-routes")
    app = Starlette(
        routes=[
            *AUTH_ROUTES,
            Route("/health", lambda req: JSONResponse({"ok": True})),
        ],
        middleware=[Middleware(app_main.ArchivistAuthMiddleware)],
    )
    owner_headers = {"Authorization": f"Bearer {owner_token}"}

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Invalid JSON & missing token on /auth/enroll
            r_bad_json = await client.post(
                "/auth/enroll",
                content=b"{not-json",
                headers={"Content-Type": "application/json"},
            )
            assert r_bad_json.status_code == 400
            r_missing = await client.post("/auth/enroll", json={})
            assert r_missing.status_code == 400

            # Admin: create principal, list principals, inspect principal
            r_create = await client.post(
                "/admin/auth/principals",
                json={
                    "principal_id": "worker-r1",
                    "display_name": "Worker R1",
                    "role": "worker_agent",
                },
                headers=owner_headers,
            )
            assert r_create.status_code == 201

            r_list = await client.get("/admin/auth/principals", headers=owner_headers)
            assert r_list.status_code == 200
            assert any(p["id"] == "worker-r1" for p in r_list.json()["principals"])

            r_inspect = await client.get("/admin/auth/principals/worker-r1", headers=owner_headers)
            assert r_inspect.status_code == 200
            assert r_inspect.json()["principal_id"] == "worker-r1"

            # Admin: mint token for worker
            r_mint = await client.post(
                "/admin/auth/principals/worker-r1/tokens",
                json={"token_kind": "agent", "ttl_days": 7},
                headers=owner_headers,
            )
            assert r_mint.status_code == 201
            worker_token = r_mint.json()["token"]
            assert worker_token.startswith("arch_ag_")

            # Worker self-rotates credential (plus invalid grace_seconds branch)
            r_bad_rot = await client.post(
                "/auth/rotate",
                json={"grace_seconds": "nope"},
                headers={"Authorization": f"Bearer {worker_token}"},
            )
            assert r_bad_rot.status_code == 400
            r_rot = await client.post(
                "/auth/rotate",
                json={"grace_seconds": 60},
                headers={"Authorization": f"Bearer {worker_token}"},
            )
            assert r_rot.status_code == 200
            assert r_rot.json()["token"].startswith("arch_ag_")

            # Worker denied on admin endpoint
            r_denied = await client.get(
                "/admin/auth/principals",
                headers={"Authorization": f"Bearer {worker_token}"},
            )
            assert r_denied.status_code == 403

            # Admin: create grant, list/revoke grant, query audit log
            r_grant = await client.post(
                "/admin/auth/grants",
                json={
                    "principal_id": "worker-r1",
                    "namespace_pattern": "team-x",
                    "permissions": ["read", "write"],
                    "ttl_days": 7,
                },
                headers=owner_headers,
            )
            assert r_grant.status_code == 201
            grant_id = r_grant.json()["id"]

            r_del_grant = await client.delete(
                f"/admin/auth/grants/{grant_id}", headers=owner_headers
            )
            assert r_del_grant.status_code == 200
            assert r_del_grant.json()["revoked"] == grant_id

            r_audit = await client.get("/admin/auth/audit?limit=20", headers=owner_headers)
            assert r_audit.status_code == 200
            assert len(r_audit.json()["entries"]) >= 3

            # Admin: revoke principal
            r_rev = await client.post(
                "/admin/auth/principals/worker-r1/revoke",
                json={"cascade": True, "reason": "done"},
                headers=owner_headers,
            )
            assert r_rev.status_code == 200
            assert "worker-r1" in r_rev.json()["revoked_principals"]
    finally:
        set_auth_service(None)


# ---------------------------------------------------------------------------
# 3. Fleet-mode v4_consolidated delegation coverage (all modes/actions/views)
# ---------------------------------------------------------------------------


async def test_v4_consolidated_fleet_delegation_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def _make_stub(tool_name: str):
        async def _fn(payload: dict[str, Any]) -> list[TextContent]:
            calls.append((tool_name, dict(payload)))
            return [TextContent(type="text", text=json.dumps({"tool": tool_name, "ok": True}))]

        return _fn

    from archivist.app.handlers import (
        tools_admin,
        tools_context,
        tools_search,
        tools_storage,
    )

    monkeypatch.setattr(
        tools_context, "HANDLERS", {"archivist_get_context": _make_stub("archivist_get_context")}
    )
    monkeypatch.setattr(
        tools_search,
        "HANDLERS",
        {
            k: _make_stub(k)
            for k in (
                "archivist_search",
                "archivist_timeline",
                "archivist_entity_brief",
                "archivist_contradictions",
                "archivist_wake_up",
                "archivist_deref",
                "archivist_index",
            )
        },
    )
    monkeypatch.setattr(
        tools_storage,
        "HANDLERS",
        {
            k: _make_stub(k)
            for k in (
                "archivist_store",
                "archivist_pin",
                "archivist_unpin",
                "archivist_merge",
                "archivist_compress",
                "archivist_delete",
            )
        },
    )
    monkeypatch.setattr(
        tools_admin,
        "HANDLERS",
        {
            k: _make_stub(k)
            for k in (
                "archivist_memory_lineage",
                "archivist_health_dashboard",
                "archivist_savings_dashboard",
                "archivist_audit_trail",
            )
        },
    )

    ctx = RequestContext(
        principal_id="fleet-worker",
        actor_type="verified_agent",
        role="worker_agent",
        auth_method="agent_key",
    )
    tok = set_request_context(ctx)
    try:
        recall = v4.FLEET_HANDLERS["memory_recall"]
        save = v4.FLEET_HANDLERS["memory_save"]
        forget = v4.FLEET_HANDLERS["memory_forget"]
        inspect = v4.FLEET_HANDLERS["memory_inspect"]

        # Recall: all 7 modes + required-query guards
        assert json.loads((await recall({"mode": "context"}))[0].text)["error"] == "query_required"
        assert json.loads((await recall({"mode": "search"}))[0].text)["error"] == "query_required"
        assert json.loads((await recall({"mode": "entity"}))[0].text)["error"] == "query_required"
        assert json.loads((await recall({"mode": "deref"}))[0].text)["error"] == "query_required"

        for mode, q in (
            ("context", "deploy pipeline"),
            ("search", "postgres"),
            ("timeline", "last week"),
            ("entity", "Archivist"),
            ("contradictions", "policy"),
            ("wake_up", ""),
            ("deref", "archivist://mem/1"),
        ):
            res = json.loads(
                (await recall({"mode": mode, "query": q, "namespace": "team-a"}))[0].text
            )
            assert res["ok"] is True

        # Save: all 5 actions + content guard
        assert (
            json.loads((await save({"action": "save", "namespace": "team-a"}))[0].text)["error"]
            == "content_required"
        )
        for action in ("save", "pin", "unpin", "merge", "compress"):
            res = json.loads(
                (
                    await save(
                        {
                            "action": action,
                            "content": "fact",
                            "memory_id": "m1",
                            "namespace": "team-a",
                        }
                    )
                )[0].text
            )
            assert res["ok"] is True

        # Forget: missing memory_id + fleet delete
        assert (
            json.loads((await forget({"namespace": "team-a"}))[0].text)["error"]
            == "memory_id_required"
        )
        res_f = json.loads(
            (await forget({"memory_id": "m1", "mode": "delete", "namespace": "team-a"}))[0].text
        )
        assert res_f["ok"] is True

        # Inspect: index, memory, health, savings, audit, quarantine
        for view in ("index", "memory", "health", "savings", "audit", "quarantine"):
            res_i = json.loads(
                (await inspect({"view": view, "memory_id": "m1", "namespace": "team-a"}))[0].text
            )
            assert res_i["ok"] is True

        # Verify parameter mapping fidelity
        called_map = dict(calls)
        assert called_map["archivist_get_context"]["task_description"] == "deploy pipeline"
        assert called_map["archivist_store"]["text"] == "fact"
        assert called_map["archivist_delete"]["mode"] == "delete"
    finally:
        reset_request_context(tok)


# ---------------------------------------------------------------------------
# 4. PostgresAuthRepository unit coverage with fake asyncpg pool
# ---------------------------------------------------------------------------


class _FakePgAuthConn:
    def __init__(self) -> None:
        self.executed: list[str] = []
        self.fetchrow_queue: list[Any] = []
        self.fetch_queue: list[Any] = []

    async def execute(self, sql: str, *args: Any) -> str:
        self.executed.append(sql)
        return "OK"

    async def fetchrow(self, sql: str, *args: Any) -> Any:
        self.executed.append(sql)
        return self.fetchrow_queue.pop(0) if self.fetchrow_queue else None

    async def fetch(self, sql: str, *args: Any) -> Any:
        self.executed.append(sql)
        return self.fetch_queue.pop(0) if self.fetch_queue else []

    @asynccontextmanager
    async def transaction(self):
        yield self


class _FakePgAuthPool:
    def __init__(self, conn: _FakePgAuthConn) -> None:
        self._conn = conn

    @asynccontextmanager
    async def acquire(self):
        yield self._conn


async def test_postgres_auth_repository_all_operations() -> None:
    conn = _FakePgAuthConn()
    pool = _FakePgAuthPool(conn)
    repo = PostgresAuthRepository(pool)

    p_row = {
        "id": "p1",
        "display_name": "P1",
        "principal_type": "agent",
        "role": "head_agent",
        "parent_principal_id": None,
        "tenant_id": "default",
        "default_namespace": "team-a",
        "status": "active",
        "metadata_json": "{}",
        "created_at": "2026-01-01T00:00:00Z",
        "revoked_at": None,
        "revoke_reason": "",
    }
    c_row = {
        "id": "c1",
        "principal_id": "p1",
        "key_prefix": "arch_ag_1234",
        "token_hash": "hash",
        "token_kind": "agent",
        "scopes_json": "[]",
        "namespace_ceiling_json": "[]",
        "allow_external": 0,
        "expires_at": None,
        "idle_timeout_s": None,
        "grace_until": None,
        "rotated_from_id": None,
        "created_by": "owner",
        "created_at": "2026-01-01T00:00:00Z",
        "last_used_at": None,
        "revoked_at": None,
        "revoke_reason": "",
    }
    e_row = {
        "id": "e1",
        "target_principal_id": "p2",
        "token_hash": "ehash",
        "issued_by": "p1",
        "scopes_json": "[]",
        "namespace_ceiling_json": "[]",
        "allow_external": 0,
        "credential_ttl_s": 3600,
        "idle_timeout_s": None,
        "max_uses": 1,
        "uses_count": 0,
        "expires_at": "2026-12-31T00:00:00Z",
        "consumed_at": None,
        "revoked_at": None,
        "created_at": "2026-01-01T00:00:00Z",
    }
    g_row = {
        "id": "g1",
        "principal_id": "p1",
        "namespace_pattern": "team-a",
        "permissions_json": '["read"]',
        "delegatable": 1,
        "granted_by": "owner",
        "delegation_depth": 0,
        "reason": "test",
        "expires_at": None,
        "created_at": "2026-01-01T00:00:00Z",
        "revoked_at": None,
        "revoked_by": None,
    }
    a_row = {
        "id": "a1",
        "request_id": "r1",
        "actor_principal_id": "owner",
        "credential_id": "c1",
        "action": "grant",
        "target_principal_id": "p1",
        "namespace": "team-a",
        "outcome": "allowed",
        "detail_json": "{}",
        "created_at": "2026-01-01T00:00:00Z",
    }

    # Principals
    conn.fetchrow_queue.extend([p_row, p_row])
    conn.fetch_queue.append([p_row])
    assert (
        await repo.create_principal(principal_id="p1", display_name="P1", role="head_agent")
    ).id == "p1"
    assert (await repo.get_principal("p1")) is not None
    assert len(await repo.list_principals(parent_principal_id="owner", include_revoked=False)) == 1
    with pytest.raises(ValueError):
        await repo.create_principal(principal_id="bad", display_name="Bad", role="invalid_role")

    # Credentials
    conn.fetchrow_queue.extend([c_row, c_row, c_row, {"principal_id": "p1"}, None])
    conn.fetch_queue.append([c_row])
    assert (
        await repo.create_credential(principal_id="p1", key_prefix="arch_ag_1234", token_hash="h")
    ).id == "c1"
    assert (await repo.get_credential_by_prefix("arch_ag_1234")) is not None
    assert (await repo.get_credential_by_id("c1")) is not None
    assert len(await repo.list_credentials(principal_id="p1")) == 1
    await repo.touch_credential_last_used("c1", "2026-01-02T00:00:00Z")
    await repo.set_credential_grace_until("c1", "2026-01-03T00:00:00Z")
    assert await repo.revoke_credential("c1", reason="rot") is True
    assert await repo.revoke_credential("missing") is False

    # Enrollment tokens
    conn.fetchrow_queue.extend([e_row, e_row])
    assert (
        await repo.create_enrollment_token(
            target_principal_id="p2",
            token_hash="ehash",
            issued_by="p1",
            expires_at="2026-12-31T00:00:00Z",
        )
    ).id == "e1"
    assert (await repo.consume_enrollment_token("ehash")) is not None

    # Namespace grants
    conn.fetchrow_queue.extend([g_row, g_row, None])
    conn.fetch_queue.append([g_row])
    assert (
        await repo.create_namespace_grant(
            principal_id="p1", namespace_pattern="team-a", permissions=("read",), granted_by="owner"
        )
    ).id == "g1"
    assert len(await repo.list_namespace_grants(principal_id="p1", granted_by="owner")) == 1
    assert (await repo.revoke_namespace_grant("g1", revoked_by="owner")) is not None
    assert (await repo.revoke_namespace_grant("missing", revoked_by="owner")) is None
    with pytest.raises(ValueError):
        await repo.create_namespace_grant(
            principal_id="p1", namespace_pattern="team-a", permissions=("bad",), granted_by="owner"
        )

    # Cascade revoke (both cascade=True and cascade=False)
    conn.fetch_queue.extend(
        [
            [{"id": "p1"}, {"id": "p2"}],
            [{"id": "c1"}],
            [{"id": "e1"}],
            [{"id": "g1"}],
            [{"id": "c1"}],
            [{"id": "e1"}],
            [{"id": "g1"}],
        ]
    )
    res_cas = await repo.cascade_revoke_principal("p1", actor_principal_id="owner", cascade=True)
    assert res_cas.revoked_principals == ("p1", "p2")
    res_single = await repo.cascade_revoke_principal(
        "p1", actor_principal_id="owner", cascade=False
    )
    assert res_single.revoked_principals == ("p1",)

    # Audit log & rate-limit count
    conn.fetchrow_queue.extend([a_row, {"c": 3}])
    conn.fetch_queue.append([a_row])
    assert (await repo.record_audit(action="grant", outcome="allowed")).id == "a1"
    assert len(await repo.list_audit_entries(actor_principal_id="owner", action="grant")) == 1
    assert (
        await repo.count_recent_mutations(
            actor_principal_id="owner", actions=(), since_iso="2026-01-01"
        )
        == 0
    )
    assert (
        await repo.count_recent_mutations(
            actor_principal_id="owner", actions=("grant",), since_iso="2026-01-01"
        )
        == 3
    )
