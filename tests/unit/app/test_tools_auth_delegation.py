"""Unit tests for collapsed role-gated archivist_access MCP tool (INIT-028/SPEC-005 + INIT-029/SPEC-004)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from archivist.app.handlers._registry import dispatch_tool, get_all_tools
from archivist.app.handlers.scope_resolver import reset_request_context, set_request_context
from archivist.app.handlers.tools_auth_delegation import ACCESS_ACTIONS, DELEGATION_TOOL_NAME
from archivist.security.auth_service import AuthService, set_auth_service
from archivist.storage.auth_repo import SqliteAuthRepository

pytestmark = [pytest.mark.unit, pytest.mark.mcp]


@pytest.fixture
async def auth_service(tmp_path: Path) -> AuthService:
    repo = SqliteAuthRepository(tmp_path / "delegation_tools.db")
    await repo.initialize()
    svc = AuthService(repo=repo, cache_ttl_s=30.0)
    set_auth_service(svc)
    try:
        yield svc
    finally:
        set_auth_service(None)


async def test_collapsed_archivist_access_adds_only_1_tool_and_enforces_roles(
    auth_service: AuthService,
) -> None:
    _, _, owner_raw = await auth_service.bootstrap_owner(principal_id="owner-1")
    owner_ctx = await auth_service.verify_bearer_token(owner_raw)

    _, _, head_raw = await auth_service.mint_credential(
        owner_ctx, principal_id="head-1", role="head_agent"
    )
    await auth_service.grant_namespace(
        owner_ctx,
        target_principal_id="head-1",
        namespace_pattern="team-x-*",
        permissions=("read", "write"),
        delegatable=True,
    )
    head_ctx = await auth_service.verify_bearer_token(head_raw)

    # 1. Head agent sees EXACTLY +1 delegation tool (archivist_access) over coding's 5 -> 6 total!
    tok = set_request_context(head_ctx)
    try:
        head_tools = [t.name for t in get_all_tools("coding")]
        assert len(head_tools) == 6
        assert DELEGATION_TOOL_NAME in head_tools

        # Invalid action returns self-correcting valid_actions list
        bad = json.loads((await dispatch_tool("archivist_access", {"action": "nope"}))[0].text)
        assert bad["error"] == "invalid_action"
        assert set(bad["valid_actions"]) == set(ACCESS_ACTIONS)

        # Head agent enrolls worker via archivist_access(action="enroll")
        res = await dispatch_tool(
            "archivist_access",
            {
                "action": "enroll",
                "target_principal_id": "worker-x",
                "role": "worker_agent",
                "params": {
                    "initial_grants": [
                        {
                            "namespace_pattern": "team-x-docs",
                            "permissions": ["read"],
                            "ttl_days": 7,
                        }
                    ]
                },
            },
        )
        enroll_data = json.loads(res[0].text)
        assert enroll_data["principal_id"] == "worker-x"
        assert enroll_data["enrollment_token"].startswith("arch_en_")

        # Head agent grants another delegatable namespace
        grant_res = await dispatch_tool(
            "archivist_access",
            {
                "action": "grant",
                "target_principal_id": "worker-x",
                "namespace_pattern": "team-x-notes",
                "permissions": ["read", "write"],
                "ttl_days": 7,
            },
        )
        grant_data = json.loads(grant_res[0].text)
        assert grant_data["delegation_depth"] == 1
        grant_id = grant_data["grant_id"]

        # Head agent inspects subordinate worker (secret-free)
        inspect_res = await dispatch_tool(
            "archivist_access",
            {"action": "inspect", "target_principal_id": "worker-x"},
        )
        inspect_data = json.loads(inspect_res[0].text)
        assert inspect_data["principal_id"] == "worker-x"
        assert len(inspect_data["dynamic_grants"]) == 2
    finally:
        reset_request_context(tok)

    # Exchange worker enrollment token
    _, _, worker_raw = await auth_service.exchange_enrollment_token(enroll_data["enrollment_token"])
    worker_ctx = await auth_service.verify_bearer_token(worker_raw)

    # 2. Worker agent does NOT see archivist_access in list_tools()
    tok = set_request_context(worker_ctx)
    try:
        assert DELEGATION_TOOL_NAME not in {t.name for t in get_all_tools("coding")}
        assert DELEGATION_TOOL_NAME not in {t.name for t in get_all_tools("full")}

        # Direct mutating dispatch attempt by worker fails closed server-side
        denied = await dispatch_tool(
            "archivist_access",
            {
                "action": "grant",
                "target_principal_id": "worker-x",
                "namespace_pattern": "team-x-docs",
                "permissions": ["write"],
            },
        )
        assert json.loads(denied[0].text)["error"] == "delegation_denied"

        # Worker CAN call archivist_namespaces with omitted agent_id and see dynamic grants
        from archivist.app.handlers import _registry as reg

        prev_profile = reg.config.TOOL_PROFILE
        reg.config.TOOL_PROFILE = "core"
        try:
            ns_res = await dispatch_tool("archivist_namespaces", {})
        finally:
            reg.config.TOOL_PROFILE = prev_profile
        ns_payload = json.loads(ns_res[0].text)
        assert ns_payload["agent_id"] == "worker-x"
        assert ns_payload["role"] == "worker_agent"
        ns_from_tool = {entry["namespace"] for entry in ns_payload["accessible_namespaces"]}
        assert {"team-x-docs", "team-x-notes"}.issubset(ns_from_tool)

        # Self-inspect succeeds; inspecting another principal is forbidden
        self_inspect = await dispatch_tool("archivist_access", {"action": "inspect"})
        self_data = json.loads(self_inspect[0].text)
        assert self_data["principal_id"] == "worker-x"
        other_inspect = await dispatch_tool(
            "archivist_access", {"action": "inspect", "target_principal_id": "head-1"}
        )
        assert json.loads(other_inspect[0].text)["error"] == "inspect_forbidden"
    finally:
        reset_request_context(tok)

    # 3. Head agent revokes grant and cascades worker revocation
    tok = set_request_context(head_ctx)
    try:
        rev_g = await dispatch_tool(
            "archivist_access", {"action": "revoke_grant", "grant_id": grant_id}
        )
        assert json.loads(rev_g[0].text)["revoked"] is True

        rev_a = await dispatch_tool(
            "archivist_access",
            {
                "action": "revoke_agent",
                "target_principal_id": "worker-x",
                "cascade": True,
                "reason": "done",
            },
        )
        rev_data = json.loads(rev_a[0].text)
        assert "worker-x" in rev_data["revoked_principals"]
    finally:
        reset_request_context(tok)
