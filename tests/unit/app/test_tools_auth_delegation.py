"""Unit tests for role-gated Head-Agent delegation MCP tools & dynamic list_tools (INIT-028/SPEC-005)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from archivist.app.handlers._registry import dispatch_tool, get_all_tools
from archivist.app.handlers.scope_resolver import reset_request_context, set_request_context
from archivist.app.handlers.tools_auth_delegation import DELEGATION_MUTATION_TOOL_NAMES
from archivist.security.auth_service import AuthService, set_auth_service
from archivist.storage.auth_repo import SqliteAuthRepository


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


async def test_dynamic_list_tools_and_server_side_role_enforcement(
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

    # 1. Head agent sees delegation tools in list_tools() even under coding profile
    tok = set_request_context(head_ctx)
    try:
        head_tools = {t.name for t in get_all_tools("coding")}
        assert DELEGATION_MUTATION_TOOL_NAMES.issubset(head_tools)
        assert "archivist_access_inspect" in head_tools

        # Head agent enrolls worker via MCP tool
        res = await dispatch_tool(
            "archivist_agent_enroll",
            {
                "target_principal_id": "worker-x",
                "role": "worker_agent",
                "initial_grants": [
                    {"namespace_pattern": "team-x-docs", "permissions": ["read"], "ttl_days": 7}
                ],
            },
        )
        enroll_data = json.loads(res[0].text)
        assert enroll_data["principal_id"] == "worker-x"
        assert enroll_data["enrollment_token"].startswith("arch_en_")

        # Head agent grants another delegatable namespace via MCP tool
        grant_res = await dispatch_tool(
            "archivist_namespace_grant",
            {
                "target_principal_id": "worker-x",
                "namespace_pattern": "team-x-notes",
                "permissions": ["read", "write"],
                "ttl_days": 7,
            },
        )
        grant_data = json.loads(grant_res[0].text)
        assert grant_data["delegation_depth"] == 1
        grant_id = grant_data["grant_id"]

        # Head agent inspects subordinate worker via MCP tool (secret-free)
        inspect_res = await dispatch_tool(
            "archivist_access_inspect",
            {"target_principal_id": "worker-x"},
        )
        inspect_data = json.loads(inspect_res[0].text)
        assert inspect_data["principal_id"] == "worker-x"
        assert len(inspect_data["dynamic_grants"]) == 2
    finally:
        reset_request_context(tok)

    # Exchange worker enrollment token
    _, _, worker_raw = await auth_service.exchange_enrollment_token(enroll_data["enrollment_token"])
    worker_ctx = await auth_service.verify_bearer_token(worker_raw)

    # 2. Worker agent does NOT see delegation mutation tools in list_tools()
    tok = set_request_context(worker_ctx)
    try:
        worker_tools_coding = {t.name for t in get_all_tools("coding")}
        worker_tools_full = {t.name for t in get_all_tools("full")}
        assert DELEGATION_MUTATION_TOOL_NAMES.isdisjoint(worker_tools_coding)
        assert DELEGATION_MUTATION_TOOL_NAMES.isdisjoint(worker_tools_full)

        # Direct dispatch attempt by worker fails closed server-side
        denied = await dispatch_tool(
            "archivist_namespace_grant",
            {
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

        # Test archivist_access_inspect on self
        self_inspect = await dispatch_tool("archivist_access_inspect", {})
        self_data = json.loads(self_inspect[0].text)
        assert self_data["principal_id"] == "worker-x"
        ns_names = {entry["namespace"] for entry in self_data["accessible_namespaces"]}
        assert {"team-x-docs", "team-x-notes"}.issubset(ns_names)
    finally:
        reset_request_context(tok)

    # 3. Head agent revokes grant and cascades worker revocation via MCP tools
    tok = set_request_context(head_ctx)
    try:
        rev_g = await dispatch_tool("archivist_namespace_revoke", {"grant_id": grant_id})
        assert json.loads(rev_g[0].text)["revoked"] is True

        rev_a = await dispatch_tool(
            "archivist_agent_revoke",
            {"target_principal_id": "worker-x", "cascade": True, "reason": "done"},
        )
        rev_data = json.loads(rev_a[0].text)
        assert "worker-x" in rev_data["revoked_principals"]
    finally:
        reset_request_context(tok)
