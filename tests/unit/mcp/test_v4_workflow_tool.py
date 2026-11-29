"""Unit tests for consolidated memory_workflow tool (INIT-029/SPEC-003)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from mcp.types import TextContent

from archivist.app.handlers import v4_consolidated as v4
from archivist.app.handlers.scope_resolver import reset_request_context, set_request_context
from archivist.security.trust_tiers import RequestContext

pytestmark = [pytest.mark.unit, pytest.mark.mcp]


async def test_workflow_routing_table_covers_all_27_operations() -> None:
    total = sum(len(actions) for actions in v4.WORKFLOW_ROUTING.values())
    assert total == 27

    # Verify every module + tool_name resolves to a real callable handler
    for kind, actions in v4.WORKFLOW_ROUTING.items():
        for action, (mod_name, tool_name) in actions.items():
            fn = v4._load_workflow_handler(mod_name, tool_name)
            assert callable(fn), f"{kind}.{action} -> {mod_name}.{tool_name} not callable"


async def test_workflow_invalid_kind_and_action_return_self_correcting_enums() -> None:
    bad_kind = json.loads(
        (await v4.FLEET_HANDLERS["memory_workflow"]({"kind": "unknown", "action": "list"}))[0].text
    )
    assert bad_kind["error"] == "invalid_kind"
    assert set(bad_kind["valid_kinds"]) == {"handoff", "share", "checkpoint", "map", "trajectory"}

    bad_action = json.loads(
        (await v4.FLEET_HANDLERS["memory_workflow"]({"kind": "share", "action": "bogus"}))[0].text
    )
    assert bad_action["error"] == "invalid_action"
    assert set(bad_action["valid_actions"]) == {
        "propose",
        "accept",
        "reject",
        "get",
        "attach_conflict",
    }


async def test_workflow_propagates_verified_caller_and_params(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    async def fake_handler(payload: dict[str, Any]) -> list[TextContent]:
        captured.update(payload)
        return [TextContent(type="text", text=json.dumps({"ok": True, "captured": payload}))]

    monkeypatch.setattr(v4, "_load_workflow_handler", lambda _m, _t: fake_handler)

    ctx = RequestContext(
        principal_id="worker-wf",
        actor_type="verified_agent",
        role="worker_agent",
        auth_method="agent_key",
    )
    tok = set_request_context(ctx)
    try:
        res = await v4.FLEET_HANDLERS["memory_workflow"](
            {
                "kind": "checkpoint",
                "action": "save",
                "namespace": "team-alpha",
                "params": {"thread_id": "t-1", "state": {"step": 3}},
            }
        )
        data = json.loads(res[0].text)
        assert data["ok"] is True
        assert captured["agent_id"] == "worker-wf"
        assert captured["namespace"] == "team-alpha"
        assert captured["thread_id"] == "t-1"
        assert captured["state"] == {"step": 3}
    finally:
        reset_request_context(tok)
