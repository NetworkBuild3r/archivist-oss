"""Hard CI schema-token budgets & tool-surface clarity tests for ADR-016 (INIT-029/SPEC-005)."""

from __future__ import annotations

import json

import pytest
import tiktoken

import archivist.core.config as config
from archivist.app.handlers._registry import dispatch_tool, get_all_tools
from archivist.app.handlers.scope_resolver import reset_request_context, set_request_context
from archivist.security.trust_tiers import RequestContext

pytestmark = [pytest.mark.unit, pytest.mark.mcp]


def _measure_tokens(tools: list, enc_name: str) -> int:
    raw = json.dumps([t.model_dump(exclude_none=True) for t in tools])
    return len(tiktoken.get_encoding(enc_name).encode(raw))


class TestCompactFleetSurfaceBudgets:
    def test_fleet_worker_is_exactly_5_tools_under_1200_tokens(self, monkeypatch) -> None:
        monkeypatch.setattr(config, "TOOL_PROFILE", "fleet")
        worker_ctx = RequestContext(
            principal_id="worker-1",
            actor_type="verified_agent",
            role="worker_agent",
            auth_method="agent_key",
        )
        tok = set_request_context(worker_ctx)
        try:
            tools = get_all_tools()
            names = [t.name for t in tools]
            assert names == [
                "memory_recall",
                "memory_save",
                "memory_forget",
                "memory_inspect",
                "memory_workflow",
            ]
            for enc in ("cl100k_base", "o200k_base"):
                tokens = _measure_tokens(tools, enc)
                assert tokens < 1200, f"fleet worker exceeded 1,200-token budget in {enc}: {tokens}"
        finally:
            reset_request_context(tok)

    def test_fleet_head_agent_is_exactly_6_tools_under_1500_tokens(self, monkeypatch) -> None:
        monkeypatch.setattr(config, "TOOL_PROFILE", "fleet")
        head_ctx = RequestContext(
            principal_id="head-1",
            actor_type="verified_agent",
            role="head_agent",
            auth_method="agent_key",
        )
        tok = set_request_context(head_ctx)
        try:
            tools = get_all_tools()
            names = [t.name for t in tools]
            assert len(names) == 6
            assert names[-1] == "archivist_access"
            for enc in ("cl100k_base", "o200k_base"):
                tokens = _measure_tokens(tools, enc)
                assert tokens < 1500, f"fleet+head exceeded 1,500-token budget in {enc}: {tokens}"
        finally:
            reset_request_context(tok)

    def test_fleet_reduces_tools_and_tokens_by_over_85_percent_vs_ops(self) -> None:
        fleet_tools = get_all_tools("fleet")
        ops_tools = get_all_tools("ops")
        fleet_toks = _measure_tokens(fleet_tools, "o200k_base")
        ops_toks = _measure_tokens(ops_tools, "o200k_base")

        tool_reduction = 1.0 - (len(fleet_tools) / len(ops_tools))
        token_reduction = 1.0 - (fleet_toks / ops_toks)
        assert tool_reduction >= 0.90, f"Expected >=90% tool reduction, got {tool_reduction:.1%}"
        assert token_reduction >= 0.90, f"Expected >=90% token reduction, got {token_reduction:.1%}"

    def test_fleet_tools_have_zero_required_identity_or_namespace_args(self) -> None:
        head_ctx = RequestContext(
            principal_id="head-1",
            actor_type="verified_agent",
            role="head_agent",
            auth_method="agent_key",
        )
        tok = set_request_context(head_ctx)
        try:
            for tool in get_all_tools("fleet"):
                required = set(tool.inputSchema.get("required") or [])
                assert "agent_id" not in required
                assert "caller_agent_id" not in required
                assert "namespace" not in required
                assert len(tool.description or "") <= 240
        finally:
            reset_request_context(tok)

    async def test_legacy_micro_tools_fail_closed_under_fleet_profile(self, monkeypatch) -> None:
        monkeypatch.setattr(config, "TOOL_PROFILE", "fleet")
        for blocked in (
            "archivist_store",
            "archivist_search",
            "archivist_checkpoint_save",
            "archivist_share_propose",
            "archivist_map_list",
        ):
            res = await dispatch_tool(blocked, {})
            data = json.loads(res[0].text)
            assert "error" in data
            assert "not available" in data["error"]
            assert "fleet" in data["error"]
