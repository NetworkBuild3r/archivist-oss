"""Black-box Streamable HTTP ``/mcp`` and REST conformance tests (`SPEC-017`).

Strictly zero ``archivist.*`` imports. Works against either:
  - an ephemeral local Archivist HTTP server spawned on ``127.0.0.1:<port>``, OR
  - any external HTTP server pointed to by ``ARCHIVIST_HTTP_URL`` (e.g., Stage 2 Rust).

Verifies:
- ``GET /health`` unauthenticated 200 healthy
- ``POST /mcp`` Streamable HTTP session (``initialize`` -> ``Mcp-Session-Id`` ->
  ``notifications/initialized`` -> ``tools/list`` 5-tool contract -> ``memory_save`` -> ``memory_context``)
- ``GET /metrics`` Prometheus histogram ``le="+Inf" == _count`` invariant
- ``/admin/*`` & ``/debug/config`` auth scope split (``401`` unauthenticated,
  ``401`` OpenClaw literal placeholder, ``403`` standard MCP key, ``200`` admin key)
"""

from __future__ import annotations

import pytest
from tests.conformance.harness import (
    HttpMcpRestClient,
    TargetConfig,
    assert_prometheus_histogram_invariant,
)

pytestmark = [pytest.mark.conformance]

EXPECTED_CODING_TOOLS = frozenset(
    {
        "memory_context",
        "memory_save",
        "memory_search",
        "memory_forget",
        "memory_inspect",
    }
)


def test_http_health_endpoint_unauthenticated(
    http_conformance_target: tuple[HttpMcpRestClient, TargetConfig],
) -> None:
    client, _cfg = http_conformance_target
    status, payload = client.get_health()
    assert status == 200, f"GET /health failed: {status} {payload}"
    assert payload.get("status") == "healthy"
    assert payload.get("service") == "archivist"


def test_http_auth_scope_split_and_openclaw_placeholder_rejected(
    http_conformance_target: tuple[HttpMcpRestClient, TargetConfig],
) -> None:
    client, cfg = http_conformance_target

    # 1. Unauthenticated /debug/config -> 401
    st_unauth, _, _ = client.raw_request("GET", "/debug/config", api_key="")
    assert st_unauth == 401, f"Expected 401 unauthenticated /debug/config, got {st_unauth}"

    # 2. Literal un-interpolated OpenClaw placeholder -> 401 (never bypassed)
    st_placeholder, _, _ = client.raw_request(
        "GET",
        "/debug/config",
        api_key="",
        headers={"Authorization": "Bearer ${ARCHIVIST_API_KEY}"},
    )
    assert st_placeholder == 401, f"OpenClaw placeholder bypass! status={st_placeholder}"

    # 3. Standard MCP key on /admin/backups & /debug/config -> 403 Forbidden (scope split!)
    for admin_path in ("/debug/config", "/admin/backups"):
        st_std, _, _ = client.raw_request("GET", admin_path, api_key=cfg.http_api_key)
        assert st_std == 403, f"Expected 403 for MCP key on {admin_path}, got {st_std}"

    # 4. Admin key on /debug/config & /admin/backups -> 200 OK (and zero secret leaks)
    st_admin, _, body_admin = client.raw_request(
        "GET", "/debug/config", api_key=cfg.http_admin_api_key
    )
    assert st_admin == 200, f"Expected 200 for admin key on /debug/config, got {st_admin}"
    assert cfg.http_api_key not in body_admin
    assert cfg.http_admin_api_key not in body_admin

    st_backups, _, _ = client.raw_request("GET", "/admin/backups", api_key=cfg.http_admin_api_key)
    assert st_backups == 200, f"Expected 200 for admin key on /admin/backups, got {st_backups}"

    # 5. Unauthenticated /mcp -> 401
    st_mcp_unauth, _, _ = client.mcp_post(
        {"jsonrpc": "2.0", "id": 99, "method": "tools/list", "params": {}},
        api_key="",
        session_id="",
    )
    assert st_mcp_unauth == 401, f"Expected 401 on unauthenticated /mcp, got {st_mcp_unauth}"


def test_http_streamable_mcp_roundtrip_and_metrics_histogram_invariant(
    http_conformance_target: tuple[HttpMcpRestClient, TargetConfig],
) -> None:
    client, _cfg = http_conformance_target

    init_result = client.mcp_initialize()
    assert "serverInfo" in init_result

    tools = client.mcp_list_tools()
    tool_names = {t["name"] for t in tools}
    assert tool_names == EXPECTED_CODING_TOOLS, f"Unexpected HTTP MCP tools: {sorted(tool_names)}"

    scope = "repo:github.com/archivist/http-conformance"
    canary = "HTTP_STREAMABLE_ROUNDTRIP_TOKEN_614"
    saved = client.mcp_call_tool_json(
        "memory_save",
        {"content": f"HTTP transport verified with {canary}.", "kind": "fact", "scope": scope},
    )
    assert saved.get("memory_id")

    ctx = client.mcp_call_tool_json(
        "memory_context",
        {"query": canary, "scope": scope, "max_tokens": 2000},
    )
    assert canary in ctx.get("context", ""), f"Saved token missing over HTTP MCP: {ctx}"

    # /metrics must satisfy Prometheus histogram le="+Inf" == _count invariant after MCP calls
    st_metrics, metrics_text = client.get_metrics(api_key="")
    assert st_metrics == 200, f"GET /metrics returned {st_metrics}"
    n_hist = assert_prometheus_histogram_invariant(metrics_text)
    assert n_hist >= 1
