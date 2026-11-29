"""Unit tests for remote MCP Streamable HTTP LongMemEval benchmark support."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from benchmarks.academic.longmemeval.dual_pareto import (
    _build_parser,
    generate_synthetic_longmemeval_s,
    render_dual_pareto_markdown,
    run_dual_pareto,
)
from benchmarks.academic.longmemeval.endpoints import EvalEndpointConfig
from benchmarks.academic.longmemeval.remote_client import (
    MCP_PROTOCOL_VERSION,
    McpAuthError,
    McpProtocolError,
    RemoteArchivistClient,
    RemoteArchivistConfig,
    format_remote_retrieval,
    normalize_archivist_url,
    parse_mcp_response_body,
    parse_outbox_metrics,
)
from benchmarks.stats import wilson_ci

pytestmark = [pytest.mark.unit]


def _make_mock_archivist_server(
    *,
    expected_api_key: str = "archivist-secret-key-999",
    use_sse: bool = False,
    metrics_sequence: list[tuple[float, float]] | None = None,
    metrics_status: int = 200,
    expire_session_on_call: int | None = None,
    fail_delete_ids: set[str] | None = None,
    transient_503_before_ok: int = 0,
) -> tuple[httpx.MockTransport, dict[str, Any]]:
    """Build an in-memory mock Archivist Streamable HTTP server for deterministic tests."""
    lock = threading.Lock()
    state: dict[str, Any] = {
        "sessions": {},
        "session_counter": 0,
        "memories": {},  # memory_id -> dict
        "mem_counter": 0,
        "deleted_calls": [],
        "store_calls": [],
        "retrieve_calls": [],
        "health_headers": [],
        "metrics_headers": [],
        "mcp_headers": [],
        "metrics_polls": 0,
        "tool_call_count": 0,
        "transient_503_left": transient_503_before_ok,
        "expired_once": False,
        "deleted_sessions": [],
    }

    def _sse_body(payload: dict[str, Any]) -> str:
        # Include an SSE comment + notification frame before the matching JSON-RPC result
        notif = json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}})
        data = json.dumps(payload)
        return f": keepalive\n\nevent: message\ndata: {notif}\n\nevent: message\ndata: {data}\n\n"

    def _rpc_response(
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        hdrs = dict(headers or {})
        if use_sse:
            hdrs["Content-Type"] = "text/event-stream"
            return httpx.Response(200, text=_sse_body(payload), headers=hdrs)
        hdrs["Content-Type"] = "application/json"
        return httpx.Response(200, json=payload, headers=hdrs)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        auth = request.headers.get("authorization", "")

        if path == "/health":
            with lock:
                state["health_headers"].append(dict(request.headers))
            return httpx.Response(
                200,
                json={
                    "status": "healthy",
                    "service": "archivist",
                    "version": "3.0.0-test",
                    "subsystems": {
                        "postgres": {"healthy": True, "detail": "ok"},
                        "qdrant": {"healthy": True, "detail": "ok"},
                        "embeddings": {"healthy": True, "detail": "bge-m3"},
                    },
                    "timestamp": "2026-11-28T00:00:00+00:00",
                },
            )

        if path == "/metrics":
            with lock:
                state["metrics_headers"].append(dict(request.headers))
                poll_idx = state["metrics_polls"]
                state["metrics_polls"] += 1
            if expected_api_key and auth != f"Bearer {expected_api_key}":
                return httpx.Response(401, json={"error": "unauthorized"})
            if metrics_status != 200:
                return httpx.Response(metrics_status, text="metrics unavailable")
            seq = metrics_sequence or [(0.0, 0.0)]
            pending, lag = seq[min(poll_idx, len(seq) - 1)]
            body = (
                "# TYPE archivist_outbox_pending gauge\n"
                f"archivist_outbox_pending {pending}\n"
                "# TYPE archivist_outbox_lag_seconds gauge\n"
                f"archivist_outbox_lag_seconds {lag}\n"
            )
            return httpx.Response(200, text=body, headers={"Content-Type": "text/plain"})

        if path == "/mcp":
            with lock:
                state["mcp_headers"].append(dict(request.headers))
            if expected_api_key and auth != f"Bearer {expected_api_key}":
                return httpx.Response(
                    401,
                    json={"error": "unauthorized"},
                    headers={
                        "WWW-Authenticate": 'Bearer resource_metadata="https://example/.well-known"'
                    },
                )

            if request.method == "DELETE":
                sid = request.headers.get("mcp-session-id", "")
                with lock:
                    state["sessions"].pop(sid, None)
                    state["deleted_sessions"].append(sid)
                return httpx.Response(204)

            body = json.loads(request.content.decode("utf-8"))
            method = body.get("method")
            req_id = body.get("id")

            if method == "initialize":
                assert body["params"]["protocolVersion"] == MCP_PROTOCOL_VERSION
                with lock:
                    state["session_counter"] += 1
                    sid = f"sess-{state['session_counter']:04d}"
                    state["sessions"][sid] = {"initialized": False}
                return _rpc_response(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": MCP_PROTOCOL_VERSION,
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "archivist", "version": "3.0.0-test"},
                        },
                    },
                    headers={"Mcp-Session-Id": sid},
                )

            sid = request.headers.get("mcp-session-id", "")
            with lock:
                valid_session = sid in state["sessions"]
            if not valid_session:
                return httpx.Response(404, json={"error": "unknown session"})

            if method == "notifications/initialized":
                with lock:
                    state["sessions"][sid]["initialized"] = True
                return httpx.Response(202)

            if method == "tools/call":
                with lock:
                    if state["transient_503_left"] > 0:
                        state["transient_503_left"] -= 1
                        return httpx.Response(503, headers={"Retry-After": "0.01"}, text="busy")
                    state["tool_call_count"] += 1
                    call_num = state["tool_call_count"]
                    if (
                        expire_session_on_call is not None
                        and call_num == expire_session_on_call
                        and not state["expired_once"]
                    ):
                        state["expired_once"] = True
                        state["sessions"].pop(sid, None)
                        return httpx.Response(404, json={"error": "session expired"})

                params = body["params"]
                tname = params["name"]
                targs = params["arguments"]

                if tname == "archivist_store":
                    with lock:
                        state["mem_counter"] += 1
                        mid = f"mem-{state['mem_counter']:05d}"
                        rec = {
                            "memory_id": mid,
                            "text": targs["text"],
                            "agent_id": targs["agent_id"],
                            "namespace": targs.get("namespace", ""),
                            "source_trace": targs.get("source_trace", {}),
                        }
                        state["memories"][mid] = rec
                        state["store_calls"].append(dict(targs))
                    tool_out = {
                        "stored": True,
                        "memory_id": mid,
                        "namespace": targs.get("namespace", ""),
                        "duration_ms": 4,
                        "embed_deferred": False,
                    }
                    return _rpc_response(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [{"type": "text", "text": json.dumps(tool_out)}],
                                "isError": False,
                            },
                        }
                    )

                if tname in ("archivist_get_context", "archivist_search"):
                    ns = targs.get("namespace", "")
                    with lock:
                        state["retrieve_calls"].append({"tool": tname, "args": dict(targs)})
                        matching = [m for m in state["memories"].values() if m["namespace"] == ns]
                    # Score higher if memory mentions "Confirmed final codename"
                    ranked = sorted(
                        matching,
                        key=lambda m: 1.0 if "Confirmed final codename" in m["text"] else 0.5,
                        reverse=True,
                    )
                    mems = [
                        {
                            "id": m["memory_id"],
                            "text": m["text"],
                            "score": 0.92 if "Confirmed final codename" in m["text"] else 0.68,
                            "provenance": {"namespace": ns, "agent_id": m["agent_id"]},
                        }
                        for m in ranked
                    ]
                    if tname == "archivist_get_context":
                        tool_out = {
                            "agent_id": targs["agent_id"],
                            "task_description": targs["task_description"],
                            "mode": targs.get("mode", "normal"),
                            "answer": "",
                            "memories": mems,
                            "sources": [
                                {
                                    "memory_id": m["id"],
                                    "text": m["text"],
                                    "score": m["score"],
                                    "tier": "l2",
                                    "file_path": f"explicit/{targs['agent_id']}",
                                    "date": "2024-06-01",
                                    "agent_id": targs["agent_id"],
                                }
                                for m in mems
                            ],
                            "graph_facts": ["Milestone codename confirmed in session notes."],
                            "tips": [],
                            "provenance": [m["id"] for m in mems],
                        }
                    else:
                        tool_out = {
                            "answer": "",
                            "memories": mems,
                            "sources": [
                                {
                                    "id": m["id"],
                                    "text": m["text"],
                                    "score": m["score"],
                                    "file_path": f"explicit/{targs['agent_id']}",
                                    "date": "2024-06-01",
                                    "agent_id": targs["agent_id"],
                                }
                                for m in mems
                            ],
                        }
                    return _rpc_response(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [{"type": "text", "text": json.dumps(tool_out)}],
                                "isError": False,
                            },
                        }
                    )

                if tname == "archivist_delete":
                    mid = targs["memory_id"]
                    with lock:
                        state["deleted_calls"].append(dict(targs))
                        if fail_delete_ids and mid in fail_delete_ids:
                            return _rpc_response(
                                {
                                    "jsonrpc": "2.0",
                                    "id": req_id,
                                    "result": {
                                        "content": [
                                            {
                                                "type": "text",
                                                "text": json.dumps(
                                                    {"error": "simulated delete failure"}
                                                ),
                                            }
                                        ],
                                        "isError": True,
                                    },
                                }
                            )
                        state["memories"].pop(mid, None)
                    return _rpc_response(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [
                                    {
                                        "type": "text",
                                        "text": json.dumps(
                                            {
                                                "forgotten": True,
                                                "deleted": True,
                                                "memory_id": mid,
                                                "namespace": targs.get("namespace", ""),
                                            }
                                        ),
                                    }
                                ],
                                "isError": False,
                            },
                        }
                    )

                return _rpc_response(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unknown tool: {tname}"},
                    }
                )

        return httpx.Response(404, text="not found")

    return httpx.MockTransport(handler), state


def test_url_normalization_config_isolation_and_wilson_ci(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert normalize_archivist_url("http://127.0.0.1:3100/") == "http://127.0.0.1:3100"
    assert (
        normalize_archivist_url("https://user:pass@mcp-archivist.example.com/mcp?foo=1#frag")
        == "https://mcp-archivist.example.com"
    )
    with pytest.raises(ValueError, match="Unsupported Archivist URL scheme"):
        normalize_archivist_url("ftp://127.0.0.1:3100")

    # Strict credential isolation: OPENAI_API_KEY must NEVER be picked up by RemoteArchivistConfig,
    # and ARCHIVIST_API_KEY must NEVER be picked up by EvalEndpointConfig.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-OPENAI-SECRET-NEVER-TO-ARCHIVIST")
    monkeypatch.delenv("ARCHIVIST_API_KEY", raising=False)
    rcfg_no_key = RemoteArchivistConfig.resolve(archivist_url="http://127.0.0.1:3100")
    assert rcfg_no_key.api_key == ""

    monkeypatch.setenv("ARCHIVIST_API_KEY", "arch-SECRET-NEVER-TO-LLM")
    rcfg = RemoteArchivistConfig.resolve(archivist_url="http://127.0.0.1:3100/mcp")
    assert rcfg.api_key == "arch-SECRET-NEVER-TO-LLM"
    assert "arch-SECRET-NEVER-TO-LLM" not in repr(rcfg)
    prov_json = json.dumps(rcfg.to_provenance_dict())
    assert "arch-SECRET-NEVER-TO-LLM" not in prov_json
    assert rcfg.mcp_url == "http://127.0.0.1:3100/mcp"
    assert rcfg.health_url == "http://127.0.0.1:3100/health"
    assert rcfg.metrics_url == "http://127.0.0.1:3100/metrics"

    ep_local = EvalEndpointConfig.resolve(
        base_url="http://127.0.0.1:11434/v1",
        model="Qwen/Qwen3.6-35B-A3B",
        judge_model="Qwen/Qwen3.6-35B-A3B",
    )
    assert ep_local.api_key == "local"
    assert ep_local.judge_api_key == "local"
    assert "arch-SECRET" not in ep_local.api_key
    assert "sk-OPENAI" not in ep_local.api_key

    # Wilson 95% CI sanity
    lo, hi = wilson_ci(8, 10)
    assert 0.45 < lo < 0.80 < hi < 0.99
    assert wilson_ci(0, 0) == (0.0, 0.0)


def test_mcp_streamable_http_json_and_sse_framing_401_and_session_reinit() -> None:
    # 1. SSE parsing unit checks (multi-line data, notifications before result, errors)
    sse_raw = (
        ": ping\n\n"
        'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/log","params":{}}\n\n'
        'event: message\ndata: {"jsonrpc":"2.0",\n'
        'data: "id": 7, "result": {"ok": true}}\n\n'
        "data: [DONE]\n\n"
    )
    res = parse_mcp_response_body(
        content_type="text/event-stream; charset=utf-8",
        body_text=sse_raw,
        expected_id=7,
    )
    assert res == {"ok": True}

    with pytest.raises(McpProtocolError, match="JSON-RPC error"):
        parse_mcp_response_body(
            content_type="application/json",
            body_text=json.dumps(
                {"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "boom"}}
            ),
            expected_id=1,
        )

    # 2. Full handshake + SSE framing + 503 retry + session expiry re-init
    transport, state = _make_mock_archivist_server(
        expected_api_key="my-live-key",
        use_sse=True,
        expire_session_on_call=2,
        transient_503_before_ok=1,
    )
    cfg = RemoteArchivistConfig.resolve(
        archivist_url="http://127.0.0.1:3100",
        archivist_api_key="my-live-key",
        retry_base_delay_s=0.01,
    )

    async def _exercise() -> tuple[str, str]:
        async with RemoteArchivistClient(cfg, transport=transport) as client:
            health = await client.check_health()
            assert health["version"] == "3.0.0-test"
            # /health MUST be unauthenticated (never receives Authorization header)
            assert "authorization" not in state["health_headers"][0]

            async with client.session() as sess:
                first_sid = sess.session_id
                assert first_sid == "sess-0001"
                out1 = await sess.store(
                    text="first memory", agent_id="longmemeval-bench", namespace="lme-test-q0000"
                )
                assert out1["stored"] is True
                # Call 2 triggers 404 session expiry -> transparent re-init to sess-0002!
                out2 = await sess.store(
                    text="second memory", agent_id="longmemeval-bench", namespace="lme-test-q0000"
                )
                assert out2["stored"] is True
                second_sid = sess.session_id
                assert second_sid == "sess-0002"
                return first_sid, second_sid

    s1, s2 = asyncio.run(_exercise())
    assert s1 != s2
    assert "sess-0002" in state["deleted_sessions"]

    # 3. 401 auth error must fail fast (no retry) and never leak key in message
    bad_cfg = RemoteArchivistConfig.resolve(
        archivist_url="http://127.0.0.1:3100",
        archivist_api_key="wrong-key-secret-value",
        max_retries=3,
    )
    calls_before = len(state["mcp_headers"])

    async def _bad_auth() -> None:
        async with RemoteArchivistClient(bad_cfg, transport=transport) as client:
            async with client.session():
                pass

    with pytest.raises(McpAuthError) as exc_info:
        asyncio.run(_bad_auth())
    assert "401" in str(exc_info.value)
    assert "wrong-key-secret-value" not in str(exc_info.value)
    assert len(state["mcp_headers"]) == calls_before + 1  # zero retries on 401


def test_outbox_drain_polling_and_fallback() -> None:
    snap = parse_outbox_metrics(
        "# TYPE archivist_outbox_pending gauge\n"
        "archivist_outbox_pending 3\n"
        "archivist_outbox_lag_seconds 1.25\n"
    )
    assert snap.is_known is True
    assert snap.is_drained is False
    assert snap.pending == pytest.approx(3.0)
    assert snap.lag_seconds == pytest.approx(1.25)

    # Polls /metrics with Bearer token until pending == 0 and lag == 0
    transport, state = _make_mock_archivist_server(
        expected_api_key="metrics-secret",
        metrics_sequence=[(4.0, 1.5), (1.0, 0.3), (0.0, 0.0)],
    )
    cfg = RemoteArchivistConfig.resolve(
        archivist_url="http://127.0.0.1:3100",
        archivist_api_key="metrics-secret",
        outbox_wait_seconds=0.0,
        outbox_poll_timeout=5.0,
        outbox_poll_interval=0.02,
    )

    async def _poll() -> dict[str, Any]:
        async with RemoteArchivistClient(cfg, transport=transport) as client:
            return await client.wait_for_outbox_drain()

    drain = asyncio.run(_poll())
    assert drain["metrics_available"] is True
    assert drain["drained"] is True
    assert drain["polls"] == 3
    assert drain["last_pending"] == pytest.approx(0.0)
    assert state["metrics_headers"][0]["authorization"] == "Bearer metrics-secret"

    # Fallback sleep when /metrics returns 404 (no spin for full timeout)
    t_404, _ = _make_mock_archivist_server(expected_api_key="metrics-secret", metrics_status=404)
    cfg_fb = RemoteArchivistConfig.resolve(
        archivist_url="http://127.0.0.1:3100",
        archivist_api_key="metrics-secret",
        outbox_wait_seconds=0.03,
        outbox_poll_timeout=5.0,
    )

    async def _poll_fb() -> dict[str, Any]:
        async with RemoteArchivistClient(cfg_fb, transport=t_404) as client:
            return await client.wait_for_outbox_drain()

    fb = asyncio.run(_poll_fb())
    assert fb["metrics_available"] is False
    assert fb["polls"] == 1
    assert fb["wait_ms"] >= 25.0


def test_format_remote_retrieval_enforces_token_budget_and_session_mapping() -> None:
    raw = {
        "answer": "",
        "memories": [
            {"id": "m1", "text": "alpha " * 300, "score": 0.91, "provenance": {}},
            {"id": "m2", "text": "beta " * 300, "score": 0.85, "provenance": {}},
        ],
        "graph_facts": ["Entity X uses PostgreSQL 17."],
    }
    ctx, srcs, tok = format_remote_retrieval(
        raw,
        max_tokens=120,
        memory_id_to_session_id={"m1": "sess_ev_1", "m2": "sess_bg_2"},
    )
    assert tok <= 125
    assert "alpha" in ctx
    assert srcs[0]["session_id"] == "sess_ev_1"
    assert srcs[1]["session_id"] == "sess_bg_2"


def test_guaranteed_finally_cleanup_on_exception_and_failure_reporting(tmp_path: Path) -> None:
    items = generate_synthetic_longmemeval_s(2)
    data_file = tmp_path / "mini.json"
    data_file.write_text(json.dumps(items), encoding="utf-8")

    # 1. Answer LLM raises mid-question -> finally: MUST still delete every stored memory_id!
    remote_transport, rstate = _make_mock_archivist_server(expected_api_key="k-clean")

    def failing_llm(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="llm exploded")

    rcfg = RemoteArchivistConfig.resolve(
        archivist_url="http://127.0.0.1:3100",
        archivist_api_key="k-clean",
        outbox_wait_seconds=0.0,
        outbox_poll_timeout=1.0,
    )
    ep_cfg = EvalEndpointConfig.resolve(
        base_url="http://127.0.0.1:11434/v1",
        model="Qwen/Qwen3.6-35B-A3B",
        judge_model="Qwen/Qwen3.6-35B-A3B",
        max_retries=1,
        concurrency=1,
    )

    with pytest.raises(RuntimeError, match="failed after 1 attempts"):
        asyncio.run(
            run_dual_pareto(
                data_file=str(data_file),
                limit=1,
                remote_config=rcfg,
                endpoint_config=ep_cfg,
                transport=httpx.MockTransport(failing_llm),
                remote_transport=remote_transport,
                cache_dir=None,
            )
        )
    assert len(rstate["store_calls"]) == 2
    assert len(rstate["deleted_calls"]) == 2
    assert rstate["memories"] == {}
    for dc in rstate["deleted_calls"]:
        assert dc["mode"] == "delete"
        assert dc["reason"] == "longmemeval benchmark cleanup"
        assert dc["agent_id"] == "longmemeval-bench"
        assert dc["namespace"].startswith("lme-bench-")

    # 2. Cleanup failure is never silently swallowed -> reported in cleanup_failures!
    fail_transport, fstate = _make_mock_archivist_server(
        expected_api_key="k-clean",
        fail_delete_ids={"mem-00001"},
    )
    rep = asyncio.run(
        run_dual_pareto(
            data_file=str(data_file),
            limit=1,
            dry_run=True,
            remote_config=rcfg,
            endpoint_config=ep_cfg,
            remote_transport=fail_transport,
            cache_dir=None,
        )
    )
    assert rep["cleanup"]["stored_count"] == 2
    assert rep["cleanup"]["deleted_count"] == 1
    assert rep["cleanup"]["cleanup_failures"] == 1
    assert len(fstate["deleted_calls"]) == 2  # attempted both deletes
    md = render_dual_pareto_markdown(rep)
    assert "failures=`1`" in md


def test_remote_mcp_lightweight_no_onnx_credential_isolation_and_2run_cache_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify:
    - Default operating point is remote_mcp when --archivist-url is provided
    - LocalOnnxRuntime is NEVER instantiated for remote-only runs
    - ARCHIVIST_API_KEY never leaks to LLM endpoint or JSON/MD/cache/checkpoint outputs
    - Run 2 makes 0 LLM HTTP calls (100% cache reuse)
    """
    from archivist.features.local_onnx import LocalOnnxRuntime

    onnx_inits = {"count": 0}
    orig_init = LocalOnnxRuntime.__init__

    def _guard_onnx(self: Any, *args: Any, **kwargs: Any) -> None:
        onnx_inits["count"] += 1
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(LocalOnnxRuntime, "__init__", _guard_onnx)

    items = generate_synthetic_longmemeval_s(3)
    data_file = tmp_path / "lme3.json"
    data_file.write_text(json.dumps(items), encoding="utf-8")

    archivist_secret = "ARCHIVIST-TOP-SECRET-TOKEN-XYZ"
    openai_secret = "sk-OPENAI-SECRET-ABC"
    monkeypatch.setenv("ARCHIVIST_API_KEY", archivist_secret)
    monkeypatch.setenv("OPENAI_API_KEY", openai_secret)

    llm_calls: list[dict[str, Any]] = []

    def llm_handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("authorization", "")
        assert archivist_secret not in auth, "ARCHIVIST_API_KEY leaked to LLM endpoint!"
        assert openai_secret not in auth, "OPENAI_API_KEY leaked to local LLM endpoint!"
        assert auth == "Bearer local"
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        llm_calls.append({"len": len(user_msg)})
        if "answer yes or no" in user_msg.lower():
            reply = "yes"
        else:
            reply = "emerald-falcon-0001"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": reply}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 8},
            },
        )

    remote_transport, rstate = _make_mock_archivist_server(
        expected_api_key=archivist_secret,
        use_sse=True,
    )
    rcfg = RemoteArchivistConfig.resolve(
        archivist_url="http://127.0.0.1:3100",
        outbox_wait_seconds=0.0,
        outbox_poll_timeout=1.0,
    )
    ep_cfg = EvalEndpointConfig.resolve(
        base_url="http://127.0.0.1:11434/v1",
        model="Qwen/Qwen3.6-35B-A3B",
        judge_model="Qwen/Qwen3.6-35B-A3B",
        concurrency=2,
    )
    cache_dir = tmp_path / "cache"
    ckpt1 = tmp_path / "ckpt1"

    rep1 = asyncio.run(
        run_dual_pareto(
            data_file=str(data_file),
            operating_points=None,  # MUST default to ("remote_mcp",)
            max_tokens_sweep=(4000,),
            remote_config=rcfg,
            endpoint_config=ep_cfg,
            cache_dir=cache_dir,
            checkpoint_dir=ckpt1,
            transport=httpx.MockTransport(llm_handler),
            remote_transport=remote_transport,
            run_id="run01",
        )
    )

    assert onnx_inits["count"] == 0, "LocalOnnxRuntime must NOT be instantiated for remote_mcp!"
    assert [p["operating_point"] for p in rep1["operating_points"]] == ["remote_mcp"]
    assert rep1["cleanup"] == {
        "stored_count": 6,
        "deleted_count": 6,
        "cleanup_failures": 0,
        "keep_namespaces": False,
    }
    assert rstate["memories"] == {}
    # Distinct per-question scratch namespaces
    stored_namespaces = {c["namespace"] for c in rstate["store_calls"]}
    assert stored_namespaces == {
        "lme-bench-run01-q0000",
        "lme-bench-run01-q0001",
        "lme-bench-run01-q0002",
    }
    pt = rep1["operating_points"][0]
    assert "store_p50_ms" in pt and "store_p95_ms" in pt
    assert "outbox_wait_p50_ms" in pt and "p50_ms" in pt and "p95_ms" in pt
    assert pt["overall_accuracy_wilson_ci95"] is not None
    assert rep1["provenance"]["remote_archivist"]["health"]["version"] == "3.0.0-test"

    # Verify zero secret leakage across JSON, Markdown, checkpoints, and cache files!
    report_json = json.dumps(rep1)
    report_md = render_dual_pareto_markdown(rep1)
    for blob in (report_json, report_md):
        assert archivist_secret not in blob
        assert openai_secret not in blob
    for fpath in list(ckpt1.rglob("*")) + list(cache_dir.rglob("*")):
        if fpath.is_file():
            content = fpath.read_text(encoding="utf-8")
            assert archivist_secret not in content
            assert openai_secret not in content

    # Run 2 (fresh checkpoint dir, same cache dir): MUST make 0 LLM HTTP calls!
    run1_llm_calls = len(llm_calls)
    assert run1_llm_calls == 6  # 3 questions * (answer + judge)
    rep2 = asyncio.run(
        run_dual_pareto(
            data_file=str(data_file),
            operating_points=None,
            max_tokens_sweep=(4000,),
            remote_config=rcfg,
            endpoint_config=ep_cfg,
            cache_dir=cache_dir,
            checkpoint_dir=tmp_path / "ckpt2",
            transport=httpx.MockTransport(llm_handler),
            remote_transport=remote_transport,
            run_id="run02",
        )
    )
    assert len(llm_calls) == run1_llm_calls
    assert rep2["cache"]["misses"] == 0
    assert rep2["cache"]["hits"] == 6
    assert rstate["memories"] == {}


def test_side_by_side_remote_mcp_and_zero_llm_single_store_and_search_mode(
    tmp_path: Path,
) -> None:
    items = generate_synthetic_longmemeval_s(2)
    data_file = tmp_path / "sbs.json"
    data_file.write_text(json.dumps(items), encoding="utf-8")

    remote_transport, rstate = _make_mock_archivist_server(expected_api_key="sbs-key")
    rcfg = RemoteArchivistConfig.resolve(
        archivist_url="http://127.0.0.1:3100",
        archivist_api_key="sbs-key",
        retrieval_tool="search",
        min_score=0.35,
        outbox_wait_seconds=0.0,
        outbox_poll_timeout=1.0,
    )
    ep_cfg = EvalEndpointConfig.resolve(
        base_url="http://127.0.0.1:11434/v1",
        model="Qwen/Qwen3.6-35B-A3B",
        judge_model="Qwen/Qwen3.6-35B-A3B",
        concurrency=2,
    )

    rep = asyncio.run(
        run_dual_pareto(
            data_file=str(data_file),
            operating_points=("remote_mcp", "zero_llm_single_store"),
            max_tokens_sweep=(4000,),
            dry_run=True,
            offline_embed=True,
            remote_config=rcfg,
            endpoint_config=ep_cfg,
            remote_transport=remote_transport,
            cache_dir=None,
        )
    )
    op_names = [p["operating_point"] for p in rep["operating_points"]]
    assert op_names == ["remote_mcp", "zero_llm_single_store"]
    assert "remote_mcp_vs_zero_llm" in rep["paired_tests"]
    assert all(c["tool"] == "archivist_search" for c in rstate["retrieve_calls"])
    assert all(c["args"]["min_score"] == pytest.approx(0.35) for c in rstate["retrieve_calls"])
    assert all(c["args"]["refine"] is False for c in rstate["retrieve_calls"])
    assert rstate["memories"] == {}

    # CLI parser accepts all remote flags cleanly
    parser = _build_parser()
    parsed = parser.parse_args(
        [
            "--archivist-url",
            "http://127.0.0.1:3100",
            "--remote-retrieval-tool",
            "search",
            "--remote-min-score",
            "0.4",
            "--outbox-wait-seconds",
            "1.5",
            "--outbox-poll-timeout",
            "10",
            "--namespace-prefix",
            "lme-custom",
            "--archivist-agent-id",
            "bench-agent",
            "--keep-namespaces",
        ]
    )
    assert parsed.archivist_url == "http://127.0.0.1:3100"
    assert parsed.remote_retrieval_tool == "search"
    assert parsed.remote_min_score == pytest.approx(0.4)
    assert parsed.keep_namespaces is True


def test_remote_mcp_edge_cases_keep_namespaces_outbox_timeout_and_validation(
    tmp_path: Path,
) -> None:
    # Config & stats validation
    with pytest.raises(ValueError, match="must not be empty"):
        normalize_archivist_url("")
    with pytest.raises(ValueError, match="missing host"):
        normalize_archivist_url("http://")
    with pytest.raises(ValueError, match="Invalid --remote-retrieval-tool"):
        RemoteArchivistConfig.resolve(
            archivist_url="http://127.0.0.1:3100",
            retrieval_tool="invalid_tool",
        )
    with pytest.raises(ValueError, match="--remote-min-score"):
        RemoteArchivistConfig.resolve(
            archivist_url="http://127.0.0.1:3100",
            min_score=1.5,
        )
    with pytest.raises(ValueError, match="n must be >= 0"):
        wilson_ci(0, -1)
    with pytest.raises(ValueError, match="successes must be in"):
        wilson_ci(5, 3)

    # Error when remote_mcp requested without remote_config
    with pytest.raises(ValueError, match="--archivist-url"):
        asyncio.run(
            run_dual_pareto(
                data_file=None,
                operating_points=("remote_mcp",),
                dry_run=True,
            )
        )

    # Outbox poll timeout when pending stays > 0 (must warn, not crash)
    t_stuck, _ = _make_mock_archivist_server(
        expected_api_key="k",
        metrics_sequence=[(5.0, 9.0)],
    )
    cfg_stuck = RemoteArchivistConfig.resolve(
        archivist_url="http://127.0.0.1:3100",
        archivist_api_key="k",
        outbox_wait_seconds=0.0,
        outbox_poll_timeout=0.08,
        outbox_poll_interval=0.02,
    )

    async def _poll_timeout() -> dict[str, Any]:
        async with RemoteArchivistClient(cfg_stuck, transport=t_stuck) as client:
            return await client.wait_for_outbox_drain()

    tout = asyncio.run(_poll_timeout())
    assert tout["metrics_available"] is True
    assert tout["drained"] is False
    assert tout["last_pending"] == pytest.approx(5.0)

    # --keep-namespaces opt-out preserves memories and records keep_namespaces=True
    items = generate_synthetic_longmemeval_s(4)
    data_file = tmp_path / "keep.json"
    data_file.write_text(json.dumps(items), encoding="utf-8")

    t_keep, kstate = _make_mock_archivist_server(expected_api_key="k-keep")
    cfg_keep = RemoteArchivistConfig.resolve(
        archivist_url="http://127.0.0.1:3100",
        archivist_api_key="k-keep",
        outbox_wait_seconds=0.0,
        outbox_poll_timeout=1.0,
        keep_namespaces=True,
    )
    ep_cfg = EvalEndpointConfig.resolve(
        base_url="http://127.0.0.1:11434/v1",
        model="Qwen/Qwen3.6-35B-A3B",
        judge_model="Qwen/Qwen3.6-35B-A3B",
        concurrency=4,
    )
    rep = asyncio.run(
        run_dual_pareto(
            data_file=str(data_file),
            max_tokens_sweep=(2000, 4000),
            dry_run=True,
            remote_config=cfg_keep,
            endpoint_config=ep_cfg,
            remote_transport=t_keep,
            cache_dir=None,
            run_id="keep1",
        )
    )
    assert rep["cleanup"]["keep_namespaces"] is True
    assert rep["cleanup"]["deleted_count"] == 0
    assert rep["cleanup"]["stored_count"] == 16  # 4 questions * 2 sessions * 2 budgets
    assert len(kstate["memories"]) == 16
    assert len(kstate["deleted_calls"]) == 0
    # Each budget used distinct namespaces (zero collision across --max-tokens-sweep)
    namespaces = {c["namespace"] for c in kstate["store_calls"]}
    assert len(namespaces) == 8


def test_remote_client_transport_retries_and_protocol_error_edges() -> None:
    # Empty body & bad JSON framing
    with pytest.raises(McpProtocolError, match="Empty response"):
        parse_mcp_response_body(content_type="application/json", body_text="   ")
    with pytest.raises(McpProtocolError, match="Invalid JSON"):
        parse_mcp_response_body(content_type="application/json", body_text="{bad")
    with pytest.raises(McpProtocolError, match="no JSON-RPC frames"):
        parse_mcp_response_body(content_type="text/event-stream", body_text=": comment\n\n")
    with pytest.raises(McpProtocolError, match="Invalid JSON in MCP SSE"):
        parse_mcp_response_body(content_type="text/event-stream", body_text="data: {bad\n\n")

    # Transport error retry -> succeeds on attempt 2; health retry on 503 -> succeeds
    state = {"health_n": 0, "post_n": 0}

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            state["health_n"] += 1
            if state["health_n"] == 1:
                return httpx.Response(503, text="starting")
            return httpx.Response(200, json={"status": "healthy", "version": "3.0.1"})
        if request.url.path == "/mcp":
            state["post_n"] += 1
            if state["post_n"] == 1:
                raise httpx.ConnectError("transient tcp reset")
            body = json.loads(request.content.decode("utf-8"))
            if body.get("method") == "initialize":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "result": {"serverInfo": {"name": "archivist"}},
                    },
                    headers={"Mcp-Session-Id": "flaky-sess-1"},
                )
            if body.get("method") == "notifications/initialized":
                return httpx.Response(202)
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body.get("id"), "result": {}})
        return httpx.Response(404)

    cfg = RemoteArchivistConfig.resolve(
        archivist_url="http://127.0.0.1:3100",
        max_retries=3,
        retry_base_delay_s=0.01,
    )

    async def _run() -> dict[str, Any]:
        async with RemoteArchivistClient(cfg, transport=httpx.MockTransport(flaky_handler)) as c:
            h = await c.check_health()
            async with c.session() as s:
                assert s.session_id == "flaky-sess-1"
            return h

    health = asyncio.run(_run())
    assert health["version"] == "3.0.1"
    assert state["health_n"] == 2
    assert state["post_n"] >= 3
