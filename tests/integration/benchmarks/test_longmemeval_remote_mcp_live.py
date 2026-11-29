"""Live loopback integration test: remote MCP benchmark against real Archivist ASGI app.

Exercises the REAL ``archivist.app.main.app`` (Starlette + ``ArchivistAuthMiddleware`` +
``StreamableHTTPSessionManager`` + ``ARCHIVIST_TOOL_PROFILE=core``) over
``httpx.ASGITransport`` end-to-end:
  - Unauthenticated ``GET /health``
  - Authenticated ``GET /metrics`` (Prometheus outbox drain polling)
  - Authenticated ``POST /mcp`` Streamable HTTP handshake (``Mcp-Session-Id``)
  - Core tool profile (``archivist_store``, ``archivist_get_context``, ``archivist_delete``)
  - Guaranteed ``finally:`` cleanup (zero orphaned scratch memories)
  - 2-run ``DiskCache`` reuse (0 LLM calls on Run 2)
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from benchmarks.academic.longmemeval.dual_pareto import (
    generate_synthetic_longmemeval_s,
    render_dual_pareto_markdown,
    run_dual_pareto,
)
from benchmarks.academic.longmemeval.endpoints import EvalEndpointConfig
from benchmarks.academic.longmemeval.remote_client import (
    McpAuthError,
    RemoteArchivistClient,
    RemoteArchivistConfig,
)
from mcp.types import TextContent

import archivist.app.handlers._registry as registry
import archivist.app.main as main
import archivist.core.config as config
import archivist.core.health as health
import archivist.core.metrics as metrics

pytestmark = [pytest.mark.integration]


async def test_remote_mcp_benchmark_end_to_end_against_real_archivist_asgi_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run LongMemEval remote_mcp end-to-end against real Archivist ASGI /mcp + /health + /metrics."""
    api_key = "live-asgi-archivist-key-42"

    # Configure real Archivist ASGI auth, metrics, and core tool profile.
    monkeypatch.setattr(main, "ARCHIVIST_API_KEY", api_key, raising=False)
    monkeypatch.setattr(main, "ARCHIVIST_ADMIN_API_KEY", "", raising=False)
    monkeypatch.setattr(main, "METRICS_ENABLED", True, raising=False)
    monkeypatch.setattr(main, "METRICS_AUTH_EXEMPT", False, raising=False)
    monkeypatch.setattr(config, "METRICS_ENABLED", True, raising=False)
    monkeypatch.setattr(config, "TOOL_PROFILE", "core", raising=False)

    # Isolate global health registry so this test leaves zero state behind.
    monkeypatch.setattr(health, "_status", dict(health._status))
    health.register("postgres", healthy=True, detail="ok")
    health.register("qdrant", healthy=True, detail="ok")
    health.register("embeddings", healthy=True, detail="BAAI/bge-m3")
    metrics.gauge_set(metrics.OUTBOX_PENDING, 0.0)
    metrics.gauge_set(metrics.OUTBOX_LAG_SECONDS, 0.0)

    # Ensure core tools are loaded in the real MCP registry and back store/get_context/delete
    # with an in-memory store (zero external Postgres/Qdrant containers needed here) while
    # exercising real MCP Streamable HTTP routing, auth middleware, JSON-RPC framing,
    # session IDs, and ARCHIVIST_TOOL_PROFILE=core gating.
    registry._ensure_legacy_loaded()
    mem_lock = threading.Lock()
    mem_store: dict[str, dict[str, Any]] = {}
    mem_seq = {"n": 0}

    async def _mem_store_handler(arguments: dict[str, Any]) -> list[TextContent]:
        with mem_lock:
            mem_seq["n"] += 1
            mid = f"live-mem-{mem_seq['n']:04d}"
            mem_store[mid] = {
                "memory_id": mid,
                "text": arguments["text"],
                "agent_id": arguments["agent_id"],
                "namespace": arguments.get("namespace", ""),
            }
        return [
            TextContent(
                type="text",
                text=json.dumps(
                    {
                        "stored": True,
                        "memory_id": mid,
                        "namespace": arguments.get("namespace", ""),
                        "duration_ms": 2,
                        "embed_deferred": False,
                    }
                ),
            )
        ]

    async def _mem_get_context_handler(arguments: dict[str, Any]) -> list[TextContent]:
        ns = arguments.get("namespace", "")
        with mem_lock:
            rows = [m for m in mem_store.values() if m["namespace"] == ns]
        rows.sort(
            key=lambda m: 1.0 if "Confirmed final codename" in m["text"] else 0.5,
            reverse=True,
        )
        mems = [
            {
                "id": r["memory_id"],
                "text": r["text"],
                "score": 0.9 if "Confirmed final codename" in r["text"] else 0.66,
                "provenance": {"namespace": ns, "agent_id": r["agent_id"]},
            }
            for r in rows
        ]
        return [
            TextContent(
                type="text",
                text=json.dumps(
                    {
                        "agent_id": arguments["agent_id"],
                        "task_description": arguments["task_description"],
                        "mode": arguments.get("mode", "normal"),
                        "answer": "",
                        "memories": mems,
                        "sources": [
                            {
                                "memory_id": m["id"],
                                "text": m["text"],
                                "score": m["score"],
                                "tier": "l2",
                                "file_path": f"explicit/{arguments['agent_id']}",
                                "date": "2024-06-01",
                                "agent_id": arguments["agent_id"],
                            }
                            for m in mems
                        ],
                        "graph_facts": [],
                        "tips": [],
                        "provenance": [m["id"] for m in mems],
                    }
                ),
            )
        ]

    async def _mem_delete_handler(arguments: dict[str, Any]) -> list[TextContent]:
        mid = arguments["memory_id"]
        with mem_lock:
            mem_store.pop(mid, None)
        return [
            TextContent(
                type="text",
                text=json.dumps(
                    {
                        "forgotten": True,
                        "deleted": True,
                        "mode": arguments.get("mode", "delete"),
                        "memory_id": mid,
                        "namespace": arguments.get("namespace", ""),
                    }
                ),
            )
        ]

    monkeypatch.setitem(registry._full_registry, "archivist_store", _mem_store_handler)
    monkeypatch.setitem(registry._full_registry, "archivist_get_context", _mem_get_context_handler)
    monkeypatch.setitem(registry._full_registry, "archivist_delete", _mem_delete_handler)

    items = generate_synthetic_longmemeval_s(2)
    data_file = tmp_path / "live_lme.json"
    data_file.write_text(json.dumps(items), encoding="utf-8")

    llm_calls = {"count": 0}

    def llm_handler(request: httpx.Request) -> httpx.Response:
        assert api_key not in request.headers.get("authorization", "")
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        llm_calls["count"] += 1
        reply = "yes" if "answer yes or no" in user_msg.lower() else "emerald-falcon-0001"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": reply}}],
                "usage": {"prompt_tokens": 60, "completion_tokens": 6},
            },
        )

    mgr = main._create_streamable_http_session_manager()
    monkeypatch.setattr(main, "streamable_http_session_manager", mgr)
    asgi_transport = httpx.ASGITransport(app=main.app)

    async with mgr.run():
        # Verify real ArchivistAuthMiddleware rejects bad key with 401
        bad_cfg = RemoteArchivistConfig.resolve(
            archivist_url="http://testserver",
            archivist_api_key="wrong-key",
        )
        async with RemoteArchivistClient(bad_cfg, transport=asgi_transport) as bad_client:
            with pytest.raises(McpAuthError, match="401"):
                async with bad_client.session():
                    pass

        rcfg = RemoteArchivistConfig.resolve(
            archivist_url="http://testserver",
            archivist_api_key=api_key,
            outbox_wait_seconds=0.0,
            outbox_poll_timeout=2.0,
        )
        ep_cfg = EvalEndpointConfig.resolve(
            base_url="http://127.0.0.1:11434/v1",
            model="Qwen/Qwen3.6-35B-A3B",
            judge_model="Qwen/Qwen3.6-35B-A3B",
            concurrency=2,
        )
        cache_dir = tmp_path / "live_cache"

        # Run 1 against real ASGI Archivist server
        rep1 = await run_dual_pareto(
            data_file=str(data_file),
            operating_points=None,
            max_tokens_sweep=(4000,),
            remote_config=rcfg,
            endpoint_config=ep_cfg,
            cache_dir=cache_dir,
            checkpoint_dir=tmp_path / "ckpt1",
            transport=httpx.MockTransport(llm_handler),
            remote_transport=asgi_transport,
            run_id="live1",
        )
        assert rep1["cleanup"]["stored_count"] == 4
        assert rep1["cleanup"]["deleted_count"] == 4
        assert rep1["cleanup"]["cleanup_failures"] == 0
        assert mem_store == {}
        assert rep1["provenance"]["remote_archivist"]["health"]["status"] == "healthy"
        assert api_key not in json.dumps(rep1)
        assert api_key not in render_dual_pareto_markdown(rep1)
        assert llm_calls["count"] == 4

        # Run 2 with fresh checkpoint dir and same cache dir: 0 new LLM HTTP calls!
        rep2 = await run_dual_pareto(
            data_file=str(data_file),
            operating_points=None,
            max_tokens_sweep=(4000,),
            remote_config=rcfg,
            endpoint_config=ep_cfg,
            cache_dir=cache_dir,
            checkpoint_dir=tmp_path / "ckpt2",
            transport=httpx.MockTransport(llm_handler),
            remote_transport=asgi_transport,
            run_id="live2",
        )
        assert llm_calls["count"] == 4
        assert rep2["cache"]["misses"] == 0
        assert rep2["cache"]["hits"] == 4
        assert mem_store == {}
