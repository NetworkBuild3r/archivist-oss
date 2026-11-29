"""Live async ASGI loop smoke tests with >50ms stall watchdog (INIT-025/SPEC-011, SPEC-012).

Exercises Starlette ASGI routes directly over ``httpx.ASGITransport`` inside
the running asyncio loop with ``event_loop_watchdog`` active, verifying:
  - ``GET /health`` returns 200 healthy payload with service + version
  - ``GET /metrics`` returns Prometheus text satisfying the ``le="+Inf" == _count`` invariant
  - ``GET /debug/config`` returns non-secret runtime settings
  - ``GET /admin/invalidate`` is rejected (405 Method Not Allowed)
  - Zero event-loop stalls (>50ms) on async HTTP handlers
"""

from __future__ import annotations

import asyncio
import gc
import re
import sys

import httpx
import pytest
from tests.fixtures.event_loop_watchdog import EventLoopStallWatchdog

import archivist.app.main as main
import archivist.core.health as health
import archivist.core.metrics as metrics

pytestmark = [pytest.mark.integration]

_HIST_BUCKET_INF_RE = re.compile(
    r'^(?P<name>[a-zA-Z0-9_:]+)_bucket\{(?P<labels>[^}]*le="\+Inf"[^}]*)\}\s+(?P<val>[0-9.eE+-]+)$'
)
_HIST_COUNT_RE = re.compile(
    r"^(?P<name>[a-zA-Z0-9_:]+)_count(?:\{(?P<labels>[^}]*)\})?\s+(?P<val>[0-9.eE+-]+)$"
)


def _strip_le_label(labels: str) -> str:
    parts = [p.strip() for p in labels.split(",") if p.strip()]
    kept = [p for p in parts if not p.startswith("le=")]
    return ",".join(sorted(kept))


def assert_prometheus_histogram_invariant(metrics_text: str) -> None:
    """Assert that every histogram's ``le="+Inf"`` bucket equals its ``_count`` series."""
    inf_buckets: dict[tuple[str, str], float] = {}
    counts: dict[tuple[str, str], float] = {}

    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m_inf = _HIST_BUCKET_INF_RE.match(line)
        if m_inf:
            key = (m_inf.group("name"), _strip_le_label(m_inf.group("labels")))
            inf_buckets[key] = float(m_inf.group("val"))
            continue
        m_cnt = _HIST_COUNT_RE.match(line)
        if m_cnt:
            key = (m_cnt.group("name"), _strip_le_label(m_cnt.group("labels") or ""))
            counts[key] = float(m_cnt.group("val"))

    assert len(inf_buckets) > 0, (
        "Expected at least one Prometheus histogram with le='+Inf' bucket in /metrics "
        "(histogram invariant must not pass vacuously)"
    )
    for key, inf_val in inf_buckets.items():
        assert key in counts, f"Histogram {key} has +Inf bucket but no _count series"
        assert inf_val == pytest.approx(counts[key]), (
            f"Prometheus histogram invariant broken for {key}: +Inf={inf_val} != _count={counts[key]}"
        )


async def test_live_asgi_routes_and_metrics_invariant_without_loop_stalls(
    monkeypatch,
) -> None:
    """Core ASGI routes respond cleanly with valid Prometheus histograms and zero >50ms stalls."""
    monkeypatch.setattr(main, "ARCHIVIST_API_KEY", "", raising=False)
    monkeypatch.setattr(main, "ARCHIVIST_ADMIN_API_KEY", "", raising=False)
    monkeypatch.setattr(main, "METRICS_ENABLED", True, raising=False)

    # Record a real histogram observation so /metrics emits histogram +Inf & _count series.
    metrics.observe(metrics.INVALIDATE_DURATION, 12.5)
    for subsystem in ("qdrant", "sqlite", "postgres", "embeddings"):
        health.register(subsystem, healthy=True)

    # Flush cyclic garbage from prior tests and construct httpx.AsyncClient before
    # activating the watchdog so neither prior-test GC nor client init is billed
    # to the first HTTP route callback.
    gc.collect()
    transport = httpx.ASGITransport(app=main.app)

    # Under Python's sys.settrace coverage tracer (CTracer), pure-Python frames in
    # httpx/starlette execute ~3-5x slower on shared CI VMs; enforce the strict
    # 50ms ceiling for un-instrumented runs (local, performance job, downstream)
    # and a bounded 120ms ceiling when a trace hook is attached.
    threshold_ms = 120.0 if sys.gettrace() is not None else 50.0

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        async with EventLoopStallWatchdog(threshold_ms=threshold_ms) as watchdog:
            # Yield between independent requests: httpx.ASGITransport invokes the ASGI
            # app inline on the caller's task without socket I/O, so without a yield a
            # pure ASGI stack would charge all 4 requests + test assertions to a single
            # event-loop callback turn (unlike a real ASGI server).
            await asyncio.sleep(0)
            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
            health_body = health_resp.json()
            assert health_body["status"] == "healthy"
            assert health_body["service"] == "archivist"
            assert health_body["version"]

            await asyncio.sleep(0)
            metrics_resp = await client.get("/metrics")
            assert metrics_resp.status_code == 200
            assert "# TYPE" in metrics_resp.text
            assert_prometheus_histogram_invariant(metrics_resp.text)

            await asyncio.sleep(0)
            cfg_resp = await client.get("/debug/config")
            assert cfg_resp.status_code == 200
            cfg_body = cfg_resp.json()
            assert "graph_backend" in cfg_body
            assert "bm25_enabled" in cfg_body

            await asyncio.sleep(0)
            inv_get = await client.get("/admin/invalidate")
            assert inv_get.status_code == 405

            await asyncio.sleep(0)
            # Verify live MCP Streamable HTTP initialize handshake on the running loop.
            mgr = main._create_streamable_http_session_manager()
            monkeypatch.setattr(main, "streamable_http_session_manager", mgr)
            async with mgr.run():
                mcp_resp = await client.post(
                    "/mcp",
                    headers={
                        "Accept": "application/json, text/event-stream",
                        "Content-Type": "application/json",
                    },
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {},
                            "clientInfo": {"name": "asgi-live-test", "version": "1.0"},
                        },
                    },
                )
                assert mcp_resp.status_code == 200
                assert "serverInfo" in mcp_resp.text

    assert watchdog.stalls == []
