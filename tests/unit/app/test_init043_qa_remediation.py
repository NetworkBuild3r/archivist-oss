"""Regression tests for INIT-043 local QA defect remediations.

Covers:
- DEFECT-02: RFC-3986 path-based ``archivist://memory/{scope}/{id}`` URI (AnyUrl-safe for
  colon-prefixed v3 scopes) + backward-compatible legacy ``archivist://{scope}/memory/{id}``.
- DEFECT-04: Windows direct-stdio fallback in ``stdio_shim.run_stdio_bridge`` when
  ``socket.AF_UNIX`` is unavailable.
- DEFECT-05: ``QDRANT_ENABLED=false`` graceful degradation in dashboard, invalidation,
  and agent export.
- DEFECT-06: ``namespaces.yaml.example`` includes v3 ``<prefix>:<name>`` scopes.
- DEFECT-07: ``ARCHIVIST_ADMIN_API_KEY`` accepted on ``GET /metrics`` when auth is active.
- DEFECT-09: ``docker-compose.postgres.yml`` uses ``pgvector/pgvector:pg16``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml
from pydantic import AnyUrl

from archivist.app.handlers.v3_coding import set_local_store, set_storage_repository
from archivist.app.handlers.v3_resources import get_resource_templates, read_resource_uri
from archivist.storage.local_store import LocalMemoryStore

pytestmark = [pytest.mark.unit]

_REPO_ROOT = Path(__file__).resolve().parents[3]


def test_defect02_memory_resource_uri_passes_anyurl_and_preserves_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ARCHIVIST_V3_REPOSITORY_ENABLED", "false")
    set_storage_repository(None)
    store = LocalMemoryStore(
        db_path=tmp_path / "uri_test.db",
        vector_backend="sqlite-vec",
        offline_deterministic=True,
    )
    set_local_store(store)
    try:
        saved = store.save_memory(
            "Use RFC-3986 path-based memory resource URIs for colon-prefixed scopes.",
            scope="repo:github.com/acme/demoapp",
            kind="decision",
        )
        # 1. Path-based URI must pass strict pydantic.AnyUrl validation (used by MCP SDK).
        uri_path = f"archivist://memory/{saved.scope}/{saved.memory_id}"
        parsed = AnyUrl(uri_path)
        payload = json.loads(read_resource_uri(parsed))
        assert payload["id"] == saved.memory_id
        assert payload["scope"] == "repo:github.com/acme/demoapp"

        # 2. Legacy URI remains readable for backward compatibility.
        legacy_payload = json.loads(
            read_resource_uri(f"archivist://{saved.scope}/memory/{saved.memory_id}")
        )
        assert legacy_payload["id"] == saved.memory_id

        # 3. Templates advertise both primary path-based and legacy alias.
        tpl_uris = {t.uriTemplate for t in get_resource_templates()}
        assert "archivist://memory/{scope}/{id}" in tpl_uris
        assert "archivist://{scope}/memory/{id}" in tpl_uris

        # 4. build_context / build_compact_index emit AnyUrl-valid URIs.
        ctx = store.build_context("RFC-3986 path-based", scopes=[saved.scope])
        assert ctx["sources"]
        for src in ctx["sources"]:
            assert src["uri"].startswith("archivist://memory/")
            AnyUrl(src["uri"])
    finally:
        set_local_store(None)
        store.close()


def test_defect05_qdrant_disabled_degrades_dashboard_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from archivist.app.dashboard import _qdrant_stats, _stale_estimate
    from archivist.core.config import is_qdrant_enabled
    from archivist.storage.backup_manager import export_agent

    monkeypatch.setenv("QDRANT_ENABLED", "false")
    assert is_qdrant_enabled() is False

    q_stats = _qdrant_stats()
    assert q_stats["status"] == "disabled"
    assert "error" not in q_stats

    s_stats = _stale_estimate()
    assert s_stats["status"] == "disabled"
    assert "error" not in s_stats

    monkeypatch.setattr(
        "archivist.storage.backup_manager._export_agent_graph",
        lambda *_a, **_kw: 0,
    )
    res = export_agent("qa-agent", output_dir=str(tmp_path))
    assert res["points"] == 0
    assert res["qdrant"] == "disabled"
    assert Path(res["file"]).exists()


def test_defect06_and_defect09_config_files_updated() -> None:
    ns_cfg = yaml.safe_load((_REPO_ROOT / "namespaces.yaml.example").read_text(encoding="utf-8"))
    ns_ids = {entry["id"] for entry in ns_cfg["namespaces"]}
    assert "user:global" in ns_ids
    assert "project:default" in ns_ids
    assert "default" in ns_ids

    pg_compose = (_REPO_ROOT / "docker-compose.postgres.yml").read_text(encoding="utf-8")
    assert "pgvector/pgvector:pg16" in pg_compose


async def test_defect07_metrics_accepts_admin_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from starlette.datastructures import Headers

    from archivist.app import main as app_main

    monkeypatch.setattr(app_main, "METRICS_AUTH_EXEMPT", False)
    monkeypatch.setattr(app_main, "ARCHIVIST_AUTH_MODE", "hybrid")
    monkeypatch.setattr(app_main, "ARCHIVIST_API_KEY", "worker-secret")
    monkeypatch.setattr(app_main, "ARCHIVIST_ADMIN_API_KEY", "admin-secret")

    mw = app_main.ArchivistAuthMiddleware(app=None)
    ctx_admin, err_admin = await mw._authenticate(
        "/metrics", Headers({"authorization": "Bearer admin-secret"}), "127.0.0.1"
    )
    assert err_admin is None
    assert ctx_admin is not None and ctx_admin.role == "owner"

    ctx_worker, err_worker = await mw._authenticate(
        "/metrics", Headers({"authorization": "Bearer worker-secret"}), "127.0.0.1"
    )
    assert err_worker is None
    assert ctx_worker is not None

    _ctx_unauth, err_unauth = await mw._authenticate("/metrics", Headers({}), "127.0.0.1")
    assert err_unauth is not None and err_unauth.status_code == 401

    # Fail-closed when only ARCHIVIST_ADMIN_API_KEY is set (even in legacy auth mode).
    monkeypatch.setattr(app_main, "ARCHIVIST_AUTH_MODE", "legacy")
    monkeypatch.setattr(app_main, "ARCHIVIST_API_KEY", "")
    _ctx_unauth2, err_unauth2 = await mw._authenticate("/metrics", Headers({}), "127.0.0.1")
    assert err_unauth2 is not None and err_unauth2.status_code == 401


async def test_defect05_handle_invalidate_qdrant_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from archivist.app import main as app_main

    monkeypatch.setenv("QDRANT_ENABLED", "false")
    resp = await app_main.handle_invalidate(None)
    assert resp.status_code == 200
    body = json.loads(resp.body.decode("utf-8"))
    assert body == {"invalidated": 0, "qdrant": "disabled"}


async def test_defect02_async_reader_and_malformed_empty_uri_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from archivist.app.handlers.v3_resources import (
        _parse_memory_resource_remainder,
        read_resource_uri_async,
    )

    assert _parse_memory_resource_remainder("memory/project:default/") is None
    assert _parse_memory_resource_remainder("memory//mem_1") is None
    assert _parse_memory_resource_remainder("/memory/mem_1") is None

    monkeypatch.setenv("ARCHIVIST_V3_REPOSITORY_ENABLED", "false")
    set_storage_repository(None)
    store = LocalMemoryStore(
        db_path=tmp_path / "uri_async_test.db",
        vector_backend="sqlite-vec",
        offline_deterministic=True,
    )
    set_local_store(store)
    try:
        saved = store.save_memory("Async URI check.", scope="project:async", kind="decision")
        raw = await read_resource_uri_async(f"archivist://memory/{saved.scope}/{saved.memory_id}")
        assert json.loads(raw)["id"] == saved.memory_id
    finally:
        set_local_store(None)
        store.close()


def test_defect04_stdio_shim_direct_fallback_when_af_unix_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import asynccontextmanager

    import mcp.server.stdio as mcp_stdio

    from archivist.app import stdio_shim

    ran = {"called": False}

    class _FakeServer:
        def create_initialization_options(self):
            return {}

        async def run(self, _r, _w, _opts):
            ran["called"] = True

    @asynccontextmanager
    async def _fake_stdio_server():
        yield (object(), object())

    monkeypatch.setattr(mcp_stdio, "stdio_server", _fake_stdio_server)
    monkeypatch.setattr("archivist.app.mcp_server.create_mcp_server", lambda _name: _FakeServer())

    # Simulate non-AF_UNIX platform (Windows) even when running on Linux CI.
    class _NoUnixSocket:
        pass

    monkeypatch.setattr(stdio_shim, "socket", _NoUnixSocket)
    monkeypatch.delenv("ARCHIVIST_LOCAL_EMBED_OFFLINE", raising=False)
    rc = stdio_shim.run_stdio_bridge(
        db_path=tmp_path / "stdio_direct.db",
        offline_embed=True,
    )
    assert rc == 0
    assert ran["called"] is True
    assert "ARCHIVIST_LOCAL_EMBED_OFFLINE" not in os.environ
