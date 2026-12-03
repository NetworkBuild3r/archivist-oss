"""Unit tests for consolidated core memory tools & archivist://namespaces resource (INIT-029/SPEC-002)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from archivist.app.handlers.scope_resolver import reset_request_context, set_request_context
from archivist.app.handlers.v3_coding import set_local_store
from archivist.app.handlers.v3_resources import get_static_resources, read_resource_uri
from archivist.app.handlers.v4_consolidated import (
    CORE_CONSOLIDATED_HANDLERS,
    FORGET_MODES,
    INSPECT_VIEWS,
    RECALL_MODES,
    SAVE_ACTIONS,
)
from archivist.security.trust_tiers import RequestContext
from archivist.storage.local_store import LocalMemoryStore

pytestmark = [pytest.mark.unit, pytest.mark.mcp]


@pytest.fixture
def local_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from archivist.app.handlers.v3_coding import set_storage_repository
    from archivist.core import rbac as _rbac

    monkeypatch.setenv("ARCHIVIST_V3_REPOSITORY_ENABLED", "false")
    monkeypatch.setattr(_rbac, "_config", None, raising=False)
    set_storage_repository(None)
    tok = set_request_context(None)
    store = LocalMemoryStore(
        db_path=tmp_path / "v4_core.db",
        vector_backend="sqlite-vec",
        offline_deterministic=True,
    )
    set_local_store(store)
    try:
        yield store
    finally:
        set_local_store(None)
        set_storage_repository(None)
        reset_request_context(tok)
        store.close()


async def test_core_4_tools_local_roundtrip(local_store: LocalMemoryStore) -> None:
    save = CORE_CONSOLIDATED_HANDLERS["memory_save"]
    recall = CORE_CONSOLIDATED_HANDLERS["memory_recall"]
    inspect = CORE_CONSOLIDATED_HANDLERS["memory_inspect"]
    forget = CORE_CONSOLIDATED_HANDLERS["memory_forget"]

    # 1. Save a memory (default action="save")
    res_save = await save(
        {
            "content": "ADR-016 consolidates 60 Archivist MCP tools into 5 orthogonal verbs.",
            "kind": "decision",
            "tags": ["mcp", "adr-016"],
        }
    )
    saved = json.loads(res_save[0].text)
    mem_id = saved["memory_id"]
    assert mem_id

    # 2. Recall via default mode="context" AND mode="search"
    res_ctx = await recall({"query": "ADR-016 consolidates MCP tools"})
    ctx_data = json.loads(res_ctx[0].text)
    assert "error" not in ctx_data

    res_search = await recall({"query": "ADR-016", "mode": "search", "limit": 5})
    search_data = json.loads(res_search[0].text)
    assert any(r["id"] == mem_id for r in search_data.get("results", []))

    # 3. Inspect index, memory, docs, and namespaces
    res_idx = await inspect({"view": "index", "limit": 10})
    assert "error" not in json.loads(res_idx[0].text)

    res_docs = await inspect({"view": "docs", "topic": "overview"})
    assert len(res_docs[0].text) > 50

    # 4. Forget via default mode="suppress"
    res_forget = await forget({"memory_id": mem_id, "reason": "test cleanup"})
    assert "error" not in json.loads(res_forget[0].text)


async def test_invalid_discriminators_return_self_correcting_enums() -> None:
    r_bad = json.loads(
        (await CORE_CONSOLIDATED_HANDLERS["memory_recall"]({"mode": "bogus"}))[0].text
    )
    assert r_bad["error"] == "invalid_mode"
    assert set(r_bad["valid_modes"]) == set(RECALL_MODES)

    s_bad = json.loads(
        (await CORE_CONSOLIDATED_HANDLERS["memory_save"]({"action": "bogus"}))[0].text
    )
    assert s_bad["error"] == "invalid_action"
    assert set(s_bad["valid_actions"]) == set(SAVE_ACTIONS)

    f_bad = json.loads(
        (await CORE_CONSOLIDATED_HANDLERS["memory_forget"]({"memory_id": "1", "mode": "bogus"}))[
            0
        ].text
    )
    assert f_bad["error"] == "invalid_mode"
    assert set(f_bad["valid_modes"]) == set(FORGET_MODES)

    i_bad = json.loads(
        (await CORE_CONSOLIDATED_HANDLERS["memory_inspect"]({"view": "bogus"}))[0].text
    )
    assert i_bad["error"] == "invalid_view"
    assert set(i_bad["valid_views"]) == set(INSPECT_VIEWS)


async def test_inspect_namespaces_and_resource_reflect_dynamic_grants() -> None:
    ctx = RequestContext(
        principal_id="worker-v4",
        actor_type="verified_agent",
        role="worker_agent",
        auth_method="agent_key",
        effective_grants=(("proj-beta", ("read", "write")),),
    )
    tok = set_request_context(ctx)
    try:
        # Tool view="namespaces"
        res = await CORE_CONSOLIDATED_HANDLERS["memory_inspect"]({"view": "namespaces"})
        data = json.loads(res[0].text)
        assert data["agent_id"] == "worker-v4"
        assert any(ns["namespace"] == "proj-beta" for ns in data["accessible_namespaces"])

        # Zero-token MCP resource archivist://namespaces
        uris = {str(r.uri) for r in get_static_resources()}
        assert "archivist://namespaces" in uris
        res_data = json.loads(read_resource_uri("archivist://namespaces"))
        assert res_data["principal_id"] == "worker-v4"
        assert any(ns["namespace"] == "proj-beta" for ns in res_data["accessible_namespaces"])
    finally:
        reset_request_context(tok)
