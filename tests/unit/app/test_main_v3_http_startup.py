"""Unit test for Archivist v3 local HTTP repository startup/shutdown in main.py."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

import archivist.app.main as main_mod
from archivist.app.handlers import v3_coding

pytestmark = [pytest.mark.unit]


async def test_main_v3_repository_http_startup_skips_qdrant_and_closes_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_repo = AsyncMock()
    fake_repo.close = AsyncMock()

    async def _fake_get_repo():
        v3_coding.set_storage_repository(fake_repo)
        return fake_repo

    import archivist.storage.sqlite_pool as sqlite_pool

    fake_graph_backend = AsyncMock()
    fake_graph_backend.close = AsyncMock()

    monkeypatch.setattr(sqlite_pool, "pool", sqlite_pool.pool)
    monkeypatch.setenv("ARCHIVIST_V3_REPOSITORY_ENABLED", "1")
    monkeypatch.setattr(main_mod, "QDRANT_URL", "", raising=False)
    monkeypatch.setattr(
        "archivist.storage.backend_factory.create_graph_backend",
        AsyncMock(return_value=fake_graph_backend),
    )
    monkeypatch.setattr(main_mod, "init_schema_async", AsyncMock())
    monkeypatch.setattr(main_mod, "load_rbac_config", lambda: None)
    monkeypatch.setattr(
        main_mod,
        "ensure_qdrant_collection",
        lambda: (_ for _ in ()).throw(AssertionError("Qdrant should be skipped in v3 HTTP mode")),
    )
    monkeypatch.setattr(v3_coding, "get_storage_repository", _fake_get_repo)

    async with main_mod.lifespan(main_mod.app):
        assert v3_coding._STORAGE_REPO is fake_repo

    fake_repo.close.assert_awaited_once()
    assert v3_coding._STORAGE_REPO is None
