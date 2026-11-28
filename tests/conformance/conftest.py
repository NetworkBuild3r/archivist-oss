"""Pytest fixtures for language-agnostic black-box conformance tests (`SPEC-017`).

Strictly ZERO imports from ``archivist`` or ``archivist.*``.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from tests.conformance.harness import (
    DaemonProcess,
    HttpMcpRestClient,
    HttpServerProcess,
    StdioMcpClient,
    TargetConfig,
)


@pytest.fixture(scope="session")
def target_config() -> TargetConfig:
    return TargetConfig.from_env()


@pytest.fixture
def stdio_mcp_session(target_config: TargetConfig) -> Iterator[tuple[StdioMcpClient, Path, Path]]:
    """Isolated temp DB + Unix socket daemon + initialized stdio MCP client."""
    # Short /tmp dir so Unix socket path stays well below 104-byte AF_UNIX limit.
    with tempfile.TemporaryDirectory(prefix="arch-conf-") as tmp:
        root = Path(tmp)
        sock_dir = root / "run"
        sock_path = sock_dir / "archivistd.sock"
        db_path = root / "memory.db"
        daemon = DaemonProcess(target_config, socket_path=sock_path, db_path=db_path)
        try:
            daemon.start()
            with StdioMcpClient(target_config, socket_path=sock_path, db_path=db_path) as client:
                client.initialize()
                yield client, db_path, sock_path
        finally:
            daemon.stop()


@pytest.fixture
def stdio_v3_repo_session(
    target_config: TargetConfig,
) -> Iterator[tuple[StdioMcpClient, Path, Path]]:
    """Isolated temp DB + Unix socket daemon with Wave 3B bi-temporal repository enabled."""
    with tempfile.TemporaryDirectory(prefix="arch-conf-v3-") as tmp:
        root = Path(tmp)
        sock_dir = root / "run"
        sock_path = sock_dir / "archivistd.sock"
        db_path = root / "memory_v3.db"
        extra_env = {
            "ARCHIVIST_V3_REPOSITORY_ENABLED": "1",
            "ARCHIVIST_STORAGE_BACKEND": "sqlite",
        }
        daemon = DaemonProcess(
            target_config,
            socket_path=sock_path,
            db_path=db_path,
            extra_env=extra_env,
        )
        try:
            daemon.start()
            with StdioMcpClient(
                target_config,
                socket_path=sock_path,
                db_path=db_path,
                extra_env=extra_env,
            ) as client:
                client.initialize()
                yield client, db_path, sock_path
        finally:
            daemon.stop()


@pytest.fixture(scope="module")
def http_conformance_target(
    target_config: TargetConfig,
) -> Iterator[tuple[HttpMcpRestClient, TargetConfig]]:
    """Either connect to external ARCHIVIST_HTTP_URL or spawn ephemeral local HTTP server."""
    if target_config.http_url:
        yield (
            HttpMcpRestClient(
                target_config.http_url,
                default_api_key=target_config.http_api_key,
            ),
            target_config,
        )
        return

    with tempfile.TemporaryDirectory(prefix="arch-conf-http-") as tmp:
        server = HttpServerProcess(target_config, work_dir=Path(tmp))
        try:
            server.start()
            yield (
                HttpMcpRestClient(
                    server.base_url,
                    default_api_key=target_config.http_api_key,
                ),
                target_config,
            )
        finally:
            server.stop()
