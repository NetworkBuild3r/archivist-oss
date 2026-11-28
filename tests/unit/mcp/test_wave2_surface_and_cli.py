"""Unit tests exercising Wave 2 CLI, stdio shim, socket security, ONNX runtime, and L1 tiering."""

from __future__ import annotations

import hashlib
import io
import json
import os
import socket
import sys
import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from archivist.app import socket_security, stdio_shim
from archivist.app.handlers import tools_docs
from archivist.app.mcp_server import (
    _get_cached_roots,
    _set_cached_roots,
    create_mcp_server,
    invalidate_session_roots,
)
from archivist.cli import main as cli_main
from archivist.features.local_onnx import (
    LocalOnnxConfig,
    LocalOnnxRuntime,
    ModelIntegrityError,
    verify_cached_models,
)
from archivist.write.tiering import extract_l1_query_window


@pytest.mark.unit
class TestStdioShimAndCliEntrypoints:
    def test_stdio_shim_help_version_and_arg_parsing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        assert stdio_shim.main(["--help"]) == 0
        assert "usage: archivist-mcp" in capsys.readouterr().out

        assert stdio_shim.main(["--version"]) == 0
        assert "archivist-mcp" in capsys.readouterr().out

        assert cli_main.mcp_entrypoint(["-h"]) == 0
        assert "usage: archivist-mcp" in capsys.readouterr().out

        captured: dict[str, Any] = {}

        def fake_bridge(**kwargs: Any) -> int:
            captured.update(kwargs)
            return 0

        monkeypatch.setattr(stdio_shim, "run_stdio_bridge", fake_bridge)
        rc = stdio_shim.main(
            [
                "--socket",
                str(tmp_path / "d.sock"),
                "--db",
                str(tmp_path / "m.db"),
                "--embed-url",
                "http://127.0.0.1:9999",
                "--offline-embed",
                "--ignored-extra-flag",
            ]
        )
        assert rc == 0
        assert captured["socket_path"] == tmp_path / "d.sock"
        assert captured["db_path"] == tmp_path / "m.db"
        assert captured["embed_url"] == "http://127.0.0.1:9999"
        assert captured["offline_embed"] is True

    def test_stdio_shim_in_process_bridge_and_bounded_frames(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Bounded line helper edge cases
        assert stdio_shim._read_bounded_line(io.BytesIO(b'{"a":1}\n'), 16) == b'{"a":1}\n'
        with pytest.raises(ValueError, match="exceeds"):
            stdio_shim._read_bounded_line(io.BytesIO(b"x" * 20 + b"\n"), 10)
        with pytest.raises(ValueError, match="exceeds"):
            stdio_shim._read_bounded_line(io.BytesIO(b"x" * 20), 10)

        # Successful in-process bidirectional bridge over real AF_UNIX socketpair
        client_sock, server_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)

        def _echo_server() -> None:
            try:
                data = server_sock.recv(4096)
                if data:
                    server_sock.sendall(data.upper())
            finally:
                server_sock.close()

        t = threading.Thread(target=_echo_server, daemon=True)
        t.start()

        monkeypatch.setattr(stdio_shim, "ensure_daemon_connected", lambda **_kw: client_sock)
        out_buf = io.BytesIO()
        rc = stdio_shim.run_stdio_bridge(
            stdin_stream=io.BytesIO(b'{"jsonrpc":"2.0"}\n'),
            stdout_stream=out_buf,
        )
        t.join(timeout=2.0)
        assert rc == 0
        assert out_buf.getvalue() == b'{"JSONRPC":"2.0"}\n'

        # Oversized incoming frame returns exit code 1
        c2, s2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        t2 = threading.Thread(target=lambda: (s2.recv(64), s2.close()), daemon=True)
        t2.start()
        monkeypatch.setattr(stdio_shim, "ensure_daemon_connected", lambda **_kw: c2)
        monkeypatch.setattr(stdio_shim, "MAX_FRAME_BYTES", 8)
        rc2 = stdio_shim.run_stdio_bridge(
            stdin_stream=io.BytesIO(b'{"too_big":true}\n'),
            stdout_stream=io.BytesIO(),
        )
        t2.join(timeout=2.0)
        assert rc2 == 1

    def test_ensure_daemon_connected_warm_spawn_retry_and_timeout(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sock_path = tmp_path / "run" / "archivistd.sock"
        dummy = object()

        # Warm path returns immediately
        monkeypatch.setattr(stdio_shim, "_connect_unix", lambda _p, timeout_s=1.0: dummy)
        assert stdio_shim.ensure_daemon_connected(sock_path) is dummy

        # Spawn + retry succeeds on 2nd poll
        attempts = {"n": 0}

        def flaky_connect(_p: Path, timeout_s: float = 1.0) -> Any:
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise ConnectionRefusedError("starting")
            return dummy

        spawned_cmds: list[list[str]] = []

        def fake_popen(cmd: list[str], **_kw: Any) -> Any:
            spawned_cmds.append(cmd)
            return object()

        monkeypatch.setattr(stdio_shim, "_connect_unix", flaky_connect)
        monkeypatch.setattr(stdio_shim.subprocess, "Popen", fake_popen)
        res = stdio_shim.ensure_daemon_connected(
            sock_path,
            db_path=tmp_path / "m.db",
            embed_url="http://127.0.0.1:8080",
            offline_embed=True,
            startup_timeout_s=1.0,
        )
        assert res is dummy
        assert "--offline-embed" in spawned_cmds[0]
        assert "--embed-url" in spawned_cmds[0]

        # PermissionError propagates immediately (never swallowed)
        perm_attempts = {"n": 0}

        def perm_connect(_p: Path, timeout_s: float = 1.0) -> Any:
            perm_attempts["n"] += 1
            if perm_attempts["n"] == 1:
                raise FileNotFoundError("not yet")
            raise PermissionError("UID mismatch")

        monkeypatch.setattr(stdio_shim, "_connect_unix", perm_connect)
        with pytest.raises(PermissionError, match="UID mismatch"):
            stdio_shim.ensure_daemon_connected(sock_path, startup_timeout_s=0.2)

        # Timeout raises RuntimeError
        monkeypatch.setattr(
            stdio_shim,
            "_connect_unix",
            lambda _p, timeout_s=1.0: (_ for _ in ()).throw(ConnectionRefusedError("down")),
        )
        with pytest.raises(RuntimeError, match="Timed out waiting"):
            stdio_shim.ensure_daemon_connected(sock_path, startup_timeout_s=0.03)

    def test_connect_unix_real_socket_and_error_close(self, tmp_path: Path) -> None:
        sock_path = tmp_path / "echo.sock"
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(sock_path))
        srv.listen(1)
        try:
            client = stdio_shim._connect_unix(sock_path, timeout_s=1.0)
            conn, _ = srv.accept()
            conn.close()
            client.close()
        finally:
            srv.close()

        with pytest.raises(OSError):
            stdio_shim._connect_unix(tmp_path / "missing.sock", timeout_s=0.1)

    def test_cli_main_subcommands_in_process(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        home = tmp_path / "home"
        home.mkdir()
        db_path = tmp_path / "memory.db"

        # init --dry-run
        assert cli_main.main(["init", "claude", "--home", str(home), "--dry-run"]) == 0
        init_out = json.loads(capsys.readouterr().out)
        assert init_out["dry_run"] is True

        # doctor JSON and text modes
        rc_doc = cli_main.main(["doctor", "--json", "--home", str(home), "--db", str(db_path)])
        assert rc_doc in (0, 1)
        assert "checks" in json.loads(capsys.readouterr().out)

        # inspect markdown, JSON, and export
        assert cli_main.main(["inspect", "--db", str(db_path), "--offline-embed"]) == 0
        assert "Archivist Memory Inspection" in capsys.readouterr().out

        assert (
            cli_main.main(["inspect", "--db", str(db_path), "--offline-embed", "--format", "json"])
            == 0
        )
        assert "memories" in json.loads(capsys.readouterr().out)

        export_path = tmp_path / "shared.jsonl"
        assert (
            cli_main.main(
                [
                    "inspect",
                    "--db",
                    str(db_path),
                    "--offline-embed",
                    "--export",
                    str(export_path),
                ]
            )
            == 0
        )
        assert "exported_count" in json.loads(capsys.readouterr().out)

        # import markdown file
        md_file = tmp_path / "CLAUDE.md"
        md_file.write_text("# Team Rules\n- Always run pytest before pushing.\n", encoding="utf-8")
        assert cli_main.main(["import", "--db", str(db_path), "--offline-embed", str(md_file)]) == 0
        assert "imported_count" in json.loads(capsys.readouterr().out)

        # hook session-start, pre-compact, stop
        for hook_name in ("session-start", "pre-compact", "stop"):
            monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"cwd": str(tmp_path)})))
            assert cli_main.main(["hook", hook_name, "--db", str(db_path), "--offline-embed"]) == 0
            capsys.readouterr()

        # mcp and daemon forwarding
        called: dict[str, Any] = {}
        monkeypatch.setattr(
            stdio_shim,
            "run_stdio_bridge",
            lambda **kw: (called.setdefault("mcp", kw), 0)[1],
        )
        assert (
            cli_main.main(
                [
                    "mcp",
                    "--socket",
                    str(tmp_path / "d.sock"),
                    "--db",
                    str(db_path),
                    "--offline-embed",
                ]
            )
            == 0
        )
        assert called["mcp"]["offline_embed"] is True

        import archivist.app.daemon as daemon_mod

        monkeypatch.setattr(
            daemon_mod,
            "main",
            lambda argv: (called.setdefault("daemon", argv), 0)[1],
        )
        assert (
            cli_main.main(
                [
                    "daemon",
                    "--socket",
                    str(tmp_path / "d.sock"),
                    "--db",
                    str(db_path),
                    "--embed-url",
                    "http://127.0.0.1:8000",
                    "--vector-backend",
                    "sqlite-vec",
                    "--offline-embed",
                ]
            )
            == 0
        )
        assert "--vector-backend" in called["daemon"]


@pytest.mark.unit
class TestSocketSecurityBranches:
    def test_default_socket_path_variants(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ARCHIVIST_SOCKET_PATH", str(tmp_path / "custom.sock"))
        assert socket_security.default_socket_path() == tmp_path / "custom.sock"

        monkeypatch.delenv("ARCHIVIST_SOCKET_PATH", raising=False)
        rt = tmp_path / "xdg-run"
        rt.mkdir()
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(rt))
        assert socket_security.default_socket_path() == rt / "archivist" / "archivistd.sock"

        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        data = tmp_path / "xdg-data"
        monkeypatch.setenv("XDG_DATA_HOME", str(data))
        assert socket_security.default_socket_path() == data / "archivist" / "archivistd.sock"

    def test_socket_parent_validation_and_private_log_guards(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Symlink parent rejected
        real_dir = tmp_path / "real"
        real_dir.mkdir()
        link_dir = tmp_path / "link"
        link_dir.symlink_to(real_dir)
        with pytest.raises(PermissionError, match="symlink"):
            socket_security.validate_socket_parent(link_dir)

        # Regular file parent rejected
        not_dir = tmp_path / "file.txt"
        not_dir.write_text("x", encoding="utf-8")
        with pytest.raises(PermissionError, match="not a directory"):
            socket_security.validate_socket_parent(not_dir)

        # Non-existent socket removal is a clean no-op
        socket_security.safe_remove_stale_socket(
            tmp_path / "missing.sock", is_live=lambda _p: False
        )

        # Private log creation sets 0600 and rejects symlinks
        log_file = tmp_path / "archivistd.log"
        fd = socket_security.open_private_log_fd(log_file)
        os.close(fd)
        assert (log_file.stat().st_mode & 0o777) == 0o600

        sym_log = tmp_path / "evil.log"
        sym_log.symlink_to(log_file)
        with pytest.raises(OSError):
            socket_security.open_private_log_fd(sym_log)

        # Peer UID mismatch fails closed
        s1, s2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            with pytest.raises(PermissionError, match="Rejected Unix socket peer"):
                socket_security.verify_peer_uid(s1, expected_uid=os.getuid() + 99999)
        finally:
            s1.close()
            s2.close()

        # Unsupported platform fails closed
        monkeypatch.setattr(socket_security.sys, "platform", "win32")
        s3, s4 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            with pytest.raises(PermissionError, match="unsupported"):
                socket_security.read_peer_credentials(s3)
        finally:
            s3.close()
            s4.close()


@pytest.mark.unit
class TestLocalOnnxAndTieringCoverage:
    def test_onnx_remote_url_mocked_fastembed_and_idle_unload(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # 1. Remote --embed-url path via mocked httpx.post
        class _FakeResp:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict[str, Any]:
                return {
                    "data": [
                        {"index": 1, "embedding": [0.0, 1.0, 0.0, 0.0]},
                        {"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]},
                    ]
                }

        import archivist.features.local_onnx as onnx_mod

        monkeypatch.setattr(onnx_mod.httpx, "post", lambda *a, **kw: _FakeResp())
        rt_remote = LocalOnnxRuntime(
            LocalOnnxConfig(
                embed_url="http://127.0.0.1:8000",
                embed_api_key="tok-123",
                vector_dim=4,
                cache_dir=tmp_path / "cache-remote",
            )
        )
        vecs = rt_remote.embed_texts(["first", "second"])
        assert vecs == [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        assert rt_remote.embed_texts([]) == []

        # 2. Mocked fastembed embedder + reranker + SHA-256 verification + idle unload
        cache_dir = tmp_path / "cache-fe"
        cache_dir.mkdir()
        embed_file = cache_dir / "embed.onnx"
        embed_file.write_bytes(b"valid-onnx-embed-bytes")
        embed_sha = hashlib.sha256(b"valid-onnx-embed-bytes").hexdigest()
        rerank_file = cache_dir / "rerank.onnx"
        rerank_file.write_bytes(b"valid-onnx-rerank-bytes")
        rerank_sha = hashlib.sha256(b"valid-onnx-rerank-bytes").hexdigest()

        class _FakeTextEmbedding:
            def __init__(self, model_name: str, cache_dir: str) -> None:
                self.model_name = model_name
                self.cache_dir = cache_dir

            def embed(self, texts: list[str]) -> list[np.ndarray]:
                # Return dim=8 vector to exercise Matryoshka truncation to dim=4
                return [np.ones(8, dtype=np.float32) for _ in texts]

        class _FakeCrossEncoder:
            def __init__(self, model_name: str, cache_dir: str) -> None:
                self.model_name = model_name
                self.cache_dir = cache_dir

            def rerank(self, query: str, documents: list[str]) -> list[float]:
                return [0.9 - 0.1 * i for i in range(len(documents))]

        fake_fe = types.ModuleType("fastembed")
        fake_fe.TextEmbedding = _FakeTextEmbedding  # type: ignore[attr-defined]
        fake_ce = types.ModuleType("fastembed.rerank.cross_encoder")
        fake_ce.TextCrossEncoder = _FakeCrossEncoder  # type: ignore[attr-defined]

        real_import = onnx_mod.importlib.import_module
        monkeypatch.setattr(onnx_mod.importlib.util, "find_spec", lambda name: object())
        monkeypatch.setattr(
            onnx_mod.importlib,
            "import_module",
            lambda name: (
                fake_fe
                if name == "fastembed"
                else fake_ce
                if name == "fastembed.rerank.cross_encoder"
                else real_import(name)
            ),
        )

        rt = LocalOnnxRuntime(
            LocalOnnxConfig(
                vector_dim=4,
                cache_dir=cache_dir,
                expected_embed_sha256=embed_sha,
                expected_rerank_sha256=rerank_sha,
                idle_unload_seconds=10.0,
            )
        )
        out = rt.embed_texts(["hello world"])
        assert len(out) == 1 and len(out[0]) == 4
        assert rt.is_loaded is True
        assert rt.active_embed_model_id == rt.config.embed_model

        scores = rt.rerank("hello", ["hello world", "other doc"])
        assert len(scores) == 2 and scores[0] > scores[1]
        assert rt.rerank("hello", []) == []

        verified = verify_cached_models(
            cache_dir,
            expected_embed_sha256=embed_sha,
            expected_rerank_sha256=rerank_sha,
        )
        assert verified["embed_sha256"] == embed_sha
        assert verified["rerank_sha256"] == rerank_sha

        assert rt.maybe_unload_idle(now=rt._last_used_monotonic + 1.0) is False
        assert rt.maybe_unload_idle(now=rt._last_used_monotonic + 100.0) is True
        assert rt.is_loaded is False

        # Tampered artifact is flagged by verify_cached_models and raises on embed_texts
        embed_file.write_bytes(b"corrupted")
        bad = verify_cached_models(cache_dir, expected_embed_sha256=embed_sha)
        assert bad["ok"] is False
        with pytest.raises(ModelIntegrityError):
            rt.embed_texts(["trigger tamper check"])

    def test_extract_l1_query_window_linear_expansion(self) -> None:
        sentences = [
            f"Background sentence number {i} discussing general architecture patterns."
            for i in range(12)
        ]
        sentences[6] = (
            "The sqlite-vec int8 partition key keeps local vector latency under fifteen milliseconds."
        )
        sentences[7] = "Exact float32 cosine rescoring preserves recall at ten."
        body = " ".join(sentences)

        window = extract_l1_query_window(body, "sqlite-vec int8 partition key", max_tokens=45)
        assert "sqlite-vec int8 partition key" in window
        assert len(window) < len(body)

        # Query with no matching terms falls back cleanly to leading text
        fallback = extract_l1_query_window(body, "zzzznonexistentterm", max_tokens=30)
        assert "Background sentence number 0" in fallback

    def test_mcp_server_cache_invalidation_and_bundled_docs(self) -> None:
        srv = create_mcp_server()
        assert srv is not None

        class _FakeSession:
            pass

        sess = _FakeSession()
        _set_cached_roots(sess, ("file:///tmp/repo",))
        assert _get_cached_roots(sess) == ("file:///tmp/repo",)
        invalidate_session_roots(sess)
        assert _get_cached_roots(sess) is None

        # Non-weakrefable fallback object (e.g. int/tuple) also works cleanly
        _set_cached_roots(42, ("file:///tmp/fallback",))
        assert _get_cached_roots(42) == ("file:///tmp/fallback",)
        invalidate_session_roots(42)
        assert _get_cached_roots(42) is None

        # Exercise bundled docs helpers directly (named topic, section heading, missing)
        assert "reference" in tools_docs.list_bundled_doc_topics()
        doc = tools_docs.read_bundled_doc("reference")
        assert doc and "Archivist" in doc
        assert tools_docs.read_bundled_doc("definitely-nonexistent-section-xyz") is None
