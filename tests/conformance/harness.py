"""Language-agnostic black-box protocol harness for Archivist (`SPEC-017`).

Strictly ZERO imports from ``archivist`` or ``archivist.*``.
All interactions occur exclusively over external OS/protocol boundaries:
  - CLI subprocesses (``ARCHIVIST_BIN``)
  - MCP ``stdio`` JSON-RPC 2.0 (``ARCHIVIST_MCP_CMD`` + ``ARCHIVIST_DAEMON_CMD``)
  - MCP Streamable HTTP ``/mcp`` and REST ``/health``, ``/metrics``, ``/admin/*``
    (``ARCHIVIST_HTTP_URL`` or spawned via ``ARCHIVIST_HTTP_CMD``)

A Stage 2 Rust binary/server can be verified against this exact suite by
setting those environment variables to point at the Rust binary.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_HIST_BUCKET_INF_RE = re.compile(
    r'^(?P<name>[a-zA-Z0-9_:]+)_bucket\{(?P<labels>[^}]*le="\+Inf"[^}]*)\}\s+(?P<val>[0-9.eE+-]+)$'
)
_HIST_COUNT_RE = re.compile(
    r"^(?P<name>[a-zA-Z0-9_:]+)_count(?:\{(?P<labels>[^}]*)\})?\s+(?P<val>[0-9.eE+-]+)$"
)


def _split_cmd(raw: str, default: list[str]) -> list[str]:
    text = raw.strip()
    if not text:
        return list(default)
    parts = shlex.split(text)
    if not parts:
        return list(default)
    return parts


def validate_http_url(url: str) -> str:
    """Validate that an external HTTP target URL uses http/https with a host."""
    cleaned = url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid ARCHIVIST_HTTP_URL: {url!r}")
    if parsed.username or parsed.password:
        raise ValueError("ARCHIVIST_HTTP_URL must not embed credentials in the URL")
    return cleaned


def find_free_loopback_port() -> int:
    """Allocate an ephemeral TCP port on 127.0.0.1."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass(frozen=True)
class TargetConfig:
    """Resolved black-box target commands and endpoints."""

    cli_cmd: tuple[str, ...]
    mcp_cmd: tuple[str, ...]
    daemon_cmd: tuple[str, ...]
    http_url: str | None
    http_cmd_template: str
    http_api_key: str
    http_admin_api_key: str

    @classmethod
    def from_env(cls) -> TargetConfig:
        py = sys.executable
        cli_cmd = tuple(
            _split_cmd(os.environ.get("ARCHIVIST_BIN", ""), [py, "-m", "archivist.cli.main"])
        )
        mcp_cmd = tuple(
            _split_cmd(
                os.environ.get("ARCHIVIST_MCP_CMD", ""),
                [py, "-m", "archivist.app.stdio_shim"],
            )
        )
        daemon_cmd = tuple(
            _split_cmd(
                os.environ.get("ARCHIVIST_DAEMON_CMD", ""),
                [py, "-m", "archivist.app.daemon"],
            )
        )
        raw_url = os.environ.get("ARCHIVIST_HTTP_URL", "").strip()
        http_url = validate_http_url(raw_url) if raw_url else None
        http_cmd_template = os.environ.get(
            "ARCHIVIST_HTTP_CMD",
            f"{shlex.quote(py)} -m uvicorn archivist.app.main:app "
            "--host 127.0.0.1 --port {port} --log-level warning",
        )
        return cls(
            cli_cmd=cli_cmd,
            mcp_cmd=mcp_cmd,
            daemon_cmd=daemon_cmd,
            http_url=http_url,
            http_cmd_template=http_cmd_template,
            http_api_key=os.environ.get("ARCHIVIST_HTTP_API_KEY", "conformance-mcp-client-key-001"),
            http_admin_api_key=os.environ.get(
                "ARCHIVIST_HTTP_ADMIN_API_KEY", "conformance-admin-operator-key-999"
            ),
        )


def run_cli(
    config: TargetConfig,
    args: list[str],
    *,
    env_overrides: dict[str, str] | None = None,
    stdin_text: str | None = None,
    timeout_s: float = 30.0,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Invoke the Archivist CLI binary strictly as an external subprocess."""
    env = dict(os.environ)
    env.setdefault("ARCHIVIST_LOCAL_EMBED_OFFLINE", "1")
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [*config.cli_cmd, *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=env,
        cwd=str(cwd) if cwd is not None else None,
        check=False,
    )


class DaemonProcess:
    """Manages an isolated ``archivistd`` Unix-socket daemon subprocess."""

    def __init__(
        self,
        config: TargetConfig,
        *,
        socket_path: Path,
        db_path: Path,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.config = config
        self.socket_path = socket_path
        self.db_path = db_path
        self.extra_env = dict(extra_env or {})
        self.proc: subprocess.Popen[bytes] | None = None

    def start(self, *, timeout_s: float = 15.0) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self.socket_path.parent, 0o700)
        env = dict(os.environ)
        env["ARCHIVIST_LOCAL_EMBED_OFFLINE"] = "1"
        env["ARCHIVIST_LOCAL_DB"] = str(self.db_path)
        env["ARCHIVIST_TOOLSET"] = "coding"
        env.update(self.extra_env)

        cmd = [
            *self.config.daemon_cmd,
            "--socket",
            str(self.socket_path),
            "--db",
            str(self.db_path),
            "--offline-embed",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    err = (self.proc.stderr.read() if self.proc.stderr else b"").decode(
                        "utf-8", errors="replace"
                    )
                    raise RuntimeError(f"Daemon exited early (rc={self.proc.returncode}): {err}")
                if self.socket_path.exists():
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    try:
                        sock.settimeout(0.5)
                        sock.connect(str(self.socket_path))
                        sock.close()
                        return
                    except OSError:
                        sock.close()
                time.sleep(0.05)
            raise TimeoutError(
                f"Daemon socket {self.socket_path} did not become ready in {timeout_s}s"
            )
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=3.0)
        finally:
            if self.proc.stdout:
                self.proc.stdout.close()
            if self.proc.stderr:
                self.proc.stderr.close()
            self.proc = None


class StdioMcpClient:
    """Black-box MCP JSON-RPC 2.0 client speaking over subprocess ``stdio``."""

    def __init__(
        self,
        config: TargetConfig,
        *,
        socket_path: Path,
        db_path: Path,
        extra_env: dict[str, str] | None = None,
        roots: list[dict[str, str]] | None = None,
    ) -> None:
        self.config = config
        self.socket_path = socket_path
        self.db_path = db_path
        self.extra_env = dict(extra_env or {})
        self.roots: list[dict[str, str]] = list(roots or [])
        self.roots_requests_received: int = 0
        self.proc: subprocess.Popen[bytes] | None = None
        self._stdout_queue: queue.Queue[bytes | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._next_id = 1
        self.raw_stdout_lines: list[bytes] = []

    def __enter__(self) -> StdioMcpClient:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def start(self) -> None:
        env = dict(os.environ)
        env["ARCHIVIST_LOCAL_EMBED_OFFLINE"] = "1"
        env["ARCHIVIST_LOCAL_DB"] = str(self.db_path)
        env["ARCHIVIST_TOOLSET"] = "coding"
        env.update(self.extra_env)

        cmd = [
            *self.config.mcp_cmd,
            "--socket",
            str(self.socket_path),
            "--db",
            str(self.db_path),
            "--offline-embed",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )

        def _reader() -> None:
            assert self.proc is not None and self.proc.stdout is not None
            try:
                for line in self.proc.stdout:
                    self._stdout_queue.put(line)
            finally:
                self._stdout_queue.put(None)

        self._reader_thread = threading.Thread(target=_reader, daemon=True)
        self._reader_thread.start()

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            if self.proc.poll() is None:
                try:
                    self.proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=2.0)
        finally:
            if self.proc.stdout:
                self.proc.stdout.close()
            if self.proc.stderr:
                self.proc.stderr.close()
            self.proc = None

    def _send(self, payload: dict[str, Any]) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        self.proc.stdin.write(raw)
        self.proc.stdin.flush()

    def _recv(self, *, timeout_s: float = 15.0) -> dict[str, Any]:
        try:
            line = self._stdout_queue.get(timeout=timeout_s)
        except queue.Empty as exc:
            raise TimeoutError(f"Timed out waiting {timeout_s}s for MCP stdio response") from exc
        if line is None:
            stderr_text = ""
            if self.proc is not None and self.proc.stderr is not None:
                stderr_text = self.proc.stderr.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"MCP stdio server closed stdout unexpectedly. stderr={stderr_text}")
        self.raw_stdout_lines.append(line)
        # Strict JSON-RPC stdout cleanliness check: ZERO stray non-JSON bytes allowed.
        decoded = line.decode("utf-8")
        try:
            msg = json.loads(decoded)
        except json.JSONDecodeError as exc:
            raise AssertionError(
                f"Non-JSON-RPC stray output detected on MCP stdout: {decoded!r}"
            ) from exc
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            raise AssertionError(f"Non-JSON-RPC 2.0 message on stdout: {msg!r}")
        return msg

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float = 15.0,
    ) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        self._send(payload)
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = max(0.1, deadline - time.monotonic())
            msg = self._recv(timeout_s=remaining)
            # Handle server-initiated MCP JSON-RPC requests (e.g. roots/list).
            if "method" in msg and "id" in msg:
                if msg["method"] == "roots/list":
                    self.roots_requests_received += 1
                    self._send(
                        {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "result": {"roots": list(self.roots)},
                        }
                    )
                    continue
                self._send(
                    {
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "error": {"code": -32601, "message": f"Unsupported method {msg['method']}"},
                    }
                )
                continue
            if msg.get("id") == req_id:
                return msg

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._send(payload)

    def initialize(
        self,
        *,
        client_name: str = "archivist-conformance",
        protocol_version: str = "2025-03-26",
    ) -> dict[str, Any]:
        capabilities: dict[str, Any] = {}
        if self.roots:
            capabilities["roots"] = {"listChanged": False}
        resp = self.request(
            "initialize",
            {
                "protocolVersion": protocol_version,
                "capabilities": capabilities,
                "clientInfo": {"name": client_name, "version": "1.0.0"},
            },
        )
        assert "result" in resp, f"initialize failed: {resp}"
        self.notify("notifications/initialized")
        return resp["result"]

    def list_tools(self) -> list[dict[str, Any]]:
        resp = self.request("tools/list", {})
        assert "result" in resp, f"tools/list failed: {resp}"
        return list(resp["result"]["tools"])

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self.request("tools/call", {"name": name, "arguments": arguments})

    def call_tool_json(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        resp = self.call_tool(name, arguments)
        assert "result" in resp, f"tools/call({name}) returned error: {resp}"
        content = resp["result"].get("content") or []
        assert content and isinstance(content[0], dict), f"Empty tool content: {resp}"
        return json.loads(content[0]["text"])

    def list_resources(self) -> list[dict[str, Any]]:
        resp = self.request("resources/list", {})
        assert "result" in resp, f"resources/list failed: {resp}"
        return list(resp["result"]["resources"])

    def list_resource_templates(self) -> list[dict[str, Any]]:
        resp = self.request("resources/templates/list", {})
        assert "result" in resp, f"resources/templates/list failed: {resp}"
        return list(resp["result"]["resourceTemplates"])

    def read_resource(self, uri: str) -> dict[str, Any]:
        return self.request("resources/read", {"uri": uri})

    def list_prompts(self) -> list[dict[str, Any]]:
        resp = self.request("prompts/list", {})
        assert "result" in resp, f"prompts/list failed: {resp}"
        return list(resp["result"]["prompts"])

    def get_prompt(self, name: str, arguments: dict[str, str] | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"name": name}
        if arguments is not None:
            params["arguments"] = arguments
        resp = self.request("prompts/get", params)
        assert "result" in resp, f"prompts/get({name}) failed: {resp}"
        return resp["result"]


class HttpMcpRestClient:
    """Pure-stdlib HTTP client for Streamable HTTP ``/mcp`` and REST endpoints."""

    def __init__(self, base_url: str, *, default_api_key: str = "") -> None:
        self.base_url = validate_http_url(base_url)
        self.default_api_key = default_api_key
        self.session_id: str | None = None
        self._next_id = 1

    def raw_request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        api_key: str | None = None,
        timeout_s: float = 15.0,
    ) -> tuple[int, dict[str, str], str]:
        hdrs: dict[str, str] = {}
        key = self.default_api_key if api_key is None else api_key
        if key:
            hdrs["Authorization"] = f"Bearer {key}"
        if headers:
            hdrs.update(headers)
        if not path.startswith("/"):
            raise ValueError(f"HTTP request path must start with '/': {path!r}")
        url = f"{self.base_url}{path}"
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"Unsupported URL scheme: {url!r}")
        req = urllib.request.Request(url, data=body, headers=hdrs, method=method)  # noqa: S310
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
                return (
                    int(resp.status),
                    {k.lower(): v for k, v in resp.headers.items()},
                    resp.read().decode("utf-8", errors="replace"),
                )
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            return (
                int(exc.code),
                {k.lower(): v for k, v in exc.headers.items()},
                err_body,
            )

    def get_health(self) -> tuple[int, dict[str, Any]]:
        status, _, body = self.raw_request("GET", "/health", api_key="")
        return status, json.loads(body) if body else {}

    def get_metrics(self, *, api_key: str | None = None) -> tuple[int, str]:
        status, _, body = self.raw_request("GET", "/metrics", api_key=api_key)
        return status, body

    def mcp_post(
        self,
        payload: dict[str, Any],
        *,
        api_key: str | None = None,
        session_id: str | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any] | None]:
        hdrs = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        sid = session_id if session_id is not None else self.session_id
        if sid:
            hdrs["Mcp-Session-Id"] = sid
        status, resp_hdrs, text = self.raw_request(
            "POST",
            "/mcp",
            body=json.dumps(payload).encode("utf-8"),
            headers=hdrs,
            api_key=api_key,
        )
        parsed: dict[str, Any] | None = None
        stripped = text.strip()
        if stripped:
            if stripped.startswith(("event:", "data:")):
                for line in stripped.splitlines():
                    if line.startswith("data:"):
                        data_part = line[5:].strip()
                        if data_part:
                            parsed = json.loads(data_part)
                            break
            else:
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    parsed = {"raw": stripped}
        return status, resp_hdrs, parsed

    def mcp_initialize(self) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        status, hdrs, body = self.mcp_post(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "archivist-http-conformance", "version": "1.0.0"},
                },
            }
        )
        assert status == 200, f"HTTP MCP initialize failed ({status}): {body}"
        sid = hdrs.get("mcp-session-id")
        assert sid, f"HTTP MCP initialize missing Mcp-Session-Id header: {hdrs}"
        self.session_id = sid
        notif_status, _, _ = self.mcp_post(
            {"jsonrpc": "2.0", "method": "notifications/initialized"}
        )
        assert notif_status in (200, 202, 204), f"notifications/initialized returned {notif_status}"
        assert body is not None and "result" in body
        return body["result"]

    def mcp_list_tools(self) -> list[dict[str, Any]]:
        req_id = self._next_id
        self._next_id += 1
        status, _, body = self.mcp_post(
            {"jsonrpc": "2.0", "id": req_id, "method": "tools/list", "params": {}}
        )
        assert status == 200 and body and "result" in body, f"HTTP tools/list failed: {body}"
        return list(body["result"]["tools"])

    def mcp_call_tool_json(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        status, _, body = self.mcp_post(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        assert status == 200 and body and "result" in body, (
            f"HTTP tools/call({name}) failed ({status}): {body}"
        )
        content = body["result"].get("content") or []
        assert content, f"Empty HTTP tool content for {name}: {body}"
        return json.loads(content[0]["text"])


class HttpServerProcess:
    """Spawns an isolated local HTTP server on 127.0.0.1:<free_port>."""

    def __init__(
        self,
        config: TargetConfig,
        *,
        work_dir: Path,
    ) -> None:
        self.config = config
        self.work_dir = work_dir
        self.port = find_free_loopback_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen[bytes] | None = None

    def start(self, *, timeout_s: float = 20.0) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        local_db = self.work_dir / "http_local.db"
        graph_db = self.work_dir / "http_graph.db"
        backup_dir = self.work_dir / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)

        env = dict(os.environ)
        env.update(
            {
                "QDRANT_URL": "",
                "SQLITE_PATH": str(graph_db),
                "BACKUP_DIR": str(backup_dir),
                "ARCHIVIST_LOCAL_DB": str(local_db),
                "ARCHIVIST_LOCAL_EMBED_OFFLINE": "1",
                "ARCHIVIST_V3_REPOSITORY_ENABLED": "1",
                "ARCHIVIST_STORAGE_BACKEND": "sqlite",
                "ARCHIVIST_TOOLSET": "coding",
                "ARCHIVIST_API_KEY": self.config.http_api_key,
                "ARCHIVIST_ADMIN_API_KEY": self.config.http_admin_api_key,
                "METRICS_ENABLED": "true",
                "METRICS_AUTH_EXEMPT": "true",
                "MCP_SSE_ENABLED": "false",
            }
        )
        cmd_str = self.config.http_cmd_template.format(port=self.port)
        cmd = shlex.split(cmd_str)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        client = HttpMcpRestClient(self.base_url)
        try:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    err = (self.proc.stderr.read() if self.proc.stderr else b"").decode(
                        "utf-8", errors="replace"
                    )
                    out = (self.proc.stdout.read() if self.proc.stdout else b"").decode(
                        "utf-8", errors="replace"
                    )
                    raise RuntimeError(
                        f"HTTP server exited early (rc={self.proc.returncode}): "
                        f"stderr={err!r} stdout={out!r}"
                    )
                try:
                    status, payload = client.get_health()
                    if status == 200 and payload.get("status") == "healthy":
                        return
                except (OSError, ValueError):
                    pass
                time.sleep(0.1)
            raise TimeoutError(
                f"HTTP server at {self.base_url} did not become healthy in {timeout_s}s"
            )
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=3.0)
        finally:
            if self.proc.stdout:
                self.proc.stdout.close()
            if self.proc.stderr:
                self.proc.stderr.close()
            self.proc = None


def _strip_le_label(labels: str) -> str:
    parts = [p.strip() for p in labels.split(",") if p.strip()]
    kept = [p for p in parts if not p.startswith("le=")]
    return ",".join(sorted(kept))


def assert_prometheus_histogram_invariant(metrics_text: str) -> int:
    """Verify every Prometheus histogram satisfies ``bucket{le="+Inf"} == _count``."""
    infs: dict[tuple[str, str], float] = {}
    counts: dict[tuple[str, str], float] = {}
    for raw in metrics_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m_inf = _HIST_BUCKET_INF_RE.match(line)
        if m_inf:
            infs[(m_inf.group("name"), _strip_le_label(m_inf.group("labels")))] = float(
                m_inf.group("val")
            )
            continue
        m_cnt = _HIST_COUNT_RE.match(line)
        if m_cnt:
            counts[(m_cnt.group("name"), _strip_le_label(m_cnt.group("labels") or ""))] = float(
                m_cnt.group("val")
            )
    assert len(infs) > 0, (
        "Expected at least one Prometheus histogram with le='+Inf' bucket in /metrics"
    )
    for key, inf_val in infs.items():
        assert key in counts, f"Histogram {key} missing _count series"
        assert abs(inf_val - counts[key]) < 1e-9, (
            f"Prometheus histogram invariant broken for {key}: +Inf={inf_val} != _count={counts[key]}"
        )
    return len(infs)
