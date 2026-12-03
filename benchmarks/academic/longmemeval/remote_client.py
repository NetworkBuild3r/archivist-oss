"""Remote MCP Streamable HTTP client for live Archivist LongMemEval benchmarking.

Targets live Archivist deployments exposing:
  - ``POST {archivist_url}/mcp``     — MCP Streamable HTTP JSON-RPC 2.0 (2025-03-26)
  - ``GET  {archivist_url}/health``  — Unauthenticated subsystem & version health
  - ``GET  {archivist_url}/metrics`` — Authenticated Prometheus text exposition

Design guarantees:
  - **Strict credential isolation:** ``ARCHIVIST_API_KEY`` is resolved ONLY from
    ``--archivist-api-key`` or the ``ARCHIVIST_API_KEY`` environment variable, is
    sent ONLY to ``--archivist-url`` (never ``/health``), NEVER falls back to
    ``OPENAI_API_KEY``, and is NEVER logged or serialized in reports/manifests/caches.
  - **Thread-safe & concurrency-safe sessions:** Each worker task/thread opens an
    isolated :class:`RemoteMcpSession` carrying its own ``Mcp-Session-Id`` and
    JSON-RPC sequence counter, with transparent session re-initialization on expiry.
  - **Dual framing:** Cleanly parses both ``application/json`` and
    ``text/event-stream`` (SSE ``data:`` frames) MCP responses.
  - **Async outbox drain awareness:** Supports best-effort Prometheus ``/metrics``
    polling (``archivist_outbox_pending`` & ``archivist_outbox_lag_seconds``) plus
    configurable settle/fallback waiting so retrieval never races Qdrant indexing.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote, urlparse

import httpx

logger = logging.getLogger("archivist.benchmark.remote_mcp")

MCP_PROTOCOL_VERSION = "2025-03-26"
DEFAULT_REMOTE_AGENT_ID = "longmemeval-bench"
DEFAULT_NAMESPACE_PREFIX = "lme-bench"
DEFAULT_REMOTE_RETRIEVAL_TOOL = "get_context"
VALID_REMOTE_RETRIEVAL_TOOLS: tuple[str, ...] = ("get_context", "search")
DEFAULT_OUTBOX_WAIT_SECONDS = 2.5
DEFAULT_OUTBOX_POLL_TIMEOUT = 15.0
DEFAULT_OUTBOX_POLL_INTERVAL = 0.5

_IDEMPOTENT_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
# Non-idempotent writes (archivist_store) MUST NOT retry 408/500/502/503/504 because the
# server may have already committed a new UUID to Postgres+outbox before the failure.
# Only 429 (pre-dispatch rate limit) is safe to retry automatically.
_NON_IDEMPOTENT_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429})
_HEALTH_SOFT_UNAVAILABLE_STATUS_CODES: frozenset[int] = frozenset(
    {301, 302, 303, 307, 308, 401, 403, 404}
)
_PRE_DISPATCH_CONNECT_ERRORS: tuple[type[Exception], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
)
_PROM_METRIC_LINE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?[Ii]nf|[Nn]a[Nn])(?:\s+\S+)?$"
)
_BEARER_REDACT_RE = re.compile(r"(?i)\bBearer\s+[^\s,\"';]+")
_COOKIE_REDACT_RE = re.compile(
    r"(?i)\b(set-cookie|cookie|x-api-key|authorization)\s*[:=]\s*[^\r\n;,]+"
)


def _sanitize_error_snippet(
    text: str,
    *,
    secrets: Sequence[str] = (),
    max_len: int = 160,
) -> str:
    """Scrub secrets, bearer tokens, and cookie headers from an upstream error snippet."""
    cleaned = (text or "").replace("\r", " ").replace("\n", " ").strip()
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _BEARER_REDACT_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _COOKIE_REDACT_RE.sub(r"\1=[REDACTED]", cleaned)
    if len(cleaned) > max_len:
        return cleaned[: max(0, max_len - 3)] + "..."
    return cleaned


class RemoteMcpError(RuntimeError):
    """Base error raised by the remote Archivist MCP benchmark client."""


class McpAuthError(RemoteMcpError):
    """Raised on HTTP 401/403 from the remote Archivist MCP endpoint (non-retryable)."""


class McpSessionExpiredError(RemoteMcpError):
    """Raised when the remote MCP server reports an unknown/expired session."""


class McpProtocolError(RemoteMcpError):
    """Raised on malformed JSON-RPC/SSE framing or JSON-RPC error responses."""


class McpToolError(RemoteMcpError):
    """Raised when an MCP tool call returns ``isError=true`` or an error payload."""


def normalize_archivist_url(url: str) -> str:
    """Validate and normalize a remote Archivist base URL without credentials.

    - Requires ``http://`` or ``https://`` scheme and non-empty hostname.
    - Strips embedded ``user:pass@`` credentials, query strings, and fragments so
      secrets can never leak into logs, manifests, or cache keys.
    - Strips trailing ``/`` and optional trailing ``/mcp`` so both
      ``http://127.0.0.1:3100`` and ``https://mcp-archivist.example.com/mcp``
      resolve cleanly to ``{base}/mcp``, ``{base}/health``, and ``{base}/metrics``.
    """
    raw = (url or "").strip()
    if not raw:
        raise ValueError("Archivist URL must not be empty")
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(
            f"Unsupported Archivist URL scheme {scheme!r}; only http:// and https:// are allowed"
        )
    host = (parsed.hostname or "").lower()
    if not host:
        # Never echo raw input here: it may contain embedded user:pass@ credentials.
        raise ValueError("Invalid Archivist URL: missing hostname")
    port = parsed.port
    netloc = f"[{host}]" if ":" in host else host
    if port is not None and not (
        (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    ):
        netloc = f"{netloc}:{port}"
    raw_path = parsed.path or ""
    decoded_segments = [unquote(seg) for seg in raw_path.split("/") if seg]
    if any(seg in (".", "..") or ".." in seg for seg in decoded_segments):
        raise ValueError("Invalid Archivist URL: path traversal ('..') segments are not allowed")
    path = raw_path.rstrip("/")
    if path.endswith("/mcp"):
        path = path[: -len("/mcp")]
    return f"{scheme}://{netloc}{path}"


@dataclass(frozen=True)
class RemoteArchivistConfig:
    """Validated configuration for benchmarking a live remote Archivist deployment."""

    base_url_sanitized: str
    api_key: str = field(default="", repr=False)
    agent_id: str = DEFAULT_REMOTE_AGENT_ID
    namespace_prefix: str = DEFAULT_NAMESPACE_PREFIX
    retrieval_tool: str = DEFAULT_REMOTE_RETRIEVAL_TOOL
    min_score: float | None = None
    outbox_wait_seconds: float = DEFAULT_OUTBOX_WAIT_SECONDS
    outbox_poll_timeout: float = DEFAULT_OUTBOX_POLL_TIMEOUT
    outbox_poll_interval: float = DEFAULT_OUTBOX_POLL_INTERVAL
    keep_namespaces: bool = False
    use_index_context: bool = False
    timeout_s: float = 60.0
    max_retries: int = 3
    retry_base_delay_s: float = 0.5
    tool_surface: str = "legacy"  # "legacy" (core archivist_*) or "fleet" (consolidated memory_*)

    @classmethod
    def resolve(
        cls,
        *,
        archivist_url: str,
        archivist_api_key: str | None = None,
        agent_id: str = DEFAULT_REMOTE_AGENT_ID,
        namespace_prefix: str = DEFAULT_NAMESPACE_PREFIX,
        retrieval_tool: str = DEFAULT_REMOTE_RETRIEVAL_TOOL,
        min_score: float | None = None,
        outbox_wait_seconds: float = DEFAULT_OUTBOX_WAIT_SECONDS,
        outbox_poll_timeout: float = DEFAULT_OUTBOX_POLL_TIMEOUT,
        outbox_poll_interval: float = DEFAULT_OUTBOX_POLL_INTERVAL,
        keep_namespaces: bool = False,
        use_index_context: bool = False,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        retry_base_delay_s: float = 0.5,
        environ: Mapping[str, str] | None = None,
    ) -> RemoteArchivistConfig:
        """Resolve CLI flags + ``ARCHIVIST_API_KEY`` with strict credential isolation.

        NEVER reads ``OPENAI_API_KEY`` or ``ARCHIVIST_EVAL_*`` variables.
        """
        env = os.environ if environ is None else environ
        base_sanitized = normalize_archivist_url(archivist_url)

        # Strictly isolated: ONLY explicit CLI arg or ARCHIVIST_API_KEY env var.
        resolved_key = (archivist_api_key or "").strip() or env.get("ARCHIVIST_API_KEY", "").strip()

        eff_tool = (retrieval_tool or DEFAULT_REMOTE_RETRIEVAL_TOOL).strip().lower()
        if eff_tool not in VALID_REMOTE_RETRIEVAL_TOOLS:
            raise ValueError(
                f"Invalid --remote-retrieval-tool {retrieval_tool!r}; "
                f"valid: {VALID_REMOTE_RETRIEVAL_TOOLS}"
            )

        eff_agent = (agent_id or DEFAULT_REMOTE_AGENT_ID).strip() or DEFAULT_REMOTE_AGENT_ID
        eff_prefix = re.sub(
            r"[^a-zA-Z0-9._-]",
            "-",
            (namespace_prefix or DEFAULT_NAMESPACE_PREFIX).strip(),
        ).strip("-")
        if not eff_prefix:
            eff_prefix = DEFAULT_NAMESPACE_PREFIX

        eff_min_score: float | None = None
        if min_score is not None:
            val = float(min_score)
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"--remote-min-score must be in [0.0, 1.0], got {min_score!r}")
            eff_min_score = val

        return cls(
            base_url_sanitized=base_sanitized,
            api_key=resolved_key,
            agent_id=eff_agent,
            namespace_prefix=eff_prefix,
            retrieval_tool=eff_tool,
            min_score=eff_min_score,
            outbox_wait_seconds=max(0.0, float(outbox_wait_seconds)),
            outbox_poll_timeout=max(0.0, float(outbox_poll_timeout)),
            outbox_poll_interval=max(0.05, float(outbox_poll_interval)),
            keep_namespaces=bool(keep_namespaces),
            use_index_context=bool(use_index_context),
            timeout_s=max(1.0, float(timeout_s)),
            max_retries=max(1, int(max_retries)),
            retry_base_delay_s=max(0.01, float(retry_base_delay_s)),
        )

    @property
    def mcp_url(self) -> str:
        return f"{self.base_url_sanitized}/mcp"

    @property
    def health_url(self) -> str:
        return f"{self.base_url_sanitized}/health"

    @property
    def metrics_url(self) -> str:
        return f"{self.base_url_sanitized}/metrics"

    def make_question_namespace(self, run_id: str, question_idx: int) -> str:
        """Build a deterministic per-question scratch namespace: ``{prefix}-{run_id}-q{idx:04d}``."""
        safe_run = re.sub(r"[^a-zA-Z0-9._-]", "-", run_id.strip()).strip("-") or "run"
        return f"{self.namespace_prefix}-{safe_run}-q{question_idx:04d}"

    def to_provenance_dict(
        self,
        health_snapshot: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return strictly secret-free provenance metadata for JSON/Markdown reports."""
        prov: dict[str, Any] = {
            "archivist_url": self.base_url_sanitized,
            "agent_id": self.agent_id,
            "namespace_prefix": self.namespace_prefix,
            "retrieval_tool": self.retrieval_tool,
            "min_score": self.min_score,
            "outbox_wait_seconds": self.outbox_wait_seconds,
            "outbox_poll_timeout": self.outbox_poll_timeout,
            "keep_namespaces": self.keep_namespaces,
            "auth_configured": bool(self.api_key),
        }
        if health_snapshot:
            subsystems_raw = health_snapshot.get("subsystems")
            subsystems_clean: dict[str, Any] = {}
            if isinstance(subsystems_raw, Mapping):
                for name, entry in sorted(subsystems_raw.items()):
                    if isinstance(entry, Mapping):
                        subsystems_clean[str(name)] = {
                            "healthy": bool(entry.get("healthy", False)),
                            "detail": str(entry.get("detail") or ""),
                        }
                    else:
                        subsystems_clean[str(name)] = {"healthy": bool(entry)}
            resolved_status = str(
                health_snapshot.get("health_status") or health_snapshot.get("status") or "unknown"
            )
            prov["health_status"] = resolved_status
            health_entry: dict[str, Any] = {
                "status": str(health_snapshot.get("status") or resolved_status),
                "health_status": resolved_status,
                "service": str(health_snapshot.get("service") or "archivist"),
                "version": str(health_snapshot.get("version") or "unknown"),
                "subsystems": subsystems_clean,
                "timestamp": str(health_snapshot.get("timestamp") or ""),
            }
            if "http_status" in health_snapshot:
                health_entry["http_status"] = int(health_snapshot["http_status"])
            if health_snapshot.get("detail"):
                health_entry["detail"] = str(health_snapshot["detail"])
            prov["health"] = health_entry
        return prov


@dataclass(frozen=True)
class OutboxMetricsSnapshot:
    """Parsed Prometheus outbox gauge readings from ``GET /metrics``."""

    pending: float | None
    lag_seconds: float | None

    @property
    def is_known(self) -> bool:
        return self.pending is not None or self.lag_seconds is not None

    @property
    def is_drained(self) -> bool:
        if not self.is_known:
            return False
        pending_ok = self.pending is None or self.pending <= 0.0
        lag_ok = self.lag_seconds is None or self.lag_seconds <= 0.0
        return pending_ok and lag_ok


def parse_outbox_metrics(metrics_text: str) -> OutboxMetricsSnapshot:
    """Extract ``archivist_outbox_pending`` and ``archivist_outbox_lag_seconds`` from Prometheus text."""
    pending_vals: list[float] = []
    lag_vals: list[float] = []
    for raw_line in (metrics_text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_METRIC_LINE_RE.match(line)
        if not match:
            continue
        name = match.group("name")
        if name not in ("archivist_outbox_pending", "archivist_outbox_lag_seconds"):
            continue
        try:
            val = float(match.group("value"))
        except ValueError:
            continue
        if name == "archivist_outbox_pending":
            pending_vals.append(val)
        else:
            lag_vals.append(val)
    return OutboxMetricsSnapshot(
        pending=sum(pending_vals) if pending_vals else None,
        lag_seconds=max(lag_vals) if lag_vals else None,
    )


def _is_session_error_text(text: str) -> bool:
    lower = (text or "").lower()
    return (
        "session" in lower
        and any(
            kw in lower
            for kw in (
                "not found",
                "expired",
                "invalid",
                "missing",
                "terminated",
                "not initialized",
                "unknown",
            )
        )
    ) or "server not initialized" in lower


def _parse_sse_json_frames(body_text: str) -> list[dict[str, Any]]:
    """Parse ``text/event-stream`` response text into JSON-RPC frame dicts."""
    frames: list[dict[str, Any]] = []
    normalized = body_text.replace("\r\n", "\n").replace("\r", "\n")
    data_lines: list[str] = []

    def _flush() -> None:
        if not data_lines:
            return
        payload_str = "\n".join(data_lines).strip()
        data_lines.clear()
        if not payload_str or payload_str == "[DONE]":
            return
        try:
            parsed = json.loads(payload_str)
        except json.JSONDecodeError as exc:
            raise McpProtocolError(
                f"Invalid JSON in MCP SSE data frame: {exc} (snippet={payload_str[:120]!r})"
            ) from exc
        if isinstance(parsed, dict):
            frames.append(parsed)

    for line in normalized.split("\n"):
        if not line:
            _flush()
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            val = line[5:]
            if val.startswith(" "):
                val = val[1:]
            data_lines.append(val)
        # Ignore event:, id:, retry: metadata lines.
    _flush()
    return frames


def parse_mcp_response_body(
    *,
    content_type: str,
    body_text: str,
    expected_id: int | None = None,
) -> dict[str, Any]:
    """Parse a JSON or SSE MCP Streamable HTTP response and return its JSON-RPC ``result``."""
    stripped = (body_text or "").strip()
    if not stripped:
        raise McpProtocolError("Empty response body from MCP server")

    ct_lower = (content_type or "").lower()
    is_sse = "text/event-stream" in ct_lower or (
        "application/json" not in ct_lower and stripped.startswith(("data:", "event:"))
    )

    payload: dict[str, Any] | None = None
    if is_sse:
        frames = _parse_sse_json_frames(body_text)
        if not frames:
            raise McpProtocolError("MCP SSE response contained no JSON-RPC frames")
        if expected_id is not None:
            for frame in frames:
                if frame.get("id") == expected_id:
                    payload = frame
                    break
        if payload is None:
            for frame in reversed(frames):
                if "result" in frame or "error" in frame:
                    payload = frame
                    break
        if payload is None:
            payload = frames[-1]
    else:
        try:
            raw_obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise McpProtocolError(
                f"Invalid JSON from MCP server (content-type={content_type!r}): {exc}"
            ) from exc
        if isinstance(raw_obj, list):
            for item in raw_obj:
                if isinstance(item, dict) and (
                    expected_id is None or item.get("id") == expected_id
                ):
                    payload = item
                    break
            if payload is None:
                raise McpProtocolError("JSON-RPC batch response did not contain matching id")
        elif isinstance(raw_obj, dict):
            payload = raw_obj
        else:
            raise McpProtocolError(f"Expected JSON object from MCP server, got {type(raw_obj)}")

    if "error" in payload and payload["error"] is not None:
        err_obj = payload["error"]
        if isinstance(err_obj, Mapping):
            err_msg = str(err_obj.get("message") or err_obj)
            err_code = err_obj.get("code")
        else:
            err_msg = str(err_obj)
            err_code = None
        if _is_session_error_text(err_msg):
            raise McpSessionExpiredError(f"MCP session error ({err_code}): {err_msg}")
        raise McpProtocolError(f"MCP JSON-RPC error ({err_code}): {err_msg}")

    result = payload.get("result")
    return result if isinstance(result, dict) else {"value": result}


def unpack_mcp_tool_result(
    tool_name: str,
    rpc_result: Mapping[str, Any],
    *,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Extract JSON dict from an MCP ``tools/call`` result ``content[].text``."""
    is_error = bool(rpc_result.get("isError", False))
    content = rpc_result.get("content")
    text_parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, Mapping) and item.get("type") == "text":
                txt = item.get("text")
                if isinstance(txt, str):
                    text_parts.append(txt)
    raw_text = "\n".join(text_parts).strip()

    parsed: dict[str, Any]
    if raw_text:
        try:
            obj = json.loads(raw_text)
            parsed = obj if isinstance(obj, dict) else {"value": obj}
        except json.JSONDecodeError:
            parsed = {"text": raw_text}
    else:
        parsed = {}

    has_error_field = (
        isinstance(parsed.get("error"), str | Mapping)
        and bool(parsed.get("error"))
        and not parsed.get("stored")
        and not parsed.get("deleted")
        and not parsed.get("forgotten")
    )
    store_rejected = (
        tool_name in ("archivist_store", "memory_save") and parsed.get("stored") is False
    )
    if (is_error or has_error_field or store_rejected) and raise_on_error:
        raw_detail = (
            parsed.get("error")
            or parsed.get("message")
            or parsed.get("reason")
            or raw_text
            or "unknown tool error"
        )
        detail = _sanitize_error_snippet(str(raw_detail), max_len=240)
        raise McpToolError(f"MCP tool '{tool_name}' failed: {detail}")
    return parsed


def _parse_retry_after(resp: httpx.Response, default_delay: float) -> float:
    raw = resp.headers.get("retry-after", "").strip()
    if raw:
        try:
            val = float(raw)
            if 0.0 <= val <= 60.0:
                return val
        except ValueError:
            pass
    return default_delay


def _truncate_text_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate *text* to stay within *max_tokens* without breaking UTF-8."""
    from archivist.utils.tokenizer import count_tokens

    if max_tokens <= 0 or not text:
        return ""
    toks = count_tokens(text)
    if toks <= max_tokens:
        return text
    ratio = max_tokens / max(toks, 1)
    clipped = text[: max(1, int(len(text) * ratio))]
    while clipped and count_tokens(clipped) > max_tokens:
        step = max(16, len(clipped) // 10)
        clipped = clipped[: max(0, len(clipped) - step)]
    return clipped.rstrip()


def format_remote_retrieval(
    raw_result: Mapping[str, Any],
    *,
    max_tokens: int,
    memory_id_to_session_id: Mapping[str, str],
) -> tuple[str, list[dict[str, Any]], int]:
    """Normalize remote ``archivist_get_context`` / ``archivist_search`` payload and pack to ``max_tokens``.

    Handles production ``TIERED_CONTEXT_ENABLED=false`` and disabled completion LLM cleanly:
    prefers canonical ``memories[]`` (``{id, text, score, provenance}``), falls back to
    ``sources[]``, appends non-duplicate ``graph_facts[]`` within remaining budget, and maps
    retrieved ``memory_id``s back to exact LongMemEval string ``session_id``s.
    """
    from archivist.utils.tokenizer import count_tokens

    raw_memories = raw_result.get("memories")
    raw_sources = raw_result.get("sources")
    items: list[Mapping[str, Any]] = []
    if isinstance(raw_memories, list) and raw_memories:
        items = [x for x in raw_memories if isinstance(x, Mapping)]
    elif isinstance(raw_sources, list) and raw_sources:
        items = [x for x in raw_sources if isinstance(x, Mapping)]

    # Build lookup from sources[] for any extra fields (date, file_path) not on memories[].
    source_meta_by_id: dict[str, Mapping[str, Any]] = {}
    if isinstance(raw_sources, list):
        for s in raw_sources:
            if isinstance(s, Mapping):
                sid_key = str(s.get("memory_id") or s.get("id") or s.get("qdrant_id") or "").strip()
                if sid_key:
                    source_meta_by_id[sid_key] = s

    normalized_sources: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in items:
        mid = str(row.get("id") or row.get("memory_id") or row.get("qdrant_id") or "").strip()
        if mid and mid in seen_ids:
            continue
        if mid:
            seen_ids.add(mid)
        text = str(row.get("tier_text") or row.get("text") or "").strip()
        raw_prov = row.get("provenance")
        prov: Mapping[str, Any] = raw_prov if isinstance(raw_prov, Mapping) else {}
        src_extra = source_meta_by_id.get(mid, {})
        date_str = str(
            row.get("date")
            or row.get("content_date")
            or src_extra.get("date")
            or prov.get("date")
            or ""
        ).strip()
        file_path = str(
            row.get("file_path") or src_extra.get("file_path") or prov.get("file_path") or ""
        ).strip()
        parent_id = str(
            row.get("parent_id")
            or row.get("source_memory_id")
            or src_extra.get("parent_id")
            or src_extra.get("source_memory_id")
            or prov.get("parent_id")
            or prov.get("source_memory_id")
            or ""
        ).strip()
        session_id = str(
            memory_id_to_session_id.get(mid, "")
            or (memory_id_to_session_id.get(parent_id, "") if parent_id else "")
            or row.get("session_id")
            or prov.get("session_id")
            or ""
        ).strip()
        normalized_sources.append(
            {
                "id": mid,
                "parent_id": parent_id,
                "text": text,
                "tier_text": text,
                "score": float(row.get("score") or 0.0),
                "date": date_str,
                "file_path": file_path,
                "session_id": session_id,
            }
        )

    # Enforce --max-tokens budget strictly on the formatted context passed to the Answer LLM,
    # accounting for "\n\n" block separators so actual_tokens never exceeds budget.
    parts: list[str] = []
    seen_texts: set[str] = set()
    budget = max(1, int(max_tokens))

    def _joined_tokens(candidate_parts: list[str]) -> int:
        return count_tokens("\n\n".join(candidate_parts)) if candidate_parts else 0

    for idx, src in enumerate(normalized_sources, 1):
        body = str(src.get("text") or "").strip()
        if not body:
            continue
        date_str = str(src.get("date") or "").strip()
        header = f"[Memory {idx}" + (f" | date={date_str}" if date_str else "") + "]"
        block = f"{header}\n{body}"
        if _joined_tokens([*parts, block]) <= budget:
            parts.append(block)
            seen_texts.add(body)
        elif not parts:
            # Never drop the top hit completely if a single memory exceeds max_tokens.
            header_tok = count_tokens(header + "\n")
            clipped_body = _truncate_text_to_tokens(body, max(1, budget - header_tok))
            if clipped_body:
                clipped_block = f"{header}\n{clipped_body}"
                if count_tokens(clipped_block) > budget:
                    clipped_block = _truncate_text_to_tokens(clipped_block, budget)
                if clipped_block:
                    parts.append(clipped_block)
                    seen_texts.add(clipped_body)
            break
        else:
            sep_prefix = ("\n\n".join(parts) + "\n\n") if parts else ""
            used_with_sep = count_tokens(sep_prefix)
            remaining = budget - used_with_sep
            if remaining >= 48:
                header_tok = count_tokens(header + "\n")
                clipped_body = _truncate_text_to_tokens(body, max(1, remaining - header_tok))
                if clipped_body:
                    clipped_block = f"{header}\n{clipped_body}"
                    while clipped_body and _joined_tokens([*parts, clipped_block]) > budget:
                        step = max(16, len(clipped_body) // 10)
                        clipped_body = clipped_body[: max(0, len(clipped_body) - step)].rstrip()
                        clipped_block = f"{header}\n{clipped_body}"
                    if clipped_body and _joined_tokens([*parts, clipped_block]) <= budget:
                        parts.append(clipped_block)
            break

    # Optionally append concise graph facts from archivist_get_context if budget permits.
    raw_graph_facts = raw_result.get("graph_facts")
    if isinstance(raw_graph_facts, list) and raw_graph_facts and _joined_tokens(parts) < budget:
        fact_lines: list[str] = []
        for gf in raw_graph_facts:
            ftext = str(gf or "").strip()
            if not ftext or ftext in seen_texts:
                continue
            if any(ftext in st for st in seen_texts):
                continue
            candidate = f"- {ftext}"
            gf_block = "[Knowledge Graph Facts]\n" + "\n".join([*fact_lines, candidate])
            if _joined_tokens([*parts, gf_block]) > budget:
                break
            fact_lines.append(candidate)
            seen_texts.add(ftext)
        if fact_lines:
            parts.append("[Knowledge Graph Facts]\n" + "\n".join(fact_lines))

    context_text = "\n\n".join(parts)
    actual_tokens = count_tokens(context_text) if context_text else 0
    return context_text, normalized_sources, actual_tokens


class RemoteMcpSession:
    """Isolated MCP Streamable HTTP session (one per concurrent worker/question).

    Thread-safe on sequence ID and session-ID updates; handles ``Mcp-Session-Id``
    capture/propagation, JSON + SSE response parsing, 401 fail-fast, transparent
    re-initialization on session expiry, and exponential-backoff retries on 5xx.
    """

    def __init__(
        self,
        config: RemoteArchivistConfig,
        http_client: httpx.AsyncClient,
    ) -> None:
        self.config = config
        self._http = http_client
        self._lock = threading.Lock()
        self._session_id: str | None = None
        self._initialized = False
        self._req_id = 0
        self.server_info: dict[str, Any] = {}

    @property
    def session_id(self) -> str | None:
        with self._lock:
            return self._session_id

    def _next_id(self) -> int:
        with self._lock:
            self._req_id += 1
            return self._req_id

    def _build_headers(self, *, include_session: bool = True) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        if include_session:
            sid = self.session_id
            if sid:
                headers["Mcp-Session-Id"] = sid
        return headers

    def _reset_session(self) -> None:
        with self._lock:
            self._session_id = None
            self._initialized = False

    def _check_auth_or_session_status(self, resp: httpx.Response, *, is_init: bool) -> None:
        if resp.status_code in (401, 403):
            www_auth = _sanitize_error_snippet(
                resp.headers.get("www-authenticate", ""),
                secrets=(self.config.api_key,),
                max_len=180,
            )
            hint = f" (WWW-Authenticate: {www_auth})" if www_auth else ""
            raise McpAuthError(
                f"Remote Archivist MCP authentication failed with HTTP {resp.status_code} "
                f"on {self.config.mcp_url}{hint}. Check --archivist-api-key / ARCHIVIST_API_KEY."
            )
        if not is_init and resp.status_code == 404:
            raise McpSessionExpiredError(
                f"MCP session expired or unknown (HTTP 404 on {self.config.mcp_url})"
            )
        if not is_init and resp.status_code == 400 and _is_session_error_text(resp.text):
            snippet = _sanitize_error_snippet(resp.text, secrets=(self.config.api_key,))
            raise McpSessionExpiredError(
                f"MCP session rejected (HTTP 400 on {self.config.mcp_url}): {snippet}"
            )

    async def _post_rpc(
        self,
        payload: dict[str, Any],
        *,
        is_notification: bool = False,
        is_init: bool = False,
        idempotent: bool = True,
    ) -> tuple[dict[str, Any], httpx.Headers]:
        expected_id = payload.get("id") if isinstance(payload.get("id"), int) else None
        last_err: Exception | None = None
        retryable_statuses = (
            _IDEMPOTENT_RETRYABLE_STATUS_CODES
            if idempotent
            else _NON_IDEMPOTENT_RETRYABLE_STATUS_CODES
        )

        for attempt in range(1, self.config.max_retries + 1):
            try:
                resp = await self._http.post(
                    self.config.mcp_url,
                    json=payload,
                    headers=self._build_headers(include_session=not is_init),
                )
                self._check_auth_or_session_status(resp, is_init=is_init)

                if resp.status_code in retryable_statuses and attempt < self.config.max_retries:
                    delay = _parse_retry_after(
                        resp, self.config.retry_base_delay_s * (2 ** (attempt - 1))
                    )
                    logger.warning(
                        "Remote MCP %s HTTP %d on %s (attempt %d/%d) — retrying in %.2fs",
                        payload.get("method", "rpc"),
                        resp.status_code,
                        self.config.base_url_sanitized,
                        attempt,
                        self.config.max_retries,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue

                if is_notification and resp.status_code in (200, 202, 204):
                    return {}, resp.headers

                if resp.status_code >= 400:
                    snippet = _sanitize_error_snippet(
                        resp.text, secrets=(self.config.api_key,), max_len=200
                    )
                    mut_note = (
                        " (non-idempotent write not retried to avoid orphaning committed memory)"
                        if not idempotent and resp.status_code in _IDEMPOTENT_RETRYABLE_STATUS_CODES
                        else ""
                    )
                    raise McpProtocolError(
                        f"Remote MCP HTTP {resp.status_code} on {self.config.mcp_url}"
                        f"{mut_note}: {snippet}"
                    )

                result = parse_mcp_response_body(
                    content_type=resp.headers.get("content-type", ""),
                    body_text=resp.text,
                    expected_id=expected_id,
                )
                return result, resp.headers

            except (McpAuthError, McpSessionExpiredError, McpProtocolError):
                raise
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_err = exc
                can_retry = idempotent or isinstance(exc, _PRE_DISPATCH_CONNECT_ERRORS)
                if not can_retry:
                    raise RemoteMcpError(
                        f"Non-idempotent MCP {payload.get('method', 'rpc')} to "
                        f"{self.config.mcp_url} failed with ambiguous post-send "
                        f"{type(exc).__name__} (not retried to avoid orphaning committed memory)"
                    ) from exc
                if attempt < self.config.max_retries:
                    delay = self.config.retry_base_delay_s * (2 ** (attempt - 1))
                    logger.warning(
                        "Remote MCP %s transport error on %s (attempt %d/%d: %s) — retrying in %.2fs",
                        payload.get("method", "rpc"),
                        self.config.base_url_sanitized,
                        attempt,
                        self.config.max_retries,
                        type(exc).__name__,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue

        raise RemoteMcpError(
            f"Remote MCP {payload.get('method', 'rpc')} to {self.config.mcp_url} "
            f"failed after {self.config.max_retries} attempts: {last_err}"
        ) from last_err

    async def initialize(self) -> dict[str, Any]:
        """Run MCP Streamable HTTP handshake (``initialize`` + ``notifications/initialized``)."""
        self._reset_session()
        init_payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "archivist-longmemeval", "version": "1.0"},
            },
        }
        result, headers = await self._post_rpc(init_payload, is_init=True, idempotent=True)
        sid = headers.get("mcp-session-id")
        with self._lock:
            self._session_id = sid.strip() if sid else None
            self.server_info = dict(result)

        notif_payload = {
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }
        await self._post_rpc(notif_payload, is_notification=True, idempotent=True)
        with self._lock:
            self._initialized = True
        return result

    async def list_tools(self) -> list[dict[str, Any]]:
        """Invoke ``tools/list`` as an idempotent MCP connectivity/auth verification."""
        if not self._initialized:
            await self.initialize()

        for session_attempt in range(2):
            payload = {
                "jsonrpc": "2.0",
                "id": self._next_id(),
                "method": "tools/list",
                "params": {},
            }
            try:
                rpc_result, headers = await self._post_rpc(payload, idempotent=True)
                new_sid = headers.get("mcp-session-id")
                if new_sid:
                    with self._lock:
                        self._session_id = new_sid.strip()
                raw_tools = rpc_result.get("tools")
                return (
                    [t for t in raw_tools if isinstance(t, dict)]
                    if isinstance(raw_tools, list)
                    else []
                )
            except McpSessionExpiredError:
                if session_attempt == 0:
                    await self.initialize()
                    continue
                raise

        raise RemoteMcpError("MCP tools/list failed after session re-initialization")

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        raise_on_error: bool = True,
        idempotent: bool = True,
    ) -> dict[str, Any]:
        """Invoke an MCP tool with automatic session initialization & expiry recovery."""
        if not self._initialized:
            await self.initialize()

        for session_attempt in range(2):
            payload = {
                "jsonrpc": "2.0",
                "id": self._next_id(),
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
            try:
                rpc_result, headers = await self._post_rpc(payload, idempotent=idempotent)
                new_sid = headers.get("mcp-session-id")
                if new_sid:
                    with self._lock:
                        self._session_id = new_sid.strip()
                return unpack_mcp_tool_result(name, rpc_result, raise_on_error=raise_on_error)
            except McpSessionExpiredError:
                if session_attempt == 0:
                    logger.info(
                        "Remote MCP session expired during %s — re-initializing session",
                        name,
                    )
                    await self.initialize()
                    continue
                raise

        raise RemoteMcpError(f"MCP tool '{name}' failed after session re-initialization")

    async def store(
        self,
        *,
        text: str,
        agent_id: str,
        namespace: str,
        source: str = "longmemeval",
        source_trace: dict[str, Any] | None = None,
        force_skip_conflict_check: bool = True,
        retention_class: str = "standard",
    ) -> dict[str, Any]:
        """Call non-idempotent store (``archivist_store`` or consolidated ``memory_save``)."""
        if (self.config.tool_surface or "legacy").strip().lower() == "fleet":
            fleet_params: dict[str, Any] = {
                "force_skip_conflict_check": force_skip_conflict_check,
                "retention_class": retention_class,
                "source": source,
            }
            if source_trace:
                fleet_params["source_trace"] = source_trace
            res = await self.call_tool(
                "memory_save",
                {
                    "action": "save",
                    "content": text,
                    "namespace": namespace,
                    "params": fleet_params,
                },
                idempotent=False,
            )
        else:
            args: dict[str, Any] = {
                "text": text,
                "agent_id": agent_id,
                "namespace": namespace,
                "force_skip_conflict_check": force_skip_conflict_check,
                "retention_class": retention_class,
                "source": source,
            }
            if source_trace:
                args["source_trace"] = source_trace
            res = await self.call_tool("archivist_store", args, idempotent=False)
        mid = str(res.get("memory_id") or "").strip()
        if res.get("stored") is not True or not mid:
            detail = _sanitize_error_snippet(
                str(res.get("error") or res.get("reason") or res.get("message") or res),
                secrets=(self.config.api_key,),
                max_len=160,
            )
            raise McpToolError(
                f"MCP tool 'archivist_store' did not confirm persistence "
                f"(stored={res.get('stored')!r}, memory_id={mid!r}): {detail}"
            )
        return res

    async def get_context(
        self,
        *,
        agent_id: str,
        task_description: str,
        namespace: str,
        max_tokens: int,
        mode: str = "normal",
        tier_policy: str = "adaptive",
        include_graph: bool = True,
        include_tips: bool = False,
    ) -> dict[str, Any]:
        """Call ``archivist_get_context`` or consolidated ``memory_recall(mode='context')``."""
        if (self.config.tool_surface or "legacy").strip().lower() == "fleet":
            return await self.call_tool(
                "memory_recall",
                {
                    "mode": "context",
                    "query": task_description,
                    "namespace": namespace,
                    "max_tokens": int(max_tokens),
                    "params": {
                        "mode": mode,
                        "tier_policy": tier_policy,
                        "include_graph": bool(include_graph),
                        "include_tips": bool(include_tips),
                        "format_for_prompt": False,
                    },
                },
            )
        args: dict[str, Any] = {
            "agent_id": agent_id,
            "task_description": task_description,
            "namespace": namespace,
            "max_tokens": int(max_tokens),
            "mode": mode,
            "tier_policy": tier_policy,
            "include_graph": bool(include_graph),
            "include_tips": bool(include_tips),
            "format_for_prompt": False,
        }
        return await self.call_tool("archivist_get_context", args)

    async def index(
        self,
        *,
        agent_id: str,
        namespace: str,
    ) -> dict[str, Any]:
        """Call ``archivist_index`` (or ``memory_inspect(view='index')`` on fleet surface)."""
        if (self.config.tool_surface or "legacy").strip().lower() == "fleet":
            return await self.call_tool(
                "memory_inspect",
                {"view": "index", "namespace": namespace},
            )
        return await self.call_tool(
            "archivist_index",
            {"agent_id": agent_id, "namespace": namespace},
        )

    async def search(
        self,
        *,
        query: str,
        agent_id: str,
        namespace: str,
        limit: int = 10,
        max_tokens: int | None = None,
        refine: bool = False,
        tier: str = "l2",
        min_score: float | None = None,
    ) -> dict[str, Any]:
        """Call ``archivist_search`` or consolidated ``memory_recall(mode='search')``."""
        if (self.config.tool_surface or "legacy").strip().lower() == "fleet":
            fleet_params: dict[str, Any] = {"refine": bool(refine), "tier": tier}
            if max_tokens is not None:
                fleet_params["max_tokens"] = int(max_tokens)
            if min_score is not None:
                fleet_params["min_score"] = float(min_score)
            return await self.call_tool(
                "memory_recall",
                {
                    "mode": "search",
                    "query": query,
                    "namespace": namespace,
                    "limit": int(limit),
                    "params": fleet_params,
                },
            )
        args: dict[str, Any] = {
            "query": query,
            "agent_id": agent_id,
            "caller_agent_id": agent_id,
            "namespace": namespace,
            "limit": int(limit),
            "refine": bool(refine),
            "tier": tier,
        }
        if max_tokens is not None:
            args["max_tokens"] = int(max_tokens)
        if min_score is not None:
            args["min_score"] = float(min_score)
        return await self.call_tool("archivist_search", args)

    async def delete(
        self,
        *,
        memory_id: str,
        agent_id: str,
        namespace: str,
        mode: str = "delete",
        reason: str = "longmemeval benchmark cleanup",
    ) -> dict[str, Any]:
        """Call ``archivist_delete`` or consolidated ``memory_forget``."""
        if (self.config.tool_surface or "legacy").strip().lower() == "fleet":
            return await self.call_tool(
                "memory_forget",
                {
                    "memory_id": memory_id,
                    "namespace": namespace,
                    "mode": mode,
                    "reason": reason,
                },
            )
        args: dict[str, Any] = {
            "memory_id": memory_id,
            "agent_id": agent_id,
            "namespace": namespace,
            "mode": mode,
            "reason": reason,
        }
        return await self.call_tool("archivist_delete", args)

    async def aclose(self) -> None:
        """Best-effort MCP session teardown (``DELETE /mcp`` with ``Mcp-Session-Id``)."""
        sid = self.session_id
        self._reset_session()
        if not sid:
            return
        headers: dict[str, str] = {"Mcp-Session-Id": sid}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        try:
            await self._http.delete(self.config.mcp_url, headers=headers)
        except Exception as exc:
            # Teardown is strictly best-effort and must never mask caller results.
            logger.debug("Ignoring best-effort MCP session DELETE error: %s", type(exc).__name__)


class RemoteArchivistClient:
    """Thread-safe remote Archivist MCP client pool for concurrent benchmark workers."""

    def __init__(
        self,
        config: RemoteArchivistConfig,
        *,
        concurrency: int = 4,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self._concurrency = max(1, int(concurrency))
        self._transport = transport
        self._lock = threading.Lock()
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        with self._lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.AsyncClient(
                    timeout=self.config.timeout_s,
                    limits=httpx.Limits(
                        max_connections=max(16, self._concurrency * 4),
                        max_keepalive_connections=max(8, self._concurrency * 2),
                    ),
                    transport=self._transport,
                )
            return self._client

    async def __aenter__(self) -> RemoteArchivistClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        with self._lock:
            client = self._client
            self._client = None
        if client is not None and not client.is_closed:
            await client.aclose()

    def create_session(self) -> RemoteMcpSession:
        """Create a new isolated :class:`RemoteMcpSession` for one worker task/thread."""
        return RemoteMcpSession(self.config, self._get_client())

    @asynccontextmanager
    async def session(self) -> AsyncIterator[RemoteMcpSession]:
        """Async context manager yielding a freshly initialized per-worker MCP session."""
        sess = self.create_session()
        try:
            await sess.initialize()
            yield sess
        finally:
            await sess.aclose()

    async def check_health(self) -> dict[str, Any]:
        """Soft/best-effort unauthenticated ``GET {archivist_url}/health`` preflight.

        - Fails fast ONLY on true TCP connect errors (``ConnectError`` / ``ConnectTimeout``)
          or an explicit JSON payload reporting ``status == "unhealthy"``.
        - Treats ``401``/``403``/``404``/``3xx`` redirects (e.g. Traefik/OAuth ingress
          exposing only ``/mcp``) or non-JSON responses as soft provenance
          (``health_status="unavailable_or_protected"``) so MCP ``initialize`` +
          ``tools/list`` serves as the authoritative connectivity/auth gate.
        """
        client = self._get_client()
        last_connect_err: Exception | None = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                # Strictly unauthenticated and never follow SSO redirects.
                resp = await client.get(self.config.health_url, follow_redirects=False)
                if resp.status_code in _HEALTH_SOFT_UNAVAILABLE_STATUS_CODES:
                    logger.warning(
                        "Remote Archivist /health returned HTTP %d at %s — "
                        "recording health_status='unavailable_or_protected' and "
                        "continuing to MCP preflight.",
                        resp.status_code,
                        self.config.health_url,
                    )
                    return {
                        "status": "unavailable_or_protected",
                        "health_status": "unavailable_or_protected",
                        "http_status": resp.status_code,
                        "detail": f"GET /health returned HTTP {resp.status_code}",
                    }
                if resp.status_code in (200, 503):
                    try:
                        data = resp.json()
                    except ValueError:
                        if resp.status_code == 503 and attempt < self.config.max_retries:
                            delay = _parse_retry_after(
                                resp, self.config.retry_base_delay_s * (2 ** (attempt - 1))
                            )
                            await asyncio.sleep(delay)
                            continue
                        logger.warning(
                            "Remote Archivist /health returned non-JSON body (HTTP %d) at %s — "
                            "recording health_status='unavailable_or_protected'.",
                            resp.status_code,
                            self.config.health_url,
                        )
                        return {
                            "status": "unavailable_or_protected",
                            "health_status": "unavailable_or_protected",
                            "http_status": resp.status_code,
                            "detail": "GET /health returned non-JSON response",
                        }
                    if not isinstance(data, dict):
                        return {
                            "status": "unavailable_or_protected",
                            "health_status": "unavailable_or_protected",
                            "http_status": resp.status_code,
                            "detail": "GET /health returned non-object JSON payload",
                        }
                    status_str = str(data.get("status") or "").strip().lower()
                    if status_str == "unhealthy":
                        raise RemoteMcpError(
                            f"Remote Archivist /health reported status='unhealthy' "
                            f"at {self.config.health_url}"
                        )
                    enriched = dict(data)
                    enriched.setdefault("health_status", str(data.get("status") or "healthy"))
                    return enriched
                if (
                    resp.status_code in _IDEMPOTENT_RETRYABLE_STATUS_CODES
                    and attempt < self.config.max_retries
                ):
                    delay = _parse_retry_after(
                        resp, self.config.retry_base_delay_s * (2 ** (attempt - 1))
                    )
                    await asyncio.sleep(delay)
                    continue
                logger.warning(
                    "Remote Archivist /health returned HTTP %d at %s — "
                    "continuing with soft provenance.",
                    resp.status_code,
                    self.config.health_url,
                )
                return {
                    "status": "unavailable_or_protected",
                    "health_status": "unavailable_or_protected",
                    "http_status": resp.status_code,
                    "detail": f"GET /health returned HTTP {resp.status_code}",
                }
            except RemoteMcpError:
                raise
            except _PRE_DISPATCH_CONNECT_ERRORS as exc:
                last_connect_err = exc
                if attempt < self.config.max_retries:
                    await asyncio.sleep(self.config.retry_base_delay_s * (2 ** (attempt - 1)))
                    continue
                raise RemoteMcpError(
                    f"Failed to connect to Remote Archivist at {self.config.health_url}: "
                    f"{type(exc).__name__}"
                ) from exc
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                if attempt < self.config.max_retries:
                    await asyncio.sleep(self.config.retry_base_delay_s * (2 ** (attempt - 1)))
                    continue
                logger.warning(
                    "Remote Archivist /health probe failed (%s) at %s — "
                    "recording health_status='unavailable_or_protected' and "
                    "continuing to MCP preflight.",
                    type(exc).__name__,
                    self.config.health_url,
                )
                return {
                    "status": "unavailable_or_protected",
                    "health_status": "unavailable_or_protected",
                    "detail": f"GET /health probe error: {type(exc).__name__}",
                }
        raise RemoteMcpError(
            f"Failed to connect to Remote Archivist at {self.config.health_url}: {last_connect_err}"
        ) from last_connect_err

    async def scrape_outbox_metrics(self) -> OutboxMetricsSnapshot | None:
        """Best-effort authenticated scrape of ``GET {archivist_url}/metrics``."""
        client = self._get_client()
        headers: dict[str, str] = {}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        try:
            resp = await client.get(self.config.metrics_url, headers=headers)
            if resp.status_code != 200:
                return None
            return parse_outbox_metrics(resp.text)
        except Exception:
            return None

    async def wait_for_outbox_drain(
        self,
        *,
        wait_seconds: float | None = None,
        poll_timeout: float | None = None,
        poll_interval: float | None = None,
    ) -> dict[str, Any]:
        """Wait for async Qdrant outbox drain before retrieval.

        Combines an initial settle/fallback wait (``outbox_wait_seconds``, default
        ``2.5s`` to cover ``OUTBOX_DRAIN_INTERVAL=2s``) with best-effort ``/metrics``
        polling (``archivist_outbox_pending`` and ``archivist_outbox_lag_seconds`` == 0)
        up to ``outbox_poll_timeout``.

        Note on gauge staleness: Archivist refreshes ``archivist_outbox_pending`` and
        ``archivist_outbox_lag_seconds`` on ``METRICS_COLLECT_INTERVAL_SECONDS``
        (default 60s, minimum 5s). If a background metrics tick latches ``pending > 0``
        mid-ingest, polling may wait up to ``outbox_poll_timeout`` (default 15s) before
        proceeding; meanwhile ``outbox_wait_seconds`` ensures the 2s outbox drain cycle
        still completes even when a stale ``0.0`` reading is exposed.
        """
        eff_wait = (
            self.config.outbox_wait_seconds if wait_seconds is None else max(0.0, wait_seconds)
        )
        eff_timeout = (
            self.config.outbox_poll_timeout if poll_timeout is None else max(0.0, poll_timeout)
        )
        eff_interval = (
            self.config.outbox_poll_interval if poll_interval is None else max(0.02, poll_interval)
        )

        t0 = time.perf_counter()
        if eff_wait > 0.0:
            await asyncio.sleep(eff_wait)

        polls = 0
        metrics_available = False
        drained = False
        last_pending: float | None = None
        last_lag: float | None = None

        if eff_timeout > 0.0:
            deadline = time.perf_counter() + eff_timeout
            while True:
                polls += 1
                snap = await self.scrape_outbox_metrics()
                if snap is None or not snap.is_known:
                    # /metrics unreachable or outbox gauges not exposed; rely on fallback wait.
                    break
                metrics_available = True
                last_pending = snap.pending
                last_lag = snap.lag_seconds
                if snap.is_drained:
                    drained = True
                    break
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    logger.warning(
                        "Outbox drain poll timed out after %.2fs (pending=%s, lag_s=%s)",
                        eff_timeout,
                        last_pending,
                        last_lag,
                    )
                    break
                await asyncio.sleep(min(eff_interval, remaining))

        wait_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "wait_ms": wait_ms,
            "polls": polls,
            "metrics_available": metrics_available,
            "drained": drained,
            "last_pending": last_pending,
            "last_lag_seconds": last_lag,
        }
