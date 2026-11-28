"""Deterministic SHA-256 disk cache and hard USD spend cap for benchmarks.

Used by LongMemEval (`adapter.py`) and the Wave-1 ONNX ablation harness
(`ablation_onnx.py`) so embeddings, LLM answers, and judge verdicts are cached
across reruns (`<$0.50` per cached rerun) and live API spend can never exceed
the configured ceiling (`<= $5.00` for `INIT-023/SPEC-004`).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlparse

T = TypeVar("T")


class BudgetExceededError(RuntimeError):
    """Raised before issuing an API call that would exceed the configured USD cap."""

    def __init__(self, spent_usd: float, projected_usd: float, cap_usd: float) -> None:
        self.spent_usd = spent_usd
        self.projected_usd = projected_usd
        self.cap_usd = cap_usd
        super().__init__(
            f"Benchmark spend cap exceeded: spent=${spent_usd:.4f}, "
            f"projected=${projected_usd:.4f} > cap=${cap_usd:.4f}"
        )


# Conservative per-1M-token pricing table (USD) used for pre-call budget gating.
# Unknown models fall back to a conservative upper bound so spend stays strictly bounded.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # (input_usd_per_1m, output_usd_per_1m)
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
    "text-embedding-ada-002": (0.10, 0.0),
    "gpt-4o-2024-08-06": (2.50, 10.00),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o-mini-2024-07-18": (0.15, 0.60),
}
_DEFAULT_PRICING_PER_1M: tuple[float, float] = (2.50, 10.00)
_CLOUD_OPENAI_HOSTS: frozenset[str] = frozenset({"api.openai.com"})


def normalize_endpoint_url(url: str | None) -> str:
    """Validate and normalize an OpenAI-compatible base URL without credentials.

    - Requires ``http`` or ``https`` scheme and a non-empty hostname.
    - Strips embedded ``user:pass@`` credentials, query strings, and fragments so
      secrets never leak into cache keys, logs, or manifests.
    - Lowercases scheme/host and strips trailing ``/`` and trailing ``/v1``.
    """
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(
            f"Unsupported endpoint URL scheme {scheme!r}; only http:// and https:// are allowed"
        )
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError(f"Invalid endpoint URL (missing host): {raw!r}")
    port = parsed.port
    netloc = f"[{host}]" if ":" in host else host
    if port is not None and not (
        (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    ):
        netloc = f"{netloc}:{port}"
    path = (parsed.path or "").rstrip("/")
    if path.endswith("/v1"):
        path = path[: -len("/v1")]
    return f"{scheme}://{netloc}{path}"


def classify_backend(base_url: str | None) -> tuple[str, str, str]:
    """Classify an evaluation endpoint into ``(backend_kind, backend_id, sanitized_url)``.

    Returns:
      - ``("cloud-openai", "cloud-openai:https://api.openai.com", "https://api.openai.com")``
        when *base_url* is empty or points at official ``api.openai.com``.
      - ``("local-openai-compatible", "local-openai-compatible:<normalized>", "<normalized>")``
        for custom / local OpenAI-compatible servers (DGX Spark, vLLM, SGLang,
        Ollama, llama.cpp).
    """
    norm = normalize_endpoint_url(base_url)
    if not norm:
        return ("cloud-openai", "cloud-openai:https://api.openai.com", "https://api.openai.com")
    host = (urlparse(norm).hostname or "").lower()
    if host in _CLOUD_OPENAI_HOSTS:
        return ("cloud-openai", f"cloud-openai:{norm}", norm)
    return ("local-openai-compatible", f"local-openai-compatible:{norm}", norm)


def estimate_call_usd(
    model: str,
    input_tokens: int,
    output_tokens: int = 0,
    *,
    backend_kind: str = "cloud-openai",
) -> float:
    """Estimate USD cost for a single embedding or chat-completion call."""
    if backend_kind == "local-openai-compatible":
        return 0.0
    key = (model or "").strip().lower()
    if (
        key.startswith(("local:", "onnx:"))
        or "bge-" in key
        or "nomic-" in key
        or "arctic-" in key
        or "minilm" in key
    ):
        return 0.0
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(key, _DEFAULT_PRICING_PER_1M)
    return (max(0, input_tokens) / 1_000_000.0) * in_rate + (
        max(0, output_tokens) / 1_000_000.0
    ) * out_rate


@dataclass
class SpendTracker:
    """Tracks cumulative benchmark API spend, token throughput, and enforces a hard USD cap.

    Pass ``max_budget_usd=None`` for uncapped runs; ``max_budget_usd=0.0``
    enforces a strict ``$0.00`` ceiling (rejecting any positive-cost cloud call
    while permitting ``$0.00`` local OpenAI-compatible / DGX Spark calls).
    Thread-safe via an internal :class:`threading.Lock`.
    """

    max_budget_usd: float | None = 5.0
    spent_usd: float = 0.0
    calls_by_stage: dict[str, int] = field(default_factory=dict)
    usd_by_stage: dict[str, float] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_seconds: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def check_budget(
        self,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int = 0,
        backend_kind: str = "cloud-openai",
    ) -> float:
        """Non-mutating pre-flight budget check (safe to run before retries)."""
        cost = estimate_call_usd(
            model,
            input_tokens,
            output_tokens,
            backend_kind=backend_kind,
        )
        with self._lock:
            projected = self.spent_usd + cost
            if self.max_budget_usd is not None and projected > self.max_budget_usd + 1e-9:
                raise BudgetExceededError(self.spent_usd, projected, self.max_budget_usd)
            return cost

    def check_and_reserve(
        self,
        *,
        stage: str,
        model: str,
        input_tokens: int,
        output_tokens: int = 0,
        backend_kind: str = "cloud-openai",
    ) -> float:
        """Raise :class:`BudgetExceededError` if this call would breach the cap.

        Records the estimated cost immediately when allowed so concurrent or
        sequential callers cannot overshoot ``max_budget_usd``.
        """
        cost = estimate_call_usd(
            model,
            input_tokens,
            output_tokens,
            backend_kind=backend_kind,
        )
        with self._lock:
            projected = self.spent_usd + cost
            if self.max_budget_usd is not None and projected > self.max_budget_usd + 1e-9:
                raise BudgetExceededError(self.spent_usd, projected, self.max_budget_usd)
            self.spent_usd = projected
            self.calls_by_stage[stage] = self.calls_by_stage.get(stage, 0) + 1
            self.usd_by_stage[stage] = round(self.usd_by_stage.get(stage, 0.0) + cost, 6)
            return cost

    def snapshot(self) -> dict[str, Any]:
        """Return an immutable point-in-time snapshot for per-stage delta accounting."""
        with self._lock:
            return {
                "spent_usd": self.spent_usd,
                "calls_by_stage": dict(self.calls_by_stage),
                "usd_by_stage": dict(self.usd_by_stage),
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "wall_seconds": self.wall_seconds,
            }

    def delta_since(self, snap: dict[str, Any]) -> dict[str, Any]:
        """Compute an isolated spend summary for calls recorded since *snap*."""
        with self._lock:
            d_usd = max(0.0, self.spent_usd - float(snap.get("spent_usd", 0.0)))
            d_prompt = max(0, self.prompt_tokens - int(snap.get("prompt_tokens", 0)))
            d_comp = max(0, self.completion_tokens - int(snap.get("completion_tokens", 0)))
            d_wall = max(0.0, self.wall_seconds - float(snap.get("wall_seconds", 0.0)))
            prev_calls = snap.get("calls_by_stage", {})
            prev_usd = snap.get("usd_by_stage", {})
            d_calls = {
                k: v - int(prev_calls.get(k, 0))
                for k, v in self.calls_by_stage.items()
                if v - int(prev_calls.get(k, 0)) > 0
            }
            d_stage_usd = {
                k: round(max(0.0, v - float(prev_usd.get(k, 0.0))), 6)
                for k, v in self.usd_by_stage.items()
                if v - float(prev_usd.get(k, 0.0)) > 0 or k in d_calls
            }
            total_tok = d_prompt + d_comp
            tok_per_sec = (
                round(d_comp / d_wall, 2)
                if d_wall > 0 and d_comp > 0
                else (round(total_tok / d_wall, 2) if d_wall > 0 and total_tok > 0 else 0.0)
            )
            return {
                "max_budget_usd": (
                    round(self.max_budget_usd, 4) if self.max_budget_usd is not None else None
                ),
                "estimated_usd": round(d_usd, 6),
                "calls_by_stage": d_calls,
                "usd_by_stage": d_stage_usd,
                "prompt_tokens": d_prompt,
                "completion_tokens": d_comp,
                "total_tokens": total_tok,
                "llm_wall_seconds": round(d_wall, 3),
                "tokens_per_sec": tok_per_sec,
            }

    def record_usage(
        self,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        elapsed_seconds: float = 0.0,
    ) -> None:
        """Record actual token counts and wall time for tok/s throughput reporting."""
        with self._lock:
            self.prompt_tokens += max(0, int(prompt_tokens))
            self.completion_tokens += max(0, int(completion_tokens))
            self.wall_seconds += max(0.0, float(elapsed_seconds))

    def summary(self) -> dict[str, Any]:
        with self._lock:
            total_tok = self.prompt_tokens + self.completion_tokens
            tok_per_sec = (
                round(self.completion_tokens / self.wall_seconds, 2)
                if self.wall_seconds > 0 and self.completion_tokens > 0
                else (
                    round(total_tok / self.wall_seconds, 2)
                    if self.wall_seconds > 0 and total_tok > 0
                    else 0.0
                )
            )
            return {
                "max_budget_usd": (
                    round(self.max_budget_usd, 4) if self.max_budget_usd is not None else None
                ),
                "estimated_usd": round(self.spent_usd, 6),
                "calls_by_stage": dict(self.calls_by_stage),
                "usd_by_stage": {k: round(v, 6) for k, v in self.usd_by_stage.items()},
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": total_tok,
                "llm_wall_seconds": round(self.wall_seconds, 3),
                "tokens_per_sec": tok_per_sec,
            }


def sha256_key(namespace: str, payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest for *(namespace, payload)*."""
    canonical = json.dumps(
        {"ns": namespace, "payload": payload},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class DiskCache:
    """Content-addressed SHA-256 JSON disk cache with atomic writes.

    Each entry is stored at ``<cache_dir>/<namespace>/<digest[:2]>/<digest>.json``.
    Writes go to a sibling temporary file and replace atomically via
    ``os.replace()`` so interrupted runs never leave truncated cache files.
    """

    def __init__(self, cache_dir: str | Path) -> None:
        self.root = Path(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits: int = 0
        self.misses: int = 0
        self._lock = threading.Lock()

    def _entry_path(self, namespace: str, digest: str) -> Path:
        safe_ns = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in namespace)
        return self.root / safe_ns / digest[:2] / f"{digest}.json"

    def get(self, namespace: str, payload: Any) -> tuple[bool, Any]:
        """Return ``(True, value)`` on cache hit or ``(False, None)`` on miss."""
        digest = sha256_key(namespace, payload)
        path = self._entry_path(namespace, digest)
        if not path.is_file():
            with self._lock:
                self.misses += 1
            return False, None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            with self._lock:
                self.hits += 1
            return True, data["value"]
        except (OSError, ValueError, KeyError):
            with self._lock:
                self.misses += 1
            return False, None

    def set(self, namespace: str, payload: Any, value: Any) -> str:
        """Atomically persist *value* under the SHA-256 key for *(namespace, payload)*."""
        digest = sha256_key(namespace, payload)
        path = self._entry_path(namespace, digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps({"digest": digest, "value": value}, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_cache_", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(serialized)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return digest

    async def get_or_compute_async(
        self,
        namespace: str,
        payload: Any,
        compute: Callable[[], Awaitable[T]],
    ) -> T:
        """Return cached value or await *compute()*, persist atomically, and return."""
        found, value = self.get(namespace, payload)
        if found:
            return value  # type: ignore[no-any-return]
        computed = await compute()
        self.set(namespace, payload, computed)
        return computed

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"hits": self.hits, "misses": self.misses}
