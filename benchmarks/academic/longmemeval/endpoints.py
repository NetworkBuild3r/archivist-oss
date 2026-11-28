"""First-class OpenAI-compatible evaluation client for DGX Spark & cloud runs (SPEC-016).

Supports local OpenAI-compatible servers (DGX Spark running vLLM, SGLang, Ollama,
or llama.cpp) as well as official OpenAI cloud endpoints with:
  - Optional ``--api-key`` defaulting to ``"local"`` on local endpoints (never failing
    on missing ``OPENAI_API_KEY``).
  - Bounded ``--concurrency`` semaphore + exponential backoff retries (429/5xx/network).
  - Strict cache-key isolation on ``(model, judge_model, backend_id, prompt_hash)`` so
    local DGX Spark runs and cloud runs never cross-contaminate cache entries.
  - Honest ``$0`` local cost tracking alongside prompt/completion tokens & tok/s throughput.
  - Secret-free provenance metadata (including official judge comparability caveats).
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from benchmarks.cache import (
    BudgetExceededError,
    DiskCache,
    SpendTracker,
    classify_backend,
)
from benchmarks.stats import prompt_sha256

logger = logging.getLogger("archivist.benchmark.endpoints")

OFFICIAL_LONGMEMEVAL_JUDGE = "gpt-4o-2024-08-06"
DEFAULT_ANSWER_MODEL = "gpt-4o-mini"
DEFAULT_CONCURRENCY = 4
MAX_CONCURRENCY = 64

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_CHUNK_OPEN_NONCE_RE = re.compile(r"<chunk_[0-9a-f]{16}\b")
_CHUNK_CLOSE_NONCE_RE = re.compile(r"</chunk_[0-9a-f]{16}>")


def canonicalize_consolidation_prompt(text: str) -> str:
    """Replace per-call random ``<chunk_{nonce}>`` delimiters for deterministic cache keys.

    The live random nonce is ALWAYS preserved in the actual HTTP payload sent to the
    LLM; only the cache key canonicalizes it so reruns and sweeps achieve 100% reuse.
    """
    normalized = _CHUNK_OPEN_NONCE_RE.sub("<chunk_CANONICAL", text)
    return _CHUNK_CLOSE_NONCE_RE.sub("</chunk_CANONICAL>", normalized)


@dataclass(frozen=True)
class EvalEndpointConfig:
    """Validated generator & judge endpoint configuration with honest provenance."""

    model: str
    judge_model: str
    base_url_sanitized: str
    backend_kind: str
    backend_id: str
    api_key: str
    judge_base_url_sanitized: str
    judge_backend_kind: str
    judge_backend_id: str
    judge_api_key: str
    concurrency: int = DEFAULT_CONCURRENCY
    max_retries: int = 3
    retry_base_delay_s: float = 1.0
    timeout_s: float = 120.0
    is_custom_endpoint: bool = False

    @classmethod
    def resolve(
        cls,
        *,
        base_url: str | None = None,
        judge_base_url: str | None = None,
        model: str | None = None,
        judge_model: str | None = None,
        api_key: str | None = None,
        judge_api_key: str | None = None,
        concurrency: int = DEFAULT_CONCURRENCY,
        max_retries: int = 3,
        retry_base_delay_s: float = 1.0,
        timeout_s: float = 120.0,
        environ: Mapping[str, str] | None = None,
    ) -> EvalEndpointConfig:
        """Resolve CLI flags + env vars into a validated :class:`EvalEndpointConfig`.

        Precedence:
          - ``base_url``: CLI > ``ARCHIVIST_EVAL_BASE_URL`` > ``OPENAI_BASE_URL`` > ``""``
          - ``judge_base_url``: CLI > ``ARCHIVIST_EVAL_JUDGE_BASE_URL`` > ``base_url``
          - ``model``: CLI > ``ARCHIVIST_EVAL_MODEL`` > ``DEFAULT_ANSWER_MODEL``
          - ``judge_model``: CLI > ``ARCHIVIST_EVAL_JUDGE_MODEL`` > ``OFFICIAL_LONGMEMEVAL_JUDGE``
          - ``api_key``: CLI > ``ARCHIVIST_EVAL_API_KEY`` > ``OPENAI_API_KEY`` (defaults to ``"local"``
            when targeting a local OpenAI-compatible server)
          - ``judge_api_key``: CLI > ``ARCHIVIST_EVAL_JUDGE_API_KEY`` > ``api_key``
        """
        env = os.environ if environ is None else environ

        raw_base = (
            (base_url or "").strip()
            or env.get("ARCHIVIST_EVAL_BASE_URL", "").strip()
            or env.get("OPENAI_BASE_URL", "").strip()
        )
        raw_judge_base = (
            (judge_base_url or "").strip()
            or env.get("ARCHIVIST_EVAL_JUDGE_BASE_URL", "").strip()
            or raw_base
        )

        backend_kind, backend_id, base_sanitized = classify_backend(raw_base)
        j_kind, j_id, j_sanitized = classify_backend(raw_judge_base)

        eff_model = (
            (model or "").strip()
            or env.get("ARCHIVIST_EVAL_MODEL", "").strip()
            or DEFAULT_ANSWER_MODEL
        )
        eff_judge_model = (
            (judge_model or "").strip()
            or env.get("ARCHIVIST_EVAL_JUDGE_MODEL", "").strip()
            or OFFICIAL_LONGMEMEVAL_JUDGE
        )

        if backend_kind == "cloud-openai":
            raw_key = (
                (api_key or "").strip()
                or env.get("ARCHIVIST_EVAL_API_KEY", "").strip()
                or env.get("OPENAI_API_KEY", "").strip()
            )
        else:
            # Never fall back to OPENAI_API_KEY for local HTTP endpoints (prevents leaking
            # a developer's live OpenAI key over unencrypted localhost/LAN HTTP).
            raw_key = (
                (api_key or "").strip()
                or env.get("ARCHIVIST_EVAL_LOCAL_API_KEY", "").strip()
                or "local"
            )

        if j_kind == "cloud-openai":
            # Never inherit "local" from a local generator into a cloud OpenAI judge.
            inherited_cloud = raw_key if backend_kind == "cloud-openai" else ""
            raw_j_key = (
                (judge_api_key or "").strip()
                or env.get("ARCHIVIST_EVAL_JUDGE_API_KEY", "").strip()
                or inherited_cloud
                or env.get("OPENAI_API_KEY", "").strip()
            )
        else:
            inherited_local = raw_key if backend_kind == "local-openai-compatible" else ""
            raw_j_key = (
                (judge_api_key or "").strip()
                or env.get("ARCHIVIST_EVAL_JUDGE_LOCAL_API_KEY", "").strip()
                or inherited_local
                or "local"
            )

        bounded_conc = max(1, min(int(concurrency), MAX_CONCURRENCY))
        is_custom = bool(raw_base or raw_judge_base)

        return cls(
            model=eff_model,
            judge_model=eff_judge_model,
            base_url_sanitized=base_sanitized,
            backend_kind=backend_kind,
            backend_id=backend_id,
            api_key=raw_key,
            judge_base_url_sanitized=j_sanitized,
            judge_backend_kind=j_kind,
            judge_backend_id=j_id,
            judge_api_key=raw_j_key,
            concurrency=bounded_conc,
            max_retries=max(1, int(max_retries)),
            retry_base_delay_s=max(0.05, float(retry_base_delay_s)),
            timeout_s=max(1.0, float(timeout_s)),
            is_custom_endpoint=is_custom,
        )

    @property
    def comparability_caveat(self) -> str | None:
        """Return an honest comparability note when judge differs from official GPT-4o."""
        if (
            self.judge_model == OFFICIAL_LONGMEMEVAL_JUDGE
            and self.judge_backend_kind == "cloud-openai"
        ):
            return None
        return (
            f"Non-official judge provenance: evaluated with judge_model={self.judge_model!r} "
            f"on {self.judge_backend_kind!r}. Official LongMemEval leaderboard publications "
            f"use pinned {OFFICIAL_LONGMEMEVAL_JUDGE!r} on 'cloud-openai'; cross-judge "
            f"scores require calibration or re-judging before direct leaderboard comparison."
        )

    @property
    def local_zero_cloud_spend(self) -> bool:
        return (
            self.backend_kind == "local-openai-compatible"
            and self.judge_backend_kind == "local-openai-compatible"
        )

    def to_provenance_dict(self) -> dict[str, Any]:
        """Return strictly secret-free provenance metadata for JSON/Markdown reports."""
        return {
            "backend_kind": self.backend_kind,
            "backend_id": self.backend_id,
            "base_url": self.base_url_sanitized,
            "generator_model": self.model,
            "judge_backend_kind": self.judge_backend_kind,
            "judge_backend_id": self.judge_backend_id,
            "judge_base_url": self.judge_base_url_sanitized,
            "judge_model": self.judge_model,
            "concurrency": self.concurrency,
            "local_zero_cloud_spend": self.local_zero_cloud_spend,
            "comparability_caveat": self.comparability_caveat,
        }


def build_eval_cache_payload(
    *,
    role: str,
    model: str,
    judge_model: str,
    backend_id: str,
    prompt_text: str,
    system_text: str = "",
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Build a strictly isolated SHA-256 cache key payload (never contains secrets).

    Keys on ``(role, model, judge_model, backend_id, prompt_hash, temperature)`` so
    local DGX Spark runs and cloud runs can never cross-contaminate cached outputs.
    """
    effective_prompt = (
        canonicalize_consolidation_prompt(prompt_text) if role == "consolidate" else prompt_text
    )
    canonical_prompt = (
        f"{system_text}\n---\n{effective_prompt}" if system_text else effective_prompt
    )
    return {
        "role": role,
        "model": model,
        "judge_model": judge_model,
        "backend_id": backend_id,
        "prompt_hash": prompt_sha256(canonical_prompt),
        "temperature": round(float(temperature), 4),
    }


def _extract_chat_text(data: dict[str, Any]) -> str:
    choice0 = (data.get("choices") or [{}])[0] or {}
    msg = choice0.get("message") or {}
    raw = msg.get("content")
    text = "" if raw is None else str(raw)
    if not text.strip():
        reasoning = msg.get("reasoning")
        if reasoning and str(reasoning).strip():
            text = str(reasoning).strip()[-8000:]
    return text.strip()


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


class OpenAICompatEvalClient:
    """Bounded-concurrency OpenAI-compatible async client with retries, cache, and telemetry."""

    def __init__(
        self,
        config: EvalEndpointConfig,
        *,
        cache: DiskCache | None = None,
        spend_tracker: SpendTracker | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self.cache = cache
        self.spend_tracker = spend_tracker
        self._sem = asyncio.Semaphore(config.concurrency)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self.config.timeout_s,
                limits=httpx.Limits(
                    max_connections=max(8, self.config.concurrency * 2),
                    max_keepalive_connections=max(4, self.config.concurrency),
                ),
                transport=self._transport,
            )
        return self._client

    async def __aenter__(self) -> OpenAICompatEvalClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def chat_completion(
        self,
        *,
        role: str,
        prompt: str,
        system: str = "",
        max_tokens: int = 256,
        temperature: float = 0.0,
        json_mode: bool = False,
        use_judge_endpoint: bool = False,
    ) -> str:
        """Issue one cached, bounded, retried OpenAI-compatible chat completion call."""
        from archivist.utils.tokenizer import count_tokens

        if use_judge_endpoint:
            base_url = self.config.judge_base_url_sanitized
            backend_kind = self.config.judge_backend_kind
            backend_id = self.config.judge_backend_id
            model = self.config.judge_model
            api_key = self.config.judge_api_key
        else:
            base_url = self.config.base_url_sanitized
            backend_kind = self.config.backend_kind
            backend_id = self.config.backend_id
            model = self.config.model
            api_key = self.config.api_key

        cache_ns = f"longmemeval_{role}"
        cache_payload = build_eval_cache_payload(
            role=role,
            model=self.config.model,
            judge_model=self.config.judge_model,
            backend_id=backend_id,
            prompt_text=prompt,
            system_text=system,
            temperature=temperature,
        )
        if self.cache is not None:
            found, cached = self.cache.get(cache_ns, cache_payload)
            if found:
                return str(cached)

        if backend_kind == "cloud-openai" and not api_key:
            raise RuntimeError(
                f"Missing API key for cloud-openai endpoint ({base_url}). "
                f"Set OPENAI_API_KEY / --api-key, or pass --base-url for a local DGX Spark endpoint."
            )

        effective_system = system
        if "qwen3" in model.lower() and "embedding" not in model.lower():
            effective_system = f"/no_think\n{effective_system}" if effective_system else "/no_think"

        messages: list[dict[str, str]] = []
        if effective_system:
            messages.append({"role": "system", "content": effective_system})
        messages.append({"role": "user", "content": prompt})

        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        est_in = count_tokens(effective_system) + count_tokens(prompt)
        endpoint = f"{base_url}/v1/chat/completions"

        last_err: Exception | None = None
        async with self._sem:
            if self.spend_tracker is not None:
                self.spend_tracker.check_budget(
                    model=model,
                    input_tokens=est_in,
                    output_tokens=max_tokens,
                    backend_kind=backend_kind,
                )
            for attempt in range(1, self.config.max_retries + 1):
                try:
                    t0 = time.perf_counter()
                    client = self._get_client()
                    resp = await client.post(endpoint, json=body, headers=headers)
                    elapsed_s = time.perf_counter() - t0

                    if (
                        resp.status_code in _RETRYABLE_STATUS_CODES
                        and attempt < self.config.max_retries
                    ):
                        delay = _parse_retry_after(
                            resp, self.config.retry_base_delay_s * (2 ** (attempt - 1))
                        )
                        logger.warning(
                            "%s call HTTP %d on %s (attempt %d/%d) — retrying in %.2fs",
                            role,
                            resp.status_code,
                            base_url,
                            attempt,
                            self.config.max_retries,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        continue

                    if json_mode and resp.status_code in (400, 422):
                        body.pop("response_format", None)
                        resp = await client.post(endpoint, json=body, headers=headers)
                        elapsed_s = time.perf_counter() - t0

                    resp.raise_for_status()
                    data = resp.json()
                    text = _extract_chat_text(data)

                    usage = data.get("usage") or {}
                    p_tok = int(usage.get("prompt_tokens") or est_in)
                    c_tok = int(usage.get("completion_tokens") or count_tokens(text))
                    if self.spend_tracker is not None:
                        self.spend_tracker.check_and_reserve(
                            stage=role,
                            model=model,
                            input_tokens=p_tok,
                            output_tokens=c_tok,
                            backend_kind=backend_kind,
                        )
                        self.spend_tracker.record_usage(
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            elapsed_seconds=elapsed_s,
                        )

                    if self.cache is not None:
                        self.cache.set(cache_ns, cache_payload, text)
                    return text

                except BudgetExceededError:
                    raise
                except Exception as exc:
                    last_err = exc
                    if attempt < self.config.max_retries:
                        delay = self.config.retry_base_delay_s * (2 ** (attempt - 1))
                        logger.warning(
                            "%s call failed on %s (attempt %d/%d: %s) — retrying in %.2fs",
                            role,
                            base_url,
                            attempt,
                            self.config.max_retries,
                            exc,
                            delay,
                        )
                        await asyncio.sleep(delay)

        raise RuntimeError(
            f"OpenAI-compatible {role} call to {base_url} (model={model!r}) "
            f"failed after {self.config.max_retries} attempts: {last_err}"
        ) from last_err
