"""Unit tests for LongMemEval_S Dual-Pareto, DGX Spark endpoints & stats (INIT-027/SPEC-016)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from benchmarks.academic.longmemeval.dual_pareto import (
    render_dual_pareto_markdown,
    run_dual_pareto,
)
from benchmarks.academic.longmemeval.endpoints import (
    OFFICIAL_LONGMEMEVAL_JUDGE,
    EvalEndpointConfig,
    OpenAICompatEvalClient,
    build_eval_cache_payload,
)
from benchmarks.cache import (
    DiskCache,
    SpendTracker,
    classify_backend,
    estimate_call_usd,
    normalize_endpoint_url,
    sha256_key,
)
from benchmarks.head_to_head.runner import run_head_to_head
from benchmarks.stats import compute_pareto_frontier, mcnemar_exact_test

pytestmark = [pytest.mark.unit]


def test_mcnemar_exact_test_and_3d_pareto_frontier() -> None:
    tie = mcnemar_exact_test([True, False, True, False], [True, False, True, False])
    assert tie["n_paired"] == 4
    assert tie["delta_pp"] == pytest.approx(0.0)
    assert tie["p_value"] == pytest.approx(1.0)

    strong = mcnemar_exact_test([False] * 10 + [True] * 5, [True] * 15)
    assert strong["n_01"] == 10
    assert strong["n_10"] == 0
    assert strong["p_value"] < 0.005
    assert strong["significant_005"] is True

    points = [
        {
            "id": "fast_low_tok",
            "overall_accuracy": 0.80,
            "latency_p50_ms": 12.0,
            "median_context_tokens": 1200,
        },
        {
            "id": "dominated",
            "overall_accuracy": 0.78,
            "latency_p50_ms": 20.0,
            "median_context_tokens": 1500,
        },
        {
            "id": "high_acc",
            "overall_accuracy": 0.90,
            "latency_p50_ms": 35.0,
            "median_context_tokens": 2500,
        },
    ]
    annotated = compute_pareto_frontier(points)
    frontier_ids = {p["id"] for p in annotated if p["is_pareto_optimal"]}
    assert frontier_ids == {"fast_low_tok", "high_acc"}


def test_endpoint_normalization_and_dgx_spark_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "ARCHIVIST_EVAL_BASE_URL",
        "ARCHIVIST_EVAL_JUDGE_BASE_URL",
        "ARCHIVIST_EVAL_API_KEY",
        "ARCHIVIST_EVAL_JUDGE_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    assert normalize_endpoint_url("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000"
    assert classify_backend("http://127.0.0.1:8000/v1")[0] == "local-openai-compatible"
    assert classify_backend("https://api.openai.com/v1")[0] == "cloud-openai"

    with pytest.raises(ValueError, match="Unsupported endpoint URL scheme"):
        normalize_endpoint_url("file:///etc/passwd")
    # Credentials stripped cleanly without leaking user:secret into sanitized URL
    sanitized = normalize_endpoint_url("http://user:secret@127.0.0.1:8000/v1")
    assert "secret" not in sanitized
    assert sanitized == "http://127.0.0.1:8000"

    # DGX Spark local config resolves cleanly with default api_key="local"
    cfg = EvalEndpointConfig.resolve(
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen2.5-72B-Instruct",
        judge_model="Qwen/Qwen2.5-72B-Instruct",
        concurrency=8,
    )
    assert cfg.backend_kind == "local-openai-compatible"
    assert cfg.judge_backend_kind == "local-openai-compatible"
    assert cfg.api_key == "local"
    assert cfg.judge_api_key == "local"
    assert cfg.judge_base_url_sanitized == "http://127.0.0.1:8000"
    assert cfg.comparability_caveat is not None
    assert OFFICIAL_LONGMEMEVAL_JUDGE in cfg.comparability_caveat

    # Provenance dict must NEVER contain API keys
    prov = cfg.to_provenance_dict()
    assert prov["backend_kind"] == "local-openai-compatible"
    assert "api_key" not in json.dumps(prov)

    # Local spend is strictly $0.00
    assert (
        estimate_call_usd(
            "Qwen/Qwen2.5-72B-Instruct",
            10_000,
            2_000,
            backend_kind="local-openai-compatible",
        )
        == 0.0
    )


def test_strict_cache_key_isolation_between_dgx_local_and_cloud() -> None:
    prompt_text = "What database did we choose?"
    local_key = sha256_key(
        "longmemeval_generator",
        build_eval_cache_payload(
            role="generator",
            model="Qwen/Qwen2.5-72B-Instruct",
            judge_model="Qwen/Qwen2.5-72B-Instruct",
            backend_id="local-openai-compatible:http://127.0.0.1:8000",
            prompt_text=prompt_text,
        ),
    )
    cloud_key = sha256_key(
        "longmemeval_generator",
        build_eval_cache_payload(
            role="generator",
            model="Qwen/Qwen2.5-72B-Instruct",
            judge_model="Qwen/Qwen2.5-72B-Instruct",
            backend_id="cloud-openai:https://api.openai.com",
            prompt_text=prompt_text,
        ),
    )
    diff_judge_key = sha256_key(
        "longmemeval_generator",
        build_eval_cache_payload(
            role="generator",
            model="Qwen/Qwen2.5-72B-Instruct",
            judge_model=OFFICIAL_LONGMEMEVAL_JUDGE,
            backend_id="local-openai-compatible:http://127.0.0.1:8000",
            prompt_text=prompt_text,
        ),
    )
    assert local_key != cloud_key
    assert local_key != diff_judge_key
    assert cloud_key != diff_judge_key


def test_openai_compat_client_retries_tracks_zero_local_cost_and_caches(tmp_path: Path) -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"}, json={"error": "busy"})
        body = json.loads(request.content.decode("utf-8"))
        assert request.url.path.endswith("/v1/chat/completions")
        assert body["model"] == "Qwen/Qwen3-32B"
        assert "/no_think" in body["messages"][0]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "PostgreSQL 17 with pgvector"}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 15},
            },
        )

    cfg = EvalEndpointConfig.resolve(
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen3-32B",
        judge_model="Qwen/Qwen3-32B",
        concurrency=4,
        max_retries=3,
        retry_base_delay_s=0.01,
    )
    cache = DiskCache(tmp_path / "cache")
    spend = SpendTracker(max_budget_usd=5.0)

    async def _run() -> tuple[str, str]:
        transport = httpx.MockTransport(handler)
        async with OpenAICompatEvalClient(
            cfg, cache=cache, spend_tracker=spend, transport=transport
        ) as client:
            ans1 = await client.chat_completion(
                role="generator",
                prompt="Which database?",
            )
            ans2 = await client.chat_completion(
                role="generator",
                prompt="Which database?",
            )
            return ans1, ans2

    ans1, ans2 = asyncio.run(_run())
    assert ans1 == "PostgreSQL 17 with pgvector"
    assert ans2 == ans1
    assert attempts["count"] == 2
    summary = spend.summary()
    assert summary["estimated_usd"] == pytest.approx(0.0)
    assert summary["prompt_tokens"] == 120
    assert summary["completion_tokens"] == 15
    assert summary["total_tokens"] == 135
    assert summary["tokens_per_sec"] > 0.0


def test_dual_pareto_dry_run_end_to_end_and_firewall_delta(tmp_path: Path) -> None:
    endpoint = EvalEndpointConfig.resolve(
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen2.5-72B-Instruct",
        judge_model="Qwen/Qwen2.5-72B-Instruct",
    )
    report = asyncio.run(
        run_dual_pareto(
            data_file=None,
            max_tokens_sweep=(2000, 4000),
            limit=12,
            dry_run=True,
            offline_embed=True,
            endpoint_config=endpoint,
            cache_dir=tmp_path / "cache",
            checkpoint_dir=tmp_path / "checkpoints",
        )
    )
    assert report["manifest"]["evaluated_questions"] == 12
    assert report["provenance"]["backend_kind"] == "local-openai-compatible"
    assert report["spend"]["estimated_usd"] == pytest.approx(0.0)
    assert report["spend"]["total_tokens"] > 0

    # 2 budgets * 2 primary configs + 1 firewall-off control = 5 evaluated points
    assert len(report["pareto_frontier"]) == 5
    assert any(p["is_pareto_optimal"] for p in report["pareto_frontier"])

    # Firewall ON vs OFF McNemar gate: <= 0.5pp degradation
    assert abs(report["firewall_delta_pp"]) <= 0.5

    md_text = render_dual_pareto_markdown(report)
    assert "LongMemEval_S" in md_text
    assert "local-openai-compatible" in md_text
    assert "Pareto" in md_text


def test_head_to_head_never_fabricates_unavailable_competitor_rows(tmp_path: Path) -> None:
    report = asyncio.run(
        run_head_to_head(
            data_file=None,
            systems=("archivist_v3_zero_llm", "full_context", "mem0_oss"),
            limit=6,
            dry_run=True,
            cache_dir=tmp_path / "cache",
        )
    )
    by_sys: dict[str, Any] = {r["system"]: r for r in report["systems"]}
    assert by_sys["archivist_v3_zero_llm"]["status"] == "completed"
    assert by_sys["full_context"]["status"] == "completed"
    assert by_sys["mem0_oss"]["status"] == "skipped_unconfigured"
    assert by_sys["mem0_oss"]["overall_accuracy"] is None
    # M4: Archivist outcomes are paired against full_context in paired_tests
    assert "archivist_v3_zero_llm_vs_full_context" in report["paired_tests"]
    assert "spend" in report


def test_h1_local_endpoint_never_leaks_openai_key_and_hybrid_judge_strict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H1 regression: never send OPENAI_API_KEY to local HTTP; never inherit 'local' into cloud judge."""
    for var in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "ARCHIVIST_EVAL_BASE_URL",
        "ARCHIVIST_EVAL_JUDGE_BASE_URL",
        "ARCHIVIST_EVAL_API_KEY",
        "ARCHIVIST_EVAL_LOCAL_API_KEY",
        "ARCHIVIST_EVAL_JUDGE_API_KEY",
        "ARCHIVIST_EVAL_JUDGE_LOCAL_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1. Local endpoint with live OPENAI_API_KEY in env -> MUST NOT leak sk-... to local HTTP
    monkeypatch.setenv("OPENAI_API_KEY", "sk-LIVE-SECRET-MUST-NOT-LEAK")
    local_cfg = EvalEndpointConfig.resolve(
        base_url="http://10.0.0.5:8000/v1",
        model="Qwen/Qwen2.5-72B-Instruct",
        judge_model="Qwen/Qwen2.5-72B-Instruct",
    )
    assert local_cfg.backend_kind == "local-openai-compatible"
    assert local_cfg.api_key == "local"
    assert local_cfg.judge_api_key == "local"

    # Explicit local key via ARCHIVIST_EVAL_LOCAL_API_KEY works when intentionally supplied
    monkeypatch.setenv("ARCHIVIST_EVAL_LOCAL_API_KEY", "my-vllm-token")
    local_explicit = EvalEndpointConfig.resolve(
        base_url="http://10.0.0.5:8000/v1",
        model="Qwen/Qwen2.5-72B-Instruct",
    )
    assert local_explicit.api_key == "my-vllm-token"
    monkeypatch.delenv("ARCHIVIST_EVAL_LOCAL_API_KEY")

    # 2. Hybrid local generator + cloud judge WITH OPENAI_API_KEY -> generator='local', judge=sk-...
    hybrid_with_key = EvalEndpointConfig.resolve(
        base_url="http://127.0.0.1:8000/v1",
        judge_base_url="https://api.openai.com/v1",
        model="Qwen/Qwen2.5-72B-Instruct",
        judge_model=OFFICIAL_LONGMEMEVAL_JUDGE,
    )
    assert hybrid_with_key.api_key == "local"
    assert hybrid_with_key.judge_backend_kind == "cloud-openai"
    assert hybrid_with_key.judge_api_key == "sk-LIVE-SECRET-MUST-NOT-LEAK"

    # 3. Hybrid local generator + cloud judge with NO OPENAI_API_KEY -> judge_api_key MUST be '' (never 'local')
    monkeypatch.delenv("OPENAI_API_KEY")
    hybrid_missing = EvalEndpointConfig.resolve(
        base_url="http://127.0.0.1:8000/v1",
        judge_base_url="https://api.openai.com/v1",
        model="Qwen/Qwen2.5-72B-Instruct",
        judge_model=OFFICIAL_LONGMEMEVAL_JUDGE,
    )
    assert hybrid_missing.api_key == "local"
    assert hybrid_missing.judge_backend_kind == "cloud-openai"
    assert hybrid_missing.judge_api_key == ""

    async def _call_cloud_judge() -> None:
        async with OpenAICompatEvalClient(hybrid_missing) as client:
            await client.chat_completion(
                role="judge",
                prompt="Is this right?",
                use_judge_endpoint=True,
            )

    with pytest.raises(RuntimeError, match="Missing API key for cloud-openai"):
        asyncio.run(_call_cloud_judge())


def test_h2_consolidation_cache_hits_100_percent_on_rerun_and_wire_nonce_preserved(
    tmp_path: Path,
) -> None:
    """H2 regression: Run 2 makes 0 HTTP calls across consolidate, answer, and judge."""
    import re

    from benchmarks.academic.longmemeval.dual_pareto import generate_synthetic_longmemeval_s

    items = generate_synthetic_longmemeval_s(2)
    data_file = tmp_path / "mini_lme.json"
    data_file.write_text(json.dumps(items), encoding="utf-8")

    http_calls: list[dict[str, Any]] = []
    seen_nonces: list[str] = []
    nonce_re = re.compile(r"<chunk_([0-9a-f]{16})\b")

    def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        auth = request.headers.get("authorization", "")
        assert auth == "Bearer local", f"Unexpected auth header to local server: {auth!r}"
        http_calls.append({"path": request.url.path, "user_len": len(user_msg)})

        m = nonce_re.search(user_msg)
        if m:
            # Consolidation call: verify random nonce is preserved on wire!
            seen_nonces.append(m.group(1))
            reply = json.dumps({"summary": "ok", "entities": [], "facts": [], "relationships": []})
        elif "yes or no" in user_msg.lower() or "answer yes" in user_msg.lower():
            reply = "yes"
        else:
            reply = "synthetic answer"

        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": reply}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            },
        )

    endpoint = EvalEndpointConfig.resolve(
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen2.5-72B-Instruct",
        judge_model="Qwen/Qwen2.5-72B-Instruct",
        concurrency=2,
    )
    cache_dir = tmp_path / "shared_cache"
    transport = httpx.MockTransport(mock_handler)

    # Run 1: populates cache across zero_llm + consolidated and 2000,4000 sweep
    rep1 = asyncio.run(
        run_dual_pareto(
            data_file=str(data_file),
            operating_points=("zero_llm_local_default", "one_pass_async_consolidated"),
            max_tokens_sweep=(2000, 4000),
            dry_run=False,
            offline_embed=True,
            endpoint_config=endpoint,
            cache_dir=cache_dir,
            checkpoint_dir=tmp_path / "ckpt1",
            transport=transport,
        )
    )
    run1_calls = len(http_calls)
    assert run1_calls > 0
    assert len(seen_nonces) >= 2  # consolidation actually ran with live nonces on wire
    assert rep1["spend"]["estimated_usd"] == pytest.approx(0.0)

    # M3: sum of per-operating-point tokens equals global spend tokens (not cumulative!)
    sum_pt_tokens = sum(p["spend"]["total_tokens"] for p in rep1["operating_points"])
    assert sum_pt_tokens == rep1["spend"]["total_tokens"]

    # Run 2 (fresh checkpoint dir, same cache dir): MUST make ZERO HTTP calls!
    rep2 = asyncio.run(
        run_dual_pareto(
            data_file=str(data_file),
            operating_points=("zero_llm_local_default", "one_pass_async_consolidated"),
            max_tokens_sweep=(2000, 4000),
            dry_run=False,
            offline_embed=True,
            endpoint_config=endpoint,
            cache_dir=cache_dir,
            checkpoint_dir=tmp_path / "ckpt2",
            transport=transport,
        )
    )
    assert len(http_calls) == run1_calls, (
        f"H2 cache miss on Run 2: expected 0 new HTTP calls, got {len(http_calls) - run1_calls}"
    )
    assert rep2["cache"]["misses"] == 0
    assert rep2["cache"]["hits"] > 0


def test_h6_shared_onnx_runtime_and_m3_no_retry_double_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H6 + M3 regression: LocalOnnxRuntime initialized once per run; retries don't double-count calls."""
    from archivist.features.local_onnx import LocalOnnxRuntime

    init_calls = {"count": 0}
    orig_init = LocalOnnxRuntime.__init__

    def _counting_init(self: Any, *args: Any, **kwargs: Any) -> None:
        init_calls["count"] += 1
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(LocalOnnxRuntime, "__init__", _counting_init)

    rep = asyncio.run(
        run_dual_pareto(
            data_file=None,
            operating_points=("zero_llm_local_default", "firewall_off_control"),
            max_tokens_sweep=(2000,),
            limit=4,
            dry_run=True,
            offline_embed=True,
            cache_dir=tmp_path / "cache",
        )
    )
    assert init_calls["count"] == 1, (
        f"Expected 1 shared LocalOnnxRuntime, got {init_calls['count']}"
    )
    assert rep["manifest"]["models"]["embed_model"] == "archivist/deterministic-hash-384"

    # M3: Retryable 429 must only reserve/count 1 call in SpendTracker (not 2)
    attempts = {"n": 0}

    def retry_handler(_request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    cfg = EvalEndpointConfig.resolve(
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen2.5-72B-Instruct",
        max_retries=3,
        retry_base_delay_s=0.01,
    )
    spend = SpendTracker(max_budget_usd=5.0)

    async def _run_retry() -> None:
        async with OpenAICompatEvalClient(
            cfg, spend_tracker=spend, transport=httpx.MockTransport(retry_handler)
        ) as client:
            await client.chat_completion(role="answer", prompt="hello")

    asyncio.run(_run_retry())
    assert attempts["n"] == 2
    assert spend.summary()["calls_by_stage"]["answer"] == 1


def test_m2_firewall_off_control_disables_read_side_framing_and_sanitization(
    tmp_path: Path,
) -> None:
    """M2 regression: firewall_off_control sends unframed raw context; zero_llm frames in <archivist_memory>."""
    from benchmarks.academic.longmemeval.dual_pareto import generate_synthetic_longmemeval_s

    items = generate_synthetic_longmemeval_s(1)
    data_file = tmp_path / "fw_test.json"
    data_file.write_text(json.dumps(items), encoding="utf-8")

    answer_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        if "Retrieved memories:" in user_msg:
            answer_prompts.append(user_msg)
            reply = "ok"
        else:
            reply = "yes"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": reply}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            },
        )

    endpoint = EvalEndpointConfig.resolve(
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen2.5-72B-Instruct",
        judge_model="Qwen/Qwen2.5-72B-Instruct",
        concurrency=1,
    )
    asyncio.run(
        run_dual_pareto(
            data_file=str(data_file),
            operating_points=("zero_llm_local_default", "firewall_off_control"),
            max_tokens_sweep=(4000,),
            dry_run=False,
            offline_embed=True,
            endpoint_config=endpoint,
            cache_dir=None,
            transport=httpx.MockTransport(handler),
        )
    )
    assert len(answer_prompts) == 2
    assert "<archivist_memory" in answer_prompts[0]
    assert "<archivist_memory" not in answer_prompts[1]
