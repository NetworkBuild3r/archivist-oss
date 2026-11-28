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
