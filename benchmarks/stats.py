"""Shared statistical utilities for Archivist benchmark harnesses.

All benchmark harnesses (LongMemEval, BEIR, pipeline) import from here so
that statistical methods are consistent and independently testable.
"""

from __future__ import annotations

import hashlib
import math
import random
import shutil
import statistics
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    *,
    seed: int | None = 42,
) -> tuple[float, float, float]:
    """Estimate mean and bootstrap 95% confidence interval.

    Uses the percentile bootstrap method: resample ``values`` with replacement
    ``n_boot`` times, compute the mean of each resample, then take the
    ``alpha/2`` and ``1 - alpha/2`` percentiles of the bootstrap distribution
    as the interval endpoints.

    Args:
        values:  Sequence of per-sample scores (e.g. 0/1 correctness flags or
                 float metrics). Must contain at least 2 elements.
        n_boot:  Number of bootstrap resamples.  1000 is standard for 95% CI.
        alpha:   Significance level.  0.05 gives a 95% CI.
        seed:    RNG seed for reproducibility.  Pass ``None`` for non-determinism.

    Returns:
        ``(mean, ci_low, ci_high)`` where ``ci_low`` and ``ci_high`` are the
        lower and upper bounds of the ``(1 - alpha) * 100``% confidence interval.

    Raises:
        ValueError: If ``values`` is empty or has fewer than 2 elements.

    Notes:
        - The CI is *only reliable when n >= 30*.  Callers should check
          ``len(values) >= 30`` before surfacing CI numbers to users.
        - The percentile bootstrap can be slightly conservative for proportions
          near 0 or 1, but is simple and widely understood.
    """
    n = len(values)
    if n < 2:
        raise ValueError(f"bootstrap_ci requires at least 2 values, got {n}")

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        resample = [rng.choice(values) for _ in range(n)]  # type: ignore[arg-type]
        means.append(statistics.mean(resample))

    means.sort()
    lo_idx = int(alpha / 2 * n_boot)
    hi_idx = int((1 - alpha / 2) * n_boot) - 1
    return (
        statistics.mean(values),
        means[max(lo_idx, 0)],
        means[min(hi_idx, n_boot - 1)],
    )


MIN_N_FOR_CI: int = 30
"""Minimum sample size before CI is surfaced in output.

Below this threshold the bootstrap percentile CI is unreliable and should
not be reported.  The field is still computed internally but excluded from
the output dict when n < MIN_N_FOR_CI.
"""


def maybe_ci(
    values: Sequence[float],
    key: str,
    out: dict,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int | None = 42,
) -> None:
    """Compute bootstrap CI for ``values`` and inject it into ``out`` if n >= 30.

    Mutates ``out`` in-place:
    - Always sets ``out[key]`` to the mean (rounded to 4 decimal places).
    - Sets ``out[key + "_ci95"]`` to ``[ci_low, ci_high]`` only when
      ``len(values) >= MIN_N_FOR_CI``.

    Args:
        values:  Per-sample metric values.
        key:     Output dict key for the mean (e.g. ``"overall_accuracy"``).
        out:     Dict to mutate.
        n_boot:  Passed to ``bootstrap_ci``.
        alpha:   Passed to ``bootstrap_ci``.
        seed:    Passed to ``bootstrap_ci``.
    """
    if not values:
        out[key] = 0.0
        return
    if len(values) == 1:
        out[key] = round(float(values[0]), 4)
        return
    mean, ci_lo, ci_hi = bootstrap_ci(values, n_boot=n_boot, alpha=alpha, seed=seed)
    out[key] = round(mean, 4)
    if len(values) >= MIN_N_FOR_CI:
        out[key + "_ci95"] = [round(ci_lo, 4), round(ci_hi, 4)]


_WILSON_Z_95: float = 1.959963984540054


def wilson_ci(
    successes: int,
    n: int,
    *,
    z: float = _WILSON_Z_95,
) -> tuple[float, float]:
    """Compute the Wilson score confidence interval for a binomial proportion.

    Unlike percentile bootstrap, Wilson score intervals are well-calibrated for
    both small smoke samples (e.g. ``n=5..20``) and boundary proportions (0% or 100%).
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if successes < 0 or successes > n:
        raise ValueError(f"successes must be in [0, {n}], got {successes}")
    if z <= 0:
        raise ValueError(f"z must be > 0, got {z}")
    if n == 0:
        return (0.0, 0.0)
    p_hat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p_hat * (1.0 - p_hat)) / n + z2 / (4.0 * n * n))) / denom
    lo = max(0.0, center - margin)
    hi = min(1.0, center + margin)
    return (round(lo, 4), round(hi, 4))


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile ``pct`` in ``[0, 100]``."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    clamped = max(0.0, min(100.0, pct))
    pos = (clamped / 100.0) * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def prompt_sha256(text: str) -> str:
    """Return a SHA-256 hex digest identifying a judge/answer prompt template."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def mcnemar_exact_test(
    a_correct: Sequence[bool],
    b_correct: Sequence[bool],
) -> dict[str, Any]:
    """Compute exact two-sided McNemar paired test between two binary outcome series.

    Compares system ``A`` against system ``B`` on identical paired items:
      - ``n_11``: both A and B correct
      - ``n_10``: A correct, B wrong
      - ``n_01``: A wrong, B correct
      - ``n_00``: both A and B wrong

    Uses the exact binomial distribution over ``n_disc = n_10 + n_01`` discordant
    pairs (zero external scipy dependency), plus Edwards continuity-corrected chi2.
    """
    if len(a_correct) != len(b_correct):
        raise ValueError(
            f"mcnemar_exact_test requires equal-length sequences "
            f"(got {len(a_correct)} vs {len(b_correct)})"
        )
    n = len(a_correct)
    n_11 = n_10 = n_01 = n_00 = 0
    for a, b in zip(a_correct, b_correct):
        ai, bi = bool(a), bool(b)
        if ai and bi:
            n_11 += 1
        elif ai and not bi:
            n_10 += 1
        elif not ai and bi:
            n_01 += 1
        else:
            n_00 += 1

    n_disc = n_10 + n_01
    if n_disc == 0:
        p_value = 1.0
        chi2_cc = 0.0
    else:
        k = min(n_10, n_01)
        # Exact two-sided binomial probability: 2 * sum_{i=0..k} C(n_disc, i) * 0.5^n_disc
        # Compute in log-space for numerical safety when n_disc is large.
        log_half = math.log(0.5) * n_disc
        tail = sum(
            math.exp(
                math.lgamma(n_disc + 1)
                - math.lgamma(i + 1)
                - math.lgamma(n_disc - i + 1)
                + log_half
            )
            for i in range(k + 1)
        )
        p_value = min(1.0, max(0.0, 2.0 * tail))
        chi2_cc = (max(0.0, abs(n_10 - n_01) - 1.0) ** 2) / n_disc

    acc_a = (n_11 + n_10) / n if n else 0.0
    acc_b = (n_11 + n_01) / n if n else 0.0
    return {
        "n_paired": n,
        "n_11": n_11,
        "n_10": n_10,
        "n_01": n_01,
        "n_00": n_00,
        "discordant": n_disc,
        "acc_a": round(acc_a, 4),
        "acc_b": round(acc_b, 4),
        "delta_pp": round((acc_a - acc_b) * 100.0, 3),
        "chi2_corrected": round(chi2_cc, 4),
        "p_value": round(p_value, 6),
        "significant_005": p_value < 0.05,
    }


def compute_pareto_frontier(
    points: Sequence[dict[str, Any]],
    *,
    accuracy_key: str = "overall_accuracy",
    latency_key: str = "latency_p50_ms",
    tokens_key: str = "median_context_tokens",
) -> list[dict[str, Any]]:
    """Annotate points with ``is_pareto_optimal`` (maximize accuracy, minimize latency & tokens).

    Returns a new list of point copies sorted by descending accuracy then ascending
    tokens and latency, with ``is_pareto_optimal: bool`` added to each entry.
    """
    annotated: list[dict[str, Any]] = []
    valid_coords: list[tuple[float, float, float] | None] = []
    for p in points:
        acc = p.get(accuracy_key)
        lat = p.get(latency_key)
        tok = p.get(tokens_key)
        if acc is None or lat is None or tok is None:
            valid_coords.append(None)
        else:
            valid_coords.append((float(acc), float(lat), float(tok)))

    for i, p in enumerate(points):
        copy = dict(p)
        ci = valid_coords[i]
        if ci is None:
            copy["is_pareto_optimal"] = False
            annotated.append(copy)
            continue
        dominated = False
        for j, cj in enumerate(valid_coords):
            if i == j or cj is None:
                continue
            no_worse = cj[0] >= ci[0] and cj[1] <= ci[1] and cj[2] <= ci[2]
            strictly_better = cj[0] > ci[0] or cj[1] < ci[1] or cj[2] < ci[2]
            if no_worse and strictly_better:
                dominated = True
                break
        copy["is_pareto_optimal"] = not dominated
        annotated.append(copy)

    annotated.sort(
        key=lambda x: (
            -(float(x[accuracy_key]) if x.get(accuracy_key) is not None else -1.0),
            float(x[tokens_key]) if x.get(tokens_key) is not None else float("inf"),
            float(x[latency_key]) if x.get(latency_key) is not None else float("inf"),
        )
    )
    return annotated


def _detect_git_sha() -> str:
    git_bin = shutil.which("git")
    if not git_bin:
        return "unknown"
    try:
        out = subprocess.check_output(
            [git_bin, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return "unknown"


def build_run_manifest(
    *,
    benchmark: str,
    profile: str,
    data_file: str,
    evaluated_questions: int,
    total_questions: int,
    judge_model: str,
    judge_prompt_hash: str,
    answer_model: str,
    embed_model: str,
    max_tokens: int,
    judge_fallbacks: int,
    estimated_usd: float,
    metrics: dict[str, Any],
    reproduce_cmd: str = "",
    git_sha: str | None = None,
) -> dict[str, Any]:
    """Build a canonical immutable benchmark run manifest (INIT-023/SPEC-003)."""
    return {
        "schema_version": "3.0",
        "benchmark": benchmark,
        "git_sha": git_sha or _detect_git_sha(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "profile": profile,
        "data_file": data_file,
        "total_questions": total_questions,
        "evaluated_questions": evaluated_questions,
        "models": {
            "embed_model": embed_model,
            "answer_model": answer_model,
            "judge_model": judge_model,
            "judge_prompt_sha256": judge_prompt_hash,
        },
        "max_tokens": max_tokens,
        "judge_fallbacks": judge_fallbacks,
        "estimated_usd": round(estimated_usd, 6),
        "metrics": metrics,
        "reproduce_cmd": reproduce_cmd,
    }
