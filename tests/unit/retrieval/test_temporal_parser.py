"""Unit tests for deterministic <2ms temporal & needle query parser (INIT-026/SPEC-014)."""

from __future__ import annotations

import time
from datetime import UTC, datetime

import pytest

from archivist.retrieval.temporal_parser import parse_temporal_query

pytestmark = [pytest.mark.unit, pytest.mark.retrieval]


def test_explicit_as_of_overrides_query_text():
    parsed = parse_temporal_query(
        "What changed in March 2025?",
        explicit_as_of="2024-11-15T12:00:00+00:00",
    )
    assert parsed.as_of == "2024-11-15T12:00:00+00:00"
    assert parsed.temporal_intent == "historical"


def test_parse_month_year_and_quarter():
    p_month = parse_temporal_query("Which database did we run in March 2025?")
    assert p_month.window_start == "2025-03-01T00:00:00+00:00"
    assert p_month.window_end == "2025-03-31T23:59:59+00:00"
    assert p_month.as_of == "2025-03-31T23:59:59+00:00"
    assert p_month.temporal_intent == "historical"

    p_q = parse_temporal_query("Deployments during Q2 2025")
    assert p_q.window_start == "2025-04-01T00:00:00+00:00"
    assert p_q.window_end == "2025-06-30T23:59:59+00:00"
    assert p_q.as_of == "2025-06-30T23:59:59+00:00"


def test_parse_relative_windows_anchored_on_reference_time():
    ref = datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC)

    p_yest = parse_temporal_query("What failed yesterday?", reference_time=ref)
    assert p_yest.as_of == "2026-06-14T23:59:59+00:00"
    assert p_yest.temporal_intent == "historical"

    p_days = parse_temporal_query("Incidents in the last 14 days", reference_time=ref)
    assert p_days.window_start == "2026-06-01T12:00:00+00:00"
    assert p_days.window_end == "2026-06-15T12:00:00+00:00"
    assert p_days.temporal_intent == "recency"

    assert (
        parse_temporal_query("Changes in the last 2 weeks", reference_time=ref).temporal_intent
        == "recency"
    )
    assert (
        parse_temporal_query("Changes in the last 3 months", reference_time=ref).temporal_intent
        == "recency"
    )
    assert (
        parse_temporal_query("Changes in the last 1 year", reference_time=ref).temporal_intent
        == "recency"
    )
    assert (
        parse_temporal_query("What happened last week?", reference_time=ref).temporal_intent
        == "recency"
    )
    assert (
        parse_temporal_query("What happened last month?", reference_time=ref).temporal_intent
        == "recency"
    )
    assert (
        parse_temporal_query("Deployments before 2025-05-01", reference_time="2026-06-15").as_of
        == "2025-05-01T00:00:00+00:00"
    )
    assert (
        parse_temporal_query("Deployments since 2025-05-01").window_start
        == "2025-05-01T00:00:00+00:00"
    )
    assert parse_temporal_query("Outages in 2024").as_of == "2024-12-31T23:59:59+00:00"
    assert parse_temporal_query("Check 2025-02-10 log").as_of == "2025-02-10T23:59:59+00:00"
    assert parse_temporal_query("What did we previously use?").temporal_intent == "historical"
    assert parse_temporal_query("What is the latest config?").temporal_intent == "recency"


def test_parse_date_range_and_needles():
    p = parse_temporal_query(
        "Check error on 10.99.1.42 between 2025-01-01 and 2025-03-01 in /etc/archivist/config.yaml"
    )
    assert p.window_start == "2025-01-01T00:00:00+00:00"
    assert p.window_end == "2025-03-01T23:59:59+00:00"
    assert "10.99.1.42" in p.needles
    assert "/etc/archivist/config.yaml" in p.needles


def test_parse_latency_under_2ms():
    t0 = time.perf_counter()
    for _ in range(50):
        parse_temporal_query("What did PaymentService use as of 2025-03-15 on 10.0.0.5?")
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 50.0
    assert avg_ms < 2.0, f"Temporal parser avg latency {avg_ms:.3f}ms exceeded 2ms budget"
