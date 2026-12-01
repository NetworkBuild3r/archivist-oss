"""Unit tests for INIT-033: turn-aware dialogue distillation, temporal grounding, and tail packing."""

from __future__ import annotations

import pytest

from archivist.retrieval.context_packer import pack_context
from archivist.retrieval.temporal_parser import (
    annotate_relative_dates,
    format_temporal_delta,
    parse_temporal_query,
)
from archivist.storage.graph_retrieval import apply_temporal_proximity_boost
from archivist.utils.tokenizer import count_tokens
from archivist.write.tiering import extract_l1_query_window

pytestmark = pytest.mark.unit


def _make_long_dialogue(
    heading: str,
    user_facts: list[str],
    assistant_filler: str | None = None,
    *,
    style: str = "bold",
) -> str:
    """Build a realistic multi-turn session where verbose assistant essays dominate ~88% of tokens."""
    filler = assistant_filler or (
        "Here is a thorough step-by-step breakdown covering best practices, considerations, "
        "preparation checklists, troubleshooting strategies, and long-term maintenance advice. "
        * 22
    )
    parts = [heading] if heading else []
    for idx, fact in enumerate(user_facts):
        if style == "bold":
            parts.append(f"**user:** {fact}")
            parts.append(f"**assistant:** Turn {idx + 1} response. {filler}")
        else:
            parts.append(f"User: {fact}")
            parts.append(f"Assistant: Turn {idx + 1} response. {filler}")
    return "\n\n".join(parts)


class TestTurnAwareDialogueDistillation:
    """INIT-033/SPEC-001: deterministic dialogue distillation in extract_l1_query_window."""

    def test_preserves_all_user_turns_and_date_heading_despite_verbose_assistant_essays(self):
        doc = _make_long_dialogue(
            "# Session 4 (sess_4) — 2023/04/12 (Wed) 18:10",
            [
                "I bought a snake plant from the downtown nursery this morning.",
                "I also picked up a fiddle leaf fig for my living room corner.",
                "By the way, my friend Sarah gifted me a pothos cutting last weekend.",
                "Can you give me general watering tips for indoor plants?",
            ],
        )
        assert count_tokens(doc) > 1500
        out = extract_l1_query_window(
            doc,
            query="How many plants did I acquire in the last month?",
            max_tokens=500,
        )
        assert count_tokens(out) <= 500
        assert "2023/04/12" in out
        assert "snake plant" in out
        assert "fiddle leaf fig" in out
        assert "pothos cutting" in out

    def test_preserves_plain_colon_dialogue_style(self):
        doc = _make_long_dialogue(
            "# Chat Log — 2023-05-01",
            [
                "I paid $45 for a new bike helmet.",
                "Yesterday I spent $140 on a bike tune-up at REI.",
            ],
            style="plain",
        )
        out = extract_l1_query_window(
            doc, query="How much money did I spend on bike expenses?", max_tokens=400
        )
        assert count_tokens(out) <= 400
        assert "2023-05-01" in out
        assert "$45" in out
        assert "$140" in out

    def test_assistant_targeted_query_preserves_matching_assistant_recommendation(self):
        doc = (
            "# Session 2 (sess_2) — 2023/03/15 (Wed) 10:00\n\n"
            "**user:** I am planning a weekend trip to Austin and want food ideas.\n\n"
            "**assistant:** For barbecue in Austin, I recommend Franklin Barbecue for brisket "
            "and Terry Black's for beef ribs. "
            + ("Extra general travel planning context. " * 45)
            + "\n\n"
            "**user:** Thanks, also what is the weather usually like in April?\n\n"
            "**assistant:** April is warm and pleasant with highs in the upper 70s. "
            + ("Additional seasonal weather commentary and packing reminders. " * 40)
        )
        out = extract_l1_query_window(
            doc,
            query="What barbecue restaurant did you recommend for my Austin trip?",
            max_tokens=260,
        )
        assert count_tokens(out) <= 260
        assert "2023/03/15" in out
        assert "Franklin Barbecue" in out

    def test_zero_user_overlap_assistant_fact_preserved(self):
        doc = (
            "# Session 9 — 2023/02/10\n\n"
            "**user:** Tell me about famous alpine peaks in Europe.\n\n"
            "**assistant:** The Matterhorn stands at 4,478 meters on the Swiss-Italian border. "
            + ("Background geography and climbing history details. " * 40)
            + "\n\n**user:** What else should I pack?\n\n"
            "**assistant:** Crampons and thermal layers are essential. "
            + ("More gear guidance. " * 40)
        )
        out = extract_l1_query_window(doc, query="Matterhorn elevation meters", max_tokens=220)
        assert count_tokens(out) <= 220
        assert "Matterhorn" in out
        assert "4,478" in out

    def test_tight_budget_enforces_hard_token_cap(self):
        doc = _make_long_dialogue(
            "# Session 1 — 2023/05/01",
            [
                f"User turn number {i} mentioning rare jazz vinyl records and budget."
                for i in range(10)
            ],
        )
        for cap in (60, 120, 200):
            out = extract_l1_query_window(doc, query="rare jazz vinyl records", max_tokens=cap)
            assert out
            assert count_tokens(out) <= cap

    def test_non_dialogue_prose_uses_sentence_extractor(self):
        prose = (
            "# Architecture Notes — 2025-01-15\n\n"
            + ("General overview paragraph about distributed systems and queues. " * 30)
            + "Critical needle: REDIS_SHARD_PORT=6399 handles session locking. "
            + ("Trailing operations runbook text. " * 30)
        )
        out = extract_l1_query_window(prose, query="REDIS_SHARD_PORT", max_tokens=100)
        assert count_tokens(out) <= 100
        assert "REDIS_SHARD_PORT=6399" in out


class TestDeterministicTemporalGrounding:
    """INIT-033/SPEC-002: relative target-date parsing, deltas, and inline annotations."""

    def test_parse_temporal_query_extracts_ago_and_last_weekday_with_slash_ref(self):
        p1 = parse_temporal_query(
            "What kitchen appliance did I buy 10 days ago?",
            reference_time="2023/05/30 (Tue) 23:40",
        )
        assert p1.target_date == "2023-05-20"
        assert p1.window_start is not None
        assert p1.window_end is not None

        p2 = parse_temporal_query(
            "What milestone did I mention four weeks ago?",
            explicit_as_of="2023/05/30 (Tue) 23:40",
            reference_time="2023/05/30 (Tue) 23:40",
        )
        assert p2.target_date == "2023-05-02"

        p3 = parse_temporal_query(
            "What relative event happened a month ago?",
            reference_time="2023-05-30",
        )
        assert p3.target_date == "2023-04-30"

        # 2023-05-30 is Tuesday → last Saturday is 2023-05-27.
        p4 = parse_temporal_query(
            "Who did I go with to the concert last Saturday?",
            reference_time="2023-05-30",
        )
        assert p4.target_date == "2023-05-27"

    def test_format_temporal_delta_accuracy(self):
        assert format_temporal_delta("2023-03-04", "2023/04/01 (Sat) 12:00") == (
            "28 days (4 weeks, ~0.9 months) before 2023-04-01"
        )
        assert (
            format_temporal_delta("2023-05-09", "2023-05-30")
            == "21 days (3 weeks) before 2023-05-30"
        )
        assert format_temporal_delta("2023-05-29", "2023-05-30") == "1 day before 2023-05-30"
        assert format_temporal_delta("2023-05-30", "2023-05-30") == "same day as 2023-05-30"
        assert format_temporal_delta("2023-06-02", "2023-05-30") == "3 days after 2023-05-30"
        assert format_temporal_delta("invalid", "2023-05-30") == ""

    def test_annotate_relative_dates_resolves_cues_skips_code_and_is_idempotent(self):
        # 2023-05-20 is Saturday → last Friday is 2023-05-19, last Saturday is 2023-05-13.
        raw = (
            "I bought the smoker yesterday and ordered wood chips the day before yesterday. "
            "I started prepping two days ago, signed up 2 weeks ago, stayed up late last night, "
            "plan to cook tomorrow, and met Sam last Friday.\n"
            "```python\n# yesterday and tomorrow inside code stay untouched\n```"
        )
        once = annotate_relative_dates(raw, "2023-05-20")
        assert "yesterday [2023-05-19]" in once
        assert "the day before yesterday [2023-05-18]" in once
        assert "two days ago [2023-05-18]" in once
        assert "2 weeks ago [2023-05-06]" in once
        assert "last night [2023-05-19]" in once
        assert "tomorrow [2023-05-21]" in once
        assert "last Friday [2023-05-19]" in once
        assert "# yesterday and tomorrow inside code stay untouched" in once
        # Idempotent on repeated application
        assert annotate_relative_dates(once, "2023-05-20") == once


class TestTemporalPackingAndProximityBoost:
    """INIT-033/SPEC-002 & SPEC-003: timeline headers, relevance preservation, tail budget, proximity boost."""

    def test_pack_context_stamps_timeline_and_preserves_relevance_order(self):
        results = [
            {
                "id": "newer",
                "score": 0.92,
                "content_date": "2023-05-15",
                "text": "I upgraded to a 70-200mm zoom lens yesterday.",
            },
            {
                "id": "older",
                "score": 0.89,
                "content_date": "2023-02-01",
                "text": "I bought a 50mm prime lens last night.",
            },
        ]
        pc = pack_context(
            results,
            max_tokens=400,
            tier_policy="adaptive",
            query="What camera lens do I currently own?",
            reference_time="2023/05/30 (Tue) 10:00",
        )
        # Relevance order preserved (newer stays #0, older stays #1)
        assert [s["id"] for s in pc.sources] == ["newer", "older"]
        assert pc.total_tokens <= 400
        # Chronological rank, pairwise gap, and exact delta stamped
        assert (
            "[Timeline: 2023-05-15 (Mon) | chronological #2/2 (latest) | "
            "+103 days (~14.7 weeks) after 2023-02-01 | 15 days (~2.1 weeks) before 2023-05-30]"
            in pc.sources[0]["tier_text"]
        )
        assert "yesterday [2023-05-14]" in pc.sources[0]["tier_text"]
        assert (
            "[Timeline: 2023-02-01 (Wed) | chronological #1/2 (earliest) |"
            in pc.sources[1]["tier_text"]
        )
        assert "last night [2023-01-31]" in pc.sources[1]["tier_text"]

    def test_pack_context_reserves_grounding_headroom_under_full_4000_budget(self):
        # Even with 6 long sessions that would otherwise consume ~3995/4000 tokens,
        # grounding reserve ensures every dated memory receives [Timeline: ...] + today [YYYY-MM-DD].
        results = [
            {
                "id": f"s-{i}",
                "score": round(0.92 - i * 0.01, 4),
                "content_date": f"2023-01-{10 + i * 3:02d}",
                "text": _make_long_dialogue(
                    f"# Session {i} — 2023/01/{10 + i * 3:02d}",
                    [f"I finished chapter {i} of The Nightingale today."],
                ),
            }
            for i in range(6)
        ]
        pc = pack_context(
            results,
            max_tokens=4000,
            tier_policy="adaptive",
            query="How many days did it take to finish The Nightingale?",
        )
        assert pc.total_tokens <= 4000
        for src in pc.sources:
            assert src["tier_text"].startswith("[Timeline: 2023-01-")
            assert "today [2023-01-" in src["tier_text"]

    def test_tail_ranks_6_to_10_receive_expanded_distilled_windows_under_4000_tokens(self):
        results = []
        for i in range(10):
            doc = _make_long_dialogue(
                f"# Session {i + 1} — 2023/04/{i + 1:02d}",
                [
                    f"User fact A in session {i + 1}: visited museum_{i + 1}.",
                    f"User fact B in session {i + 1}: spent ${20 + i} on tickets.",
                    f"User fact C in session {i + 1}: went with friend_{i + 1}.",
                ],
            )
            results.append(
                {
                    "id": f"sess-{i + 1}",
                    "score": round(0.90 - i * 0.015, 4),
                    "content_date": f"2023-04-{i + 1:02d}",
                    "text": doc,
                }
            )
        pc = pack_context(
            results,
            max_tokens=4000,
            tier_policy="adaptive",
            query="List all museums I visited and how much I spent on tickets",
            reference_time="2023-05-01",
        )
        assert pc.total_tokens <= 4000
        assert len(pc.sources) == 10
        # Even rank #6-#10 sessions preserve their distilled user facts
        for idx in range(5, 10):
            txt = pc.sources[idx]["tier_text"]
            assert f"museum_{idx + 1}" in txt, f"Rank #{idx + 1} missing user fact"

    def test_apply_temporal_proximity_boost_promotes_exact_date_without_dropping_others(self):
        hits = [
            {"id": "distractor-a", "score": 0.78, "content_date": "2023-01-15"},
            {"id": "undated-ref", "score": 0.75},
            {"id": "target-hit", "score": 0.72, "content_date": "2023-05-20"},
            {"id": "far-hit", "score": 0.71, "content_date": "2023-03-01"},
        ]
        out = apply_temporal_proximity_boost(hits, target_date="2023-05-20")
        assert len(out) == 4  # never hard-filters
        assert out[0]["id"] == "target-hit"
        assert out[0]["temporal_proximity_bonus"] > 0
        # Undated and far hits remain untouched
        assert next(r for r in out if r["id"] == "undated-ref")["score"] == 0.75
        assert next(r for r in out if r["id"] == "far-hit")["score"] == 0.71

    def test_apply_temporal_proximity_boost_noop_on_invalid_or_empty(self):
        assert apply_temporal_proximity_boost([], target_date="2023-05-20") == []
        sample = [{"id": "a", "score": 0.5, "content_date": "2023-05-20"}]
        assert apply_temporal_proximity_boost(sample, target_date=None) == sample
        assert apply_temporal_proximity_boost(sample, target_date="bad-date") == sample
