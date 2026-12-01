"""Unit tests for INIT-032: content-date extraction, multi-evidence packing, and churn cleanup."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytestmark = pytest.mark.unit


class TestContentDateExtraction:
    """SPEC-001: deterministic leading-header date extraction & normalization."""

    def test_extract_content_date_slash_session_heading(self):
        from archivist.retrieval.temporal_parser import extract_content_date_from_text

        text = "# Session 14 (answer_abc_1) — 2023/05/09 (Tue) 19:21\n\n**user:** Hello"
        assert extract_content_date_from_text(text) == "2023-05-09"

    def test_extract_content_date_iso_and_leading_blank_lines(self):
        from archivist.retrieval.temporal_parser import extract_content_date_from_text

        assert extract_content_date_from_text("\n\nDate: 2024-11-02\nBody") == "2024-11-02"
        assert extract_content_date_from_text("## [2025-01-15] Standup\nDone") == "2025-01-15"

    def test_extract_content_date_ignores_body_dates_and_invalid_dates(self):
        from archivist.retrieval.temporal_parser import extract_content_date_from_text

        assert extract_content_date_from_text("Meeting notes\nBorn on 1995-03-12") == ""
        assert extract_content_date_from_text("# Session — 2023-02-31\nBody") == ""
        assert extract_content_date_from_text("") == ""
        assert extract_content_date_from_text("   \n  ") == ""

    def test_normalize_date_str_variants(self):
        from archivist.retrieval.temporal_parser import normalize_date_str

        assert normalize_date_str("2023/05/09") == "2023-05-09"
        assert normalize_date_str("2023-05-09T12:00:00Z") == "2023-05-09"
        assert normalize_date_str("2023-02-30") == ""
        assert normalize_date_str("not-a-date") == ""
        assert normalize_date_str(None) == ""


class TestL1HeadingDatePreservation:
    """SPEC-001: L1 query windows never strip leading session date headings."""

    def test_long_heading_is_trimmed_and_preserved_under_tight_budget(self):
        from archivist.utils.tokenizer import count_tokens
        from archivist.write.tiering import extract_l1_query_window

        filler = "Generic chatter about daily errands and grocery runs. "
        long_heading = (
            "# Session 42 (2023/05/19) — Extended conversation about marathon training "
            "plans, shoe rotation, hydration schedules, and upcoming race dates"
        )
        text = (
            f"{long_heading}\n\n"
            + (filler * 60)
            + "My fastest 10K time was 44:12 at the riverfront race.\n"
            + (filler * 60)
        )
        out = extract_l1_query_window(text, query="fastest 10K time riverfront race", max_tokens=90)
        assert "2023/05/19" in out
        assert "44:12" in out
        assert count_tokens(out) <= 90

    def test_oversized_single_anchor_still_retains_lead_heading(self):
        from archivist.utils.tokenizer import count_tokens
        from archivist.write.tiering import extract_l1_query_window

        long_turn = (
            "alpha beta gamma delta " * 25 + "NEEDLE_IBOTTA_START " + "epsilon zeta eta theta " * 25
        )
        text = f"# Session 9 — 2023/05/04\n{long_turn}"
        out = extract_l1_query_window(text, query="NEEDLE_IBOTTA_START", max_tokens=70)
        assert "2023/05/04" in out
        assert "NEEDLE_IBOTTA_START" in out
        assert count_tokens(out) <= 70


class TestRecencyTiebreaker:
    """SPEC-001: bounded corpus-relative recency tie-breaker."""

    def test_promotes_newer_superseding_session_within_close_tie_band(self):
        from archivist.storage.graph_retrieval import apply_recency_tiebreaker

        results = [
            {"id": "old", "score": 1.25, "content_date": "2023-05-01"},
            {"id": "new", "score": 1.23, "content_date": "2023-05-25"},
            {"id": "weak_newest", "score": 0.90, "content_date": "2023-05-30"},
        ]
        out = apply_recency_tiebreaker(results, temporal_intent="neutral")
        assert [r["id"] for r in out] == ["new", "old", "weak_newest"]
        assert "recency_tiebreak_bonus" not in out[2]

    def test_historical_intent_is_noop(self):
        from archivist.storage.graph_retrieval import apply_recency_tiebreaker

        results = [
            {"id": "old", "score": 1.25, "content_date": "2023-05-01"},
            {"id": "new", "score": 1.24, "content_date": "2023-05-25"},
        ]
        out = apply_recency_tiebreaker(results, temporal_intent="historical")
        assert [r["id"] for r in out] == ["old", "new"]

    def test_recency_intent_gives_stronger_tiebreak_than_neutral(self):
        from archivist.storage.graph_retrieval import apply_recency_tiebreaker

        base = [
            {"id": "old", "score": 1.25, "content_date": "2023-05-01"},
            {"id": "new", "score": 1.215, "content_date": "2023-05-25"},
        ]
        out_recency = apply_recency_tiebreaker([dict(r) for r in base], temporal_intent="recency")
        assert out_recency[0]["id"] == "new"

    def test_noop_when_single_date_or_missing_dates(self):
        from archivist.storage.graph_retrieval import apply_recency_tiebreaker

        same_date = [
            {"id": "a", "score": 1.25, "content_date": "2023-05-01"},
            {"id": "b", "score": 1.24, "content_date": "2023-05-01"},
        ]
        out = apply_recency_tiebreaker(same_date)
        assert [r["id"] for r in out] == ["a", "b"]
        assert apply_recency_tiebreaker([]) == []


class TestMultiEvidenceBalancedPacking:
    """SPEC-002: multi-evidence balanced budget allocation across ranks #1-#10."""

    def test_competitive_multi_session_balances_ranks_1_to_10_with_passages(self):
        from archivist.retrieval.context_packer import pack_context
        from archivist.utils.tokenizer import count_tokens

        filler = "Unrelated background discussion about errands and weather forecasts. "
        results = []
        for i in range(10):
            fact = f"I spent ${10 * (i + 1)} on bicycle gear item_{i + 1} at shop_{i + 1}."
            text = (
                f"# Session {i + 1} — 2023/05/{i + 10:02d}\n\n"
                + (filler * 120)
                + fact
                + "\n"
                + (filler * 120)
            )
            results.append(
                {
                    "id": f"sess-{i + 1}",
                    "score": 1.28 - i * 0.025,
                    "text": text,
                    "matched_passage": fact,
                    "date": f"2023-05-{i + 10:02d}",
                }
            )

        pc = pack_context(
            results,
            max_tokens=4000,
            tier_policy="adaptive",
            min_full_results=3,
            query="How much total did I spend on bicycle gear?",
        )
        assert pc.total_tokens <= 4000
        assert len(pc.sources) == 10

        # Rank #1 must NOT monopolize > 40% of the budget in multi-evidence mode
        tok_r1 = count_tokens(pc.sources[0]["tier_text"])
        assert 500 <= tok_r1 <= 1400, f"Rank #1 tokens={tok_r1} out of balanced range"

        # Ranks #1-#10 must ALL carry their matched passage and session date (not 40-tok L0!)
        for idx, src in enumerate(pc.sources):
            assert src["_packed_tier"] in ("l1", "l2"), (
                f"Rank #{idx + 1} starved to {src['_packed_tier']}"
            )
            assert f"item_{idx + 1}" in src["tier_text"], f"Rank #{idx + 1} missing matched passage"
            assert f"2023/05/{idx + 10:02d}" in src["tier_text"], (
                f"Rank #{idx + 1} missing session date"
            )

    def test_lone_dominant_winner_still_expands_to_full_l2(self):
        from archivist.retrieval.context_packer import pack_context

        filler = "Unrelated background discussion about coffee and schedules. "
        dominant_text = (
            "# Session 1 — 2023/05/01\n\n"
            + (filler * 100)
            + "My favorite hiking trail is Emerald Lake.\n"
            + (filler * 100)
        )
        others = [
            {
                "id": f"other-{i}",
                "score": 0.90 - i * 0.05,
                "text": f"# Session {i + 2} — 2023/05/0{i + 2}\n\n" + (filler * 100),
            }
            for i in range(4)
        ]
        results = [{"id": "dom", "score": 1.35, "text": dominant_text}, *others]
        pc = pack_context(
            results,
            max_tokens=4000,
            tier_policy="adaptive",
            min_full_results=3,
            query="What is my favorite hiking trail?",
        )
        assert pc.total_tokens <= 4000
        assert pc.sources[0]["_packed_tier"] == "l2"
        assert "Emerald Lake" in pc.sources[0]["tier_text"]


class TestSoftDeleteAndOutboxChurnFixes:
    """SPEC-003: O(1) point-registry soft delete + outbox payload clearing."""

    @pytest.mark.asyncio
    async def test_soft_delete_uses_memory_points_for_o1_qdrant_and_fts_child_exclusion(self):
        from archivist.lifecycle.memory_lifecycle import soft_delete_memory

        mock_client = MagicMock()
        mock_client.set_payload = MagicMock()
        mock_fts_exclude = AsyncMock(return_value=3)
        mock_lookup = AsyncMock(
            return_value=[
                {"memory_id": "mem-1", "qdrant_id": "mem-1", "point_type": "primary"},
                {"memory_id": "mem-1", "qdrant_id": "child-1", "point_type": "micro_chunk"},
                {"memory_id": "mem-1", "qdrant_id": "child-2", "point_type": "micro_chunk"},
            ]
        )

        with (
            patch("archivist.lifecycle.memory_lifecycle.qdrant_client", return_value=mock_client),
            patch("archivist.lifecycle.memory_lifecycle.collection_for", return_value="test_col"),
            patch("archivist.lifecycle.memory_lifecycle.lookup_memory_points", mock_lookup),
            patch("archivist.lifecycle.memory_lifecycle.set_fts_excluded_batch", mock_fts_exclude),
            patch(
                "archivist.storage.outbox.cancel_pending_outbox_upserts",
                AsyncMock(return_value=(0, False)),
            ),
            patch(
                "archivist.lifecycle.memory_lifecycle.curator_queue.enqueue",
                AsyncMock(return_value="op-1"),
            ),
            patch("archivist.lifecycle.memory_lifecycle.log_memory_event", AsyncMock()),
        ):
            res = await soft_delete_memory("mem-1", "test-ns")

        assert res["status"] == "soft_delete_initiated"
        # Exactly ONE O(1) set_payload call with [primary, child-1, child-2] — zero Filter scans!
        assert mock_client.set_payload.call_count == 1
        call_kwargs = mock_client.set_payload.call_args.kwargs
        assert call_kwargs["points"] == ["mem-1", "child-1", "child-2"]
        # FTS exclusion covers primary AND children immediately!
        mock_fts_exclude.assert_awaited_once_with(["mem-1", "child-1", "child-2"], 1)

    @pytest.mark.asyncio
    async def test_outbox_mark_applied_batch_clears_payload_in_single_update(self):
        from archivist.storage.outbox import OutboxProcessor

        executed: list[tuple[str, list]] = []

        class _FakeConn:
            async def execute(self, sql, params=None):
                executed.append((sql, list(params or [])))

        class _FakeWriteCtx:
            async def __aenter__(self):
                return _FakeConn()

            async def __aexit__(self, *args):
                return False

        fake_pool = MagicMock()
        fake_pool.write.return_value = _FakeWriteCtx()

        proc = OutboxProcessor(vector_backend=MagicMock())
        with patch("archivist.storage.sqlite_pool.pool", fake_pool):
            await proc._mark_applied_batch(["evt-1", "evt-2", "evt-3"])

        assert len(executed) == 1
        sql, params = executed[0]
        assert "status='applied'" in sql
        assert "payload=''" in sql
        assert params[1:] == ["evt-1", "evt-2", "evt-3"]

    def test_anchor_hint_without_query_terms_does_not_override_direct_lexical_match(self):
        from archivist.write.tiering import extract_l1_query_window

        filler = "Generic unrelated discussion about errands and weather. "
        user_turn = "I played Hyper Light Drifter, which took me 5 hours to finish."
        assistant_fluff = "Its episodic structure and emotional storytelling resonate deeply."
        text = (
            "# Session 12 — 2023/05/23\n\n"
            + user_turn
            + "\n"
            + (filler * 60)
            + assistant_fluff
            + "\n"
            + (filler * 60)
        )
        out = extract_l1_query_window(
            text,
            query="How many hours have I spent playing games in total?",
            max_tokens=120,
            anchor_hint=assistant_fluff,
        )
        assert "5 hours" in out
        assert "2023/05/23" in out

    @pytest.mark.asyncio
    async def test_outbox_drain_coalesces_consecutive_same_collection_deletes_and_upserts(self):
        import json

        from archivist.storage.outbox import OutboxProcessor

        rows = [
            (
                "e1",
                "qdrant_delete",
                json.dumps({"collection": "col_a", "ids": ["id1", "id2"]}),
                0,
                None,
            ),
            ("e2", "qdrant_delete", json.dumps({"collection": "col_a", "ids": ["id3"]}), 0, None),
            (
                "e3",
                "qdrant_upsert",
                json.dumps(
                    {
                        "collection": "col_a",
                        "points": [
                            {"id": "p1", "vector": [0.1, 0.2], "payload": {"namespace": "ns"}}
                        ],
                    }
                ),
                0,
                None,
            ),
            (
                "e4",
                "qdrant_upsert",
                json.dumps(
                    {
                        "collection": "col_a",
                        "points": [
                            {"id": "p2", "vector": [0.3, 0.4], "payload": {"namespace": "ns"}}
                        ],
                    }
                ),
                0,
                None,
            ),
        ]

        class _FakeCursor:
            rowcount = 0

            def __init__(self, data):
                self._data = data

            async def fetchall(self):
                return self._data

        class _FakeConn:
            async def execute(self, sql, params=None):
                if "status = 'pending'" in sql:
                    return _FakeCursor(rows)
                return _FakeCursor([])

        class _FakeWriteCtx:
            async def __aenter__(self):
                return _FakeConn()

            async def __aexit__(self, *args):
                return False

        fake_pool = MagicMock()
        fake_pool.write.return_value = _FakeWriteCtx()
        mock_backend = MagicMock()
        mock_backend.delete = AsyncMock()
        mock_backend.upsert = AsyncMock()

        proc = OutboxProcessor(vector_backend=mock_backend)
        with (
            patch("archivist.storage.sqlite_pool.pool", fake_pool),
            patch("archivist.storage.outbox._assert_upsert_namespace_safe"),
            patch("archivist.core.metrics.refresh_outbox_gauges_async", AsyncMock()),
            patch.object(proc, "_mark_applied_batch", AsyncMock()) as mock_mark,
        ):
            applied = await proc.drain()

        assert applied == 4
        # 2 consecutive deletes coalesced into 1 RPC, 2 consecutive upserts coalesced into 1 RPC!
        mock_backend.delete.assert_awaited_once_with("col_a", ["id1", "id2", "id3"])
        assert mock_backend.upsert.await_count == 1
        assert len(mock_backend.upsert.call_args.args[1]) == 2
        mock_mark.assert_awaited_once_with(["e1", "e2", "e3", "e4"])

    @pytest.mark.asyncio
    async def test_outbox_drain_coalesced_error_falls_back_to_per_event_replay(self):
        import json

        from archivist.storage.outbox import OutboxProcessor

        rows = [
            ("e1", "qdrant_delete", json.dumps({"collection": "col_a", "ids": ["id1"]}), 0, None),
            ("e2", "qdrant_delete", json.dumps({"collection": "col_a", "ids": ["id2"]}), 0, None),
            ("e3", "qdrant_delete", json.dumps(["not-a-dict"]), 0, None),
        ]

        class _FakeCursor:
            rowcount = 0

            def __init__(self, data):
                self._data = data

            async def fetchall(self):
                return self._data

        class _FakeConn:
            async def execute(self, sql, params=None):
                if "status = 'pending'" in sql:
                    return _FakeCursor(rows)
                return _FakeCursor([])

        class _FakeWriteCtx:
            async def __aenter__(self):
                return _FakeConn()

            async def __aexit__(self, *args):
                return False

        fake_pool = MagicMock()
        fake_pool.write.return_value = _FakeWriteCtx()
        mock_backend = MagicMock()
        # First call (coalesced batch) fails; individual replays succeed
        mock_backend.delete = AsyncMock(side_effect=[RuntimeError("batch fail"), None, None])

        proc = OutboxProcessor(vector_backend=mock_backend)
        with (
            patch("archivist.storage.sqlite_pool.pool", fake_pool),
            patch("archivist.core.metrics.refresh_outbox_gauges_async", AsyncMock()),
            patch.object(proc, "_mark_applied_batch", AsyncMock()) as mock_mark,
            patch.object(proc, "_mark_dead", AsyncMock()) as mock_dead,
        ):
            applied = await proc.drain()

        assert applied == 2
        assert mock_backend.delete.await_count == 3
        mock_mark.assert_awaited_once_with(["e1", "e2"])
        mock_dead.assert_awaited_once()
