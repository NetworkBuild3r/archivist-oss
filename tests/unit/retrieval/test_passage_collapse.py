"""Unit tests for INIT-031/SPEC-002 & SPEC-003: parent-child collapse, BM25 boost, and anchoring."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.retrieval]


class TestGraphPointsParentHelpers:
    """Batched parent resolution and namespace/suppression-scoped hydration."""

    async def test_resolve_parent_ids_and_fetch_parent_chunks(self, async_pool):
        from archivist.storage.chunk_lifecycle import set_chunk_suppressed
        from archivist.storage.graph_fts import upsert_fts_chunk
        from archivist.storage.graph_points import (
            fetch_parent_chunks_batch,
            register_memory_points_batch,
            resolve_parent_ids_batch,
        )

        await upsert_fts_chunk(
            qdrant_id="parent-1",
            text="# Session 1\nFull parent memory text with deep needle.",
            file_path="memory/parent-1",
            date="2023-05-20",
            agent_id="bench",
            namespace="ns-a",
            chunk_index=0,
            memory_type="episodic",
        )
        await upsert_fts_chunk(
            qdrant_id="parent-suppressed",
            text="Suppressed parent should never hydrate.",
            file_path="memory/parent-suppressed",
            date="2023-05-20",
            agent_id="bench",
            namespace="ns-a",
            chunk_index=0,
            memory_type="episodic",
        )
        await set_chunk_suppressed("parent-suppressed", "ns-a", suppressed=True)

        await upsert_fts_chunk(
            qdrant_id="parent-other-ns",
            text="Other namespace parent.",
            file_path="memory/parent-other-ns",
            date="2023-05-20",
            agent_id="bench",
            namespace="ns-b",
            chunk_index=0,
            memory_type="episodic",
        )

        await register_memory_points_batch(
            [
                {"memory_id": "parent-1", "qdrant_id": "parent-1", "point_type": "primary"},
                {"memory_id": "parent-1", "qdrant_id": "child-1a", "point_type": "micro_chunk"},
                {"memory_id": "parent-1", "qdrant_id": "child-1b", "point_type": "micro_chunk"},
                {
                    "memory_id": "parent-suppressed",
                    "qdrant_id": "child-sup",
                    "point_type": "micro_chunk",
                },
                {
                    "memory_id": "parent-other-ns",
                    "qdrant_id": "child-nsb",
                    "point_type": "micro_chunk",
                },
            ]
        )

        mapping = await resolve_parent_ids_batch(
            ["parent-1", "child-1a", "child-1b", "child-sup", "missing"]
        )
        assert mapping == {
            "child-1a": "parent-1",
            "child-1b": "parent-1",
            "child-sup": "parent-suppressed",
        }
        assert "parent-1" not in mapping  # primary point is not a child

        hydrated = await fetch_parent_chunks_batch(
            ["parent-1", "parent-suppressed", "parent-other-ns"],
            namespace="ns-a",
        )
        assert list(hydrated.keys()) == ["parent-1"]
        assert "Full parent memory text" in hydrated["parent-1"]["text"]


class TestCollapseChildrenToParents:
    """Pre-fusion collapse of vector and FTS5 child passage hits."""

    async def test_collapses_multiple_children_and_keeps_best_passage(self):
        from archivist.retrieval.memory_fusion import collapse_children_to_parents

        hits = [
            {
                "id": "child-1a",
                "parent_id": "parent-1",
                "is_parent": False,
                "chunk_index": 1,
                "chunk_type": "passage",
                "score": 0.72,
                "text": "# Session 1\nEarlier discussion about weather.",
            },
            {
                "id": "child-1b",
                "parent_id": "parent-1",
                "is_parent": False,
                "chunk_index": 4,
                "chunk_type": "passage",
                "score": 0.91,
                "text": "# Session 1\nMy daily commute is 45 minutes each way.",
            },
            {
                "id": "standalone-2",
                "parent_id": None,
                "is_parent": False,
                "chunk_index": 0,
                "score": 0.80,
                "text": "Short standalone memory.",
            },
        ]

        fake_parent_rows = {
            "parent-1": {
                "qdrant_id": "parent-1",
                "text": "# Session 1\nFull 16KB conversation containing commute details.",
                "file_path": "memory/parent-1",
                "date": "2023-05-20",
                "agent_id": "bench",
                "namespace": "ns-a",
                "memory_type": "episodic",
                "actor_id": "",
                "actor_type": "user",
                "tier_label": "l2",
            }
        }

        with patch(
            "archivist.storage.graph_points.fetch_parent_chunks_batch",
            new=AsyncMock(return_value=fake_parent_rows),
        ):
            collapsed = await collapse_children_to_parents(hits, namespace="ns-a")

        assert len(collapsed) == 2
        assert collapsed[0]["id"] == "parent-1"
        assert collapsed[0]["score"] == pytest.approx(0.91)
        assert collapsed[0]["is_parent"] is True
        assert collapsed[0]["parent_id"] is None
        assert "Full 16KB conversation" in collapsed[0]["text"]
        assert "45 minutes each way" in collapsed[0]["matched_passage"]
        assert collapsed[1]["id"] == "standalone-2"

    async def test_resolves_fts_child_hits_and_skips_suppressed_passage_parent(self):
        from archivist.retrieval.memory_fusion import collapse_children_to_parents

        fts_hits = [
            {
                "qdrant_id": "fts-child-1",
                "chunk_index": 3,
                "chunk_type": "passage",
                "score": 0.65,
                "bm25_score": 0.65,
                "text": "# Session 9\nStudied abroad at University of Melbourne.",
            },
            {
                "qdrant_id": "fts-child-sup",
                "chunk_index": 2,
                "chunk_type": "passage",
                "score": 0.99,
                "bm25_score": 0.99,
                "text": "Should be skipped because parent is suppressed.",
            },
        ]

        with (
            patch(
                "archivist.storage.graph_points.resolve_parent_ids_batch",
                new=AsyncMock(
                    return_value={
                        "fts-child-1": "parent-9",
                        "fts-child-sup": "parent-sup",
                    }
                ),
            ),
            patch(
                "archivist.storage.graph_points.fetch_parent_chunks_batch",
                new=AsyncMock(
                    return_value={
                        "parent-9": {
                            "qdrant_id": "parent-9",
                            "text": "# Session 9\nFull session text about study abroad.",
                            "file_path": "memory/parent-9",
                            "date": "2023-05-25",
                            "agent_id": "bench",
                            "namespace": "ns-a",
                            "memory_type": "episodic",
                        }
                    }
                ),
            ),
        ):
            collapsed = await collapse_children_to_parents(fts_hits, namespace="ns-a")

        assert len(collapsed) == 1
        assert collapsed[0]["id"] == "parent-9"
        assert "University of Melbourne" in collapsed[0]["matched_passage"]

    async def test_child_outranking_present_parent_keeps_child_score_and_parent_text(self):
        """Regression: child at rank #1 + parent at rank #45 must keep child's 0.618 score."""
        from archivist.retrieval.memory_fusion import collapse_children_to_parents

        hits = [
            {
                "id": "child-gold",
                "parent_id": "parent-gold",
                "is_parent": False,
                "chunk_index": 7,
                "chunk_type": "passage",
                "score": 0.618,
                "text": "# Session spotify\nMy Spotify playlist is Summer Vibes.",
            },
            {
                "id": "distractor",
                "parent_id": None,
                "is_parent": True,
                "chunk_index": 0,
                "score": 0.495,
                "text": "# Session distractor\nUnrelated Minecraft mods.",
            },
            {
                "id": "parent-gold",
                "parent_id": None,
                "is_parent": True,
                "chunk_index": 0,
                "score": 0.441,
                "text": "# Session spotify\nFull 13KB parent session including Summer Vibes.",
            },
        ]

        collapsed = await collapse_children_to_parents(hits, namespace="ns-a")
        assert len(collapsed) == 2
        assert collapsed[0]["id"] == "parent-gold"
        assert collapsed[0]["score"] == pytest.approx(0.618)
        assert "Full 13KB parent session" in collapsed[0]["text"]
        assert "Summer Vibes" in collapsed[0]["matched_passage"]
        assert collapsed[1]["id"] == "distractor"

    async def test_bm25_collapse_preserves_bm25_score_ranking(self):
        """BM25 hits have score=0 and bm25_score>0; collapse must sort by bm25_score."""
        from archivist.retrieval.memory_fusion import collapse_children_to_parents

        bm25_hits = [
            {
                "qdrant_id": "child-low",
                "chunk_index": 2,
                "bm25_score": 5.0,
                "text": "Lower BM25 child",
            },
            {
                "qdrant_id": "child-high",
                "chunk_index": 7,
                "bm25_score": 16.4,
                "text": "Higher BM25 Spotify playlist child",
            },
        ]
        with (
            patch(
                "archivist.storage.graph_points.resolve_parent_ids_batch",
                new=AsyncMock(return_value={"child-low": "p-low", "child-high": "p-high"}),
            ),
            patch(
                "archivist.storage.graph_points.fetch_parent_chunks_batch",
                new=AsyncMock(
                    return_value={
                        "p-low": {"qdrant_id": "p-low", "text": "Parent low"},
                        "p-high": {"qdrant_id": "p-high", "text": "Parent high"},
                    }
                ),
            ),
        ):
            collapsed = await collapse_children_to_parents(bm25_hits, namespace="ns-a")

        assert [r["id"] for r in collapsed] == ["p-high", "p-low"]
        assert collapsed[0]["bm25_score"] == pytest.approx(16.4)
        assert "Spotify playlist" in collapsed[0]["matched_passage"]

    def test_merge_vector_and_bm25_preserves_matched_passage(self):
        from archivist.storage.fts_search import merge_vector_and_bm25

        vec = [
            {
                "id": "p1",
                "score": 0.88,
                "text": "Full parent 1",
                "matched_passage": "Semantic match snippet from vector child",
            },
            {"id": "p2", "score": 0.70, "text": "Full parent 2"},
        ]
        bm25 = [
            {"id": "p1", "qdrant_id": "p1", "bm25_score": 0.5, "text": "Full parent 1"},
            {
                "id": "p2",
                "qdrant_id": "p2",
                "bm25_score": 0.9,
                "text": "Full parent 2",
                "matched_passage": "Lexical match snippet from BM25 child",
            },
        ]
        merged = merge_vector_and_bm25(vec, bm25)
        by_id = {r["id"]: r for r in merged}
        assert by_id["p1"]["matched_passage"] == "Semantic match snippet from vector child"
        assert by_id["p2"]["matched_passage"] == "Lexical match snippet from BM25 child"

    def test_merge_vector_and_bm25_lifts_bm25_confirmed_hit_among_tight_vector_scores(self):
        """A tightly-clustered vector hit confirmed at BM25 #1-#2 should beat pure-vector noise."""
        from archivist.storage.fts_search import merge_vector_and_bm25

        vec = [
            {"id": "dist-1", "score": 0.514, "text": "Pure vector distractor 1"},
            {"id": "dist-2", "score": 0.499, "text": "Pure vector distractor 2"},
            {"id": "dist-3", "score": 0.496, "text": "Pure vector distractor 3"},
            {"id": "gold", "score": 0.475, "text": "Previous role marketing specialist"},
        ]
        bm25 = [
            {"id": "other-b", "qdrant_id": "other-b", "bm25_score": 11.1, "text": "BM25 #1"},
            {"id": "gold", "qdrant_id": "gold", "bm25_score": 9.2, "text": "Previous role"},
        ]
        merged = merge_vector_and_bm25(vec, bm25)
        assert merged[0]["id"] == "gold"
        assert merged[0]["score"] > merged[1]["score"]


class TestBm25SmallNamespaceAndPhraseBoost:
    """BM25 runs AND + phrase boosts even when OR returns fewer than limit hits."""

    async def test_runs_and_and_phrase_when_or_has_two_hits(self):
        from archivist.storage.fts_search import search_bm25

        seen_modes: list[str] = []

        async def _fake_search_fts(*, fts_mode: str = "or", **kwargs):
            seen_modes.append(fts_mode)
            return [
                {"qdrant_id": "doc-1", "score": 1.0, "text": "daily commute to work"},
                {"qdrant_id": "doc-2", "score": 0.5, "text": "daily routine"},
            ]

        with (
            patch("archivist.storage.fts_search.BM25_ENABLED", True),
            patch("archivist.storage.fts_search.health.is_healthy", return_value=True),
            patch("archivist.storage.fts_search.search_fts", side_effect=_fake_search_fts),
        ):
            results = await search_bm25("daily commute to work", namespace="ns-small", limit=30)

        assert len(results) == 2
        assert "or" in seen_modes
        assert "and" in seen_modes


class TestSemanticPassageAnchoringAndBudget:
    """SPEC-003: anchor_hint centers L1 on semantic-only hits and fits ~2.8k Rank #1 L2."""

    def test_extract_l1_query_window_anchors_semantic_only_passage(self):
        from archivist.write.tiering import extract_l1_query_window

        header = "# Session career-01 — 2023/05/20"
        filler_before = "\n\n".join(
            f"Turn {i}: We talked about hiking trails, camping gear, and weekend weather."
            for i in range(25)
        )
        needle_para = (
            "User: Before switching into product design, I worked as a marketing specialist "
            "at a small startup for three years."
        )
        filler_after = "\n\n".join(
            f"Turn {i}: More discussion about coffee beans and espresso grinders."
            for i in range(25)
        )
        doc = f"{header}\n\n{filler_before}\n\n{needle_para}\n\n{filler_after}"

        # Query shares ZERO lexical tokens with needle_para ("occupation" vs "marketing specialist")
        window = extract_l1_query_window(
            doc,
            query="What was my previous occupation?",
            max_tokens=200,
            anchor_hint=f"{header}\n{needle_para}",
        )
        assert "marketing specialist" in window
        assert header in window

    def test_pack_context_upgrades_2800_tok_rank1_to_full_l2_under_4000(self):
        from archivist.retrieval.context_packer import pack_context
        from archivist.utils.tokenizer import count_tokens

        # Build a ~2,750-token Rank #1 session with the needle at the end
        rank1_body = (
            "# Session coupon-1 — 2023/05/22\n\n"
            + ("User: General grocery chat about produce and pantry staples. " * 260)
            + "\n\nUser: By the way I redeemed that $5 coupon on coffee creamer at Target."
        )
        assert 2400 < count_tokens(rank1_body) < 3000

        others = [
            {
                "id": f"other-{i}",
                "score": 0.7 - i * 0.05,
                "text": f"# Session other-{i}\n" + ("Unrelated background chatter. " * 220),
            }
            for i in range(1, 6)
        ]
        results = [{"id": "gold-1", "score": 0.95, "text": rank1_body}, *others]

        packed = pack_context(
            results,
            max_tokens=4000,
            tier_policy="adaptive",
            min_full_results=3,
            query="Where did I redeem a $5 coupon on coffee creamer?",
        )
        assert packed.total_tokens <= 4000
        assert packed.sources[0]["id"] == "gold-1"
        assert packed.sources[0]["_packed_tier"] == "l2"
        assert "Target" in packed.sources[0]["tier_text"]
        # Ranks #2-#5 still get substantive L1 windows (not starved to 1-line L0)
        for src in packed.sources[1:5]:
            assert src["_packed_tier"] in ("l1", "l2")

    def test_oversized_rank1_is_not_starved_by_slightly_smaller_rank2_l2(self):
        """Regression: if Rank #1 (3,400 tok) exceeds remaining_cap, Rank #2 (2,400 tok) must not
        monopolize remaining_cap in Pass 3 and leave Rank #1 stuck at 200 tokens."""
        from archivist.retrieval.context_packer import pack_context
        from archivist.utils.tokenizer import count_tokens

        rank1_text = "# Session newer — 2023/05/25\n" + ("Newer 5K PB is 25:50. " * 460)
        rank2_text = "# Session older — 2023/04/10\n" + ("Older 5K PB was 27:12. " * 280)
        others = [
            {"id": f"d-{i}", "score": 0.6 - i * 0.05, "text": f"Distractor {i}. " * 200}
            for i in range(5)
        ]
        results = [
            {"id": "newer", "score": 0.95, "text": rank1_text},
            {"id": "older", "score": 0.90, "text": rank2_text},
            *others,
        ]
        packed = pack_context(
            results,
            max_tokens=4000,
            tier_policy="adaptive",
            min_full_results=3,
            query="What is my personal best 5K time?",
        )
        assert packed.total_tokens <= 4000
        tok_rank1 = count_tokens(packed.sources[0]["tier_text"])
        tok_rank2 = count_tokens(packed.sources[1]["tier_text"])
        assert tok_rank1 > tok_rank2, (
            f"Rank #1 ({tok_rank1} tok) was starved by Rank #2 ({tok_rank2} tok)"
        )
        assert tok_rank1 > 1000
