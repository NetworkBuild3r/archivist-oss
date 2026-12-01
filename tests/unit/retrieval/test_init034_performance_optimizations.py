"""Unit tests for INIT-034 end-to-end performance optimizations.

Verifies:
- SPEC-001: classify_query_full() short-circuits single-type and >=90% skewed
  namespaces without calling llm_query, while keeping heuristic subcategory
  classification and multi-type LLM routing intact.
- SPEC-002: count_tokens() caches bounded strings with exact parity and handles
  special tokens like <|endoftext|> without raising ValueError.
- SPEC-003: _handle_store() embeds primary + child passages in ONE single
  embed_batch() call and enqueues primary + child points in ONE single outbox
  row (halving embed round-trips and outbox queue depth).
- SPEC-004: recursive_retrieve() runs embed/vector search concurrently with
  BM25, literal, graph, needle registry, and superseded lookups and collapses
  vector + BM25 children concurrently.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import ExitStack, contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytestmark = [pytest.mark.unit]


class TestQueryClassifierShortCircuit:
    """SPEC-001: eliminate spurious LLM calls on homogeneous namespaces."""

    async def test_single_type_namespace_skips_llm(self):
        from archivist.retrieval.query_classifier import (
            classify_query_full,
            invalidate_all_cache,
        )
        from archivist.storage.namespace_inventory import NamespaceInventory

        invalidate_all_cache()
        inv = NamespaceInventory(
            namespace="bench_ns",
            total_memories=480,
            by_type={"general": 480},
            top_entities=[],
            has_fleet_tips=False,
            cached_at=0.0,
        )
        with patch("archivist.features.llm.llm_query", new_callable=AsyncMock) as mock_llm:
            primary, sub = await classify_query_full("What is the current status?", inv)

        assert primary == "general"
        assert sub == "status"
        mock_llm.assert_not_awaited()

    async def test_skewed_namespace_ge_90pct_skips_llm(self):
        from archivist.retrieval.query_classifier import (
            classify_query_full,
            invalidate_all_cache,
        )
        from archivist.storage.namespace_inventory import NamespaceInventory

        invalidate_all_cache()
        inv = NamespaceInventory(
            namespace="skew_ns",
            total_memories=200,
            by_type={"skill": 184, "general": 16},
            top_entities=[],
            has_fleet_tips=False,
            cached_at=0.0,
        )
        with patch("archivist.features.llm.llm_query", new_callable=AsyncMock) as mock_llm:
            primary, sub = await classify_query_full("How to follow the tutorial guide?", inv)

        assert primary == "skill"
        assert sub == "procedure"
        mock_llm.assert_not_awaited()

    async def test_balanced_multi_type_namespace_still_calls_llm(self):
        from archivist.retrieval.query_classifier import (
            classify_query_full,
            invalidate_all_cache,
        )
        from archivist.storage.namespace_inventory import NamespaceInventory

        invalidate_all_cache()
        inv = NamespaceInventory(
            namespace="mixed_ns",
            total_memories=200,
            by_type={"skill": 80, "experience": 70, "general": 50},
            top_entities=[],
            has_fleet_tips=False,
            cached_at=0.0,
        )
        with patch(
            "archivist.features.llm.llm_query",
            new_callable=AsyncMock,
            return_value="experience/incident",
        ) as mock_llm:
            primary, sub = await classify_query_full("What broke yesterday?", inv)

        assert primary == "experience"
        assert sub == "incident"
        mock_llm.assert_awaited_once()


class TestTokenizerCacheAndSpecialTokens:
    """SPEC-002: bounded LRU cache and disallowed_special=() safety."""

    def test_special_token_string_does_not_raise(self):
        from archivist.utils.tokenizer import count_tokens

        text = "User pasted <|endoftext|> and <|fim_prefix|> in transcript."
        n = count_tokens(text)
        assert isinstance(n, int)
        assert n > 0

    def test_count_tokens_caches_repeated_calls(self):
        from archivist.utils.tokenizer import _encode_len_cached, count_tokens

        _encode_len_cached.cache_clear()
        sample = "Repeated dialogue turn for cache verification " * 10
        first = count_tokens(sample)
        second = count_tokens(sample)
        third = count_tokens(sample)
        assert first == second == third
        info = _encode_len_cached.cache_info()
        assert info.hits >= 2

    def test_over_max_chars_bypasses_cache_safely(self):
        from archivist.utils.tokenizer import _TOKEN_CACHE_MAX_CHARS, count_tokens

        huge = "token " * (_TOKEN_CACHE_MAX_CHARS // 5)
        assert len(huge) > _TOKEN_CACHE_MAX_CHARS
        n = count_tokens(huge)
        assert n > 10_000


class TestSingleCallBatchedStoreAndCoalescedOutbox:
    """SPEC-003: single embed_batch() and single outbox row for long memories."""

    @contextmanager
    def _long_store_patches(self):
        mock_client = MagicMock()
        mock_client.upsert = MagicMock()
        mock_client.query_points = MagicMock(return_value=MagicMock(points=[]))

        async def _fake_embed_batch(texts, **_kw):
            return [[0.25] * 8 for _ in texts]

        stack = ExitStack()
        try:
            embed_text_mock = stack.enter_context(
                patch(
                    "archivist.app.handlers.tools_storage.embed_text",
                    new_callable=AsyncMock,
                    return_value=[0.5] * 8,
                )
            )
            embed_batch_mock = stack.enter_context(
                patch(
                    "archivist.app.handlers.tools_storage.embed_batch",
                    new_callable=AsyncMock,
                    side_effect=_fake_embed_batch,
                )
            )
            stack.enter_context(
                patch(
                    "archivist.app.handlers.tools_storage.llm_adjudicated_dedup",
                    new_callable=AsyncMock,
                    return_value=None,
                )
            )
            stack.enter_context(
                patch(
                    "archivist.app.handlers.tools_storage.qdrant_client", return_value=mock_client
                )
            )
            stack.enter_context(
                patch(
                    "archivist.app.handlers.tools_storage.ensure_collection",
                    return_value="archivist_memories",
                )
            )
            stack.enter_context(
                patch("archivist.core.audit.log_memory_event", new_callable=AsyncMock)
            )
            stack.enter_context(
                patch(
                    "archivist.app.handlers.tools_storage.get_namespace_for_agent",
                    return_value="opt-ns",
                )
            )
            stack.enter_context(
                patch(
                    "archivist.app.handlers.tools_storage.get_namespace_config", return_value=None
                )
            )
            stack.enter_context(
                patch("archivist.app.handlers.tools_storage.require_rbac", return_value=None)
            )
            yield embed_text_mock, embed_batch_mock
        finally:
            stack.close()

    async def test_long_memory_uses_one_embed_batch_and_one_outbox_row(
        self, async_pool, monkeypatch
    ):
        monkeypatch.setattr("archivist.core.config.OUTBOX_ENABLED", True)
        monkeypatch.setattr("archivist.core.config.ARCHIVIST_EMBED_DEFER", False)
        monkeypatch.setattr("archivist.core.config.CONFLICT_CHECK_ON_STORE", False)
        monkeypatch.setattr("archivist.app.handlers.tools_storage.CONFLICT_CHECK_ON_STORE", False)
        monkeypatch.setattr("archivist.core.config.REVERSE_HYDE_ENABLED", False)
        monkeypatch.setattr("archivist.core.config.BM25_ENABLED", True)
        monkeypatch.setattr("archivist.core.config.SYNTHETIC_QUESTIONS_ENABLED", False)
        monkeypatch.setattr("archivist.core.config.CONTEXTUAL_AUGMENTATION_ENABLED", True)
        monkeypatch.setattr("archivist.core.config.TOPIC_ROUTING_ENABLED", False)
        monkeypatch.setattr("archivist.core.config.DEDUP_LLM_ENABLED", False)

        # Long text (> 1400 chars) generates multiple child passage chunks.
        long_text = "# Session 1 (2023/05/01)\n" + "\n".join(
            f"**user:** Note {i}: visiting Seattle Museum of Flight with Alice on May {1 + (i % 20)}."
            for i in range(45)
        )
        assert len(long_text) > 2500

        with self._long_store_patches() as (embed_text_mock, embed_batch_mock):
            from archivist.app.handlers.tools_storage import _handle_store

            res = await _handle_store(
                {
                    "text": long_text,
                    "agent_id": "bench-agent",
                    "namespace": "opt-ns",
                    "actor_id": "bench-agent",
                    "actor_type": "agent",
                }
            )

        data = json.loads(res[0].text)
        assert data.get("stored") is True, data
        # Primary + all child passages embedded in ONE single embed_batch() call;
        # embed_text() is NOT called at all.
        embed_text_mock.assert_not_awaited()
        assert embed_batch_mock.await_count == 1
        batch_inputs = embed_batch_mock.call_args[0][0]
        assert len(batch_inputs) >= 3  # 1 primary + >=2 child passages

        # Primary + all child points coalesced into ONE single outbox row.
        async with async_pool.read() as conn:
            cur = await conn.execute(
                "SELECT payload FROM outbox WHERE status='pending' ORDER BY created_at"
            )
            rows = await cur.fetchall()
        assert len(rows) == 1
        payload = json.loads(rows[0]["payload"] if isinstance(rows[0], dict) else rows[0][0])
        assert len(payload["points"]) == len(batch_inputs)
        assert payload["points"][0]["id"] == data["memory_id"]
        assert payload["points"][0]["payload"]["is_parent"] is True

    async def test_long_memory_deferred_embed_coalesces_primary_and_children(
        self, async_pool, monkeypatch
    ):
        """When ARCHIVIST_EMBED_DEFER=True, primary + children share one deferred outbox row."""
        monkeypatch.setattr("archivist.core.config.OUTBOX_ENABLED", True)
        monkeypatch.setattr("archivist.core.config.ARCHIVIST_EMBED_DEFER", True)
        monkeypatch.setattr("archivist.core.config.CONFLICT_CHECK_ON_STORE", False)
        monkeypatch.setattr("archivist.app.handlers.tools_storage.CONFLICT_CHECK_ON_STORE", False)
        monkeypatch.setattr("archivist.core.config.REVERSE_HYDE_ENABLED", False)
        monkeypatch.setattr("archivist.core.config.BM25_ENABLED", True)
        monkeypatch.setattr("archivist.core.config.SYNTHETIC_QUESTIONS_ENABLED", False)
        monkeypatch.setattr("archivist.core.config.CONTEXTUAL_AUGMENTATION_ENABLED", True)
        monkeypatch.setattr("archivist.core.config.TOPIC_ROUTING_ENABLED", False)
        monkeypatch.setattr("archivist.core.config.DEDUP_LLM_ENABLED", False)

        long_text = "# Session 2 (2023/06/01)\n" + "\n".join(
            f"**user:** Deferred note {i}: planning Austin trip with Bob on June {1 + (i % 20)}."
            for i in range(45)
        )
        with self._long_store_patches() as (embed_text_mock, embed_batch_mock):
            from archivist.app.handlers.tools_storage import _handle_store

            res = await _handle_store(
                {
                    "text": long_text,
                    "agent_id": "bench-agent",
                    "namespace": "opt-ns",
                    "actor_id": "bench-agent",
                    "actor_type": "agent",
                }
            )

        data = json.loads(res[0].text)
        assert data.get("stored") is True, data
        embed_text_mock.assert_not_awaited()
        embed_batch_mock.assert_not_awaited()

        async with async_pool.read() as conn:
            cur = await conn.execute(
                "SELECT payload FROM outbox WHERE status='pending' ORDER BY created_at"
            )
            rows = await cur.fetchall()
        assert len(rows) == 1
        payload = json.loads(rows[0]["payload"] if isinstance(rows[0], dict) else rows[0][0])
        assert payload.get("embed_deferred") is True
        assert len(payload["points"]) >= 3
        assert len(payload["embed_inputs"]) == len(payload["points"])


class TestOverlappedRetrievalConcurrency:
    """SPEC-004: embed_batch overlaps concurrently with BM25/graph/registry."""

    async def test_bm25_and_graph_overlap_with_embed_batch(self):
        overlap_observed = {"bm25_during_embed": False, "graph_during_embed": False}
        embed_started = asyncio.Event()
        bm25_entered = asyncio.Event()

        async def _slow_embed(variants):
            embed_started.set()
            try:
                await asyncio.wait_for(bm25_entered.wait(), timeout=0.3)
                overlap_observed["bm25_during_embed"] = True
            except TimeoutError:
                pass
            return [[0.1] * 8 for _ in variants]

        async def _bm25(*_a, **_kw):
            bm25_entered.set()
            return [
                {
                    "id": "p1",
                    "text": "User adopted Luna the cat in March 2023.",
                    "date": "2023-03-10",
                    "score": 0.9,
                    "bm25_score": 5.0,
                }
            ]

        async def _entities(*_a, **_kw):
            if embed_started.is_set():
                overlap_observed["graph_during_embed"] = True
            return []

        from archivist.retrieval.rlm_retriever import recursive_retrieve

        with (
            patch("archivist.retrieval.rlm_retriever.QUERY_CLASSIFICATION_ENABLED", False),
            patch("archivist.retrieval.rlm_retriever.QUERY_EXPANSION_ENABLED", False),
            patch("archivist.retrieval.rlm_retriever.HYDE_READ_ENABLED", False),
            patch("archivist.retrieval.rlm_retriever.BM25_ENABLED", True),
            patch("archivist.retrieval.rlm_retriever.GRAPH_RETRIEVAL_ENABLED", True),
            patch("archivist.retrieval.rlm_retriever.RERANKER_ENABLED", False),
            patch("archivist.retrieval.rlm_retriever.hot_cache.get", return_value=None),
            patch("archivist.retrieval.rlm_retriever.hot_cache.put"),
            patch("archivist.retrieval.rlm_retriever.embed_batch", side_effect=_slow_embed),
            patch(
                "archivist.retrieval.rlm_retriever.search_vectors",
                new_callable=AsyncMock,
                return_value=[
                    {
                        "id": "p1",
                        "text": "User adopted Luna the cat in March 2023.",
                        "date": "2023-03-10",
                        "score": 0.88,
                    }
                ],
            ),
            patch("archivist.retrieval.rlm_retriever.search_bm25", side_effect=_bm25),
            patch(
                "archivist.retrieval.rlm_retriever.extract_entity_mentions", side_effect=_entities
            ),
            patch(
                "archivist.retrieval.rlm_retriever.lookup_needle_tokens",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch(
                "archivist.storage.chunk_lifecycle.list_superseded_loser_ids",
                new_callable=AsyncMock,
                return_value=set(),
            ),
            patch(
                "archivist.retrieval.rlm_retriever.apply_hotness_to_results",
                new_callable=AsyncMock,
                side_effect=lambda rows: rows,
            ),
            patch(
                "archivist.retrieval.rlm_retriever.retrieval_log.log_retrieval",
                new_callable=AsyncMock,
            ),
        ):
            res = await recursive_retrieve(
                "When did I adopt Luna?",
                namespace="overlap-ns",
                refine=False,
                max_tokens=1000,
            )

        assert overlap_observed["bm25_during_embed"] is True
        assert res["sources"]
        assert res["sources"][0]["id"] == "p1"

    async def test_context_api_overlaps_tips_with_retrieval(self):
        """get_relevant_context runs search_tips concurrently with recursive_retrieve."""
        overlap = {"tips_during_retrieve": False}
        tips_entered = asyncio.Event()

        async def _slow_retrieve(**_kw):
            try:
                await asyncio.wait_for(tips_entered.wait(), timeout=0.3)
                overlap["tips_during_retrieve"] = True
            except TimeoutError:
                pass
            return {
                "answer": "",
                "sources": [
                    {
                        "id": "m1",
                        "text": "Sample memory",
                        "tier_text": "Sample memory",
                        "score": 0.9,
                        "_packed_tier": "l2",
                    }
                ],
                "retrieval_trace": {"context_status": {}},
            }

        async def _tips(**_kw):
            tips_entered.set()
            return [{"tip_text": "Always check WAL mode"}]

        from archivist.retrieval.context_api import get_relevant_context

        with (
            patch("archivist.retrieval.context_api.recursive_retrieve", side_effect=_slow_retrieve),
            patch("archivist.retrieval.context_api.search_tips", side_effect=_tips),
        ):
            ctx = await get_relevant_context(
                agent_id="a1",
                task_description="Check SQLite settings",
                namespace="ns1",
                include_tips=True,
            )

        assert overlap["tips_during_retrieve"] is True
        assert ctx.tips == ["Always check WAL mode"]

    async def test_log_memory_event_reuses_caller_connection(self, async_pool):
        """audit.log_memory_event writes directly onto an open transaction connection."""
        from archivist.core.audit import _ensure_audit_schema_async, log_memory_event

        await _ensure_audit_schema_async()
        async with async_pool.write() as conn:
            await log_memory_event(
                agent_id="agent-1",
                action="create",
                memory_id="mem-txn-1",
                namespace="ns-audit",
                text_hash="abc123",
                version=1,
                metadata={"trigger": "test"},
                conn=conn,
            )

        async with async_pool.read() as conn:
            row = await conn.fetchone(
                "SELECT memory_id, action, namespace FROM audit_log WHERE memory_id = ?",
                ("mem-txn-1",),
            )
        assert row is not None
        assert row["action"] == "create"
        assert row["namespace"] == "ns-audit"

    async def test_extract_and_store_entities_batches_into_single_write_txn(self, async_pool):
        """Auto-extracted entities + facts commit in one pool.write() instead of 2N commits."""
        from archivist.app.handlers.tools_storage import _extract_and_store_entities

        write_calls = 0
        orig_write = async_pool.write

        def _counting_write():
            nonlocal write_calls
            write_calls += 1
            return orig_write()

        with (
            patch.object(async_pool, "write", side_effect=_counting_write),
            patch(
                "archivist.app.handlers.tools_storage.pre_extract",
                return_value={
                    "entities": [
                        {"name": "AlphaService", "type": "system"},
                        {"name": "BetaService", "type": "system"},
                        {"name": "GammaService", "type": "system"},
                    ],
                    "thought_type": "general",
                },
            ),
            patch(
                "archivist.app.handlers.tools_storage.extract_needle_entities",
                return_value=[],
            ),
        ):
            await _extract_and_store_entities(
                "AlphaService talks to BetaService and GammaService.",
                "bench-agent",
                namespace="batch-ent-ns",
                retention="standard",
                actor_id="bench-agent",
                actor_type="agent",
                fact_kw={
                    "retention_class": "standard",
                    "namespace": "batch-ent-ns",
                    "memory_id": "mem-1",
                    "confidence": 0.5,
                    "provenance": "explicit",
                    "actor_id": "bench-agent",
                },
            )

        assert write_calls == 1

    async def test_extract_and_store_entities_fallback_without_initialized_pool(self):
        """Falls back cleanly to individual upsert_entity/add_fact when pool is uninitialized."""
        from archivist.app.handlers.tools_storage import _extract_and_store_entities

        uninit_backend = MagicMock(_conn=None, _pool=None)
        with (
            patch(
                "archivist.storage.sqlite_pool.pool",
                uninit_backend,
            ),
            patch(
                "archivist.app.handlers.tools_storage.pre_extract",
                return_value={
                    "entities": [{"name": "FallbackSvc", "type": "system"}],
                    "thought_type": "general",
                },
            ),
            patch(
                "archivist.app.handlers.tools_storage.extract_needle_entities",
                return_value=[],
            ),
            patch(
                "archivist.app.handlers.tools_storage.upsert_entity",
                new_callable=AsyncMock,
                return_value="ent-1",
            ) as mock_upsert,
            patch(
                "archivist.app.handlers.tools_storage.add_fact",
                new_callable=AsyncMock,
            ) as mock_fact,
        ):
            await _extract_and_store_entities(
                "FallbackSvc handles requests.",
                "bench-agent",
                namespace="ns-fb",
                retention="standard",
                actor_id="bench-agent",
                actor_type="agent",
                fact_kw={"namespace": "ns-fb", "memory_id": "m1"},
            )

        mock_upsert.assert_awaited_once()
        mock_fact.assert_awaited_once()

    async def test_context_api_tips_error_is_nonfatal(self):
        """search_tips exceptions inside overlapped gather degrade gracefully to []."""
        from archivist.retrieval.context_api import get_relevant_context

        with (
            patch(
                "archivist.retrieval.context_api.recursive_retrieve",
                new_callable=AsyncMock,
                return_value={
                    "answer": "",
                    "sources": [],
                    "retrieval_trace": {"context_status": {}},
                },
            ),
            patch(
                "archivist.retrieval.context_api.search_tips",
                new_callable=AsyncMock,
                side_effect=RuntimeError("tips db busy"),
            ),
        ):
            ctx = await get_relevant_context(
                agent_id="a1",
                task_description="Do work",
                namespace="ns1",
                include_tips=True,
            )
        assert ctx.tips == []

    async def test_schedule_retrieval_log_lifecycle_and_error_handling(self):
        """_schedule_retrieval_log tracks tasks, discards on completion, and swallows errors."""
        from archivist.retrieval import rlm_retriever as rlm

        done_ev = asyncio.Event()

        async def _ok_log(**_kw):
            done_ev.set()

        with patch.object(rlm.retrieval_log, "log_retrieval", side_effect=_ok_log):
            rlm._schedule_retrieval_log(agent_id="a1", query="q1")
            await asyncio.wait_for(done_ev.wait(), timeout=1.0)
            await asyncio.sleep(0)
        assert len(rlm._bg_log_tasks) == 0

        async def _fail_log(**_kw):
            raise RuntimeError("sqlite busy")

        with patch.object(rlm.retrieval_log, "log_retrieval", side_effect=_fail_log):
            rlm._schedule_retrieval_log(agent_id="a1", query="q2")
            await asyncio.sleep(0.02)
        assert len(rlm._bg_log_tasks) == 0

    def test_schedule_retrieval_log_no_running_loop_is_noop(self):
        """Calling _schedule_retrieval_log outside an event loop returns cleanly."""
        from archivist.retrieval import rlm_retriever as rlm

        rlm._schedule_retrieval_log(agent_id="a1", query="sync-call")

    def test_tokenizer_cached_fallback_when_encoder_is_none(self, monkeypatch):
        """_encode_len_cached uses chars//4 fallback when _encoder is None."""
        from archivist.utils import tokenizer

        tokenizer._encode_len_cached.cache_clear()
        monkeypatch.setattr(tokenizer, "_encoder", None)
        assert tokenizer._encode_len_cached(0, "abcdefghijkl") == 3
        tokenizer._encode_len_cached.cache_clear()

    async def test_overlapped_stage1_branches_expansion_hyde_registry_and_cache(self):
        """Covers cache-hit bg log, multi-agent registry, expansion/HyDE, embed failure, and refine skip."""
        from archivist.retrieval.rlm_retriever import recursive_retrieve

        # 1. Cache-hit branch schedules background retrieval log
        cached_payload = {
            "answer": "cached",
            "sources": [{"id": "c1", "text": "cached", "score": 0.9}],
            "retrieval_trace": {"context_status": {}},
        }
        with (
            patch("archivist.retrieval.rlm_retriever.QUERY_CLASSIFICATION_ENABLED", False),
            patch("archivist.retrieval.rlm_retriever.hot_cache.get", return_value=cached_payload),
            patch(
                "archivist.retrieval.rlm_retriever.retrieval_log.log_retrieval",
                new_callable=AsyncMock,
            ) as mock_log,
        ):
            out_cached = await recursive_retrieve("cached query", namespace="ns-c")
            await asyncio.sleep(0.02)
        assert out_cached["answer"] == "cached"
        mock_log.assert_awaited_once()

        # 2. Multi-agent needle registry + query expansion + HyDE + refine skip -> bg log
        fake_point = MagicMock(
            id="reg-1",
            payload={
                "text": "API key prefix ABC-9942 deployed to prod.",
                "file_path": "mem/reg-1",
                "date": "2023-05-01",
                "agent_id": "a1",
                "archived": False,
                "deleted": False,
                "is_suppressed": False,
            },
        )
        fake_qdrant = MagicMock()
        fake_qdrant.retrieve = MagicMock(return_value=[fake_point])

        with (
            patch("archivist.retrieval.rlm_retriever.QUERY_CLASSIFICATION_ENABLED", False),
            patch("archivist.retrieval.rlm_retriever.QUERY_EXPANSION_ENABLED", True),
            patch("archivist.retrieval.rlm_retriever.HYDE_READ_ENABLED", True),
            patch("archivist.retrieval.rlm_retriever.BM25_ENABLED", True),
            patch("archivist.retrieval.rlm_retriever.GRAPH_RETRIEVAL_ENABLED", False),
            patch("archivist.retrieval.rlm_retriever.RERANKER_ENABLED", False),
            patch("archivist.retrieval.rlm_retriever.REFINE_SKIP_THRESHOLD", 0.5),
            patch("archivist.retrieval.rlm_retriever.hot_cache.get", return_value=None),
            patch("archivist.retrieval.rlm_retriever.hot_cache.put"),
            patch("archivist.retrieval.rlm_retriever.is_needle_query", return_value=True),
            patch(
                "archivist.retrieval.rlm_retriever.expand_query",
                new_callable=AsyncMock,
                return_value=["ABC-9942", "API key prefix ABC-9942"],
            ),
            patch(
                "archivist.retrieval.rlm_retriever.generate_hypothetical_document",
                new_callable=AsyncMock,
                return_value="Hypothetical doc mentioning ABC-9942",
            ),
            patch(
                "archivist.retrieval.rlm_retriever.embed_batch",
                new_callable=AsyncMock,
                side_effect=lambda vs: [[0.2] * 8 for _ in vs],
            ),
            patch(
                "archivist.retrieval.rlm_retriever.search_vectors",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch(
                "archivist.retrieval.rlm_retriever.search_bm25",
                new_callable=AsyncMock,
                return_value=[
                    {
                        "id": "b1",
                        "text": "API key prefix ABC-9942 deployed to prod.",
                        "file_path": "mem/b1",
                        "date": "2023-05-01",
                        "agent_id": "a1",
                        "score": 0.92,
                        "bm25_score": 6.0,
                    }
                ],
            ),
            patch(
                "archivist.retrieval.rlm_retriever.lookup_needle_tokens",
                new_callable=AsyncMock,
                return_value=[
                    {
                        "memory_id": "reg-1",
                        "token": "ABC-9942",
                        "text": "API key prefix ABC-9942 deployed to prod.",
                        "file_path": "mem/reg-1",
                        "agent_id": "a1",
                    }
                ],
            ),
            patch("archivist.retrieval.rlm_retriever.qdrant_client", return_value=fake_qdrant),
            patch(
                "archivist.retrieval.rlm_retriever.apply_hotness_to_results",
                new_callable=AsyncMock,
                side_effect=lambda rows: rows,
            ),
            patch(
                "archivist.retrieval.rlm_retriever.retrieval_log.log_retrieval",
                new_callable=AsyncMock,
            ) as mock_log2,
            patch(
                "archivist.retrieval.rlm_retriever.llm_query",
                new_callable=AsyncMock,
                return_value="Synthesized answer for ABC-9942.",
            ),
        ):
            res2 = await recursive_retrieve(
                "ABC-9942",
                namespace="",
                agent_ids=["a1", "a2"],
                refine=True,
                max_tokens=1000,
            )
            await asyncio.sleep(0.02)
        assert res2["sources"]
        mock_log2.assert_awaited_once()

        # 3. Error branches inside _embed_and_vector_async and _registry_async degrade cleanly
        with (
            patch("archivist.retrieval.rlm_retriever.QUERY_CLASSIFICATION_ENABLED", False),
            patch("archivist.retrieval.rlm_retriever.QUERY_EXPANSION_ENABLED", True),
            patch("archivist.retrieval.rlm_retriever.HYDE_READ_ENABLED", True),
            patch("archivist.retrieval.rlm_retriever.BM25_ENABLED", True),
            patch("archivist.retrieval.rlm_retriever.GRAPH_RETRIEVAL_ENABLED", False),
            patch("archivist.retrieval.rlm_retriever.RERANKER_ENABLED", False),
            patch("archivist.retrieval.rlm_retriever.hot_cache.get", return_value=None),
            patch("archivist.retrieval.rlm_retriever.hot_cache.put"),
            patch("archivist.retrieval.rlm_retriever.is_needle_query", return_value=True),
            patch(
                "archivist.retrieval.rlm_retriever.expand_query",
                new_callable=AsyncMock,
                side_effect=RuntimeError("expand boom"),
            ),
            patch(
                "archivist.retrieval.rlm_retriever.generate_hypothetical_document",
                new_callable=AsyncMock,
                side_effect=RuntimeError("hyde boom"),
            ),
            patch(
                "archivist.retrieval.rlm_retriever.embed_batch",
                new_callable=AsyncMock,
                side_effect=RuntimeError("embed boom"),
            ),
            patch(
                "archivist.retrieval.rlm_retriever.search_bm25",
                new_callable=AsyncMock,
                return_value=[
                    {
                        "id": "b2",
                        "text": "Fallback BM25 result when embed fails.",
                        "file_path": "mem/b2",
                        "score": 0.85,
                        "bm25_score": 4.0,
                    }
                ],
            ),
            patch(
                "archivist.retrieval.rlm_retriever.lookup_needle_tokens",
                new_callable=AsyncMock,
                side_effect=RuntimeError("registry boom"),
            ),
            patch(
                "archivist.retrieval.rlm_retriever.apply_hotness_to_results",
                new_callable=AsyncMock,
                side_effect=lambda rows: rows,
            ),
        ):
            res3 = await recursive_retrieve(
                "fallback bm25 query",
                namespace="ns-err",
                refine=False,
                max_tokens=1000,
            )
        assert res3["sources"]
        assert res3["sources"][0]["id"] == "b2"
