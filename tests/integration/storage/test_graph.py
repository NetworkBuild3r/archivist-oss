import pytest

pytestmark = [pytest.mark.integration, pytest.mark.storage]
"""Tests for graph.py — entity, fact, relationship CRUD and FTS5 with real SQLite."""


class TestEntityOperations:
    async def test_upsert_entity_creates(self, async_pool):
        from archivist.storage.graph import search_entities, upsert_entity

        eid = await upsert_entity("Kubernetes", "tool")
        assert eid > 0

        results = await search_entities("kubernetes")
        assert len(results) >= 1
        assert results[0]["name"] == "Kubernetes"

    async def test_upsert_entity_increments_mention_count(self, async_pool):
        from archivist.storage.graph import get_db, upsert_entity

        eid1 = await upsert_entity("ArgoCD", "tool")
        eid2 = await upsert_entity("ArgoCD", "tool")
        assert eid1 == eid2

        conn = get_db()
        row = conn.execute("SELECT mention_count FROM entities WHERE id = ?", (eid1,)).fetchone()
        conn.close()
        assert row["mention_count"] == 2

    async def test_upsert_entity_case_insensitive(self, async_pool):
        from archivist.storage.graph import upsert_entity

        eid1 = await upsert_entity("grafana")
        eid2 = await upsert_entity("Grafana")
        assert eid1 == eid2


class TestFactOperations:
    async def test_add_and_retrieve_fact(self, async_pool):
        from archivist.storage.graph import add_fact, get_entity_facts, upsert_entity

        eid = await upsert_entity("PostgreSQL", "database")
        fid = await add_fact(eid, "Migration approved for Q2 2026", "test.md", "chief")
        assert fid > 0

        facts = await get_entity_facts(eid)
        assert len(facts) == 1
        assert "Migration approved" in facts[0]["fact_text"]

    async def test_multiple_facts_for_entity(self, async_pool):
        from archivist.storage.graph import add_fact, get_entity_facts, upsert_entity

        eid = await upsert_entity("Redis")
        await add_fact(eid, "Used for caching", "a.md", "chief")
        await add_fact(eid, "Version 7.2 deployed", "b.md", "argo")

        facts = await get_entity_facts(eid)
        assert len(facts) == 2


class TestRelationshipOperations:
    async def test_add_relationship(self, async_pool):
        from archivist.storage.graph import (
            add_relationship,
            get_entity_relationships,
            upsert_entity,
        )

        eid1 = await upsert_entity("ArgoCD")
        eid2 = await upsert_entity("Kubernetes")
        await add_relationship(eid1, eid2, "deploys_to", "ArgoCD deploys to K8s", "chief")

        rels = await get_entity_relationships(eid1)
        assert len(rels) == 1
        assert rels[0]["relation_type"] == "deploys_to"

    async def test_relationship_upsert_updates_evidence(self, async_pool):
        from archivist.storage.graph import add_relationship, get_db, upsert_entity

        eid1 = await upsert_entity("A")
        eid2 = await upsert_entity("B")
        await add_relationship(eid1, eid2, "uses", "evidence1", "agent1")
        await add_relationship(eid1, eid2, "uses", "evidence2", "agent1")

        conn = get_db()
        row = conn.execute(
            "SELECT confidence, evidence FROM relationships WHERE source_entity_id=? AND target_entity_id=?",
            (eid1, eid2),
        ).fetchone()
        conn.close()
        assert row["confidence"] == 1.0  # capped at 1.0 by min(confidence+0.1, 1.0)
        assert row["evidence"] == "evidence2"  # updated to latest


class TestSearchEntities:
    async def test_search_by_partial_name(self, async_pool):
        from archivist.storage.graph import search_entities, upsert_entity

        await upsert_entity("GitLab CI/CD", "tool")
        results = await search_entities("gitlab")
        assert len(results) >= 1

    async def test_search_limit(self, async_pool):
        from archivist.storage.graph import search_entities, upsert_entity

        for i in range(20):
            await upsert_entity(f"entity_{i}", "test")
        results = await search_entities("entity", limit=5)
        assert len(results) == 5

    async def test_search_empty_query(self, async_pool):
        from archivist.storage.graph import search_entities

        results = await search_entities("")
        assert isinstance(results, list)

    async def test_extract_entity_mentions_uses_single_bulk_query_and_preserves_rules(
        self, async_pool
    ):
        """INIT-030/SPEC-002: multi-word query executes 1 entity query, not O(N) round-trips."""
        from contextlib import asynccontextmanager

        from archivist.storage.graph import add_entity_alias, upsert_entity
        from archivist.storage.graph_retrieval import extract_entity_mentions
        from archivist.storage.sqlite_pool import pool

        eid_argo = await upsert_entity("Argo CD", "tool", namespace="ns-bulk")
        await upsert_entity("Wells Fargo", "org", namespace="ns-bulk")
        await upsert_entity("Wells Fargo", "org", namespace="ns-other")
        await add_entity_alias(eid_argo, "gitops-deployer")

        exec_count = 0
        orig_read = pool.read

        class _CountingConnProxy:
            def __init__(self, inner):
                self._inner = inner

            async def execute(self, sql, *args, **kwargs):
                nonlocal exec_count
                if "FROM entities" in sql:
                    exec_count += 1
                return await self._inner.execute(sql, *args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        @asynccontextmanager
        async def _counting_read():
            async with orig_read() as conn:
                yield _CountingConnProxy(conn)

        query = (
            "Please remind me how Argo CD and Wells Fargo interact with our "
            "deployment pipeline and mortgage workflow today"
        )
        orig_attr = pool.read
        pool.read = _counting_read
        try:
            entities = await extract_entity_mentions(query, namespace="ns-bulk")
        finally:
            pool.read = orig_attr

        names = [e["name"] for e in entities]
        assert "Argo CD" in names
        assert "Wells Fargo" in names
        assert all(e["namespace"] == "ns-bulk" for e in entities)
        # 18-word query (~45 N-grams) must execute in at most 2 bulk queries (1 per 40 phrases),
        # never 40+ sequential round-trips.
        assert exec_count <= 2, f"Expected bulk entity lookup (<=2 queries), got {exec_count}"

        # Short/medium 10-word query must execute in strictly 1 DB query
        exec_count = 0
        pool.read = _counting_read
        try:
            entities2 = await extract_entity_mentions(
                "Check gitops-deployer status for Wells Fargo cluster", namespace="ns-bulk"
            )
        finally:
            pool.read = orig_attr

        assert exec_count == 1, f"Expected strictly 1 SQL query, got {exec_count}"
        names2 = [e["name"] for e in entities2]
        assert "Argo CD" in names2
        assert "Wells Fargo" in names2


class TestCuratorState:
    async def test_set_and_get(self, async_pool):
        from archivist.storage.graph import get_curator_state, set_curator_state

        await set_curator_state("test_key", "test_value")
        assert await get_curator_state("test_key") == "test_value"

    async def test_overwrite(self, async_pool):
        from archivist.storage.graph import get_curator_state, set_curator_state

        await set_curator_state("k", "v1")
        await set_curator_state("k", "v2")
        assert await get_curator_state("k") == "v2"

    async def test_missing_key(self, async_pool):
        from archivist.storage.graph import get_curator_state

        assert await get_curator_state("nonexistent") is None


class TestFTS5:
    async def test_upsert_and_search(self, async_pool):
        from archivist.storage.graph import search_fts, upsert_fts_chunk

        await upsert_fts_chunk(
            qdrant_id="abc-123",
            text="The deployment pipeline uses ArgoCD for continuous delivery",
            file_path="agents/argo/2026-03-21.md",
            chunk_index=0,
            agent_id="argo",
            namespace="deployer",
        )

        results = await search_fts("deployment pipeline")
        assert len(results) >= 1
        assert results[0]["qdrant_id"] == "abc-123"

    async def test_search_with_namespace_filter(self, async_pool):
        from archivist.storage.graph import search_fts, upsert_fts_chunk

        await upsert_fts_chunk("id1", "kubernetes cluster health", "a.md", 0, "argo", "deployer")
        await upsert_fts_chunk(
            "id2", "kubernetes monitoring dashboards", "b.md", 0, "grafgreg", "pipeline"
        )

        results = await search_fts("kubernetes", namespace="deployer")
        assert all(r["namespace"] == "deployer" for r in results)

    async def test_delete_by_file(self, async_pool):
        from archivist.storage.graph import delete_fts_chunks_by_file, search_fts, upsert_fts_chunk

        await upsert_fts_chunk("id1", "some text content", "file_a.md", 0)
        await upsert_fts_chunk("id2", "other text content", "file_a.md", 1)
        await upsert_fts_chunk("id3", "different file content", "file_b.md", 0)

        await delete_fts_chunks_by_file("file_a.md")

        results = await search_fts("content")
        ids = [r["qdrant_id"] for r in results]
        assert "id1" not in ids
        assert "id2" not in ids
        assert "id3" in ids
