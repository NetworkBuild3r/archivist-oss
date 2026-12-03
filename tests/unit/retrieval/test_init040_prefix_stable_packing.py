"""Unit tests for INIT-040/SPEC-003: Prompt-Cache-Native Context Packing."""

from __future__ import annotations

from pathlib import Path

import pytest

from archivist.retrieval.context_packer import (
    is_stable_memory,
    pack_context_cache_stable,
)
from archivist.security.trust_tiers import TrustTier
from archivist.storage.local_store import LocalMemoryStore

pytestmark = [pytest.mark.unit]


def test_prefix_hash_is_byte_identical_across_diverse_queries_and_siblings(tmp_path: Path) -> None:
    store = LocalMemoryStore(tmp_path / "cache.db", offline_deterministic=True)
    try:
        scope = "project:core"
        # Stable architectural decisions & preferences.
        store.save_memory(
            "Architecture decision: use SQLite WAL + FTS5 + sqlite-vec for local zero-Docker mode.",
            scope=scope,
            kind="decision",
        )
        store.save_memory(
            "Coding convention: all public functions must have strict mypy type annotations.",
            scope=scope,
            kind="convention",
        )
        store.save_memory(
            "Security invariant: T3_QUARANTINED memories are excluded from default retrieval.",
            scope=scope,
            kind="invariant",
            trust_tier=TrustTier.T0_HUMAN,
        )
        # Volatile episodic notes.
        store.save_memory(
            "Debugging note: checkout latency spiked to 420ms during load test #4.",
            scope=scope,
            kind="fact",
        )
        store.save_memory(
            "Scratch note: tried batch size 32 for ONNX embedding inference.",
            scope=scope,
            kind="fact",
        )

        # Fork two parallel workers (Claude + Grok) from the same base epoch.
        store.fork_branch("sub/claude-perf", scope=scope, owner_agent_id="claude")
        store.fork_branch("sub/grok-tests", scope=scope, owner_agent_id="grok")
        store.save_memory(
            "Speculative worker note: testing batch size 64 on branch sub/claude-perf.",
            scope=scope,
            kind="decision",  # Even a 'decision' on a speculative branch MUST stay volatile!
            branch_id="sub/claude-perf",
        )
        store.save_memory(
            "Speculative worker note: added pytest fixtures on branch sub/grok-tests.",
            scope=scope,
            kind="decision",
            branch_id="sub/grok-tests",
        )

        queries = [
            "checkout latency spike load test",
            "ONNX embedding batch size",
            "SQLite WAL local mode",
            "pytest fixtures verification",
            "mypy type annotations",
        ]
        hashes: list[str] = []
        prefixes: list[str] = []
        for idx, q in enumerate(queries):
            br = "main" if idx == 0 else ("sub/claude-perf" if idx % 2 == 1 else "sub/grok-tests")
            res = store.build_context(
                q,
                scopes=[scope],
                max_tokens=1200,
                branch_id=br,
                prefix_stable=True,
            )
            assert res["prefix_stable"] is True
            assert res["prefix_hash"]
            assert res["total_tokens"] <= 1200
            assert res["prefix_tokens"] + res["delta_tokens"] == res["total_tokens"]
            hashes.append(res["prefix_hash"])
            prefixes.append(res["stable_prefix"])

        # 100% byte-identical stable_prefix across all 5 turns and both sibling branches!
        assert len(set(hashes)) == 1
        assert len(set(prefixes)) == 1
        # Speculative branch notes never leak into stable_prefix!
        assert "batch size 64" not in prefixes[0]
        assert "pytest fixtures" not in prefixes[0]

        # Adding a new volatile episodic fact on main MUST NOT change stable prefix_hash!
        store.save_memory(
            "Ephemeral observation: CI build #912 ran in 38 seconds.",
            scope=scope,
            kind="fact",
        )
        after_volatile = store.build_context(
            "CI build runtime",
            scopes=[scope],
            max_tokens=1200,
            prefix_stable=True,
        )
        assert after_volatile["prefix_hash"] == hashes[0]

        # Adding a new stable decision on main MUST cleanly bump cache_epoch and prefix_hash!
        store.save_memory(
            "Architecture decision: enforce <900 schema tokens on coding MCP surface.",
            scope=scope,
            kind="decision",
        )
        after_stable = store.build_context(
            "schema tokens coding surface",
            scopes=[scope],
            max_tokens=1200,
            prefix_stable=True,
        )
        assert after_stable["prefix_hash"] != hashes[0]
        assert after_stable["cache_epoch"] > after_volatile["cache_epoch"]
    finally:
        store.close()


def test_pack_context_cache_stable_strict_token_budget() -> None:
    stable = [
        {
            "id": f"st_{i:02d}",
            "scope": "project:x",
            "kind": "decision",
            "trust_tier": "T1_AGENT",
            "created_at": f"2026-01-0{i + 1}T00:00:00Z",
            "text": f"Decision #{i}: " + ("architectural invariant text " * 25),
            "l0": f"Decision #{i} short headline.",
            "branch_id": "main",
        }
        for i in range(6)
    ]
    volatile = [
        {
            "id": f"vl_{i:02d}",
            "scope": "project:x",
            "kind": "fact",
            "trust_tier": "T1_AGENT",
            "created_at": f"2026-02-0{i + 1}T00:00:00Z",
            "text": f"Episodic log #{i}: " + ("recent debugging trace details " * 25),
            "l0": f"Episodic log #{i}.",
            "score": 1.0 - i * 0.1,
            "branch_id": "main",
        }
        for i in range(6)
    ]

    assert is_stable_memory(stable[0]) is True
    assert is_stable_memory(volatile[0]) is False
    assert is_stable_memory({**stable[0], "branch_id": "sub/test"}) is False

    packed = pack_context_cache_stable(
        volatile,
        max_tokens=300,
        stable_pool=stable,
        query="debugging trace",
        cache_epoch=7,
    )
    assert packed.total_tokens <= 300
    assert packed.prefix_tokens + packed.delta_tokens == packed.total_tokens
    assert packed.cache_epoch == 7
    assert packed.prefix_hash != ""
    # Stable prefix is strictly ordered append-only by (created_at, id).
    stable_ids = [s["id"] for s in packed.stable_sources]
    assert stable_ids == sorted(stable_ids)
