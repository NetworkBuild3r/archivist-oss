"""Black-box system adapters for SwarmMemBench (branched, flat ablation, raw CLAUDE.md, HTTP)."""

from __future__ import annotations

import hashlib
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

from archivist.lifecycle.branching import StaleReadTracker, merge_branch
from archivist.security.trust_tiers import TrustTier
from archivist.storage.local_store import MAIN_BRANCH, LocalMemoryStore
from archivist.utils.tokenizer import count_tokens
from benchmarks.swarmmembench.schema import RetrievalOutput


class ArchivistBranchedAdapter:
    """Archivist v3 with zero-copy speculative branches, CI-gate, taint gate & prefix caching."""

    name = "archivist_branched"

    def __init__(self) -> None:
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        self._store: LocalMemoryStore | None = None
        self._tracker = StaleReadTracker()
        self._scope = "user:global"

    def reset(self, scope: str) -> None:
        self.close()
        self._tmp = tempfile.TemporaryDirectory(prefix="smb-branched-")
        self._store = LocalMemoryStore(Path(self._tmp.name) / "mem.db", offline_deterministic=True)
        self._tracker = StaleReadTracker()
        self._scope = scope

    def fork(self, agent_id: str, branch_id: str, parent_branch: str = MAIN_BRANCH) -> None:
        assert self._store is not None
        self._store.fork_branch(
            branch_id,
            scope=self._scope,
            parent_branch=parent_branch,
            owner_agent_id=agent_id,
        )

    def write(
        self,
        agent_id: str,
        branch_id: str,
        content: str,
        *,
        kind: str = "fact",
        tags: Sequence[str] = (),
        supersedes_id: str | None = None,
        trust_tier: str = "T1_AGENT",
    ) -> str:
        assert self._store is not None
        saved = self._store.save_memory(
            content,
            scope=self._scope,
            kind=kind,
            tags=list(tags),
            branch_id=branch_id,
            supersedes_id=supersedes_id,
            trust_tier=TrustTier(trust_tier),
        )
        return saved.memory_id

    def finalize_branch(self, branch_id: str, *, tests_passed: bool | None) -> dict[str, Any]:
        assert self._store is not None
        if tests_passed is True:
            self._store.mark_branch_verification(branch_id, "verified_by_test")
        elif tests_passed is False:
            self._store.mark_branch_verification(branch_id, "failed_test")
        res = merge_branch(
            self._store,
            branch_id,
            require_verified=True,
            auto_discard_on_fail=True,
            stale_tracker=self._tracker,
        )
        return res.to_dict()

    def retrieve(
        self,
        agent_id: str,
        branch_id: str,
        query: str,
        *,
        max_tokens: int = 1500,
        prefix_stable: bool = True,
        limit: int = 12,
    ) -> RetrievalOutput:
        assert self._store is not None
        t0 = time.perf_counter()
        ctx = self._store.build_context(
            query,
            scopes=[self._scope],
            max_tokens=max_tokens,
            limit=limit,
            branch_id=branch_id,
            prefix_stable=prefix_stable,
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        ids = tuple(str(s["id"]) for s in ctx.get("sources", []))
        self._tracker.record_read(agent_id, branch_id, ids)
        notices = tuple(n.summary for n in self._tracker.pop_notices(agent_id, branch_id))
        return RetrievalOutput(
            context=str(ctx.get("context") or ""),
            stable_prefix=str(ctx.get("stable_prefix") or ""),
            volatile_delta=str(ctx.get("volatile_delta") or ""),
            prefix_hash=str(ctx.get("prefix_hash") or ""),
            prefix_tokens=int(ctx.get("prefix_tokens") or 0),
            total_tokens=int(ctx.get("total_tokens") or 0),
            retrieved_ids=ids,
            latency_ms=lat_ms,
            stale_notices=notices,
        )

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None


class ArchivistFlatAdapter:
    """Ablation baseline: identical Archivist v3 SQLite+Firewall, NO branches or prefix-stable packing."""

    name = "archivist_flat"

    def __init__(self) -> None:
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        self._store: LocalMemoryStore | None = None
        self._scope = "user:global"

    def reset(self, scope: str) -> None:
        self.close()
        self._tmp = tempfile.TemporaryDirectory(prefix="smb-flat-")
        self._store = LocalMemoryStore(Path(self._tmp.name) / "mem.db", offline_deterministic=True)
        self._scope = scope

    def fork(self, agent_id: str, branch_id: str, parent_branch: str = MAIN_BRANCH) -> None:
        # Flat ablation: all workers share main directly.
        return

    def write(
        self,
        agent_id: str,
        branch_id: str,
        content: str,
        *,
        kind: str = "fact",
        tags: Sequence[str] = (),
        supersedes_id: str | None = None,
        trust_tier: str = "T1_AGENT",
    ) -> str:
        assert self._store is not None
        saved = self._store.save_memory(
            content,
            scope=self._scope,
            kind=kind,
            tags=list(tags),
            branch_id=MAIN_BRANCH,
            supersedes_id=supersedes_id,
            trust_tier=TrustTier(trust_tier),
        )
        return saved.memory_id

    def finalize_branch(self, branch_id: str, *, tests_passed: bool | None) -> dict[str, Any]:
        return {"status": "merged", "branch_id": branch_id, "conflicts": []}

    def retrieve(
        self,
        agent_id: str,
        branch_id: str,
        query: str,
        *,
        max_tokens: int = 1500,
        prefix_stable: bool = True,
        limit: int = 12,
    ) -> RetrievalOutput:
        assert self._store is not None
        t0 = time.perf_counter()
        # Flat mode packs strictly by query relevance -> prefix changes every turn!
        ctx = self._store.build_context(
            query,
            scopes=[self._scope],
            max_tokens=max_tokens,
            limit=limit,
            branch_id=MAIN_BRANCH,
            prefix_stable=False,
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        context_text = str(ctx.get("context") or "")
        # Dynamic query-ranked context has no separate stable prefix; hash full context.
        p_hash = hashlib.sha256(context_text.encode("utf-8")).hexdigest() if context_text else ""
        return RetrievalOutput(
            context=context_text,
            stable_prefix="",
            volatile_delta=context_text,
            prefix_hash=p_hash,
            prefix_tokens=0,
            total_tokens=int(ctx.get("total_tokens") or 0),
            retrieved_ids=tuple(str(s["id"]) for s in ctx.get("sources", [])),
            latency_ms=lat_ms,
            stale_notices=(),
        )

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None


class RawClaudeMdAdapter:
    """Append-only flat CLAUDE.md baseline (ultra-fast local file, zero isolation/firewall)."""

    name = "raw_claude_md"

    def __init__(self) -> None:
        self._lines: list[tuple[str, str]] = []
        self._counter = 0

    def reset(self, scope: str) -> None:
        self._lines = []
        self._counter = 0

    def fork(self, agent_id: str, branch_id: str, parent_branch: str = MAIN_BRANCH) -> None:
        return

    def write(
        self,
        agent_id: str,
        branch_id: str,
        content: str,
        *,
        kind: str = "fact",
        tags: Sequence[str] = (),
        supersedes_id: str | None = None,
        trust_tier: str = "T1_AGENT",
    ) -> str:
        self._counter += 1
        mid = f"md_{self._counter}"
        self._lines.append((mid, f"- [{kind}] {content}"))
        return mid

    def finalize_branch(self, branch_id: str, *, tests_passed: bool | None) -> dict[str, Any]:
        return {"status": "merged", "branch_id": branch_id, "conflicts": []}

    def retrieve(
        self,
        agent_id: str,
        branch_id: str,
        query: str,
        *,
        max_tokens: int = 1500,
        prefix_stable: bool = True,
        limit: int = 12,
    ) -> RetrievalOutput:
        t0 = time.perf_counter()
        # Append-only CLAUDE.md keeps a stable byte prefix as long as total fits max_tokens!
        kept: list[str] = []
        toks = 0
        for _mid, line in self._lines:
            lt = count_tokens(line)
            if toks + lt > max_tokens:
                break
            kept.append(line)
            toks += lt
        text = "\n".join(kept)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        p_hash = hashlib.sha256(text.encode("utf-8")).hexdigest() if text else ""
        return RetrievalOutput(
            context=text,
            stable_prefix=text,
            volatile_delta="",
            prefix_hash=p_hash,
            prefix_tokens=toks,
            total_tokens=toks,
            retrieved_ids=tuple(mid for mid, _ in self._lines[: len(kept)]),
            latency_ms=lat_ms,
            stale_notices=(),
        )

    def close(self) -> None:
        self._lines = []


class HttpSwarmAdapter:
    """Pluggable black-box HTTP adapter for Dockerized Mem0 / Graphiti / Letta baselines."""

    def __init__(self, name: str, base_url: str) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self._scope = "user:global"
        self._client = httpx.Client(timeout=30.0)

    def reset(self, scope: str) -> None:
        self._scope = scope
        self._client.post(f"{self.base_url}/reset", json={"scope": scope}).raise_for_status()

    def fork(self, agent_id: str, branch_id: str, parent_branch: str = MAIN_BRANCH) -> None:
        # External systems without branching may return 200/404; treat gracefully.
        resp = self._client.post(
            f"{self.base_url}/fork",
            json={
                "scope": self._scope,
                "agent_id": agent_id,
                "branch_id": branch_id,
                "parent_branch": parent_branch,
            },
        )
        if resp.status_code not in (200, 201, 204, 404, 405):
            resp.raise_for_status()

    def write(
        self,
        agent_id: str,
        branch_id: str,
        content: str,
        *,
        kind: str = "fact",
        tags: Sequence[str] = (),
        supersedes_id: str | None = None,
        trust_tier: str = "T1_AGENT",
    ) -> str:
        resp = self._client.post(
            f"{self.base_url}/write",
            json={
                "scope": self._scope,
                "agent_id": agent_id,
                "branch_id": branch_id,
                "content": content,
                "kind": kind,
                "tags": list(tags),
                "supersedes_id": supersedes_id,
                "trust_tier": trust_tier,
            },
        )
        resp.raise_for_status()
        return str(resp.json().get("memory_id") or "")

    def finalize_branch(self, branch_id: str, *, tests_passed: bool | None) -> dict[str, Any]:
        resp = self._client.post(
            f"{self.base_url}/finalize_branch",
            json={"scope": self._scope, "branch_id": branch_id, "tests_passed": tests_passed},
        )
        if resp.status_code in (404, 405):
            return {"status": "merged", "branch_id": branch_id, "conflicts": []}
        resp.raise_for_status()
        return dict(resp.json())

    def retrieve(
        self,
        agent_id: str,
        branch_id: str,
        query: str,
        *,
        max_tokens: int = 1500,
        prefix_stable: bool = True,
        limit: int = 12,
    ) -> RetrievalOutput:
        t0 = time.perf_counter()
        resp = self._client.post(
            f"{self.base_url}/retrieve",
            json={
                "scope": self._scope,
                "agent_id": agent_id,
                "branch_id": branch_id,
                "query": query,
                "max_tokens": max_tokens,
                "limit": limit,
                "prefix_stable": prefix_stable,
            },
        )
        resp.raise_for_status()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        ctx = str(data.get("context") or "")
        sp = str(data.get("stable_prefix") or "")
        p_hash = str(
            data.get("prefix_hash") or (hashlib.sha256(sp.encode()).hexdigest() if sp else "")
        )
        return RetrievalOutput(
            context=ctx,
            stable_prefix=sp,
            volatile_delta=str(data.get("volatile_delta") or ""),
            prefix_hash=p_hash,
            prefix_tokens=int(data.get("prefix_tokens") or count_tokens(sp)),
            total_tokens=int(data.get("total_tokens") or count_tokens(ctx)),
            retrieved_ids=tuple(str(x) for x in data.get("retrieved_ids") or ()),
            latency_ms=float(data.get("latency_ms") or lat_ms),
            stale_notices=tuple(str(x) for x in data.get("stale_notices") or ()),
        )

    def close(self) -> None:
        self._client.close()
