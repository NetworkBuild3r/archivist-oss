"""Thin (<200 LOC) native xAI Grok & cross-model swarm memory adapter (INIT-040/SPEC-004).

Structures OpenAI/xAI-compatible ``messages`` arrays so Archivist's byte-identical
``stable_prefix`` sits directly at the front of the system prompt for xAI Automatic
Prefix Caching, while query-specific and branch-local deltas sit strictly after the
static prefix. Supports zero-friction Claude <-> Grok shared-branch handoffs over one
local SQLite WAL store.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from archivist.lifecycle.branching import MergeResult, StaleReadTracker, merge_branch
from archivist.security.firewall import _escape_memory_body
from archivist.storage.local_store import MAIN_BRANCH, LocalMemoryStore


@dataclass
class GrokBranchSession:
    """Mutable handle yielded by :meth:`ArchivistXaiAdapter.subagent_branch`."""

    branch_id: str
    scope: str
    agent_id: str
    tests_passed: bool | None = None
    merge_result: MergeResult | None = None


class ArchivistXaiAdapter:
    """Native Automatic-Prefix-Cache & cross-model swarm adapter for xAI Grok APIs."""

    def __init__(
        self,
        store: LocalMemoryStore,
        *,
        default_scope: str = "user:global",
        stale_tracker: StaleReadTracker | None = None,
    ) -> None:
        self.store = store
        self.default_scope = default_scope
        self.stale_tracker = stale_tracker or StaleReadTracker()

    def build_messages(
        self,
        user_query: str,
        *,
        base_instructions: str = "",
        scopes: Sequence[str] | None = None,
        max_tokens: int = 4000,
        branch_id: str = MAIN_BRANCH,
        agent_id: str = "grok",
        history: Sequence[dict[str, str]] | None = None,
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """Build xAI Grok ``messages`` payload optimized for Automatic Prefix Caching.

        Places ``base_instructions`` + ``stable_prefix`` in the leading ``system`` message
        (byte-identical across turns and parallel workers) and puts ``volatile_delta``
        and any targeted ``StaleReadNotice`` alerts strictly in the trailing turn context.
        """
        eff_scopes = list(scopes) if scopes else [self.default_scope]
        ctx = self.store.build_context(
            user_query,
            scopes=eff_scopes,
            max_tokens=max_tokens,
            branch_id=branch_id,
            prefix_stable=True,
        )
        retrieved_ids = [s["id"] for s in ctx.get("sources", [])]
        if agent_id and retrieved_ids:
            self.stale_tracker.record_read(agent_id, branch_id, retrieved_ids)

        stable_parts = [
            p for p in (base_instructions.strip(), str(ctx.get("stable_prefix") or "")) if p
        ]
        messages: list[dict[str, str]] = []
        if stable_parts:
            messages.append({"role": "system", "content": "\n\n".join(stable_parts)})

        if history:
            for msg in history:
                messages.append({"role": str(msg["role"]), "content": str(msg["content"])})

        volatile_parts: list[str] = []
        volatile_delta = str(ctx.get("volatile_delta") or "")
        if volatile_delta:
            volatile_parts.append(volatile_delta)

        pending_notices = self.stale_tracker.pop_notices(agent_id, branch_id)
        if pending_notices:
            notice_text = "\n".join(
                f"- [STALE_READ] {_escape_memory_body(n.summary)}" for n in pending_notices
            )
            volatile_parts.append(
                f"<archivist_invalidation_notices>\n{notice_text}\n</archivist_invalidation_notices>"
            )

        volatile_parts.append(user_query)
        messages.append({"role": "user", "content": "\n\n".join(volatile_parts)})

        telemetry = {
            "branch_id": branch_id,
            "prefix_hash": ctx.get("prefix_hash", ""),
            "prefix_tokens": ctx.get("prefix_tokens", 0),
            "delta_tokens": ctx.get("delta_tokens", 0),
            "cache_epoch": ctx.get("cache_epoch", 0),
            "retrieved_memory_ids": retrieved_ids,
            "stale_notices_injected": len(pending_notices),
        }
        return messages, telemetry

    def save(
        self,
        content: str,
        *,
        scope: str | None = None,
        kind: str = "fact",
        tags: Sequence[str] | None = None,
        branch_id: str = MAIN_BRANCH,
        supersedes_id: str | None = None,
    ) -> Any:
        """Write a memory into *branch_id* (accessible by Claude & Grok peers after merge)."""
        return self.store.save_memory(
            content,
            scope=scope or self.default_scope,
            kind=kind,
            tags=tags,
            branch_id=branch_id,
            supersedes_id=supersedes_id,
        )

    @contextmanager
    def subagent_branch(
        self,
        agent_id: str,
        *,
        branch_id: str | None = None,
        scope: str | None = None,
        parent_branch: str = MAIN_BRANCH,
        require_verified: bool = True,
        auto_discard_on_fail: bool = True,
    ) -> Iterator[GrokBranchSession]:
        """Fork an isolated speculative branch for a Grok worker and CI-gate on exit."""
        eff_scope = scope or self.default_scope
        eff_branch = branch_id or f"grok/{agent_id}-{uuid.uuid4().hex[:8]}"
        self.store.fork_branch(
            eff_branch,
            scope=eff_scope,
            parent_branch=parent_branch,
            owner_agent_id=agent_id,
        )
        session = GrokBranchSession(branch_id=eff_branch, scope=eff_scope, agent_id=agent_id)
        try:
            yield session
        except Exception:
            self.store.mark_branch_verification(eff_branch, "failed_test")
            if auto_discard_on_fail:
                self.store.discard_branch(eff_branch)
            self.stale_tracker.unregister(agent_id, eff_branch)
            raise
        else:
            if session.tests_passed is True:
                self.store.mark_branch_verification(eff_branch, "verified_by_test")
            elif session.tests_passed is False:
                self.store.mark_branch_verification(eff_branch, "failed_test")
            session.merge_result = merge_branch(
                self.store,
                eff_branch,
                require_verified=require_verified,
                auto_discard_on_fail=auto_discard_on_fail,
                stale_tracker=self.stale_tracker,
            )
            self.stale_tracker.unregister(agent_id, eff_branch)
