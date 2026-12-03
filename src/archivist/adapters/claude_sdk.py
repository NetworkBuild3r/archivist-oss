"""Thin (<200 LOC) native Anthropic Claude / Agent SDK memory adapter (INIT-040/SPEC-004).

Emits Anthropic Messages API ``system`` blocks with ``cache_control: {"type": "ephemeral"}``
strictly on Archivist's byte-identical ``stable_prefix`` while placing query-specific and
branch-local memories in ``volatile_delta`` AFTER the cache breakpoint.
Provides a zero-boilerplate ``subagent_branch`` context manager for CI-gated speculative
memory branches and targeted stale-read invalidation.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from archivist.lifecycle.branching import MergeResult, StaleReadTracker, merge_branch
from archivist.security.firewall import _escape_memory_body
from archivist.storage.local_store import MAIN_BRANCH, LocalMemoryStore


@dataclass
class BranchSession:
    """Mutable handle yielded by :meth:`ArchivistClaudeAdapter.subagent_branch`."""

    branch_id: str
    scope: str
    agent_id: str
    tests_passed: bool | None = None
    merge_result: MergeResult | None = None
    notices_seen: list[dict[str, Any]] = field(default_factory=list)


class ArchivistClaudeAdapter:
    """Native prompt-cache & speculative-branching adapter for Anthropic Claude SDKs."""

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

    def build_system_blocks(
        self,
        query: str,
        *,
        base_instructions: str = "",
        scopes: Sequence[str] | None = None,
        max_tokens: int = 4000,
        branch_id: str = MAIN_BRANCH,
        agent_id: str = "claude",
        cache_ttl: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Build Anthropic ``system`` content blocks with ephemeral cache breakpoint.

        Returns ``(system_blocks, telemetry)`` ready to pass directly as
        ``client.messages.create(model=..., system=system_blocks, messages=...)``.
        """
        eff_scopes = list(scopes) if scopes else [self.default_scope]
        ctx = self.store.build_context(
            query,
            scopes=eff_scopes,
            max_tokens=max_tokens,
            branch_id=branch_id,
            prefix_stable=True,
        )
        retrieved_ids = [s["id"] for s in ctx.get("sources", [])]
        if agent_id and retrieved_ids:
            self.stale_tracker.record_read(agent_id, branch_id, retrieved_ids)

        cache_ctrl: dict[str, str] = {"type": "ephemeral"}
        if cache_ttl:
            cache_ctrl["ttl"] = cache_ttl

        blocks: list[dict[str, Any]] = []
        if base_instructions.strip():
            blocks.append({"type": "text", "text": base_instructions.strip()})

        stable_prefix = str(ctx.get("stable_prefix") or "")
        if stable_prefix:
            blocks.append(
                {
                    "type": "text",
                    "text": stable_prefix,
                    "cache_control": cache_ctrl,
                }
            )
        elif blocks:
            blocks[-1]["cache_control"] = cache_ctrl

        volatile_delta = str(ctx.get("volatile_delta") or "")
        if volatile_delta:
            blocks.append({"type": "text", "text": volatile_delta})

        pending_notices = self.stale_tracker.pop_notices(agent_id, branch_id)
        if pending_notices:
            notice_text = "\n".join(
                f"- [STALE_READ] {_escape_memory_body(n.summary)}" for n in pending_notices
            )
            blocks.append(
                {
                    "type": "text",
                    "text": f"<archivist_invalidation_notices>\n{notice_text}\n</archivist_invalidation_notices>",
                }
            )

        telemetry = {
            "branch_id": branch_id,
            "prefix_hash": ctx.get("prefix_hash", ""),
            "prefix_tokens": ctx.get("prefix_tokens", 0),
            "delta_tokens": ctx.get("delta_tokens", 0),
            "cache_epoch": ctx.get("cache_epoch", 0),
            "retrieved_memory_ids": retrieved_ids,
            "stale_notices_injected": len(pending_notices),
        }
        return blocks, telemetry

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
        """Write a memory into *branch_id* through Archivist's Memory Firewall."""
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
    ) -> Iterator[BranchSession]:
        """Fork an isolated speculative branch for a Claude subagent and CI-gate on exit."""
        eff_scope = scope or self.default_scope
        eff_branch = branch_id or f"claude/{agent_id}-{uuid.uuid4().hex[:8]}"
        self.store.fork_branch(
            eff_branch,
            scope=eff_scope,
            parent_branch=parent_branch,
            owner_agent_id=agent_id,
        )
        session = BranchSession(branch_id=eff_branch, scope=eff_scope, agent_id=agent_id)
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
