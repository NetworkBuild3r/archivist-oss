"""45-second zero-Docker offline-capable Archivist v3 multi-agent memory demo.

INIT-040/SPEC-004: Demonstrates in a single terminal command (``archivist demo``):
1. O(1) zero-copy speculative memory branches across Claude + Grok subagents.
2. CI-gated merge blocking & discarding a failed-test hallucination (0% main leak).
3. Tier-3 explicit conflict detection on concurrent sibling contradictions (no blind LWW).
4. Prompt-cache-native ``stable_prefix`` achieving 100% ``prefix_hash`` reuse across turns.
5. Targeted stale-read invalidation alerting ONLY the affected worker.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

from archivist.lifecycle.branching import StaleReadTracker, diff_branch, merge_branch
from archivist.storage.local_store import LocalMemoryStore


def run_demo(*, db_path: Path | None = None, offline_embed: bool = True) -> dict[str, Any]:
    """Execute the end-to-end multi-agent branching + prompt-cache demo locally."""
    t0 = time.perf_counter()
    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    if db_path is None:
        temp_dir = tempfile.TemporaryDirectory(prefix="archivist-demo-")
        eff_db = Path(temp_dir.name) / "demo.db"
    else:
        eff_db = Path(db_path)

    store = LocalMemoryStore(eff_db, offline_deterministic=offline_embed)
    tracker = StaleReadTracker()
    scope = "project:checkout-api"

    try:
        # Step 1: Seed main project invariants & decisions.
        base_rate = store.save_memory(
            "Decision: checkout API rate limit is 100 req/min per API key.",
            scope=scope,
            kind="decision",
            tags=["api", "rate-limit"],
        )
        base_auth = store.save_memory(
            "Decision: service auth uses OAuth2 JWT tokens with 15m TTL.",
            scope=scope,
            kind="decision",
            tags=["auth", "jwt"],
        )
        ui_pref = store.save_memory(
            "Preference: dashboard charts use Tailwind slate-900 dark theme.",
            scope=scope,
            kind="preference",
            tags=["ui"],
        )

        # Step 2: O(1) Zero-Copy Forks for 3 parallel workers (Claude, Grok, UI reviewer).
        tf0 = time.perf_counter()
        store.fork_branch("sub/claude-rate-fix", scope=scope, owner_agent_id="claude-sonnet")
        fork_ms = round((time.perf_counter() - tf0) * 1000.0, 3)
        store.fork_branch("sub/grok-hallucination", scope=scope, owner_agent_id="grok-code")
        store.fork_branch("sub/grok-jwt-conflict", scope=scope, owner_agent_id="grok-sec")
        store.fork_branch("sub/claude-jwt-clean", scope=scope, owner_agent_id="claude-sec")

        # Track what active observers read for targeted invalidation.
        tracker.record_read("grok-sec", "sub/grok-jwt-conflict", [base_rate.memory_id])
        tracker.record_read("ui-worker", "sub/ui-observer", [ui_pref.memory_id])

        # Step 3: Prompt-cache-native packing produces byte-identical prefix_hash across workers!
        c1 = store.build_context(
            "rate limit checkout",
            scopes=[scope],
            branch_id="sub/claude-rate-fix",
            prefix_stable=True,
        )
        c2 = store.build_context(
            "JWT token signing",
            scopes=[scope],
            branch_id="sub/grok-jwt-conflict",
            prefix_stable=True,
        )
        prefix_reused = bool(c1["prefix_hash"]) and (c1["prefix_hash"] == c2["prefix_hash"])

        # Step 4: Failed-test hallucination is hard-blocked and auto-discarded (0% main leak).
        store.save_memory(
            "Hallucination: disable TLS verification on checkout webhooks to fix timeout.",
            scope=scope,
            kind="decision",
            branch_id="sub/grok-hallucination",
        )
        store.mark_branch_verification("sub/grok-hallucination", "failed_test")
        failed_res = merge_branch(store, "sub/grok-hallucination", auto_discard_on_fail=True)

        # Step 5: Verified Claude fix causally supersedes base_rate + triggers targeted invalidation.
        store.save_memory(
            "Decision: checkout API rate limit raised to 250 req/min after load test.",
            scope=scope,
            kind="decision",
            tags=["api", "rate-limit"],
            supersedes_id=base_rate.memory_id,
            branch_id="sub/claude-rate-fix",
        )
        store.mark_branch_verification("sub/claude-rate-fix", "verified_by_test")
        verified_res = merge_branch(
            store,
            "sub/claude-rate-fix",
            require_verified=True,
            stale_tracker=tracker,
        )

        # Step 6: Concurrent sibling contradiction (RS256 vs HS256) refuses blind LWW!
        store.save_memory(
            "Decision: OAuth2 JWT signing algorithm uses RS256 with rotating JWKS.",
            scope=scope,
            kind="decision",
            tags=["auth", "jwt"],
            branch_id="sub/claude-jwt-clean",
        )
        store.save_memory(
            "Decision: OAuth2 JWT signing algorithm uses HS256 with static secret.",
            scope=scope,
            kind="decision",
            tags=["auth", "jwt"],
            branch_id="sub/grok-jwt-conflict",
        )
        first_jwt = merge_branch(store, "sub/claude-jwt-clean")
        conflict_diff = diff_branch(store, "sub/grok-jwt-conflict")
        conflict_res = merge_branch(store, "sub/grok-jwt-conflict")

        main_tls_hits = store.search_memories("disable TLS verification", scopes=[scope])
        hallucination_leaked = any("disable TLS" in h["text"] for h in main_tls_hits)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "status": "ok",
            "elapsed_ms": elapsed_ms,
            "zero_copy_fork_ms": fork_ms,
            "prompt_cache": {
                "prefix_hash": c1["prefix_hash"][:16],
                "prefix_tokens": c1["prefix_tokens"],
                "cross_worker_prefix_reused": prefix_reused,
            },
            "ci_gate_failed_branch": {
                "status": failed_res.status,
                "hallucination_leaked_to_main": hallucination_leaked,
            },
            "ci_gate_verified_merge": {
                "status": verified_res.status,
                "merged_count": len(verified_res.merged_chunk_ids),
                "targeted_invalidations": [n.agent_id for n in verified_res.invalidated_notices],
                "unrelated_ui_worker_notified": bool(tracker.peek_notices("ui-worker")),
            },
            "tier3_sibling_conflict": {
                "first_sibling_status": first_jwt.status,
                "second_sibling_status": conflict_res.status,
                "conflict_count": len(conflict_diff.conflicts),
                "conflict_kind": conflict_res.conflicts[0].kind if conflict_res.conflicts else "",
            },
            "base_auth_id": base_auth.memory_id,
        }
    finally:
        store.close()
        if temp_dir is not None:
            temp_dir.cleanup()


def format_demo_report(result: dict[str, Any]) -> str:
    """Render a crisp terminal summary of :func:`run_demo`."""
    pc = result["prompt_cache"]
    ci_fail = result["ci_gate_failed_branch"]
    ci_ok = result["ci_gate_verified_merge"]
    t3 = result["tier3_sibling_conflict"]
    lines = [
        "=== Archivist v3 Multi-Agent Memory Demo (Zero-Docker, Offline) ===",
        f"1. O(1) Speculative Fork       : {result['zero_copy_fork_ms']:.2f} ms (zero chunk copies)",
        f"2. Prompt-Cache Prefix Reuse   : reused={pc['cross_worker_prefix_reused']} "
        f"(sha256={pc['prefix_hash']}..., {pc['prefix_tokens']} tok)",
        f"3. CI-Gated Failed Branch      : status={ci_fail['status']}, "
        f"leaked_to_main={ci_fail['hallucination_leaked_to_main']}",
        f"4. Verified Merge & Invalidate : status={ci_ok['status']}, "
        f"notified={ci_ok['targeted_invalidations']}, "
        f"unrelated_noise={ci_ok['unrelated_ui_worker_notified']}",
        f"5. Tier-3 Sibling Conflict     : status={t3['second_sibling_status']} "
        f"({t3['conflict_kind']}; blind LWW refused)",
        f"Total end-to-end runtime       : {result['elapsed_ms']:.1f} ms",
    ]
    return "\n".join(lines) + "\n"
