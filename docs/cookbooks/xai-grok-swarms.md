# Cookbook: Archivist with xAI Grok & Cross-Model Claude ↔ Grok Swarms

Archivist enables **heterogeneous frontier-model engineering swarms** — e.g., **Claude Code** leading architecture while **xAI Grok** subagents execute parallel code-search, security review, or test verification — all coordinated over a single zero-Docker SQLite WAL memory store with:
1. **xAI Automatic Prefix Caching alignment** (`stable_prefix` placed cleanly at the front of the `system` message, byte-identical across turns and parallel workers).
2. **Zero-copy speculative branches** (`~0.2 ms` fork) isolating each Grok worker until tests pass.
3. **Targeted cross-model stale-read invalidation** (when Claude merges a verified architectural update, only Grok workers whose `retrieved_memory_ids` overlapped the superseded memory receive an alert on their next turn; unrelated workers receive zero noise).

---

## 1. Native xAI Grok Adapter (`ArchivistXaiAdapter`)

`src/archivist/adapters/xai_grok.py` (`<200 LOC`) builds OpenAI/xAI-compatible `messages` payloads structured for Automatic Prefix Caching:

```python
import os
from openai import OpenAI
from archivist.adapters import ArchivistXaiAdapter
from archivist.storage.local_store import LocalMemoryStore

store = LocalMemoryStore()
grok_mem = ArchivistXaiAdapter(store, default_scope="project:checkout")
client = OpenAI(
    api_key=os.environ["XAI_API_KEY"],
    base_url="https://api.x.ai/v1",
)

with grok_mem.subagent_branch("grok-sec-auditor", require_verified=True) as branch:
    messages, telemetry = grok_mem.build_messages(
        user_query="Audit the checkout webhook handler for SSRF or TLS bypasses.",
        base_instructions="You are a Grok application security reviewer.",
        branch_id=branch.branch_id,
        agent_id=branch.agent_id,
    )
    resp = client.chat.completions.create(
        model="grok-4-fast-reasoning",
        messages=messages,
    )
    grok_mem.save(
        "Decision: enforce strict TLS hostname validation on all outbound checkout webhooks.",
        kind="decision",
        branch_id=branch.branch_id,
    )
    branch.tests_passed = True

print("Grok branch merge:", branch.merge_result.status, "prefix_hash:", telemetry["prefix_hash"][:16])
```

---

## 2. Cross-Model Claude ↔ Grok Shared-Branch Handoff

Both `ArchivistClaudeAdapter` and `ArchivistXaiAdapter` share the exact same `LocalMemoryStore` and `StaleReadTracker`:

```python
from archivist.adapters import ArchivistClaudeAdapter, ArchivistXaiAdapter
from archivist.lifecycle.branching import StaleReadTracker
from archivist.storage.local_store import LocalMemoryStore

store = LocalMemoryStore()
tracker = StaleReadTracker()
scope = "project:auth"

base = store.save_memory(
    "Decision: session token cache TTL is 300s.",
    scope=scope,
    kind="decision",
    tags=["auth", "cache"],
)

claude = ArchivistClaudeAdapter(store, default_scope=scope, stale_tracker=tracker)
grok = ArchivistXaiAdapter(store, default_scope=scope, stale_tracker=tracker)

with grok.subagent_branch("grok-reviewer", require_verified=False) as g_branch:
    # Turn 1: Grok reads baseline session TTL (300s)
    _, g_tel_1 = grok.build_messages(
        "Check session token cache TTL",
        branch_id=g_branch.branch_id,
        agent_id="grok-reviewer",
    )

    # Concurrently, Claude updates TTL -> 900s, passes CI, and merges to main
    with claude.subagent_branch("claude-architect", require_verified=True) as c_branch:
        _, c_tel = claude.build_system_blocks(
            "Raise session token cache TTL",
            branch_id=c_branch.branch_id,
            agent_id="claude-architect",
        )
        assert c_tel["prefix_hash"] == g_tel_1["prefix_hash"]  # Identical stable prefix!
        claude.save(
            "Decision: session token cache TTL raised to 900s after load test.",
            kind="decision",
            tags=["auth", "cache"],
            branch_id=c_branch.branch_id,
            supersedes_id=base.memory_id,
        )
        c_branch.tests_passed = True

    # Turn 2: Grok automatically receives a targeted [STALE_READ] notice!
    # Unrelated UI/docs workers receive ZERO notices.
    g_msgs_2, g_tel_2 = grok.build_messages(
        "Confirm final session token cache TTL",
        branch_id=g_branch.branch_id,
        agent_id="grok-reviewer",
    )
    assert g_tel_2["stale_notices_injected"] == 1
```

If Claude and Grok make **incomparable contradictory decisions** (e.g., `RS256` vs `HS256`) on parallel branches, Archivist refuses blind Last-Write-Wins, surfaces a typed `MergeConflict`, and preserves the verified incumbent until resolved via `archivist branch diff` / `merge`.

---

## 3. Optional Live xAI Prefix-Cache Verification

Measure real provider-metered `usage.prompt_tokens_details.cached_tokens` on your own `XAI_API_KEY` (explicitly opt-in; never invoked during offline CI):

```bash
export XAI_API_KEY="xai-..."
uv run python -m benchmarks.swarmmembench.runner --live-xai --out-dir benchmarks/results/swarmmembench_live
```
