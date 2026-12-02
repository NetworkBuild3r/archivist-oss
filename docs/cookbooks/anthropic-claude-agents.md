# Cookbook: Archivist with Anthropic Claude Code & Claude Agent SDK

Archivist pairs directly with **Claude Code** and the **Anthropic Messages / Agent SDK** to give multi-agent Claude workflows:
1. **Zero-Docker single-file memory** (`<900` total schema tokens across all 5 MCP tools).
2. **Invisible Git-worktree-style speculative memory branches** for subagents (failed experiments auto-discard; verified work merges cleanly; sibling contradictions never silently clobber via LWW).
3. **Anthropic Prompt-Cache-native context packing** (`cache_control: {"type": "ephemeral"}` pinned strictly to Archivist's byte-identical `stable_prefix`).

---

## 1. 30-Second Claude Code Setup (MCP + Passive Hooks)

```bash
# Configure Claude Code MCP server + zero-LLM passive hooks
uvx --from archivist-mcp archivist init claude

# Verify SQLite WAL store, permissions, and Claude config
uvx --from archivist-mcp archivist doctor
```

### Invisible Subagent Branching Hooks

Configure Claude Code's `SubagentStart` and `SubagentStop` hooks so worker subagents never need to pass `branch_id` manually:

```bash
# On SubagentStart — O(1) zero-copy fork + cache-stable bootstrap context
archivist hook subagent-start --scope project:my-repo --agent-id claude-worker-1
# Outputs JSON containing: {"branch_id": "sub/claude-worker-1-...", "env": {"ARCHIVIST_BRANCH": "..."}, "prefix_hash": "..."}

# Worker subagent runs with ARCHIVIST_BRANCH set in its environment.
# Standard 5-tool MCP calls (memory_context, memory_save, memory_search) automatically
# read/write the branch overlay while main remains 100% isolated.

# On SubagentStop — CI-gated merge (auto-discards if tests fail!)
archivist hook subagent-stop --branch sub/claude-worker-1-... --tests-passed --require-verified
# Or if tests failed:
archivist hook subagent-stop --branch sub/claude-worker-1-... --tests-failed
```

Inspect active branches or 3-way diffs at any time via CLI or zero-schema-token MCP Resources:

```bash
archivist branch list
archivist branch diff sub/claude-worker-1-... --format md
```

MCP Resource URIs (zero tool-schema token overhead):
- `archivist://branches`
- `archivist://branch/{branch_id}/diff`

---

## 2. Claude Agent SDK / Anthropic Messages API (`ArchivistClaudeAdapter`)

`src/archivist/adapters/claude_sdk.py` (`<200 LOC`) emits ready-to-send Anthropic `system` blocks with `cache_control: {"type": "ephemeral"}` strictly on Archivist's append-only `stable_prefix`, placing query-specific memories and branch deltas strictly after the cache breakpoint:

```python
import anthropic
from archivist.adapters import ArchivistClaudeAdapter
from archivist.storage.local_store import LocalMemoryStore

store = LocalMemoryStore()
memory = ArchivistClaudeAdapter(store, default_scope="project:payments")
client = anthropic.Anthropic()

# Seed stable architectural invariants on main
memory.save(
    "Decision: Stripe webhooks require strict HMAC-SHA256 signature verification.",
    kind="decision",
    tags=["payments", "security"],
)

# Run an isolated Claude subagent on a speculative branch
with memory.subagent_branch("claude-auth-worker", require_verified=True) as branch:
    system_blocks, telemetry = memory.build_system_blocks(
        query="Refactor webhook retry backoff without weakening HMAC checks",
        base_instructions="You are a senior reliability engineer.",
        branch_id=branch.branch_id,
        agent_id=branch.agent_id,
    )
    # system_blocks places cache_control={"type": "ephemeral"} on stable_prefix!
    # All sibling workers forked from the same base epoch share the exact same prefix_hash.
    print("Stable prefix SHA-256:", telemetry["prefix_hash"][:16])

    response = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=1024,
        system=system_blocks,
        messages=[{"role": "user", "content": "Propose a 5-attempt jittered retry helper."}],
    )

    # Save speculative discovery on the branch (main is untouched until tests pass!)
    memory.save(
        "Decision: Stripe webhook retries use 5 jittered exponential attempts (max 60s).",
        kind="decision",
        branch_id=branch.branch_id,
    )

    # Mark CI/pytest outcome before exiting context manager:
    # - tests_passed = True  -> 3-tier CI-gated merge + targeted stale-read invalidation
    # - tests_passed = False -> hard-blocked & atomically purged (0% leak to main)
    branch.tests_passed = True

print("Merge status:", branch.merge_result.status)
```

---

## 3. Optional Live Anthropic Prompt-Cache Verification

To measure real provider-metered `cache_creation_input_tokens` vs `cache_read_input_tokens` on your own `ANTHROPIC_API_KEY` (explicitly opt-in; never called during offline CI):

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
uv run python -m benchmarks.swarmmembench.runner --live-anthropic --out-dir benchmarks/results/swarmmembench_live
```

Look for `live_kv_cache_probes` in `benchmarks/results/swarmmembench_live/swarmmembench_results.json` showing turn-1 cache creation followed by turn-2/3 `cache_read_input_tokens` hits on identical `prefix_hash` values.
