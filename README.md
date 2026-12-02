<p align="center">
  <img src="assets/archivist-hero-banner.png" alt="Archivist — Git Worktrees for AI Agent Memory" width="800">
</p>

<h1 align="center">Archivist</h1>
<p align="center"><strong>Git Worktrees for AI Agent Memory — transactional, prompt-cache-native memory for Claude Code, Grok, and multi-agent coding fleets.</strong><br>
Zero-Docker single-file SQLite WAL · O(1) speculative branches · CI-gated 3-tier merge · Memory Firewall · &lt;900-token 5-tool MCP surface.</p>

<p align="center">
  <a href="#30-second-zero-docker-quickstart"><strong>30s Quickstart</strong></a> ·
  <a href="#git-worktrees-for-agent-memory"><strong>Speculative Branches</strong></a> ·
  <a href="#prompt-cache-native-context-packing"><strong>Prompt-Cache Packing</strong></a> ·
  <a href="docs/benchmarks/SWARMMEMBENCH.md"><strong>SwarmMemBench</strong></a> ·
  <a href="docs/cookbooks/anthropic-claude-agents.md"><strong>Claude Cookbook</strong></a> ·
  <a href="docs/cookbooks/xai-grok-swarms.md"><strong>xAI Grok Cookbook</strong></a> ·
  <a href="#docker--fleet-deployment"><strong>Docker Fleet</strong></a>
</p>

<p align="center">
  <a href="https://github.com/NetworkBuild3r/archivist-oss/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License Apache 2.0" /></a>
  <a href="https://github.com/NetworkBuild3r/archivist-oss"><img src="https://img.shields.io/github/stars/NetworkBuild3r/archivist-oss?style=social" alt="GitHub stars" /></a>
  <img src="https://img.shields.io/badge/python-3.12%20%7C%203.13-blue?logo=python&logoColor=white" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/zero--docker-SQLite%20WAL%20%2B%20FTS5-brightgreen" alt="Zero-Docker SQLite WAL" />
  <img src="https://img.shields.io/badge/MCP%20coding%20surface-5%20tools%20%3C900%20tok-purple" alt="5 tools <900 tokens" />
  <img src="https://img.shields.io/badge/CodeMemBench%20heldout-100%25%20(60%2F60)-brightgreen" alt="CodeMemBench 100%" />
  <img src="https://img.shields.io/badge/SwarmMemBench-100%25%20(55%2F55)-brightgreen" alt="SwarmMemBench 100%" />
</p>

---

## 30-Second Zero-Docker Quickstart

Run the 45-second offline multi-agent branching, prompt-cache, and CI-gate demo right in your terminal — **no Docker, no cloud API keys, no background services**:

```bash
uvx --from archivist-mcp archivist demo
# Or from a local clone:
uv run archivist demo
```

Wire Archivist into **Claude Code**, **Cursor**, **Codex**, or **OpenClaw** in one command:

```bash
uvx --from archivist-mcp archivist init auto     # configures stdio MCP + zero-LLM passive hooks
uvx --from archivist-mcp archivist doctor        # verifies local SQLite WAL, permissions, and IDE configs
```

The default coding MCP server (`archivist-mcp`) exposes just **5 tools under a hard `<900`-token schema budget** (`memory_context`, `memory_save`, `memory_search`, `memory_forget`, `memory_inspect`) plus zero-schema-token MCP resources (`archivist://branches`, `archivist://branch/{branch_id}/diff`, `archivist://index/{scope}`, `archivist://health`).

---

## Git Worktrees for Agent Memory

When 4 parallel subagents (e.g., Claude Code + xAI Grok workers) share a flat memory store or `CLAUDE.md`, one failed experiment hallucinates into shared state, siblings silently clobber each other via last-write-wins, and every worker's edits bust everyone else's KV prompt cache.

Archivist v3 solves this with **O(1) copy-on-write speculative memory branches**:

| Capability | How Archivist v3 handles it |
|---|---|
| **Zero-copy fork (`~0.2 ms`)** | `archivist branch fork sub/auth-fix` records a single `memory_branches` row pinned to `base_epoch` — zero chunk or vector duplication. |
| **Invisible to worker LLMs** | `archivist hook subagent-start` sets `ARCHIVIST_BRANCH`; worker models keep using the exact 5-tool `<900`-token surface without managing branch IDs. |
| **CI-gated 3-tier merge** | **Tier 1 (Causal):** `supersedes_id` + Lamport sequence auto-merges linear updates. **Tier 2 (CI Gate):** `failed_test` branches are hard-blocked and atomically purged (`0%` leak to `main`). **Tier 3 (Explicit Conflict):** Incomparable sibling contradictions (e.g., `RS256` vs `HS256`) emit typed `MergeConflict` records — **never blind Last-Write-Wins**. |
| **Memory Firewall taint gate** | Synchronous `<5 ms` linear-time `google-re2` firewall blocks `T3_QUARANTINED` prompt injections (cannot be overridden) and unapproved `T2_EXTERNAL` writes from merging into `main`. |
| **Targeted stale-read invalidation** | `StaleReadTracker` records each active agent's `retrieved_memory_ids` and notifies **only** peers whose read-set overlaps a merged supersession (`0%` broadcast noise to unrelated workers). |

---

## Prompt-Cache-Native Context Packing

Traditional vector retrieval re-ranks chunks on every turn, mutating prompt prefixes and destroying Anthropic Prompt Caching and xAI Automatic Prefix Caching hit rates.

Passing `prefix_stable=True` (or `ARCHIVIST_PREFIX_STABLE=1`) splits packed context cleanly at a deterministic cache breakpoint:
- **`stable_prefix`** — Canonical append-only decisions, conventions, invariants, and `T0_HUMAN` rules on `main`, sorted strictly by `(created_at, id)` with a verified SHA-256 `prefix_hash`. Speculative branch writes never enter `stable_prefix`, so parallel Claude and Grok workers share the exact same byte-identical prefix.
- **`volatile_delta`** — Query-specific episodic hits, branch-local notes, and targeted stale-read notices appended strictly after the cache breakpoint.

Thin (`<200 LOC`) native adapters wire directly into frontier SDKs:
- **Anthropic Claude / Agent SDK** (`src/archivist/adapters/claude_sdk.py`): emits `cache_control: {"type": "ephemeral"}` on `stable_prefix` + `subagent_branch(...)` context manager → [`docs/cookbooks/anthropic-claude-agents.md`](docs/cookbooks/anthropic-claude-agents.md)
- **xAI Grok Swarms** (`src/archivist/adapters/xai_grok.py`): places `stable_prefix` first for Automatic Prefix Caching + Claude↔Grok shared-branch handoffs → [`docs/cookbooks/xai-grok-swarms.md`](docs/cookbooks/xai-grok-swarms.md)

---

## Measured Benchmarks (Reproducible, Zero-Fabrication)

- **`CodeMemBench` (`heldout`, `n=60`, zero-LLM offline):** **`100.0%` (`60/60`)**, `p50 = 2.60 ms`, `p95 = 3.99 ms`, `$0.00` — run `uv run python -m benchmarks.codemembench.runner --split heldout`.
- **`SwarmMemBench` (55 black-box multi-agent & adversarial tasks across 5 lanes):**

| System | Pass Rate | 95% CI | p50 Latency | Leaks | Notes |
|---|---:|---|---:|---:|---|
| `archivist_branched` | **100.0%** (55/55) | `[100.0%, 100.0%]` | `1.12 ms` | `0` | Full speculative branches + CI gate + taint gate + prefix caching |
| `archivist_flat` (ablation) | **12.7%** (7/55) | `[5.5%, 21.8%]` | `1.95 ms` | `26` | Same SQLite + MemoryFirewall, branching & prefix-stable OFF (`p < 1e-14`) |
| `raw_claude_md` | **20.0%** (11/55) | `[9.1%, 30.9%]` | `0.03 ms` | `33` | Fastest on tiny `<500`-token scopes; fails isolation, conflicts & firewall |
| `mem0_oss` / `graphiti` / `letta` | `skipped_unconfigured` | — | — | — | Live Docker HTTP adapters supported; never fabricated |

Full methodology, per-lane tables, McNemar exact tests, and explicit **"Where Archivist Loses or Ties"**: [`docs/benchmarks/SWARMMEMBENCH.md`](docs/benchmarks/SWARMMEMBENCH.md).

---

## Docker & Fleet Deployment

Need multi-tenant team deployments with HTTP Streamable MCP, Qdrant/PostgreSQL, RBAC, and the admin UI? Run the Docker Compose fleet stack:

```bash
git clone https://github.com/NetworkBuild3r/archivist-oss.git
cd archivist-oss && cp .env.example .env   # set LLM + embed (see docs/DOCKER.md for xAI + host vLLM)
docker compose up -d --build               # Archivist :3100 + Qdrant :6333
curl http://localhost:3100/health          # {"status":"ok"}
```

Full Docker options (host vLLM, persistent volumes, overrides): [`docs/DOCKER.md`](docs/DOCKER.md).

The default image installs **core** [`requirements.txt`](requirements.txt) only (no BEIR, no cross-encoder wheels). Optional Python extras are documented under [Development](#development).

Point any MCP client at `http://localhost:3100/mcp` — done. Your agents now have long-term memory with search, RBAC, knowledge graphs, and active curation out of the box. Legacy SSE compatibility remains available at `http://localhost:3100/mcp/sse`.

---

## Top-Tier Answer Finder

Archivist v2.3 introduces a single-call context assembly API designed to make every agent query as token-efficient as possible.

### `archivist_get_context` — one call, full context

Instead of agents chaining `archivist_search` + `archivist_tips` + `archivist_context_check`, a single call assembles the minimal relevant context within a hard token budget:

```python
# Before v2.3 — three round-trips
results   = await archivist_search(query=task, agent_id=agent_id, max_tokens=8000)
tips      = await archivist_tips(agent_id=agent_id)
ctx_check = await archivist_context_check(texts=[results["answer"]])

# v2.3 — one call, tier-aware, token-budgeted
context = await archivist_get_context(
    agent_id=agent_id,
    task_description=task,
    max_tokens=8000,
    tier_policy="adaptive",   # "adaptive" | "l0_first" | "l2_first"
)
# → answer, sources (packed to budget), graph_facts, tips, token_savings_pct
```

### What the Answer Finder delivers

| Capability | How it works |
|---|---|
| **Tiered memory** (L0 / L1 / L2) | Memories are stored at three compression levels. Retrieval serves the tightest tier that fits the budget, with `< 1 ms` turn-aware dialogue distillation for multi-turn conversations. |
| **Adaptive packing & temporal grounding** | Multi-pass adaptive packing allocates balanced evidence across ranks `#1–#10` and stamps deterministic chronological positions, pairwise date gaps, and inline relative-date anchors (`[YYYY-MM-DD]`) onto dated memories with zero LLM calls. |
| **Token budget enforcement** | `max_tokens` is a hard cap. The packer never returns more than you ask for. |
| **Auto-compression** | When results overflow the budget, dropped chunks are LLM-summarized and injected as a synthetic L1 result (opt-in via `AUTO_COMPRESS_ENABLED=true`). |
| **Ephemeral session tier** | `SessionStore` holds per-session scratch notes in-process, flushed to durable memory at session end. |
| **Multi-agent handoff** | `archivist_handoff` packages goals + memories + knowledge snapshot; `archivist_receive_handoff` injects them into the new agent's session. |
| **Selective share + consensus** | `archivist_share_propose` / `accept` / `reject` on **ops**/**full** (not **core**); optional `tip_ids`; conflict `apply` → resolver (Diff #5 / ADR-009; extends handoff). |
| **Memory as a Product** | `archivist_map_*` snapshot / fork / export / import on **ops**/**full** (not **core**) — Diff #4 / ADR-011. |
| **Checkpoint / time-travel** | `archivist_checkpoint_*` save/resume/replay/**branch**/HITL on **ops**/**full** (not **core**) — Diff #7 / ADR-012. |
| **Observability billboard** | Served `/admin/ui/` explorer + `GET /admin/lineage` / `/admin/audit` — Diff #8 / ADR-013 (v2.5). |
| **Token savings observability** | Every retrieval logs `tokens_returned` / `tokens_naive` / `savings_pct`; view trends via `archivist_savings_dashboard` or the billboard. |

### Measured token savings

| Policy | Avg savings vs naive full-L2 | Best use |
|---|---|---|
| `adaptive` | ~40–65% | Default — best precision/token trade-off |
| `l0_first` | ~70–85% | Maximum compression when tokens are extremely scarce |
| `l2_first` | ~0–20% | Full fidelity — previous behavior, greedy truncation only |

Run the included benchmark to measure savings on your own memory corpus:

```bash
python -m benchmarks.token_efficiency --queries 10   # quick test
python -m benchmarks.token_efficiency                # full 50-query benchmark
# → .benchmarks/token_efficiency_<date>.json
```

### Multi-agent handoff walkthrough

```python
# Agent A finishes a task and hands off to Agent B
packet = await archivist_handoff(
    agent_id="agent_a",
    session_id="session-123",
    receiving_agent_id="agent_b",
)
# packet contains: session_summary, active_goals, open_questions,
#                  key_memory_ids, knowledge_snapshot, ephemeral_notes, tips

# Agent B starts and immediately has full context
await archivist_receive_handoff(
    agent_id="agent_b",
    session_id="session-456",
    handoff_packet=packet,
)
# B's first archivist_get_context call already includes A's goals and notes
```

### Selective share walkthrough (ops / full — Diff #5)

Handoff remains the **primary** tip-transfer channel. On **ops** or **full**
profiles, selective share adds audited grants (not available on **core**):

```python
# Agent A proposes a selective share (memories and/or tip_ids)
grant = await archivist_share_propose(
    agent_id="agent_a",
    recipient_agent_id="agent_b",
    namespace="ops",
    memory_ids=["mem-1"],
    tip_ids=["tip-42"],  # optional; IDs only — tip text stays agent_id-scoped
)

# Agent B accepts (injects share_memory_ids / share_tip_ids into SessionStore)
await archivist_share_accept(
    agent_id="agent_b",
    grant_id=grant["id"],
    namespace="ops",
    session_id="session-456",
)

# Optional: attach a conflict outcome; apply=true dry_run defaults true.
# Mutating apply (dry_run=false) needs namespace write + resolve enabled.
await archivist_share_attach_conflict(
    agent_id="agent_a",
    grant_id=grant["id"],
    namespace="ops",
    action="keep_both",
)
```

See [ADR-009](docs/adr/ADR-009-native-multi-agent-coordination.md) and the
INIT-009 architecture diagrams under `sdd/initiatives/INIT-009-…/design/`.

### Competitor comparison

| Capability | **Archivist v2.3** | Mem0 | Letta / MemGPT | Zep | Graphiti |
|---|---|---|---|---|---|
| **Token-budgeted context assembly** | ✅ Hard cap + tier packing | ❌ Returns all memories | ⚠️ In-context paging | ❌ No budget API | ❌ No budget API |
| **Tiered summaries (L0 / L1 / L2)** | ✅ Write-time + retrieval-time | ❌ Flat list | ❌ Flat blocks | ❌ Entity only | ❌ Graph only |
| **Single-call context API** | ✅ `archivist_get_context` | ❌ Raw list | ❌ Manual assembly | ❌ Manual assembly | ❌ Manual assembly |
| **Multi-agent handoff protocol** | ✅ Typed packet + inject | ❌ No protocol | ⚠️ Agent migration only | ❌ No protocol | ❌ No protocol |
| **Auto-compress on overflow** | ✅ LLM-summarized spillover | ❌ Silent truncation | ⚠️ Swap out old blocks | ❌ No compression | ❌ No compression |
| **Ephemeral session memory** | ✅ `SessionStore` (in-process) | ❌ Persistent only | ✅ Working memory | ❌ Persistent only | ❌ Persistent only |
| **Token savings observability** | ✅ Per-query logs + dashboard | ❌ None | ❌ None | ❌ None | ❌ None |
| **Hybrid retrieval (vector+BM25+graph)** | ✅ All three fused | ⚠️ Vector (free tier) | ⚠️ Vector only | ✅ Graph + vector | ✅ Graph only |
| **Knowledge graph** | ✅ Entities + facts + multi-hop | ⚠️ Pro only | ❌ No | ✅ Via Graphiti | ✅ Core feature |
| **RBAC** | ✅ Namespace ACLs | ❌ No | ❌ No | ❌ No | ❌ No |
| **Self-hosted / OSS** | ✅ Apache 2.0 | ⚠️ Open core | ✅ MIT | ✅ Apache 2.0 | ✅ Apache 2.0 |

> **Estimated token reduction vs naive full-history retrieval: 40–65% (adaptive policy, 8 000-token budget).**
> Measured on a 50-query benchmark across engineering, operations, and agent-usage domains.
> Run `python -m benchmarks.token_efficiency` to reproduce with your own data.

---

## Features at a glance

| Capability | What you get |
|------------|----------------|
| **Answer Finder API** | `archivist_get_context` — one call assembles tier-packed, token-budgeted context: answer + sources + graph facts + tips. Replaces the `search + tips + context_check` pattern. See [Top-Tier Answer Finder](#top-tier-answer-finder). |
| **Dual database backends** | SQLite (default, zero-config) or PostgreSQL (`GRAPH_BACKEND=postgres`) — hot paths, backups, and tests work on both. See [docs/DOCKER.md](docs/DOCKER.md#postgresql-backend-production-grade). |
| **Transactional outbox** | Optional `OUTBOX_ENABLED=true`: SQLite/Postgres FTS, needle registry, `memory_points`, graph rows, and outbox events commit atomically; Qdrant work is drained by a background processor with retries. Default `false` keeps legacy inline Qdrant writes. |
| **Hybrid retrieval** | Vector + BM25 fusion, graph augmentation, hotness-weighted FTS, tier-aware packing, reranking — see [How It Works](#how-it-works). |
| **MCP tool surface** | 55 tools for search, storage, trajectories, admin, cache, context, handoff, checkpoints (ops), selective share, MaP, and docs — stable signatures. Profiled via `ARCHIVIST_TOOL_PROFILE` (`core` / `ops` / `full`). |
| **RBAC** | Namespace-level ACLs via optional `namespaces.yaml`. |
| **Active curation** | Background curator, queue, compaction, hotness — Diff #6 product loop with safe defaults ([ADR-010](docs/adr/ADR-010-intelligent-self-curation.md)). |
| **Observability control plane** | Prometheus `/metrics`, MCP admin dashboards, and served **`/admin/ui/`** billboard (Diff #8 / [ADR-013](docs/adr/ADR-013-observability-billboard.md)). |

---

## What's new in v2.5

**Observability billboard (Diff #8)** — closes Unique Differentiator #8 and Phase 9:

- **Served UI** — `GET /admin/ui/` static explorer (health/savings KPIs, lineage, audit, retrieval) — no React/Vite toolchain ([ADR-013](docs/adr/ADR-013-observability-billboard.md)).
- **HTTP lineage / audit** — `GET /admin/lineage` and `GET /admin/audit` for browser clients (MCP admin tools unchanged).
- **Same API-key gate** as other `/admin/*` routes — set `ARCHIVIST_API_KEY` on shared networks.
- **ROADMAP** — Diff #1–#8 Done; Phased Roadmap phases 7–10 aligned; Immediate Next → maintenance.

Recipe: [`docs/demos/observability-billboard.md`](docs/demos/observability-billboard.md).

## What's new in v2.4

**Unique Differentiators productize (BRAIN-005)** — Diff #4–#7 first-class ops surfaces:

- **Diff #7** — Checkpoint ops + branch + thin HITL ([ADR-012](docs/adr/ADR-012-checkpoint-time-travel.md)).
- **Diff #4** — Memory as a Product `archivist_map_*` + import ([ADR-011](docs/adr/ADR-011-memory-as-product-mcp.md)).
- **Diff #6** — Intelligent self-curation product loop ([ADR-010](docs/adr/ADR-010-intelligent-self-curation.md)).
- **Diff #5** — Selective share on ops + tip_ids ([ADR-009](docs/adr/ADR-009-native-multi-agent-coordination.md)).

See [`CHANGELOG.md`](CHANGELOG.md) **v2.4.0**.

## What's new in v2.3

**Answer Finder architecture** — six-phase upgrade making Archivist the most token-efficient multi-agent memory system available:

- **Tiered memory schema** — `importance`, `tier_label` (`l0/l1/l2/ephemeral`), `ttl_at`, and `decay_rate` columns on `memory_chunks`; `importance_signal` on `memory_hotness`. Hotness now influences BM25 FTS ranking via a `LEFT JOIN` weight.
- **Tier-aware context packing** — new `context_packer.py` with three policies (`adaptive`, `l0_first`, `l2_first`). Adaptive 3-pass algorithm: L0 headlines → L1 upgrades → L2 for top-K. Replaces the previous greedy truncation loop.
- **Auto-compression** — when results overflow the budget, dropped chunks are LLM-summarized and re-injected as a synthetic L1 result (opt-in via `AUTO_COMPRESS_ENABLED=true`).
- **Ephemeral session tier** — `SessionStore` holds per-session scratch notes in-process with TTL eviction. Promoted entries are flushed to durable memory at `archivist_session_end`.
- **`archivist_get_context`** — single-call context API: runs the full RLM pipeline, packs to `max_tokens`, returns answer + sources + graph facts + tips in one response.
- **Multi-agent handoff** — `archivist_handoff` / `archivist_receive_handoff` MCP tools for typed goal + memory + knowledge snapshot transfer between agents.
- **Token savings observability** — `retrieval_logs` gains `tokens_returned`, `tokens_naive`, `savings_pct`, `pack_policy`; new `archivist_savings_dashboard` MCP tool; hotness heatmap in dashboard.
- **Token efficiency benchmark** — `benchmarks/token_efficiency.py`: 50-query benchmark measuring savings vs naive full-L2 across three policies.

Config variables added: `CONTEXT_PACK_POLICY`, `CONTEXT_L0_BUDGET_SHARE`, `CONTEXT_MIN_FULL_RESULTS`, `AUTO_COMPRESS_ENABLED`, `AUTO_COMPRESS_THRESHOLD`, `SESSION_STORE_MAX_ENTRIES`, `SESSION_STORE_TTL_SECONDS` — see [Configuration Reference](#configuration-reference) and [`.env.example`](.env.example).

---

## What's new in v2.2

**PostgreSQL first-class backend** — all hot paths (`graph.py`, `fts_search.py`, `backup_manager.py`, schema init) now work equally on SQLite and Postgres. Switch with two env vars: `GRAPH_BACKEND=postgres` + `DATABASE_URL`. A `docker-compose.postgres.yml` overlay adds a managed `postgres:16-alpine` service for local use. `pg_dump`/`pg_restore` are used for backups automatically. SQL dialect differences (`INSERT OR IGNORE`, `INSERT OR REPLACE`, `COLLATE NOCASE`, `lastrowid`) are handled transparently. Dual-backend integration tests pass on both engines. See [`docs/DOCKER.md`](docs/DOCKER.md#postgresql-backend-production-grade) for full instructions.
## What's new in v2.1

**Phase 3 + 3.5 storage** — Transactional outbox (`outbox` table), `MemoryTransaction`, `OutboxProcessor`, and `conn=` pass-through on graph helpers so FTS, needle, entities/facts, and queued Qdrant operations do not leave cross-store orphans on the primary write, indexer, merge, and delete paths when the outbox is enabled. Reference: [`docs/rearchitect_storage_phase3.md`](docs/rearchitect_storage_phase3.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). **QA** — [`tests/qa/`](tests/qa/) for atomicity and chaos-style fault injection; guide: [`docs/QA.md`](docs/QA.md).

## What's New in v2.0

**Archivist 2.0** — The codebase is now a first-class Python package under [`src/archivist/`](src/archivist/): `core`, `storage`, `lifecycle`, `retrieval`, `write`, `features`, `utils`, and `app`. (The temporary top-level `src/*.py` compatibility shims shipped with 2.0 have since been removed — import from `archivist.*` only.) **Mypy** is configured for the new layout (`mypy_path` + `explicit_package_bases` in [`pyproject.toml`](pyproject.toml)).

**Benchmarks** — Phase 5 pipeline evaluation (`clean_reranker` vs `vector_plus_synth`, small corpus, 108 queries per variant) is summarized in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md). Formal release notes: [`docs/RELEASE_NOTES_v2.0.md`](docs/RELEASE_NOTES_v2.0.md).

## What's New in v1.12

**Semantic chunking** — parent chunks can follow markdown structure (headings, code blocks, lists) via `CHUNKING_STRATEGY=semantic` (default), with `fixed` for the previous fixed-size parent split. Improves retrieval on long technical documents without changing the child chunking API.

**Lean default Python install** — `sentence-transformers` (and its PyTorch stack) is **not** in the core [`requirements.txt`](requirements.txt). Add [`requirements-rerank.txt`](requirements-rerank.txt) when you enable the v2 cross-encoder reranker (`RERANKER_ENABLED=true`), and [`requirements-benchmark.txt`](requirements-benchmark.txt) only if you run BEIR thin or other academic harnesses. The shipped [`Dockerfile`](Dockerfile) stays small; [`Dockerfile.benchmark`](Dockerfile.benchmark) installs benchmark extras for reproduction runs.

**Benchmark harness in-repo** — `benchmarks/pipeline/` and `benchmarks/fixtures/corpus_small/` (plus `questions.json`) are tracked so you can reproduce retrieval evaluations locally. Sample corpus text uses **synthetic** hostnames and paths only.

---

## What's New in v1.11

**Needle Retrieval v2** — structured tokens (IPs, UUIDs, cron expressions, ticket IDs) now have **100% deterministic recall** via a dedicated registry, write-time question embeddings (Reverse HyDE), and focused micro-chunk vectors. Combined with uniform result typing and RRF fusion, needle-in-the-haystack queries that previously required luck now reliably surface.

**Delete cascade hardening** — deleting a memory now fully cleans up all derived artifacts: micro-chunk FTS5 entries, reverse HyDE FTS5 entries, and per-child needle registry rows. Previously these were orphaned on delete.

**Cascade consistency model** — Qdrant and SQLite remain separate systems. With **`OUTBOX_ENABLED=true`** (Phase 3 + 3.5), hot-path writes and deletes enqueue Qdrant work in the same SQLite transaction as FTS, needle, and `memory_points` updates, so crash windows for those paths are closed; the outbox processor applies vector changes with retries and idempotency. With **`OUTBOX_ENABLED=false`** (default), behaviour matches the pre-outbox path: inline Qdrant calls and the cascade contract below still apply. The cascade continues to guarantee: *(a) Detectable* — `DeleteResult.failed_steps`; `PartialDeletionError` on critical Qdrant failures. *(b) Repairable* — `sweep_orphans()` reconciles drift. *(c) Auditable* — `audit_log`. *(d) Retry-resilient* — transient Qdrant and SQLite lock retries. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/rearchitect_storage_phase3.md`](docs/rearchitect_storage_phase3.md).

**Structured observability** — every store and retrieval operation emits a structured log event with per-stage metrics. Feature flags are logged at startup for instant configuration visibility.

See [`CHANGELOG.md`](CHANGELOG.md) for the full list including breaking changes.

---

## The Problem

AI agents are amnesiacs. Every session starts from scratch. Teams building multi-agent systems hit three walls:

<p align="center">
  <img src="assets/archivist-problem-solution.png" alt="Problem vs Solution" width="750">
</p>

| Wall | What happens | What Archivist does |
|------|-------------|---------------------|
| **Context collapse** | Standard RAG throws top-k chunks until the token limit blows up | Active token budget tracking, tiered summaries (L0/L1/L2), structured compaction |
| **Multi-agent chaos** | Agents overwrite each other's memories, hallucinate conflicting facts | Namespace RBAC, conflict detection, contradiction surfacing, LLM-adjudicated dedup |
| **Passive storage** | Databases sit idle until queried | Background curator extracts entities, resolves contradictions, compresses stale memories, exports daily journals |

---

## How It Works

Archivist combines three storage backends behind a single MCP endpoint:

| Layer | Tech | Purpose |
|-------|------|---------|
| **Vector store** | Qdrant | Semantic similarity search over hierarchical chunks |
| **Knowledge graph** | SQLite or PostgreSQL | Entity-relationship-fact triples with temporal tracking |
| **Keyword index** | SQLite FTS5 / Postgres `tsvector` | BM25 full-text search fused with vector results |
| **File system** | Markdown | Human-readable journal exports, file-watched ingestion |

Every query flows through a **10-stage RLM (Recursive Layered Memory) pipeline:**

```
Query → Vector Search → BM25 Fusion → Graph Augmentation → Dedup
  → Temporal Decay → Hotness Scoring → Threshold Filter → Rerank
    → Parent Enrichment → Context Budget → LLM Refinement → Synthesis
```

Each stage is observable via `retrieval_trace` in every response.

---

## Why Archivist

| Feature | Archivist | Vanilla vector DB | Typical RAG |
|---------|-----------|-------------------|-------------|
| Multi-agent RBAC | Namespace-level read/write ACLs | No | No |
| Knowledge graph | Entity-relationship-fact with multi-hop traversal | No | No |
| Hybrid search | Vector + BM25 weighted fusion | Vector only | Vector only |
| Active curation | Background entity extraction, contradiction resolution, stale compression | No | No |
| Context management | Token budgets, tiered summaries, structured compaction | No | No |
| Trajectory learning | Outcome-aware retrieval scoring from past successes/failures; tip-only procedural lessons | No | No |
| Observability | Prometheus, retrieval traces, `/admin/dashboard`, **`/admin/ui/`** billboard | Varies | No |
| Protocol | MCP (language-agnostic) | Client library | Framework-specific |
| Deployment | `docker compose up` | DIY | DIY |

---

## Benchmarks

All headline metrics below come from unmodified in-repo harnesses with exact model, hardware, and judge provenance disclosed. Copy-paste reproduction commands are included for every table.

### 1. Sealed 500-Question `LongMemEval_S` (Live MCP End-to-End)

Evaluated end-to-end over live Streamable HTTP MCP (`archivist_store` → outbox drain → `archivist_get_context` → `archivist_delete`) on all **500 questions** of [`longmemeval_s_cleaned.json`](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) with a hard **`4,000`-token** context budget, **`0` ingest LLM calls** (`CURATOR_ENABLED=false`, `REVERSE_HYDE_ENABLED=false`, `TIERED_CONTEXT_ENABLED=false`), and **`23,867`** cumulative store + delete operations across the run.

**Verified Progression on Identical Hardware & Sealed Harness (`$0.00` Cloud Spend):**

| Release / Milestone | Overall Accuracy (500-Q) | Task-Avg | Wilson 95% CI | Recall@5 | NDCG@5 | Median Ctx Tok | Abstention (`n=30`) | Retrieval p50 | Cleanup (`23,867` ops) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `main@6e666c1` (`INIT-031`) | `61.4%` (`307/500`) | `63.30%` | `[57.1%, 65.6%]` | `0.8855` | `0.8694` | `~3,900` | `90.0%` (`27/30`) | `10,491.5 ms` | `23,867 / 23,867` (`0` fails) |
| `main@6161d0c` (`INIT-032`) | `69.0%` (`345/500`) | `71.26%` | `[64.8%, 72.9%]` | `0.9606` | `0.9368` | `~3,900` | `93.3%` (`28/30`) | `667.7 ms` | `23,867 / 23,867` (`0` fails) |
| `main@38e48b3` (`INIT-033`) | `75.2%` (`376/500`) | `76.80%` | `[71.2%, 78.8%]` | `0.9604` | `0.9366` | `3,890` | `96.7%` (`29/30`) | `719.0 ms` | `23,867 / 23,867` (`0` fails) |
| `INIT-034` (Deterministic) | `75.6%` (`378/500`) | `76.69%` | `[71.7%, 79.2%]` | `0.9620` | `0.9375` | `3,881` | `96.7%` (`29/30`) | `385.0 ms` | `23,867 / 23,867` (`0` fails) |
| **`INIT-035` (Current)** | **`77.2%` (`386/500`)** | **`79.65%`** | **`[73.3%, 80.7%]`** | **`0.9729`** | **`0.9713`** | **`1,308`** | **`93.3%` (`28/30`)** | **`2,729.9 ms`** | **`23,867 / 23,867` (`0` fails)** |
| **Total Delta vs `INIT-031`** | **`+15.8 pts` (`+79` net)** | **`+16.35 pts`** | `vs INIT-034: +1.6 pts / +2.96 task-avg` | **`+8.74 pts`** | **`+10.19 pts`** | **`-66.3%` vs `034`** | **`+3.3 pts`** | `385 ms w/ assist off` | **100% leak-free** |

**Per-Category Breakdown (`INIT-035`, `max_tokens=4000`, median packed context `1,308` tok vs `104,705` median raw haystack = `80.0×` / `98.8%` token reduction):**

| Category | n | `INIT-031` | `INIT-032` | `INIT-033` | `INIT-034` | **`INIT-035`** | Delta vs `INIT-034` | Wilson 95% CI | Recall@5 | NDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `single-session-assistant` | 56 | `87.5%` | `98.2%` | `100.0%` | `100.0%` | **`98.2%` (`55/56`)** | `-1.8 pts` | `[90.5%, 99.7%]` | `1.0000` | `0.9934` |
| `single-session-user` | 70 | `97.1%` | `97.1%` | `95.7%` | `95.7%` | **`98.6%` (`69/70`)** | `+2.9 pts` | `[92.3%, 99.8%]` | `1.0000` | `0.9922` |
| `knowledge-update` | 78 | `64.1%` | `82.1%` | `87.2%` | `88.5%` | **`91.0%` (`71/78`)** | `+2.6 pts` | `[82.6%, 95.6%]` | `0.9931` | `0.9893` |
| `multi-session` | 133 | `48.1%` | `50.4%` | `63.2%` | `64.7%` | **`67.7%` (`90/133`)** | `+3.0 pts` | `[59.3%, 75.0%]` | `0.9646` | `0.9713` |
| `temporal-reasoning` | 133 | `49.6%` | `59.4%` | `64.7%` | `64.7%` | **`62.4%` (`83/133`)** | `-2.2 pts` | `[53.9%, 70.2%]` | `0.9454` | `0.9525` |
| `single-session-preference` | 30 | `33.3%` | `40.0%` | `50.0%` | `46.7%` | **`60.0%` (`18/30`)** | **`+13.3 pts`** | `[42.3%, 75.4%]` | `0.9667` | `0.9216` |

**Latency & Profile Telemetry (`INIT-035`, 500-Q @ 4-way concurrency):** Store `p50 = 430.2 ms` · Retrieval `p50 = 2,729.9 ms` (`p95 = 11,714.1 ms` with opt-in `COGNITIVE_ASSIST_ENABLED=true` running complexity-gated listwise distractor pruning on the shared local vLLM; defaults to `COGNITIVE_ASSIST_ENABLED=false` for `385.0 ms` concurrent / `55–70 ms` standalone deterministic retrieval) · Median packed context cut `3,881 → 1,308` tokens (`-66.3%`) · Cleanup `23,867 / 23,867` (`0` failures, `0` orphaned structured-fact cache rows).

> **Provenance & Comparability Disclosure:** Evaluated live on **2026-12-01** against Archivist + Qdrant (`1024`-dim `BAAI/bge-m3` embeddings) with local OpenAI-compatible `Qwen/Qwen3.6-35B-A3B` (vLLM) as answer generator, LLM judge, and complexity-gated retrieval pruner (`$0.00` cloud spend, `0` ingest LLM calls). Official LongMemEval leaderboard publications evaluate with cloud **`gpt-4o-2024-08-06`** as generator/judge; cross-judge scores are not directly interchangeable without re-judging on the same judge model. To run with the official `gpt-4o-2024-08-06` judge, pass `--judge-base-url https://api.openai.com/v1 --judge-model gpt-4o-2024-08-06 --judge-api-key "$OPENAI_API_KEY"`.

**Reproduce the sealed 500-Q `LongMemEval_S` run locally (`$0` cloud spend):**

```bash
python -m benchmarks.academic.longmemeval.dual_pareto \
  --data-file data/longmemeval/longmemeval_s_cleaned.json \
  --archivist-url http://127.0.0.1:3100 \
  --base-url http://127.0.0.1:11434/v1 \
  --model Qwen/Qwen3.6-35B-A3B \
  --judge-model Qwen/Qwen3.6-35B-A3B \
  --max-tokens 4000 \
  --concurrency 4 \
  --output .benchmarks/longmemeval_s_500q.json \
  --markdown-output .benchmarks/longmemeval_s_500q.md
```

### 2. Sealed `CodeMemBench` Heldout (`60` Coding-Agent Tasks, Deterministic Offline)

Evaluates coding-agent memory retrieval & action readiness (`SqliteRepository` + `UnifiedRetrievalPipeline`, **`0` LLM calls**, **`$0.00` spend**):

| Category | Heldout (`n=60`) | Target | Heldout p50 (ms) | Status |
| --- | ---: | ---: | ---: | --- |
| `superseded_decision` | `100.0%` (`12/12`) | `>= 80%` | `5.11` | PASS |
| `exact_needle` | `100.0%` (`12/12`) | `>= 85%` | `6.97` | PASS |
| `multi_hop_dependency` | `100.0%` (`12/12`) | `>= 80%` | `7.72` | PASS |
| `cite_or_refuse` | `100.0%` (`12/12`) | `>= 80%` | `5.87` | PASS |
| `procedural_tip_transfer` | `100.0%` (`12/12`) | `>= 80%` | `7.18` | PASS |
| **Overall** | **`100.0%` (`60/60`)** | **`p50 < 200 ms`** | **`6.62` (`p95 10.85`)** | **PASS** |

```bash
python -m benchmarks.codemembench.runner --split heldout
```

**Why BEIR scores are not our headline metric.** The optional **BEIR thin** path (`benchmarks/academic/beir_thin.py`, e.g. NFCorpus with a query cap) scores classic ad-hoc dense retrieval against a static corpus — none of Archivist's hybrid fusion, turn-aware distillation, temporal grounding, graph augmentation, RBAC, or lifecycle behavior appears there. Use **LongMemEval_S**, **CodeMemBench**, and the **in-repo scale sweep** below for product-shaped signal (full methodology and raw tables in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`benchmarks/README.md`](benchmarks/README.md)).

### 3. Scale Sweep: Recall vs Context Stuffing (MD Files — Historical Pipeline Snapshot)

Live run (2026-04-06) — **Qdrant** vector store, **`BAAI/bge-base-en-v1.5`** embeddings (local), **`qwen3.5-122b`** via an OpenAI-compatible API. Four corpus scales (56 → 1,523 files), 107–110 questions per scale covering 8 query types (`--no-refine`, 32,768-token window).

<p align="center">
  <img src="assets/benchmark_comparison.png" alt="Archivist vs Context Stuffing benchmark" width="900">
</p>

| Scale | Files | Corpus Tokens | Fits in Window? | Stuffing Recall | Archivist Recall | Delta | Archivist Tok/Q | Stuffing p50 | Archivist p50 |
|-------|-------|--------------|-----------------|-----------------|-----------------|-------|-----------------|-------------|--------------|
| Small  | 56    | 8,681   | ✅ YES (27%)     | 80.0%  | **94.1%** | +14.1% | 6,302 | 3.3 s | **69 ms** |
| Medium | 253   | 24,262  | ✅ YES (74%)     | 84.8%  | **90.3%** | +5.5%  | 5,638 | 5.9 s | **83 ms** |
| Large  | 543   | 44,351  | ⚠️ OVERFLOW      | 80.6%  | **90.7%** | +10.1% | 5,423 | 6.9 s | **110 ms** |
| Stress | 1,523 | 108,847 | ⚠️ OVERFLOW      | 83.7%  | **89.7%** | +6.0%  | 5,293 | 7.0 s | **159 ms** |

**At stress scale: Archivist is 44× faster, uses 20× fewer tokens per query, and achieves 6% higher recall — with context that has completely overflowed stuffing.**

Archivist's token cost *decreases* slightly as the corpus grows (6,302 → 5,293 tok/q) because entity-anchored retrieval becomes more precise as the knowledge graph fills with facts. Stuffing's cost scales linearly with corpus size.

### Per-Query-Type Breakdown at Stress Scale (1,523 files, 100% overflow)

| Query Type | n | Stuffing Recall | Archivist Recall | Delta | Notes |
|------------|---|-----------------|-----------------|-------|-------|
| Single-hop | 50 | 96.0% | **99.0%** | +3.0% | Direct factual lookups |
| Multi-hop  | 10 | 60.0% | **77.5%** | +17.5% | Cross-document reasoning |
| Broad      | 30 | 77.9% | **90.8%** | +12.9% | Open-ended synthesis |
| Agent-scoped | 5 | 68.3% | **83.3%** | +15.0% | RBAC-filtered per-agent queries |
| Temporal   | 5  | 100.0% | 100.0% | = | Time-anchored lookups (both excel) |
| Adversarial | 5 | 40.0% | 40.0% | = | No ground truth — expected ceiling |
| Contradiction | 2 | 100.0% | 100.0% | = | Fact conflict detection |
| Needle     | 3 | 75.0% | 33.3% | −41.7% | Single rare fact; stuffing wins if doc survives truncation |

Multi-hop and broad synthesis are where Archivist's knowledge graph pays off most — these are exactly the queries that require connecting facts across many files, which stuffing handles poorly under overflow. The needle regression is real and honest: if a rare, single-document fact isn't tied to a known entity, entity injection doesn't help.

### What Each Pipeline Stage Does

| Stage | Purpose | When it matters |
|-------|---------|----------------|
| **Vector search** | Semantic similarity via embeddings | Baseline — handles most single-hop queries |
| **BM25 fusion** | Exact keyword matching merged with vector scores | Catches acronyms, error codes, and proper nouns that embeddings miss |
| **Graph augmentation** | Entity-relationship traversal from knowledge graph | Multi-hop queries: "which agents worked on X?" |
| **Entity injection** | Guarantees all known facts for detected entities are returned | Critical for agent-scoped, infrastructure, and person queries |
| **Temporal decay** | Exponential recency weighting | Prevents stale memories from crowding out recent decisions |
| **Hotness scoring** | Frequency × recency boost | Surfaces frequently-accessed memories (high signal) |
| **Reranking** | Cross-encoder reranking for precision | Tightens top-k ordering when precision matters more than recall |
| **Parent enrichment** | Expands child chunks to parent context | Provides surrounding context for better synthesis |
| **LLM refinement** | Generative synthesis of retrieved chunks | Produces coherent answers instead of raw chunk dumps |

### Competitive Positioning

| Feature | Archivist | Mem0 | Zep | Letta |
|---------|-----------|------|-----|-------|
| Hybrid search (vector + BM25) | Yes (0.7/0.3 fusion) | Vector only (free) | Graph-based | Vector |
| Temporal knowledge graph | Yes (SQLite/Postgres + FTS) | Pro only ($249/mo) | Yes (Graphiti) | No |
| Active curation (background) | Yes (LLM dedup, tip consolidation) | No | No | Self-managed |
| Retention classes (pin/unpin) | Yes (ephemeral/standard/durable/permanent) | No | No | No |
| Entity-anchored retrieval | Yes (guaranteed recall for known entities) | No | Partial | No |
| Fact versioning (superseded_by) | Yes (auto-detects conflicting facts) | No | Temporal versioning | No |
| Multi-agent RBAC | Yes (namespace ACLs) | No | No | Per-agent isolation |
| Cross-encoder reranking | Yes (BAAI/bge-reranker-v2-m3) | No | No | No |
| Hotness scoring | Yes (freq × recency) | No | Temporal decay | No |
| Conflict detection | Yes (vector + LLM adjudication) | No | Temporal versioning | No |
| Self-hosted / Apache 2.0 | Yes | Open core | Yes | Yes |

> **Reproduce:** `docker compose --profile benchmark run --rm --entrypoint /bin/bash benchmark benchmarks/scripts/run_full_comparison.sh`
>
> Full reproduction steps, raw JSON outputs, and per-query-type breakdown: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)

---

## Quick Start

### Prerequisites

- **Docker & Docker Compose** (that's it for running)
- An **OpenAI-compatible LLM API** — OpenAI, LiteLLM, Ollama, vLLM, or any `/v1/chat/completions` endpoint
- An **OpenAI-compatible embeddings API** — same providers, `/v1/embeddings` endpoint

### 1. Clone and configure

```bash
git clone https://github.com/NetworkBuild3r/archivist-oss.git
cd archivist-oss
cp .env.example .env
```

Edit `.env` with your endpoints:

```bash
LLM_URL=http://localhost:4000      # or https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=sk-...
EMBED_URL=http://localhost:4000    # or same as LLM_URL
EMBED_MODEL=text-embedding-3-small
VECTOR_DIM=1536                    # match your embedding model
```

### 2. Start services

```bash
docker compose up -d
```

This starts:
- **Archivist** on port `3100` (MCP server + REST admin)
- **Qdrant** on port `6333` (vector store)

### 3. Verify

```bash
curl http://localhost:3100/health
# {"status": "ok", "service": "archivist", "version": "2.5.0"}
```

### 4. Connect your agents

Point any MCP client at:
```
http://localhost:3100/mcp
```

Legacy SSE clients can continue using `http://localhost:3100/mcp/sse`.

That's it. Your agents can now `archivist_store`, `archivist_search`, `archivist_recall`, and use the profiled MCP surface (default **core**; **ops**/**full** for share/map/checkpoint/admin).

### 5. Optional: add RBAC

Create `namespaces.yaml` (see [`namespaces.yaml.example`](namespaces.yaml.example)):

```yaml
namespaces:
  alice:
    readers: [alice, bob]
    writers: [alice]
  bob:
    readers: [bob]
    writers: [bob]
  shared:
    readers: [all]
    writers: [alice, bob]
```

Without it, Archivist runs in **permissive mode** — all agents can read/write everything. Fine for single-user or dev setups.

---

## OpenClaw and agent workspace layout

OpenClaw (and similar) agents often keep large markdown trees under the workspace. **Archivist is the right place for durable, searchable memory** — not scattered `.md` files that must be context-stuffed on every turn. Use local files for *identity and routing*; use Archivist for *everything you need to remember*.

### Recommended core files (minimal, non-redundant)

Keep these **small**. Long procedural history, facts, and team knowledge belong in Archivist after migration.

| File | Role |
|------|------|
| **`SOUL.md`** | Voice, values, reasoning style — static personality only. |
| **`IDENTITY.md`** | Who this agent is, scope, team boundaries — no encyclopedic memory here. |
| **`MEMORY.md`** | **Pointer file only**: state that long-term memory lives in **Archivist** (MCP). List namespaces you use, when to `archivist_search` vs `archivist_recall`, and retention expectations. Do not duplicate facts that are already stored. |
| **`memory_index.md`** | **Table of contents** for *your* head: topics, projects, namespaces, and “where to look first” (e.g. “infra hosts → namespace `ops`”, “user prefs → namespace `user`”). Update when you add major new areas of knowledge — it is a map, not a dump. |
| **`USER.md`** | Lightweight defaults; **defer durable user-specific facts** to Archivist (`archivist_store` / search under the right namespace) so they survive compaction and retrievals stay precise. |
| **`TOOLS.md`** (or skills) | How you use tools, including Archivist MCP tools — not a second memory store. |

**Principle:** If it must survive past this session and be findable under load, it should be **indexed in Archivist**, with `memory_index.md` telling *you* which namespace or topic to query — not a growing pile of markdown.

### Migration prompt (copy-paste for the agent)

Use this when you want an OpenClaw agent to **refactor its own workspace** to rely on Archivist:

```text
You are migrating this workspace to use Archivist as the system of record for long-term memory.

1) Inventory: Find every markdown file under this workspace that contains durable facts, procedures, credentials references, user preferences, or team knowledge (not just SOUL/IDENTITY stubs).

2) Ingest: For each substantive file or section, store the content in Archivist using the appropriate namespace and agent_id via archivist_store (or the project’s bulk path if configured). Prefer clear titles and tags. Do not delete local files until content is successfully stored and you have verified retrieval with archivist_search.

3) Core files: Ensure these exist and stay minimal:
   - SOUL.md — personality only.
   - IDENTITY.md — role and scope only.
   - MEMORY.md — explicitly states that Archivist is your long-term memory; how to search and store; which namespaces you use.
   - memory_index.md — a short table of contents: topics, namespaces, and where to search first (update as you add domains).
   - USER.md — defer durable user facts to Archivist; keep only quick defaults here.
   - TOOLS.md (or equivalent) — includes how you use Archivist MCP tools.

4) Deduplicate: Edit SOUL, IDENTITY, MEMORY, USER, and TOOLS to remove long-form facts now living in Archivist. The goal is a lean workspace optimized for execution with your team — not duplicate encyclopedias.

5) Verify: Run a few archivist_search queries that match how you actually work; update memory_index.md if gaps appear.

Execute this migration methodically and report what was ingested and what was trimmed.
```

### Why this beats “more markdown”

Raw MD trees **do not scale**: they blow the context window, repeat facts, and drift. Archivist gives **hybrid retrieval** (vector + BM25 + graph), RBAC, and a curator — so agents stay fast and consistent. Your `memory_index.md` is the **human/agent-readable index**; Archivist is the **machine-indexed store**.

---

## MCP Tools (55)

### Search & Retrieval (9)

| Tool | What it does |
|------|-------------|
| `archivist_search` | Semantic search with 10-stage RLM pipeline. Fleet-wide, single-agent, or multi-agent. Supports `min_score`, `tier` (L0/L1/L2), `max_tokens`, date range, memory type filters. |
| `archivist_recall` | Multi-hop knowledge graph lookup — entities, relationships, facts |
| `archivist_timeline` | Chronological memory timeline for a topic |
| `archivist_insights` | Cross-agent knowledge discovery across namespaces |
| `archivist_deref` | Fetch full L2 text for a memory by ID (drill-down after compact search) |
| `archivist_index` | Compressed navigational index of a namespace (~500 tokens) |
| `archivist_contradictions` | Surface contradicting facts about an entity across agents |
| `archivist_entity_brief` | Structured knowledge card for an entity: all facts, relationships, retention class, mention count, timeline. Supports `as_of` for point-in-time views. |
| `archivist_wake_up` | Bootstrap session context — agent identity, critical pinned facts, namespace overview in ~200 tokens. Call once at session start. |

### Storage & Memory Management (6)

| Tool | What it does |
|------|-------------|
| `archivist_store` | Write a memory with entity extraction, conflict checks, LLM-adjudicated dedup |
| `archivist_delete` | Soft-delete a memory by ID — hides from all search paths in ~5 ms, background hard-cascade |
| `archivist_merge` | Merge conflicting memories (latest / concat / semantic / manual) |
| `archivist_compress` | Archive memories → compact summaries (flat or structured Goal/Progress/Decisions/Next Steps) |
| `archivist_pin` | Pin a memory or entity to retention class `permanent` so it is never forgotten |
| `archivist_unpin` | Remove the permanent pin from a memory or entity |

### Trajectory & Feedback (5)

| Tool | What it does |
|------|-------------|
| `archivist_log_trajectory` | Log execution trajectory (task + actions + outcome), auto-extract tips |
| `archivist_annotate` | Add quality annotations (note, correction, stale, verified) |
| `archivist_rate` | Rate a memory as helpful (+1) or unhelpful (-1) |
| `archivist_tips` | Retrieve strategy/recovery/optimization tips from past trajectories |
| `archivist_session_end` | Summarize a session into durable memory |

### Admin & Context Management (9)

| Tool | What it does |
|------|-------------|
| `archivist_context_check` | Pre-reasoning token counting against a budget with compaction hints |
| `archivist_namespaces` | List namespaces accessible to the calling agent |
| `archivist_audit_trail` | Immutable audit log of all memory operations |
| `archivist_resolve_uri` | Resolve `archivist://` URIs to underlying resources |
| `archivist_retrieval_logs` | Export/analyze retrieval pipeline execution traces |
| `archivist_health_dashboard` | Single-pane health: memory counts, stale %, conflict rate, cache |
| `archivist_savings_dashboard` | Token savings analytics: avg/min/max savings %, tokens saved, hotness heatmap |
| `archivist_batch_heuristic` | Recommended batch size (1-10) from health signals |
| `archivist_backup` | Create, list, restore, or delete memory snapshots (Qdrant + SQLite/Postgres). Supports `export_agent` / `import_agent` for agent migration. |

### Context Assembly & Handoff (3)

| Tool | What it does |
|------|-------------|
| `archivist_get_context` | Single-call token-budgeted context: answer + tier-packed sources + graph facts + tips. Replaces `archivist_search` + `archivist_tips` + `archivist_context_check`. Supports `max_tokens`, `tier_policy`, `namespace`, `extra_memory_ids`. |
| `archivist_handoff` | Package a session's goals, progress, key memories, and ephemeral notes into a typed `HandoffPacket` for transfer to another agent. |
| `archivist_receive_handoff` | Inject a `HandoffPacket` into the receiving agent's ephemeral session memory so it is immediately available to `archivist_get_context`. |

### Coordination Beyond Handoff (5)

| Tool | What it does |
|------|-------------|
| `archivist_share_propose` | Propose selective share of memory IDs, `tip_ids`, and/or scope (pending grant; proposer needs namespace read; **ops**/**full**). |
| `archivist_share_accept` | Recipient accepts (audited, idempotent). Injects `share_memory_ids` / `share_tip_ids`. Optional `materialize_namespace` requires write RBAC. |
| `archivist_share_reject` | Recipient rejects (audited, idempotent). |
| `archivist_share_attach_conflict` | Attach conflict outcome (`supersede` / `merge` / `keep_both`); optional `apply` → contradiction resolver. |
| `archivist_share_get` | Fetch one grant by id + namespace (proposer or recipient). |

### Cache Management (2)

| Tool | What it does |
|------|-------------|
| `archivist_cache_stats` | Hot cache stats: entries per agent, TTL, hit rate |
| `archivist_cache_invalidate` | Manual cache eviction by namespace, agent, or all |

### Reference Docs (1)

| Tool | What it does |
|------|-------------|
| `archivist_get_reference_docs` | Return the full tool skill reference from inside the server. Call on first connection or when unsure how to use a tool. Optionally pass `section` to filter to a heading. |

> Full parameter schemas, types, defaults, and examples: [`docs/CURSOR_SKILL.md`](docs/CURSOR_SKILL.md)
> Condensed reference table: [`docs/REFERENCE.md`](docs/REFERENCE.md)

---

## Architecture Deep Dive

Writes on critical paths use **`MemoryTransaction`** (when outbox mode is enabled) so SQLite artefacts and **`outbox`** rows commit together; **`OutboxProcessor`** applies queued Qdrant operations asynchronously. Read the full diagram in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

```mermaid
graph TB
    subgraph Clients ["Agent frameworks (any language)"]
        A1["Agent A"]
        A2["Agent B"]
        A3["Agent N"]
    end

    subgraph Archivist ["Archivist MCP server (:3100)"]
        Router["Handler registry"]
        RBAC["RBAC"]

        subgraph Pipeline ["10-stage RLM pipeline"]
            S1["Vector search"]
            S2["BM25 fusion"]
            S3["Graph augment"]
            S4["Dedup + decay"]
            S5["Rerank + enrich"]
            S6["LLM refine + synthesize"]
            S1 --> S2 --> S3 --> S4 --> S5 --> S6
        end

        Curator["Background curator"]
        Context["Context manager"]
        OBLoop["OutboxProcessor drain"]
        Journal["Journal writer"]

        Router --> RBAC
        RBAC --> Pipeline
        Router --> Context
        OBLoop --> Qdrant
        Journal --> Files
    end

    subgraph Storage ["Storage"]
        Qdrant[("Qdrant\nvectors")]
        SQLite[("SQLite / Postgres\ngraph + FTS + outbox\n+ audit + tips")]
        Files[("Markdown\nMEMORY_ROOT")]
    end

    A1 & A2 & A3 <-->|"MCP HTTP"| Router
    Pipeline <--> Qdrant
    Pipeline <--> SQLite
    Curator --> SQLite
    Curator --> Qdrant
    SQLite --> OBLoop
```

```mermaid
flowchart LR
    subgraph w["Write path (OUTBOX_ENABLED=true)"]
        H[Handlers / indexer / merge]
        MT[MemoryTransaction]
        SQL[SQLite commit]
        H --> MT --> SQL
    end
    SQL --> OP[OutboxProcessor]
    OP --> QD[Qdrant]
```

### Module Map (40+ Python modules)

The codebase is organized by domain:

| Package/Module | Responsibility |
|----------------|---------------|
| `main.py` | Starlette app, startup, background task management |
| `mcp_server.py` | Thin MCP orchestrator (~30 lines) → delegates to handlers |
| **`handlers/`** | |
| ↳ `_registry.py` | Central tool registry: aggregates tools, `dispatch_tool()` |
| ↳ `_common.py` | RBAC gate, error/success formatters |
| ↳ `tools_search.py` | 7 search/retrieval handlers |
| ↳ `tools_storage.py` | 3 storage handlers |
| ↳ `tools_trajectory.py` | 5 trajectory handlers |
| ↳ `tools_admin.py` | 7 admin handlers |
| ↳ `tools_cache.py` | 2 cache handlers |
| **Core** | |
| `rlm_retriever.py` | 10-stage RLM pipeline |
| `graph.py` | SQLite schema, entity/relationship/fact CRUD, FTS5 |
| `graph_retrieval.py` | Hybrid vector+graph, temporal decay, multi-hop |
| `fts_search.py` | BM25 search + vector/BM25 score fusion |
| `indexer.py` | File chunking, embedding, Qdrant + FTS5 dual-write |
| `embeddings.py` | Embedding API client with LRU+TTL cache |
| `llm.py` | LLM API client |
| `memory_lifecycle.py` | Unified delete/archive cascade (7 artifact types) |
| `result_types.py` | `ResultCandidate` dataclass, `RetrievalSource` enum |
| `contextual_augment.py` | Chunk metadata augmentation for embedding enrichment |
| `chunking.py` | Text chunking (flat, hierarchical, needle micro-chunks) |
| `pre_extractor.py` | Deterministic entity/date/thought-type extraction |
| `hyde.py` | HyDE + Reverse HyDE (write-time question generation) |
| **Memory Intelligence** | |
| `curator.py` | Background entity extraction loop |
| `curator_queue.py` | Write-ahead queue for deferred curation ops |
| `compaction.py` | Structured compaction (Goal/Progress/Decisions/Next Steps) |
| `context_manager.py` | Token budget checks, split recommendations |
| `tokenizer.py` | Token counting (tiktoken + fallback) |
| `hotness.py` | Frequency × recency scoring |
| `journal.py` | Daily markdown journal exports |
| **Infrastructure** | |
| `rbac.py` | Namespace access control |
| `audit.py` | Immutable audit logging |
| `conflict_detection.py` | Pre-write conflict detection |
| `merge.py` | Memory merge strategies |
| `versioning.py` | Memory version tracking |
| `hot_cache.py` | Per-agent LRU/TTL cache |
| `metrics.py` | Prometheus-compatible counters, histograms, gauges |
| `webhooks.py` | Async event dispatch |
| `dashboard.py` | Health aggregation + batch heuristic |
| `trajectory.py` | Trajectory logging, tips, annotations, ratings |
| `tiering.py` | L0/L1/L2 summary generation |
| `archivist_uri.py` | `archivist://` URI scheme |
| `compressed_index.py` | Per-namespace semantic TOC |
| `retrieval_log.py` | Pipeline execution traces and analytics |

### Storage Schema

**Qdrant payload fields:**

| Field | Type | Purpose |
|-------|------|---------|
| `agent_id` | keyword | Source agent |
| `namespace` | keyword | RBAC namespace |
| `text` | text | Full chunk content (L2) |
| `l0`, `l1` | text | Tiered summaries (~1 sentence, ~2-4 sentences) |
| `parent_id` | keyword | Parent chunk reference |
| `is_parent` | bool | Parent/child flag |
| `date` | keyword | ISO date |
| `memory_type` | keyword | experience / skill / general / compressed |
| `importance_score` | float | 0.0-1.0 retention score |
| `ttl_expires_at` | integer | Unix timestamp for expiry |
| `checksum` | keyword | Content hash for dedup |
| `source_memory_id` | keyword | Parent memory for reverse HyDE vectors |
| `is_reverse_hyde` | bool | Reverse HyDE question embedding flag |
| `reverse_hyde_question` | text | The generated question (for debugging) |
| `thought_type` | keyword | Semantic classification (decision/lesson/insight/...) |

**SQLite / PostgreSQL tables (23+):**

`entities`, `relationships`, `facts`, `memory_chunks`, `memory_fts` (FTS5 / tsvector), `memory_fts_exact` (FTS5 / tsvector), `needle_registry`, `curator_state`, `audit_log`, `memory_versions`, `trajectories`, `tips`, `annotations`, `ratings`, `memory_outcomes`, `retrieval_logs`, `curator_queue`, `memory_hotness`, `outbox`

### Three-Layer Memory Hierarchy

```
┌──────────────────────────────────┐
│  Layer 1: Session / Ephemeral    │  In-process, per-conversation
├──────────────────────────────────┤
│  Layer 2: Hot Cache (LRU/TTL)    │  Per-agent, auto-invalidated on writes
├──────────────────────────────────┤
│  Layer 3: Long-Term              │  Qdrant vectors + SQLite graph + FTS5
└──────────────────────────────────┘
```

Repeated queries within a session skip the full RLM pipeline via hot cache. Cache is automatically invalidated when `archivist_store` writes to the same namespace.

---

## Configuration Reference

All configuration is via environment variables. See [`.env.example`](.env.example) for the complete annotated list.

### Essential

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_URL` | `http://localhost:4000` | OpenAI-compatible chat completions endpoint |
| `LLM_MODEL` | `gpt-4o-mini` | Model for refinement, synthesis, and curation |
| `LLM_API_KEY` | *(empty)* | API key for the LLM endpoint |
| `EMBED_URL` | `$LLM_URL` | OpenAI-compatible embeddings endpoint |
| `EMBED_MODEL` | `text-embedding-v3` | Embedding model name |
| `VECTOR_DIM` | `1024` | Embedding vector dimension (match your model) |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint |
| `MEMORY_ROOT` | `/data/memories` | Directory watched for `.md` file ingestion |
| `MCP_PORT` | `3100` | Server listen port |
| `GRAPH_BACKEND` | `sqlite` | Database backend: `sqlite` (default) or `postgres` |
| `DATABASE_URL` | *(empty)* | PostgreSQL DSN — required when `GRAPH_BACKEND=postgres` |

### Retrieval Tuning

| Variable | Default | Description |
|----------|---------|-------------|
| `RETRIEVAL_THRESHOLD` | `0.65` | Minimum vector score for results (set `0` to disable) |
| `VECTOR_SEARCH_LIMIT` | `64` | Coarse vector hits before threshold/rerank |
| `BM25_ENABLED` | `true` | Enable hybrid vector + BM25 search |
| `BM25_WEIGHT` | `0.3` | Keyword score weight in fusion |
| `VECTOR_WEIGHT` | `0.7` | Vector score weight in fusion |
| `RERANK_ENABLED` | `false` | Enable cross-encoder reranking |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | Reranker model |
| `DEFAULT_CONTEXT_BUDGET` | `128000` | Default token budget for context management |

### Answer Finder (v2.3)

| Variable | Default | Description |
|----------|---------|-------------|
| `CONTEXT_PACK_POLICY` | `adaptive` | Tier packing strategy for `archivist_get_context`: `adaptive` (3-pass L0→L1→L2), `l0_first` (maximum compression), or `l2_first` (full content, legacy behavior) |
| `CONTEXT_L0_BUDGET_SHARE` | `0.30` | Fraction of `max_tokens` reserved for L0 summaries in adaptive packing |
| `CONTEXT_MIN_FULL_RESULTS` | `3` | Minimum number of results always upgraded to their best available tier regardless of budget |
| `AUTO_COMPRESS_ENABLED` | `false` | When `true`, dropped overflow results are LLM-summarized and re-injected as a synthetic L1 chunk |
| `AUTO_COMPRESS_THRESHOLD` | `0.85` | Budget utilization fraction (0–1) that triggers auto-compression when enabled |
| `SESSION_STORE_MAX_ENTRIES` | `512` | Maximum in-process entries across all sessions in the `SessionStore` ephemeral tier |
| `SESSION_STORE_TTL_SECONDS` | `3600` | Default TTL for `SessionStore` entries (1 hour) |
| `TOKEN_USD_PER_1K` | *(unset)* | Optional USD per 1k tokens for savings/cost dashboard estimates; when unset, `estimated_usd_*` fields are `null` (not a billing system) |

### Curation & Intelligence

| Variable | Default | Description |
|----------|---------|-------------|
| `DEDUP_LLM_ENABLED` | `true` | LLM-adjudicated dedup on store |
| `DEDUP_LLM_THRESHOLD` | `0.80` | Similarity threshold triggering LLM dedup decision |
| `CURATOR_INTERVAL_MINUTES` | `30` | Background curation cycle interval |
| `HOTNESS_WEIGHT` | `0.15` | Hotness score blending weight in RLM pipeline |
| `HOTNESS_HALFLIFE_DAYS` | `7` | Hotness recency decay halflife |

### Security

| Variable | Default | Description |
|----------|---------|-------------|
| `ARCHIVIST_API_KEY` | *(empty)* | Bearer/X-API-Key auth for all endpoints except `/health` |
| `NAMESPACES_CONFIG_PATH` | *(empty)* | Path to `namespaces.yaml` for RBAC (permissive mode without it) |
| `TEAM_MAP_PATH` | *(empty)* | Path to `team_map.yaml` for agent-to-team mapping |

---

## REST Endpoints

These are available alongside the MCP interface for admin, monitoring, and integrations.

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/health` | GET | No | Liveness probe (Kubernetes-friendly) |
| `/metrics` | GET | Yes | Prometheus text exposition |
| `/mcp` | GET/POST/DELETE | Yes | MCP Streamable HTTP transport entrypoint (preferred) |
| `/mcp/sse` | GET | Yes | Legacy MCP SSE transport entrypoint |
| `/mcp/messages/` | POST | Yes | Legacy SSE message handler |
| `/admin/invalidate` | GET/POST | Yes | Trigger TTL-based memory expiry |
| `/admin/retrieval-logs` | GET | Yes | Export retrieval pipeline traces |
| `/admin/dashboard` | GET | Yes | Health dashboard JSON (`?batch=true` for batch heuristic) |
| `/admin/lineage` | GET | Yes | Memory/entity lineage JSON (Diff #8 / ADR-013) |
| `/admin/audit` | GET | Yes | Audit trail JSON (Diff #8 / ADR-013) |
| `/admin/ui/` | GET | Yes | Observability billboard UI (Diff #8 / ADR-013) |

---

## Observability

Archivist is production-observable out of the box:

- **Prometheus `/metrics`** — Same port as MCP (`MCP_PORT`). Counters, histograms (durations in ms; search result counts in `archivist_search_results`), and gauges including storage and dependency availability. Set `METRICS_ENABLED=false` to disable recording and return 404 on `/metrics`; use `METRICS_AUTH_EXEMPT=true` if Prometheus must scrape without `ARCHIVIST_API_KEY`. Full list: [docs/REFERENCE.md](docs/REFERENCE.md#prometheus-metrics).
- **Retrieval traces** — Every `archivist_search` response includes `retrieval_trace` with per-stage counts and timings.
- **Health dashboard** — `archivist_health_dashboard` MCP tool or `GET /admin/dashboard`: memory counts, stale %, conflict rate, cache hit rate.
- **Observability billboard** — `GET /admin/ui/` (Diff #8 / [ADR-013](docs/adr/ADR-013-observability-billboard.md)): lineage, audit, savings, and retrieval panels over HTTP JSON (`/admin/lineage`, `/admin/audit`, dashboard, retrieval-logs). Recipe: [`docs/demos/observability-billboard.md`](docs/demos/observability-billboard.md).
- **Audit trail** — Immutable log of all memory operations, queryable via `archivist_audit_trail` or `GET /admin/audit`.
- **Webhooks** — HTTP POST on `memory_store`, `memory_conflict`, `trajectory_logged`. Configure via `WEBHOOK_URL`.

---

## FAQ

<details>
<summary><strong>What models does Archivist work with?</strong></summary>

Any OpenAI-compatible API. We test with GPT-4o-mini, Llama 3, Nemotron, and Ollama local models via LiteLLM. You need a chat completions endpoint and an embeddings endpoint. They can be the same or different providers.
</details>

<details>
<summary><strong>Do I need a GPU?</strong></summary>

No. Archivist itself is CPU-only Python. The LLM and embedding calls go to your configured API endpoint — which could be a cloud API, a local Ollama instance, or anything in between. Cross-encoder reranking (optional) does benefit from a GPU if you self-host the model.
</details>

<details>
<summary><strong>How does RBAC work with multiple agents?</strong></summary>

Define namespaces in `namespaces.yaml` with `readers` and `writers` lists. Each agent has a default namespace matching its `agent_id`. When Agent A calls `archivist_search` with `agent_ids: ["alice", "bob"]`, RBAC checks if the caller has read access to each target's namespace. Partial access is supported — only permitted namespaces are searched.
</details>

<details>
<summary><strong>What happens when the LLM is unavailable?</strong></summary>

Graceful degradation throughout. Vector search, BM25, graph lookup, and caching all work without the LLM. Features that require LLM (refinement, synthesis, tiered summaries, structured compaction, dedup adjudication) are skipped with fallback behavior. The system never hard-fails on LLM unavailability.
</details>

<details>
<summary><strong>How do I scale beyond a single instance?</strong></summary>

Qdrant can be run as a cluster (see Qdrant docs). SQLite is the bottleneck for horizontal scaling — all writes are serialized through a single `asyncio.Lock` and a single connection. This is fine for single-instance deployments with dozens of concurrent agents.

For fleets exceeding ~50 concurrent writers, switch to the **PostgreSQL backend**: set `GRAPH_BACKEND=postgres` and `DATABASE_URL` in `.env`, then restart. Postgres MVCC handles concurrent writers natively via connection pooling — no global write lock. See [`docs/DOCKER.md#postgresql-backend`](docs/DOCKER.md#postgresql-backend-production-grade) for quickstart instructions.
</details>

<details>
<summary><strong>Can I use this without MCP?</strong></summary>

The REST endpoints (`/admin/*`, `/health`, `/metrics`) work with plain HTTP. For the memory tools themselves, MCP is the protocol — but MCP clients exist for Python, TypeScript, Go, and most agent frameworks. If you need a raw REST API, wrapping the MCP tools in a thin HTTP layer is straightforward.
</details>

<details>
<summary><strong>What's the difference between archivist_search and archivist_recall?</strong></summary>

`archivist_search` does semantic similarity over vector embeddings (the 10-stage RLM pipeline). Use it when you have a natural language question. `archivist_recall` does structured graph traversal — give it an entity name and get back its relationships, facts, and connected entities. Use `search` first to discover, then `recall` to drill into specific entities.
</details>

<details>
<summary><strong>How does the hybrid search work?</strong></summary>

Vector search (Qdrant) and keyword search (SQLite FTS5 or Postgres `tsvector` with BM25 scoring) run in parallel. Results are normalized to [0,1] and fused: `0.7 × vector_score + 0.3 × bm25_score` (configurable). This catches both semantically similar content and exact keyword matches that vector search might miss.
</details>

<details>
<summary><strong>What is structured compaction?</strong></summary>

When context gets too large, agents call `archivist_compress` with `format: structured`. The LLM distills the memories into a JSON object with `goal`, `progress`, `decisions`, `next_steps`, and `critical_context`. Supports incremental compaction — pass `previous_summary` to merge old and new context. The originals are archived (still queryable), not deleted.
</details>

<details>
<summary><strong>How do I fork/branch this for my team?</strong></summary>

Fork [NetworkBuild3r/archivist-oss](https://github.com/NetworkBuild3r/archivist-oss) on GitHub. The main branch tracks stable releases with semantic version tags (v1.0.0, v1.1.0, etc.). Branch from the latest tag for your customizations. PRs back to upstream are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).
</details>

---

## Quality assurance & testing

| Suite | Command |
|-------|---------|
| Default unit + integration | `python -m pytest tests/ -q --tb=no` |
| Storage QA (outbox + chaos) | `python -m pytest tests/qa/ -q --tb=no` |
| Lint + format | `ruff check . --fix && ruff format .` |
| Types (CI ratchet) | `python -m mypy src/archivist/ --config-file pyproject.toml` |

Manual MCP and HTTP validation: [`QA_CHECKLIST.md`](QA_CHECKLIST.md). Full guide: [`docs/QA.md`](docs/QA.md).

### Roadmap snapshot

| Milestone | Status |
|-----------|--------|
| Phase 3 + 3.5 — transactional outbox, atomic SQLite + queued Qdrant | Shipped ([`docs/rearchitect_storage_phase3.md`](docs/rearchitect_storage_phase3.md)) |
| **PostgreSQL first-class backend** — all hot paths, backup, tests, Docker | **Shipped (v2.2)** |
| **Answer Finder** — tiered memory, adaptive packing, get_relevant_context, handoff, observability | **Shipped (v2.3)** |
| **Diff #5 Native Multi-Agent Coordination** — `share_*` on ops, tip_ids, conflict→resolver | **Productized (INIT-009 / [ADR-009](docs/adr/ADR-009-native-multi-agent-coordination.md))** |
| **Diff #6 Intelligent Self-Curation** — curator reconsolidate / forget / resolve | **Done (INIT-010 / [ADR-010](docs/adr/ADR-010-intelligent-self-curation.md))** |
| **Diff #4 Memory as a Product** — `archivist_map_*` on ops (+ import) | **Done (INIT-011 / [ADR-011](docs/adr/ADR-011-memory-as-product-mcp.md))** |
| **Diff #7 Checkpoint / time-travel** — ops + branch + thin HITL | **Done scoped (INIT-012 / [ADR-012](docs/adr/ADR-012-checkpoint-time-travel.md))** |
| **Diff #8 Observability billboard** — `/admin/ui/` + HTTP lineage/audit | **Done (INIT-013 / [ADR-013](docs/adr/ADR-013-observability-billboard.md))** |
| Immediate next — maintenance / optional demos | BRAIN-005 program complete (#1–#8) |
| Pydantic config validation + stronger env validation | Planned |

Full phased plan: [`docs/ROADMAP.md`](docs/ROADMAP.md).

---

## Development

**Local install (matches CI):**

```bash
pip install -r requirements.txt -r requirements-test.txt
python -m pytest tests/ -v
```

**Optional Python extras** — not part of the default [`Dockerfile`](Dockerfile); add them only when you need the feature:

| File | Use when |
|------|----------|
| [`requirements-rerank.txt`](requirements-rerank.txt) | Cross-encoder reranking (`RERANKER_ENABLED=true`); pulls `sentence-transformers` / PyTorch |
| [`requirements-benchmark.txt`](requirements-benchmark.txt) | BEIR thin and similar scripts; pulls `beir` and its dependencies |
| [`requirements-test.txt`](requirements-test.txt) | Pytest + asyncio (included in the command above; [`.github/workflows/ci.yml`](.github/workflows/ci.yml) uses the same pair) |

**Pipeline benchmark (optional):** large corpora (`corpus_medium` through `corpus_stress`) are generated or downloaded locally and stay **gitignored**. The **small** fixture and `benchmarks/fixtures/questions.json` are in the repo; run `python -m benchmarks.pipeline.evaluate --help` after configuring `.env` (see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)). For thin LongMemEval + BEIR from the shell script, see [`benchmarks/README.md`](benchmarks/README.md).

Tests are organized by domain with markers:
- **Unit tests** — Run by default, no external services needed
- **Integration tests** — Marked `@pytest.mark.integration`, require Qdrant + LLM

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for conventions.

---

## Credits & Inspiration

Archivist is integration and execution on top of public work from the agent-memory community. We credit every influence — research papers, open-source projects, blog posts, and ideas. For the full lineage (ReMe, zer0dex, OpenViking, Memex(RL), trajectory-memory papers, batch-size heuristics, and more), see **[`docs/INSPIRATION.md`](docs/INSPIRATION.md)**.

---

## Further documentation

| Document | Covers |
|----------|--------|
| [`CHANGELOG.md`](CHANGELOG.md) | Version history, breaking changes, migration notes |
| [`docs/QA.md`](docs/QA.md) | Test matrix, `tests/qa/`, lint/mypy commands, manual checklist pointer |
| [`tests/qa/README.md`](tests/qa/README.md) | QA package scope and pytest commands |
| [`benchmarks/README.md`](benchmarks/README.md) | Thin LongMemEval + BEIR commands (reference benchmarks) |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Pipeline benchmark results, reproduction steps, competitive comparison |
| [`docs/DOCKER.md`](docs/DOCKER.md) | Docker Compose stack, PostgreSQL backend, host vLLM + cloud LLM, volume overrides |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Storage transaction model, module map, diagrams, historical release notes |
| [`docs/rearchitect_storage_phase3.md`](docs/rearchitect_storage_phase3.md) | Phase 3 + 3.5 outbox design reference |
| [`docs/CURSOR_SKILL.md`](docs/CURSOR_SKILL.md) | Full parameter schemas and examples for all 55 MCP tools |
| [`docs/REFERENCE.md`](docs/REFERENCE.md) | Condensed tool reference table |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Phased roadmap and differentiation goals |
| [`docs/adr/ADR-013-observability-billboard.md`](docs/adr/ADR-013-observability-billboard.md) | Diff #8 — `/admin/ui/` billboard + HTTP lineage/audit |
| [`docs/adr/ADR-012-checkpoint-time-travel.md`](docs/adr/ADR-012-checkpoint-time-travel.md) | Diff #7 — checkpoint ops + branch + thin HITL |
| [`docs/adr/ADR-011-memory-as-product-mcp.md`](docs/adr/ADR-011-memory-as-product-mcp.md) | Diff #4 — Memory as a Product MCP |
| [`docs/adr/ADR-010-intelligent-self-curation.md`](docs/adr/ADR-010-intelligent-self-curation.md) | Diff #6 — self-curation product loop |
| [`docs/adr/ADR-009-native-multi-agent-coordination.md`](docs/adr/ADR-009-native-multi-agent-coordination.md) | Diff #5 productize — share on ops, tip/share paths, guardrails |
| [`docs/INSPIRATION.md`](docs/INSPIRATION.md) | Credits, research lineage, ReMe comparison |
| [`docs/REMOTES.md`](docs/REMOTES.md) | Multi-remote Git workflow for internal + public repos |
| [`docs/CRSI_README.md`](docs/CRSI_README.md) | CRSI harness loop & Self-Improvement Memory (SIM) operator guide ([design note](docs/CRSI_DESIGN_NOTE.md)) |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Development conventions and PR guidelines |

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
