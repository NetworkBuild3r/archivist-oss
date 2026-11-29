# ADR-016: Compact, Broad-Capability MCP Tool Surface

- **Status:** Accepted
- **Date:** 2026-11-29
- **Initiative:** `INIT-029/SPEC-001` (stacked on `INIT-028` / `ADR-015`)

---

## Context

Empirical usage across Coding IDEs and multi-agent fleets surfaced a recurring reliability failure mode: **too many MCP tools cause LLM agents to make more selection and argument mistakes**.

Measurement of Archivist's tool profiles prior to this ADR (using `tiktoken` `o200k_base` over serialized `list_tools()` JSON):

| Profile | Tools | Schema Tokens (`o200k`) | Primary Failure Modes |
| --- | ---: | ---: | --- |
| `coding` (v3 local default) | 5 | 598 | Lean, but splits retrieval across overlapping `memory_context` vs `memory_search` and lacks fleet/namespace/workflow capabilities. |
| `core` (prod HTTP default) | 8 | 3,264 | 5.5× heavier than `coding`; 3 overlapping read verbs (`get_context`, `search`, `index`) + 3 read-only status/docs tools. |
| `ops` / `full` | 60 | 13,248 | Severe sprawl: 8 `checkpoint_*`, 6 `map_*`, 6 trajectory, 5 `share_*`, 9 search/recall/timeline/brief, 6 write/pin/merge, 11 admin/cache/handoff, plus duplicate `memory_*` tools. |
| `INIT-028` Head Agent (`+delegation`) | +5 | +785 | Doubles `coding` from 5 → 10 tools (`1,383` tokens) and pushes `core` to 13 tools (`4,049` tokens) because every delegation verb was a separate tool. |

## Decision

Adopt a **"Small Tool Count, Broad Capability"** MCP architecture centered on **4–6 orthogonal cognitive verbs**, discriminated `mode`/`action`/`view`/`kind` parameters with sensible defaults, isolated destructive/privileged verbs, and zero-token MCP Resources for read-only metadata.

### 1. Canonical Consolidated Tool Taxonomy

| # | Tool Name | Cognitive Verb | Broad Capabilities (default in **bold**) | Profiles |
| --- | --- | --- | --- | --- |
| 1 | `memory_recall` | Read & retrieve | `mode`: **`context`** (packed hybrid retrieval + Answer Finder), `search` (ranked hits + IDs/URIs), `timeline`, `entity`, `contradictions`, `wake_up`, `deref` | `fleet` *(and `memory_context`/`memory_search` kept in `coding` for backward compat or unified via `fleet`)* |
| 2 | `memory_save` | Write & curate | `action`: **`save`** (firewall-checked write), `pin`, `unpin`, `merge`, `compress` | `coding`, `fleet` |
| 3 | `memory_forget` | Suppress / delete *(isolated destructive verb)* | `mode`: **`suppress`** (reversible) or `delete` (hard delete) | `coding`, `fleet` |
| 4 | `memory_inspect` | Read-only introspection & docs | `view`: **`index`**, `memory`, `namespaces`, `health`, `savings`, `audit`, `quarantine`, `docs` | `coding`, `fleet` |
| 5 | `memory_workflow` | Multi-agent handoff, sharing, checkpoints, maps & trajectories | `kind`: `handoff`, `share`, `checkpoint`, `map`, `trajectory` + `action` | `fleet` only |
| 6 | `archivist_access` | Zero-trust agent enrollment & namespace delegation *(role-gated)* | `action`: `enroll`, `revoke_agent`, `grant`, `revoke_grant`, `inspect` | Dynamically added **only** for verified `owner` / `head_agent` |

### 2. Zero-Token MCP Resources (`archivist://`)

Passive read-only lookups remain available at **0 schema tokens** via MCP Resources:
- `archivist://health`
- `archivist://namespaces` *(added in `INIT-029/SPEC-002`)*
- `archivist://stats/savings`
- `archivist://docs/{topic}`
- `archivist://index/{scope}`
- `archivist://{scope}/memory/{id}`

### 3. Complete Mapping of Legacy 65 Tools → Consolidated Surface

| Legacy Tool Family (count) | Consolidated Destination |
| --- | --- |
| `memory_context`, `memory_search`, `archivist_get_context`, `archivist_search`, `archivist_recall`, `archivist_timeline`, `archivist_insights`, `archivist_deref`, `archivist_contradictions`, `archivist_entity_brief`, `archivist_wake_up` (**11**) | `memory_recall(mode=...)` |
| `memory_save`, `archivist_store`, `archivist_pin`, `archivist_unpin`, `archivist_merge`, `archivist_compress` (**6**) | `memory_save(action=...)` |
| `memory_forget`, `archivist_delete` (**2**) | `memory_forget(mode=...)` |
| `memory_inspect`, `archivist_index`, `archivist_namespaces`, `archivist_health_dashboard`, `archivist_savings_dashboard`, `archivist_memory_lineage`, `archivist_audit_trail`, `archivist_retrieval_logs`, `archivist_resolve_uri`, `archivist_batch_heuristic`, `archivist_get_reference_docs`, `archivist_cache_stats` (**12**) | `memory_inspect(view=...)` + `archivist://` Resources |
| `archivist_handoff`, `archivist_receive_handoff` (**2**) | `memory_workflow(kind="handoff", action=...)` |
| `archivist_share_{propose,accept,reject,attach_conflict,get}` (**5**) | `memory_workflow(kind="share", action=...)` |
| `archivist_checkpoint_{save,list,get,resume,replay,branch,interrupt,approve}` (**8**) | `memory_workflow(kind="checkpoint", action=...)` |
| `archivist_map_{list,get,snapshot,fork,export,import}` (**6**) | `memory_workflow(kind="map", action=...)` |
| `archivist_{log_trajectory,annotate,rate,tips,session_end,context_check}` (**6**) | `memory_workflow(kind="trajectory", action=...)` |
| `archivist_agent_{enroll,revoke}`, `archivist_namespace_{grant,revoke}`, `archivist_access_inspect` (**5**) | `archivist_access(action=...)` (role-gated to `owner` / `head_agent`) |
| `archivist_backup`, `archivist_cache_invalidate` (**2**) | Admin HTTP REST (`/admin/backup`, `/admin/invalidate`) or opt-in `ops`/`full` |

### 4. Schema Design Rules & Hard CI Budgets

1. **Flat schemas, concise descriptions:** Tool descriptions ≤ 120 chars; parameter descriptions ≤ 80 chars; no redundant prose or multi-paragraph instructions in `inputSchema` (put deep reference docs in `memory_inspect(view="docs")` and `archivist://docs/{topic}`).
2. **Sensible defaults:** 90% of calls need only 1–2 required parameters (`query` for `memory_recall`, `content` for `memory_save`, `memory_id` for `memory_forget`).
3. **Self-correcting invalid-action errors:** Every discriminated parameter (`mode`, `action`, `view`, `kind`) returns the exact valid enum list when a caller passes an unsupported value.
4. **Hard CI schema-token budgets (`cl100k_base` & `o200k_base`):**
   - `coding`: `<= 5` tools, **`< 900` tokens** (preserves existing v3 coding contract)
   - `fleet` (worker/service): **`5` tools**, **`< 1,200` tokens**
   - `fleet` + `head_agent`/`owner`: **`6` tools**, **`< 1,500` tokens**
5. **Backwards compatibility:**
   - `ARCHIVIST_TOOL_PROFILE=coding` retains its exact 5-tool v3 coding contract (`memory_context`, `memory_save`, `memory_search`, `memory_forget`, `memory_inspect`) so existing local IDE tests and users experience zero disruption.
   - `ARCHIVIST_TOOL_PROFILE=fleet` is the new compact, broad-capability production/multi-agent profile (`memory_recall`, `memory_save`, `memory_forget`, `memory_inspect`, `memory_workflow`, plus role-gated `archivist_access`).
   - `ARCHIVIST_TOOL_PROFILE=core|legacy|ops|full` remain opt-in for existing integrations until migrated.

## Consequences

- **Positive:** Cuts production multi-agent tool count from 60–65 (`ops`) or 8–13 (`core`) down to **5–6 unmistakable tools** and schema tokens by **~90%** (`13,248 → ~1,100`), eliminating overlapping-verb confusion while preserving 100% of capabilities.
- **Positive:** Collapsing `INIT-028`'s 5 delegation tools into `archivist_access` cuts Head-Agent schema overhead by ~70% while keeping identical server-side role/containment enforcement.
- **Tradeoff:** Callers using `fleet` pass a `mode`/`action`/`kind` argument instead of distinct top-level tool names; mitigated by clear enums, sensible defaults, and self-correcting error payloads.
