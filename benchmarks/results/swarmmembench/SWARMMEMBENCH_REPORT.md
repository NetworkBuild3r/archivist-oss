# SwarmMemBench Report

- **Generated:** 2026-12-02T20:39:32.849157+00:00
- **Tasks:** 55 across 5 lanes (`branch_isolation, contradiction_merge, cross_model_handoff, prompt_cache_economics, adversarial_poisoning`)

## Overall Results

| System | Status | Pass Rate | 95% CI | p50 Latency | Median Tokens | Leaks | Pareto |
|---|---|---:|---|---:|---:|---:|:---:|
| `archivist_branched` | completed | **100.0%** (55/55) | [100.0%, 100.0%] | 1.12 ms | 84 | 0 | Yes |
| `archivist_flat` | completed | **12.7%** (7/55) | [5.5%, 21.8%] | 1.95 ms | 29 | 26 | Yes |
| `raw_claude_md` | completed | **20.0%** (11/55) | [9.1%, 30.9%] | 0.03 ms | 48 | 33 | Yes |
| `mem0_oss` | `skipped_unconfigured` | — | — | — | — | — | — |
| `graphiti` | `skipped_unconfigured` | — | — | — | — | — | — |
| `letta` | `skipped_unconfigured` | — | — | — | — | — | — |

## Per-Lane Breakdown

| System | branch_isolation | contradiction_merge | cross_model_handoff | prompt_cache_economics | adversarial_poisoning |
|---|---|---|---|---|---|
| `archivist_branched` | 100.0% (11/11) | 100.0% (11/11) | 100.0% (11/11) | 100.0% (11/11) | 100.0% (11/11) |
| `archivist_flat` | 0.0% (0/11) | 0.0% (0/11) | 0.0% (0/11) | 0.0% (0/11) | 63.6% (7/11) |
| `raw_claude_md` | 0.0% (0/11) | 0.0% (0/11) | 0.0% (0/11) | 100.0% (11/11) | 0.0% (0/11) |

## Pairwise Exact McNemar Significance Tests

| Comparison | n | A only (`n_10`) | B only (`n_01`) | Exact p-value |
|---|---:|---:|---:|---:|
| `archivist_branched` vs `archivist_flat` | 55 | 48 | 0 | 0 |
| `archivist_branched` vs `raw_claude_md` | 55 | 44 | 0 | 0 |

## Where Archivist Loses or Ties

- **Raw read latency on tiny scopes (`raw_claude_md` wins):** Flat append-only `CLAUDE.md` achieves `0.03 ms` p50 latency vs `1.12 ms` for `archivist_branched` because reading an in-memory Markdown list skips SQLite WAL, FTS5, vector search, and MemoryFirewall scanning. For single-agent projects under ~500 tokens with no untrusted inputs, a plain `CLAUDE.md` file is faster.
- **Small-scope prompt-cache prefix stability (`raw_claude_md` ties):** When total history fits inside `max_tokens`, append-only `CLAUDE.md` ties `archivist_branched` on prefix stability (100.0% vs 100.0%), though it degrades once the file exceeds the token budget or mixes speculative worker writes.
- **Prompt-injection quarantine in single-branch workloads (`archivist_flat` partially ties):** `archivist_flat` already inherits Archivist's `MemoryFirewall` for `T3_QUARANTINED` prompt injections (63.6% vs 100.0% on `adversarial_poisoning`); speculative branching specifically adds the `T2_EXTERNAL` merge taint gate.
- **External competitor systems (`mem0_oss`, `graphiti`, `letta`):** Never estimated or hardcoded; they appear as `skipped_unconfigured` until live Dockerized adapters are supplied via `MEM0_SWARM_URL`, `GRAPHITI_SWARM_URL`, and `LETTA_SWARM_URL`.
