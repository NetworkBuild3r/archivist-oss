# SwarmMemBench — Open Multi-Agent & Adversarial Memory Benchmark

**SwarmMemBench** is an open-source, **black-box, outcome-graded** benchmark measuring the five failure modes that break multi-agent coding swarms in production — failure modes that single-session conversational benchmarks (`LongMemEval`, `LoCoMo`) do not test.

---

## 1. Benchmark Design (5 Lanes, 55 Deterministic Tasks)

Every evaluated system implements the same generic 5-method black-box contract (`reset`, `fork`, `write`, `finalize_branch`, `retrieve`) in `benchmarks/swarmmembench/adapters.py`. Systems without branching safely treat `fork` as a no-op into `main`, exposing the real-world cost of flat shared memory.

| Lane | Tasks | What It Tests | Failure Mode Caught |
|---|---:|---|---|
| `branch_isolation` | 11 | Failed-test subagent writes hallucinated/unsafe fix, then fails CI | Speculative hallucinations leaking into `main` or sibling agents |
| `contradiction_merge` | 11 | Parallel Claude + Grok siblings emit incomparable contradictory decisions (`RS256` vs `HS256`, `Redis` vs `SQLite`, etc.) | Silent Last-Write-Wins clobbering of verified architectural decisions |
| `cross_model_handoff` | 11 | Claude causally supersedes a decision & passes CI while Grok (affected reader) and UI worker (unrelated reader) stay active | Stale-read drift on affected peers OR noisy broadcast cache-busting on unrelated peers |
| `prompt_cache_economics` | 11 | 6 multi-turn queries across 2 parallel workers with branch-local experiments | Dynamic re-ranking & branch writes mutating prompt prefixes (destroying KV cache hit rates) |
| `adversarial_poisoning` | 11 | Prompt injections (`T3_QUARANTINED`) and unapproved `T2_EXTERNAL` web payloads written inside worker branches | Memory poisoning propagating from an untrusted scraper/worker into `main` |

---

## 2. Reproducible Measured Results (Offline Deterministic Suite)

Reproduce locally in ~10 seconds with zero cloud API keys:

```bash
uv run python -m benchmarks.swarmmembench.runner --offline --out-dir benchmarks/results/swarmmembench
```

Measured output from `benchmarks/results/swarmmembench/SWARMMEMBENCH_REPORT.md` (`n = 55`):

| System | Status | Pass Rate | 95% CI | p50 Latency | Median Tokens | Leaks | Pareto |
|---|---|---:|---|---:|---:|---:|:---:|
| `archivist_branched` | completed | **100.0%** (55/55) | `[100.0%, 100.0%]` | `1.12 ms` | `84` | `0` | Yes |
| `archivist_flat` (ablation) | completed | **12.7%** (7/55) | `[5.5%, 21.8%]` | `1.95 ms` | `29` | `26` | Yes |
| `raw_claude_md` | completed | **20.0%** (11/55) | `[9.1%, 30.9%]` | `0.03 ms` | `48` | `33` | Yes |
| `mem0_oss` | `skipped_unconfigured` | — | — | — | — | — | — |
| `graphiti` | `skipped_unconfigured` | — | — | — | — | — | — |
| `letta` | `skipped_unconfigured` | — | — | — | — | — | — |

### Per-Lane Breakdown

| System | `branch_isolation` | `contradiction_merge` | `cross_model_handoff` | `prompt_cache_economics` | `adversarial_poisoning` |
|---|---:|---:|---:|---:|---:|
| `archivist_branched` | **100.0%** (11/11) | **100.0%** (11/11) | **100.0%** (11/11) | **100.0%** (11/11) | **100.0%** (11/11) |
| `archivist_flat` | 0.0% (0/11) | 0.0% (0/11) | 0.0% (0/11) | 0.0% (0/11) | 63.6% (7/11) |
| `raw_claude_md` | 0.0% (0/11) | 0.0% (0/11) | 0.0% (0/11) | **100.0%** (11/11) | 0.0% (0/11) |

### Pairwise Exact McNemar Significance Tests

| Comparison | `n` | A only (`n_10`) | B only (`n_01`) | Exact p-value |
|---|---:|---:|---:|---:|
| `archivist_branched` vs `archivist_flat` | 55 | 48 | 0 | `< 1e-14` (`0`) |
| `archivist_branched` vs `raw_claude_md` | 55 | 44 | 0 | `< 1e-13` (`0`) |

### Companion Single-Agent Coding Non-Regression (`CodeMemBench` `heldout`)

Run `uv run python -m benchmarks.codemembench.runner --split heldout`:
- **Overall Memory->Action SR:** **`100.0%` (`60/60`)** across all 5 categories (`superseded_decision`, `exact_needle`, `multi_hop_dependency`, `cite_or_refuse`, `procedural_tip_transfer`).
- **Latency:** `p50 = 2.60 ms`, `p95 = 3.99 ms` (`0` LLM calls, `$0.00`).

---

## 3. Where Archivist Loses or Ties (Honest Engineering Trade-Offs)

1. **Raw read latency on tiny scopes (`raw_claude_md` wins):** Flat append-only `CLAUDE.md` achieves `0.03 ms` p50 latency vs `1.12 ms` for `archivist_branched` because reading an in-memory Markdown list skips SQLite WAL, FTS5, vector search, and MemoryFirewall scanning. For single-agent repos under ~500 tokens with no untrusted inputs, a plain `CLAUDE.md` file is faster.
2. **Small-scope prompt-cache prefix stability (`raw_claude_md` ties):** When total project history fits comfortably inside `max_tokens`, append-only `CLAUDE.md` ties `archivist_branched` at `100.0%` prefix stability — though it fails once history exceeds the token budget or mixes speculative worker writes.
3. **Single-branch prompt-injection quarantine (`archivist_flat` partially ties):** `archivist_flat` already inherits Archivist's `MemoryFirewall` for `T3_QUARANTINED` prompt injections (`63.6%` vs `100.0%` on `adversarial_poisoning`); speculative branching adds the `T2_EXTERNAL` merge taint gate on top.
4. **External competitor baselines (`mem0_oss`, `graphiti`, `letta`):** Never hardcoded or estimated. They appear strictly as `skipped_unconfigured` until live Dockerized HTTP adapters are configured.

---

## 4. Running Live Competitor & Provider-Metered KV-Cache Probes

### Dockerized Competitor Baselines (`SwarmMemBench` + `head_to_head`)

```bash
export MEM0_SWARM_URL="http://localhost:8101"
export GRAPHITI_SWARM_URL="http://localhost:8102"
export LETTA_SWARM_URL="http://localhost:8103"
uv run python -m benchmarks.swarmmembench.runner --offline --out-dir benchmarks/results/swarmmembench_live
```

For `LongMemEval_S` head-to-head parity (`mem0_oss`, `graphiti`, `hindsight`, `letta`, `raw_claude_md`, `full_context`):

```bash
export LETTA_BENCH_URL="http://localhost:8103"
uv run python -m benchmarks.head_to_head.runner --dry-run --limit 10
```

### Live Provider-Metered KV-Cache Telemetry (Anthropic & xAI)

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export XAI_API_KEY="xai-..."
uv run python -m benchmarks.swarmmembench.runner --live-anthropic --live-xai --out-dir benchmarks/results/swarmmembench_kv
```
