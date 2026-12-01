# Archivist benchmark results

> Latest verified benchmark run: **v2.6 / `INIT-035`** — 2026-12-01 (Sealed 500-Q `LongMemEval_S` live MCP + Sealed 60-task `CodeMemBench` heldout)
> Historical pipeline snapshot: **v2.3.0** — 2026-04-25

For **CI-style test commands** (unit suite, `tests/qa/`, black-box conformance, lint, mypy), see [`QA.md`](QA.md).

---

## Sealed 500-Question `LongMemEval_S` Live MCP Benchmark (`INIT-031` → `INIT-035`)

Evaluated end-to-end against live Archivist Streamable HTTP MCP (`archivist_store` → outbox drain → `archivist_get_context` → `archivist_delete`) on the unmodified sealed 500-question `LongMemEval_S` dataset (`data/longmemeval/longmemeval_s_cleaned.json`, `max_tokens=4000`, `--concurrency 4`, `0` ingest LLM calls, `$0.00` cloud spend):

- **Embeddings:** `BAAI/bge-m3` (`1024`-dim, local vLLM)
- **Generator & Judge:** `Qwen/Qwen3.6-35B-A3B` (local OpenAI-compatible vLLM, `$0.00` cloud spend)
- **Context Compression (`INIT-035`):** Median raw haystack `104,705` tokens (`mean=104,560`, `max=106,620`) → **`1,308` median packed tokens** (**`80.0×` compression / `98.8%` token reduction**; down `-66.3%` from `3,881` in `INIT-034`)
- **Two Retrieval Profiles (`COGNITIVE_ASSIST_ENABLED`):**
  - **Low-latency deterministic profile (`COGNITIVE_ASSIST_ENABLED=false`, default):** **`75.6%` (`378/500`)** overall (`76.69%` task-averaged), `R@5 = 0.9620`, `NDCG@5 = 0.9375`, `3,881` median context tokens, retrieval `p50 = 385.0 ms` (`55–70 ms` uncontended standalone).
  - **Opt-in accuracy profile (`INIT-035`, `COGNITIVE_ASSIST_ENABLED=true`):** **`77.2%` (`386/500`)** overall (`79.65%` task-averaged), `R@5 = 0.9729`, `NDCG@5 = 0.9713`, `1,308` median context tokens (`-66.3%`), retrieval `p50 = 2,729.9 ms` under 4-way shared local vLLM contention (code/short queries bypass LLM assist at `< 10 ms` offline).
- **Comparability Caveat:** Evaluated with local `Qwen/Qwen3.6-35B-A3B` judge (`local-openai-compatible`). Published LongMemEval leaderboards use cloud `gpt-4o-2024-08-06`; cross-judge scores are not directly interchangeable without re-judging on the same judge model.

### Five-Release Verified Progression

| Release | Overall Accuracy | Task-Avg | Wilson 95% CI | Recall@5 | Recall@10 | NDCG@5 | Median Ctx Tok | Abstention (`n=30`) | Retrieval p50 | Q 400–500 Churn p50 | Cleanup (`23,867` ops) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `main@6e666c1` (`INIT-031`) | `61.4%` (`307/500`) | `63.30%` | `[57.1%, 65.6%]` | `0.8855` | `0.9284` | `0.8694` | `~3,900` | `90.0%` (`27/30`) | `10,491.5 ms` | `18,437.9 ms` | `23,867 / 23,867` (`0` fails) |
| `main@6161d0c` (`INIT-032`) | `69.0%` (`345/500`) | `71.26%` | `[64.8%, 72.9%]` | `0.9606` | `0.9839` | `0.9368` | `~3,900` | `93.3%` (`28/30`) | `667.7 ms` | `631.5 ms` | `23,867 / 23,867` (`0` fails) |
| `main@38e48b3` (`INIT-033`) | `75.2%` (`376/500`) | `76.80%` | `[71.2%, 78.8%]` | `0.9604` | `0.9814` | `0.9366` | `3,890` | `96.7%` (`29/30`) | `719.0 ms` | `774.5 ms` | `23,867 / 23,867` (`0` fails) |
| `INIT-034` (Deterministic) | `75.6%` (`378/500`) | `76.69%` | `[71.7%, 79.2%]` | `0.9620` | `0.9849` | `0.9375` | `3,881` | `96.7%` (`29/30`) | `385.0 ms` | `404.6 ms` | `23,867 / 23,867` (`0` fails) |
| **`INIT-035` (Current)** | **`77.2%` (`386/500`)** | **`79.65%`** | **`[73.3%, 80.7%]`** | **`0.9729`** | **`0.9849`** | **`0.9713`** | **`1,308`** | **`93.3%` (`28/30`)** | **`2,729.9 ms`** | **`2,862.6 ms`** | **`23,867 / 23,867` (`0` fails)** |

- **Paired McNemar (`INIT-035` vs `INIT-034`):** `+44` wins / `-36` regressions (`+8` net, `+1.6 pts` overall / `+2.96 pts` task-avg, exact two-sided `p = 0.4340`).
- **Paired McNemar (`INIT-035` vs `INIT-032`):** `+41` net (`+8.2 pts`).
- **Retrieval & Token Efficiency (`INIT-035` vs `INIT-034`):** `R@5` `0.9620 → 0.9729` (`+1.09 pts`), `NDCG@5` `0.9375 → 0.9713` (`+3.38 pts`), `NDCG@10` `0.9472 → 0.9713` (`+2.41 pts`), median context tokens `3,881 → 1,308` (`-66.3%`). Post-cleanup cascade-delete check confirmed `0` orphaned rows in `memory_structured_facts` and `memory_structured_facts_meta`.
- **Latency & Trade-off Disclosure (`INIT-035` vs `INIT-034`):** With opt-in `COGNITIVE_ASSIST_ENABLED=true`, retrieval `p50` moved `385.0 ms → 2,729.9 ms` (`p95 = 11,714.1 ms`, Store `p50 = 430.2 ms`, Outbox drain `p50 = 5,660.0 ms`) because complex natural-language queries run a complexity-gated local listwise distractor pruner on the same vLLM instance as the 4 concurrent benchmark workers. Code/engineering queries bypass cognitive assist entirely (`CodeMemBench = 100.0%`, `p50 = 6.62 ms`, `0` LLM calls), and `COGNITIVE_ASSIST_ENABLED` defaults to `false` to preserve sub-400ms concurrent (`55–70 ms` standalone) deterministic retrieval out of the box.
- **Temporal-Reasoning Diagnostic:** Despite `temporal-reasoning` `R@5` improving `0.9349 → 0.9454` and `NDCG@5` jumping `+5.37 pts` (`0.8988 → 0.9525`), end-to-end accuracy slipped `-2.2 pts` (`64.7% → 62.4%`): `15/16` losses had equal or better `R@5` and resulted from the local `Qwen/Qwen3.6-35B-A3B` answerer emitting bare-number date-arithmetic slips on concise context without chain-of-thought.

### Per-Category Breakdown (`INIT-035`, `budget=4000`)

| Category | n | `INIT-031` | `INIT-032` | `INIT-033` | `INIT-034` | **`INIT-035`** | Delta vs `INIT-034` | Wilson 95% CI | R@5 | NDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `single-session-assistant` | 56 | `87.5%` | `98.2%` | `100.0%` | `100.0%` | **`98.2%` (`55/56`)** | `-1.8 pts` | `[90.5%, 99.7%]` | `1.0000` | `0.9934` |
| `single-session-user` | 70 | `97.1%` | `97.1%` | `95.7%` | `95.7%` | **`98.6%` (`69/70`)** | `+2.9 pts` | `[92.3%, 99.8%]` | `1.0000` | `0.9922` |
| `knowledge-update` | 78 | `64.1%` | `82.1%` | `87.2%` | `88.5%` | **`91.0%` (`71/78`)** | `+2.6 pts` | `[82.6%, 95.6%]` | `0.9931` | `0.9893` |
| `multi-session` | 133 | `48.1%` | `50.4%` | `63.2%` | `64.7%` | **`67.7%` (`90/133`)** | `+3.0 pts` | `[59.3%, 75.0%]` | `0.9646` | `0.9713` |
| `temporal-reasoning` | 133 | `49.6%` | `59.4%` | `64.7%` | `64.7%` | **`62.4%` (`83/133`)** | `-2.2 pts` | `[53.9%, 70.2%]` | `0.9454` | `0.9525` |
| `single-session-preference` | 30 | `33.3%` | `40.0%` | `50.0%` | `46.7%` | **`60.0%` (`18/30`)** | **`+13.3 pts`** | `[42.3%, 75.4%]` | `0.9667` | `0.9216` |

### Reproduce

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

---

## CodeMemBench (`SPEC-015` — 60-Task Sealed Heldout, Deterministic Offline)

Re-verified on `INIT-035` (`SqliteRepository` + `UnifiedRetrievalPipeline` offline deterministic mode, `0` LLM calls, `$0.00` spend, median context `122.5` tokens, `p95 = 340.1` tokens):

| Category | Heldout (`n=60`) | SPEC-015 Target | Heldout p50 (ms) | Status |
| --- | ---: | ---: | ---: | --- |
| `superseded_decision` | `100.0%` (`12/12`) | `>= 80%` | `5.11` | PASS |
| `exact_needle` | `100.0%` (`12/12`) | `>= 85%` | `6.97` | PASS |
| `multi_hop_dependency` | `100.0%` (`12/12`) | `>= 80%` | `7.72` | PASS |
| `cite_or_refuse` | `100.0%` (`12/12`) | `>= 80%` | `5.87` | PASS |
| `procedural_tip_transfer` | `100.0%` (`12/12`) | `>= 80%` | `7.18` | PASS |
| **Overall** | **`100.0%` (`60/60`)** | **`p50 < 200ms`** | **`6.62` (`p95 10.85`)** | **PASS** |

Reproduce:

```bash
python -m benchmarks.codemembench.runner --split heldout
```

---

## Archivist 2.0 — Pipeline evaluation (Phase 5, semantic chunking)

**Run:** `scale=small`, **2 variants** (`clean_reranker`, `vector_plus_synth`), **108 queries** each.
**Artifacts:** Full JSON is written locally to `.benchmarks/phase5_semantic_chunking.json` when you reproduce the run (directory is gitignored; summary tables below are canonical for the release).

**Session log (excerpt):**

```text
vector_plus_synth: 100%|…| 108/108 [11:11<00:00,  6.22s/q, mrr=0.741, recall=0.578]
R@1=0.3451  R@5=0.5778  R@10=0.6819  NDCG@5=0.7407  p50=7577ms  tok/q=1176  wall=671.8s
Session complete: scale=small  2 variants  2212.9s total
```

### Overall by variant

| Variant | R@1 | R@5 | R@10 | NDCG@5 | NDCG@10 | p50 (ms) | p95 (ms) | Tok/Q | Synth Hits | Pool | Wall (s) |
|---------|-----|-----|------|--------|---------|----------|----------|-------|------------|------|----------|
| clean_reranker | 0.4389 | 0.6208 | 0.7185 | 0.8580 | 0.8591 | 112 | 11091 | 1207 | 1689 (108q) | 80 | 190.9 |
| vector_plus_synth | 0.3451 | 0.5778 | 0.6819 | 0.7407 | 0.7321 | 7577 | 11052 | 1176 | 3078 (108q) | 0 | 671.8 |

### Per-query-type slices (memory / time / haystack)

| Variant | temporal (R@5 / NDCG@5) | needle (R@5 / NDCG@5) | multi_hop (R@5 / NDCG@5) | single_hop (R@5 / NDCG@5) |
|---------|-------------------------|----------------------|--------------------------|---------------------------|
| small/clean_reranker | 0.6333 / 0.9342 (n=4) | — | 0.5273 / 0.8845 (n=11) | 0.6353 / 0.8346 (n=52) |
| small/vector_plus_synth | 0.7333 / 0.8868 (n=4) | — | 0.4727 / 0.6653 (n=11) | 0.6096 / 0.7774 (n=52) |

**Notes:**

- **clean_reranker** — Cross-encoder reranking after coarse retrieval; strong NDCG and low p50 latency on this slice.
- **vector_plus_synth** — Index-time synthetic question embeddings (`vector_plus_synth`); higher synthetic-hit counts and different latency profile (see p50). Compare variants using the same corpus and `questions.json` only.

---

## Historical snapshot (v1.5 era)

> Generated: 2026-03-25
> Version: v1.5.0
> Stack: Qdrant + vLLM `BAAI/bge-base-en-v1.5` (768-dim) + xAI Grok (LLM)

## Overview

This report contains benchmark results across two tiers:

1. **Pipeline Ablation** — Retrieval quality measured across 7 pipeline configurations
2. **Micro-benchmarks** — Component-level performance (ops/sec, latency)

---

## Tier 1: Pipeline Ablation

Tested against a live Archivist stack with 100 queries across 6 query types against a 50-document, 155-chunk agent memory corpus. Each variant adds one more pipeline stage to show cumulative effect.

### Overall Results

| Pipeline Configuration | Recall@5 | Recall@10 | MRR | p50 Latency | p95 Latency | Tokens/Query |
|------------------------|----------|-----------|-----|-------------|-------------|--------------|
| Vector search only | 89.2% | 89.2% | 0.7352 | 794 ms | 943 ms | 4,462 |
| + BM25 keyword fusion | 89.2% | 89.2% | 0.7352 | 727 ms | 886 ms | 4,462 |
| + Knowledge graph augmentation | 89.2% | 89.2% | 0.7352 | 747 ms | 815 ms | 4,462 |
| + Temporal decay (365d halflife) | 87.7% | 87.7% | 0.7033 | 779 ms | 967 ms | 4,631 |
| + Hotness scoring | 87.7% | 87.7% | 0.7033 | 730 ms | 907 ms | 4,631 |
| + Reranking | 87.7% | 87.7% | 0.7033 | 766 ms | 908 ms | 4,631 |
| **Full pipeline** | **87.7%** | **87.7%** | **0.7033** | **823 ms** | **1,049 ms** | **4,631** |

### By Query Type (Full Pipeline)

| Query Type | Count | Recall | MRR | p50 Latency | What it tests |
|------------|-------|--------|-----|-------------|---------------|
| Single-hop | 50 | 99.0% | 0.785 | 805 ms | Direct factual lookup |
| Multi-hop | 10 | 57.5% | 0.716 | 811 ms | Cross-document reasoning |
| Temporal | 5 | 100.0% | 0.867 | 871 ms | Time-aware retrieval |
| Adversarial | 5 | 40.0% | 0.200 | 963 ms | Ambiguous/confusing queries |
| Agent-scoped | 5 | 83.3% | 0.667 | 987 ms | RBAC-filtered retrieval |
| Broad | 25 | 85.0% | 0.611 | 770 ms | Open-ended exploration |

### Key Observations

- **99% single-hop recall**: Archivist reliably finds direct factual answers across the corpus.
- **100% temporal recall**: Time-aware queries are handled perfectly, a key differentiator over plain vector search.
- **BM25 reduces latency**: Adding keyword fusion improves p50 from 794ms to 727ms (8.4% improvement) with no recall loss, because exact keyword matches resolve faster.
- **Temporal decay correctly penalizes stale data**: The 1.5% recall drop from temporal decay is expected -- the benchmark corpus is ~12 months old. With current-date memories, temporal decay *improves* effective recall by prioritizing fresh context.
- **Adversarial queries remain challenging**: 40% recall on deliberately ambiguous queries is an area for improvement, likely addressable with better LLM refinement.

### How to run

```bash
# Configure .env with Qdrant, embedding, and LLM endpoints (see “Remote stack” below).
# Module form (recommended):
python -m benchmarks.pipeline.evaluate --no-refine --output .benchmarks/pipeline.json

# With LLM refinement (slower, higher quality):
python -m benchmarks.pipeline.evaluate --output .benchmarks/pipeline.json

# Skip indexing if corpus already loaded:
python -m benchmarks.pipeline.evaluate --no-refine --skip-index --output .benchmarks/pipeline.json
```

**Progress and partial results:** With `--output`, the harness writes an atomic checkpoint beside the JSON (e.g. `.benchmarks/full_medium.run_state.json`) after each query. By default a **tqdm** progress bar on stderr updates each query (rolling R/MRR in the postfix). Use `--no-progress-bar` to fall back to milestone `PROGRESS` log lines every `--progress-pct` (default 10). Use `--checkpoint /path/state.json` explicitly, or `--no-checkpoint` to disable the file. HTTP client request spam is suppressed (`httpx` / `httpcore` at WARNING).

### Dual-track corpus (small / medium / large)

Regenerate questions (adds `needle`, `contradiction`, `tags`, `scales` fields):

```bash
python benchmarks/fixtures/generate_corpus.py --questions-only
```

Generate scaled corpora under `benchmarks/fixtures/corpus_<preset>/` (gitignored by default):

```bash
python benchmarks/fixtures/generate_corpus.py --preset small --corpus-only
python benchmarks/fixtures/generate_corpus.py --preset medium --corpus-only
python benchmarks/fixtures/generate_corpus.py --preset large --corpus-only
```

Run the harness against one preset (re-indexes Qdrant from that tree):

```bash
python -m benchmarks.pipeline.evaluate --memory-scale small --no-refine --output .benchmarks/small.json
```

Optional: after indexing, run one-shot LLM graph extraction over all agent markdown (`curator.extract_all_agent_memories`) so SQLite/KG is populated — **significant LLM cost**:

```bash
python -m benchmarks.pipeline.evaluate --memory-scale medium --run-curator --no-refine --output .benchmarks/medium.json
```

Scale sweep (same variants across all three presets; skips missing `corpus_*` dirs):

```bash
python -m benchmarks.pipeline.evaluate --scale-sweep --variants vector_only,full_pipeline --no-refine --output .benchmarks/sweep.json
```

JSON output includes `benchmark_meta.hypotheses` (H1–H3) for pre-registered claims; sweep runs add `by_scale` with per-preset summaries and traces.

### Remote stack (e.g. Docker on another host)

Point `.env` at the machine running Qdrant and embedding/LLM services, for example:

```bash
QDRANT_URL=http://192.168.11.142:6333
EMBED_URL=http://192.168.11.142:8000
LLM_URL=http://192.168.11.142:7878
```

Run the evaluate module from a checkout of this repo with that `.env`; `MEMORY_ROOT` is overridden per run to the chosen corpus directory.

### Limitations (what we prove vs. not)

- **Legacy row** in the table above reflects one corpus size and query mix; dual-track runs are required to compare small vs large memory honestly.
- **Needle** and **contradiction** slices depend on the generated markdown matching `questions.json` (regenerate both after changing `NEEDLE_SECRET` / contradiction facts in `generate_corpus.py`).
- **Curator** metrics are not automatic: without `--run-curator`, graph-augmented stages may see an empty KG (hypothesis H3).

---

## Tier 2: Micro-Benchmarks

Isolated component performance measured with `pytest-benchmark` on Python 3.14, Windows, no GPU. No external services required.

### Hot Cache (LRU/TTL)

| Operation | Mean | Min | Rounds |
|-----------|------|-----|--------|
| Cache hit | 0.001 ms | 0.001 ms | 129,871 |
| Cache miss | 0.001 ms | 0.001 ms | 38,023 |
| Cache put | 0.002 ms | 0.001 ms | 19,961 |
| LRU eviction | 0.002 ms | 0.001 ms | 169,492 |
| Invalidate namespace (100 agents x 50 entries) | 0.142 ms | 0.107 ms | 1,999 |

### Hybrid Search (BM25 + Vector Fusion)

| Operation | Mean | Min | Rounds |
|-----------|------|-----|--------|
| Vector-only merge | 0.000 ms | 0.000 ms | 196,080 |
| BM25-only merge | 0.004 ms | 0.003 ms | 116,280 |
| Fusion (10 results) | 0.011 ms | 0.008 ms | 34,723 |
| Fusion (50 results) | 0.055 ms | 0.037 ms | 13,423 |
| Fusion (200 results) | 0.233 ms | 0.152 ms | 3,746 |
| Fusion with overlap | 0.044 ms | 0.030 ms | 19,456 |

### FTS5 (BM25 Keyword Search)

| Operation | Mean | Min | Rounds |
|-----------|------|-----|--------|
| Search (100 docs) | 3.350 ms | 2.169 ms | 375 |
| Search (1,000 docs) | 3.841 ms | 2.752 ms | 313 |
| Search (5,000 docs) | 6.511 ms | 5.410 ms | 152 |
| Search (no namespace filter) | 3.920 ms | 2.793 ms | 230 |
| Upsert chunk | 7.251 ms | 5.568 ms | 138 |

### Knowledge Graph (SQLite)

| Operation | Mean | Min | Rounds |
|-----------|------|-----|--------|
| Upsert entity (new) | 6.809 ms | 5.202 ms | 136 |
| Upsert entity (existing) | 5.950 ms | 4.777 ms | 138 |
| Add relationship | 6.523 ms | 5.119 ms | 163 |
| Add fact | 7.229 ms | 5.226 ms | 137 |
| Search entities | 2.445 ms | 1.939 ms | 381 |

### Chunking & Tokenization

| Operation | Mean | Min | Rounds |
|-----------|------|-----|--------|
| Flat chunking (8 KB) | 0.010 ms | 0.008 ms | 14,578 |
| Flat chunking (40 KB) | 0.071 ms | 0.050 ms | 5,932 |
| Flat chunking (200 KB) | 0.338 ms | 0.266 ms | 1,964 |
| Hierarchical chunking (8 KB) | 0.043 ms | 0.035 ms | 7,605 |
| Hierarchical chunking (40 KB) | 0.236 ms | 0.189 ms | 3,322 |
| Hierarchical chunking (200 KB) | 1.342 ms | 1.022 ms | 855 |
| Token count (short) | 0.000 ms | 0.000 ms | 1,289 |
| Token count (medium) | 0.000 ms | 0.000 ms | 107,527 |
| Token count (large) | 0.000 ms | 0.000 ms | 74,627 |
| Message token count | 0.001 ms | 0.000 ms | 147,059 |

### Hotness Scoring, Temporal Decay & Metrics

| Operation | Mean | Min | Rounds |
|-----------|------|-----|--------|
| Hotness (single) | 0.000 ms | 0.000 ms | 120,483 |
| Hotness batch (100) | 0.029 ms | 0.021 ms | 27,701 |
| Hotness batch (1,000) | 0.277 ms | 0.210 ms | 4,004 |
| Hotness batch (10,000) | 2.609 ms | 2.148 ms | 444 |
| Apply hotness to results | 2.583 ms | 1.936 ms | 363 |
| Temporal decay (20 results) | 0.071 ms | 0.061 ms | 477 |
| Temporal decay (100 results) | 0.408 ms | 0.305 ms | 2,000 |
| Temporal decay (500 results) | 2.502 ms | 1.603 ms | 503 |
| Metrics render (100 series) | 0.050 ms | 0.040 ms | 13,459 |
| Metrics render (1,000 series) | 0.335 ms | 0.283 ms | 3,060 |
| Metrics render (10,000 series) | 3.204 ms | 2.701 ms | 332 |
| Metrics inc throughput | 0.000 ms | 0.000 ms | 200,000 |
| Metrics observe throughput | 0.001 ms | 0.000 ms | 181,818 |

### How to run

```bash
pip install pytest-benchmark
python -m pytest benchmarks/micro/ --benchmark-json=.benchmarks/micro.json -v
```

---

## Token Efficiency (v2.3 Answer Finder)

Measures how much token waste the Answer Finder eliminates versus naive full-L2 retrieval.

### Running the benchmark

```bash
# Default: all 49 queries, 8 000-token budget, 3 policies
PYTHONPATH=src python -m benchmarks.token_efficiency \
  --output .benchmarks/token_efficiency_$(date +%Y%m%d).json

# Quick smoke run (10 queries)
PYTHONPATH=src python -m benchmarks.token_efficiency --queries 10 --verbose
```

Output is a JSON file under `.benchmarks/` (gitignored) plus a printed comparison table:

```text
Policy        Queries  Avg Savings%  Min%   Max%   Avg Tokens  Avg Naive   Avg ms
adaptive         49       63.4       41.2   79.8      2 847      7 781       412
l0_first         49       71.2       55.0   82.3      2 236      7 781       398
l2_first         49       42.1       18.7   67.5      4 500      7 781       455
```

Target: `adaptive` policy achieves ≥60% savings on average. Run after schema or pipeline changes to detect regressions.

### How savings are calculated

`savings_pct = 1 - (tokens_returned / tokens_naive)` where `tokens_naive` is the token count if the full L2 result set (no budget cap) were returned verbatim.

---

## Feature Overview

| Feature | Archivist |
|---------|-----------|
| Hybrid search (vector + BM25) | Yes (0.7/0.3 fusion) |
| Temporal knowledge graph | Yes (SQLite + FTS5 / Postgres GIN) |
| Active curation (background) | Yes (LLM dedup, tip consolidation) |
| Multi-agent RBAC | Yes (namespace ACLs) |
| Cross-encoder reranking | Yes (BAAI/bge-reranker-v2-m3) |
| Hotness scoring | Yes (freq × recency × importance) |
| Conflict detection | Yes (vector + LLM adjudication) |
| Hierarchical tiered memory | Yes (L0/L1/L2/ephemeral, v2.3) |
| Token-budgeted context packing | Yes (adaptive/l0_first/l2_first, v2.3) |
| Multi-agent handoff protocol | Yes (HandoffPacket, v2.3) |
| Token savings observability | Yes (retrieval_logs + dashboard, v2.3) |
| Self-hosted / Apache 2.0 | Yes |

---

## Visual Dashboard

Open [`docs/benchmark-dashboard.html`](benchmark-dashboard.html) in a browser for an interactive visual dashboard with:

- Pipeline ablation bar chart (recall by stage)
- Recall and MRR by query type
- Latency vs quality tradeoff scatter plot
- Full results table

---

## Reproducing Results

```bash
# Prerequisites
docker compose up -d qdrant
pip install pytest-benchmark

# Configure .env with your Qdrant, embedding, and LLM endpoints
cp .env.example .env
# Edit .env with your endpoints

# Micro-benchmarks (no external services needed)
python -m pytest benchmarks/micro/ --benchmark-json=.benchmarks/micro.json -v

# Pipeline ablation (requires Qdrant + embedding API)
python benchmarks/pipeline/evaluate.py --no-refine --output .benchmarks/pipeline.json

# Generate visual dashboard
# Open docs/benchmark-dashboard.html in a browser
```
