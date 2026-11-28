# Head-to-Head Reproducible Baselines (`SPEC-016`)

This directory provides the reproducible head-to-head harness comparing Archivist v3 against:

- `full_context` (all haystack sessions concatenated verbatim)
- `mem0_oss` (Dockerized HTTP adapter exposing `POST /ingest` and `POST /retrieve`)
- `graphiti` (Dockerized HTTP adapter exposing `POST /ingest` and `POST /retrieve`)
- `hindsight` (Dockerized HTTP adapter exposing `POST /ingest` and `POST /retrieve`)

All systems share the exact same generator and judge endpoints (`--base-url`, `--judge-base-url`, `--model`, `--judge-model`) so local DGX Spark runs execute at `$0` cloud spend with identical scoring. Unconfigured external baselines are recorded honestly as `skipped_unconfigured` — zero fabricated or estimated rows are ever emitted.

## Example (Offline Dry-Run Verification)

```bash
python -m benchmarks.head_to_head.runner --dry-run --limit 30 --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-72B-Instruct --judge-model Qwen/Qwen2.5-72B-Instruct
```
