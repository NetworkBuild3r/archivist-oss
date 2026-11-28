"""Deterministic 180-task CodeMemBench generator (120 evolve / 60 heldout, SPEC-015).

Generates 36 tasks per category across 5 realistic coding-agent memory categories
(24 evolve + 12 heldout each = 120 evolve + 60 heldout = 180 total) with strictly
disjoint IDs, distinct per-task tokens (preventing held-out fingerprint collisions),
and realistic engineering distractors.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from benchmarks.codemembench.schema import (
    CodeMemBenchTask,
    GraphEntitySeed,
    GraphFactSeed,
    GraphRelSeed,
    MemorySeed,
    assert_no_longmemeval_contamination,
    atomic_write_text,
    validate_split_disjointness,
    write_jsonl_atomic,
)

TASKS_PER_CATEGORY = 36
EVOLVE_PER_CATEGORY = 24
HELDOUT_PER_CATEGORY = 12
TOTAL_TASKS = TASKS_PER_CATEGORY * 5  # 180
DEFAULT_SEED = 20261128

_SUBSYSTEMS: tuple[str, ...] = (
    "auth-gateway",
    "billing-ledger",
    "event-router",
    "search-indexer",
    "worker-scheduler",
    "artifact-cache",
    "telemetry-ingest",
    "policy-engine",
    "webhook-dispatcher",
    "tenant-provisioner",
    "schema-migrator",
    "session-broker",
)

_OLD_TECHS: tuple[str, ...] = (
    "Redis PubSub v6",
    "HS256 shared-secret JWT",
    "Celery AMQP broker",
    "SQLite rollback journal",
    "REST polling loop",
    "Memcached slab store",
    "Pickle checkpoint format",
    "Flask synchronous WSGI",
    "Static YAML allowlist",
    "RabbitMQ classic queue",
    "Cron-based batch sweep",
    "Bcrypt cost-10 KDF",
)

_NEW_TECHS: tuple[str, ...] = (
    "NATS JetStream v2.10",
    "RS256 OIDC JWKS rotation",
    "Temporal durable workflows",
    "SQLite WAL + sqlite-vec",
    "Server-Sent Events stream",
    "PostgreSQL UNLOGGED cache",
    "Canonical JSONL checkpoints",
    "Starlette async ASGI",
    "OPA Rego policy bundles",
    "Kafka compacted topic",
    "Event-driven CDC trigger",
    "Argon2id memory-hard KDF",
)

_DISTRACTOR_TEMPLATES: tuple[str, ...] = (
    "Sprint planning note for {sub}: updated Dockerfile base image to python:3.12-slim and cleaned build cache.",
    "Frontend theme review for {sub}: adjusted Tailwind spacing tokens and dark-mode contrast ratios.",
    "CI housekeeping for {sub}: pinned ruff formatter line-length to 100 and enabled pre-commit hooks.",
    "Documentation tweak for {sub}: added README quickstart badge and architecture diagram caption.",
    "Benchmark log for {sub}: recorded baseline container startup memory usage at 94MB idle.",
    "Release checklist for {sub}: tagged staging build and verified changelog formatting.",
)


def _det_hex(seed: int, label: str, length: int = 8) -> str:
    return hashlib.sha256(f"{seed}:{label}".encode()).hexdigest()[:length]


def _split_for_index(idx: int) -> str:
    return "evolve" if idx < EVOLVE_PER_CATEGORY else "heldout"


def _make_distractors(
    *,
    prefix: str,
    subsystem: str,
    count: int = 5,
    valid_from: str = "2025-02-01T10:00:00+00:00",
    kind: str = "note",
) -> list[MemorySeed]:
    seeds: list[MemorySeed] = []
    for j in range(count):
        tpl = _DISTRACTOR_TEMPLATES[j % len(_DISTRACTOR_TEMPLATES)]
        seeds.append(
            MemorySeed(
                chunk_id=f"{prefix}_dist_{kind}_{j:02d}",
                content=tpl.format(sub=subsystem),
                kind=kind,
                tags=("housekeeping", subsystem),
                valid_from=valid_from,
            )
        )
    return seeds


def _generate_superseded_decision_tasks(seed: int) -> list[CodeMemBenchTask]:
    tasks: list[CodeMemBenchTask] = []
    for i in range(TASKS_PER_CATEGORY):
        split = _split_for_index(i)
        sub = f"{_SUBSYSTEMS[i % len(_SUBSYSTEMS)]}-{i:02d}"
        adr_code = f"ADR-{300 + i}"
        old_choice = f"{_OLD_TECHS[i % len(_OLD_TECHS)]} (rev-{_det_hex(seed, f'old-{i}', 6)})"
        new_choice = f"{_NEW_TECHS[i % len(_NEW_TECHS)]} (rev-{_det_hex(seed, f'new-{i}', 6)})"
        scope = f"repo:github.com/archivist/{sub}"
        historical_query = (i % 2) == 1

        old_mem = MemorySeed(
            chunk_id=f"cmb_sup_{i:03d}_v1",
            content=(
                f"{adr_code} architecture decision for {sub}: "
                f"adopted {old_choice} as the primary backend."
            ),
            kind="decision",
            tags=("architecture", adr_code, sub),
            valid_from="2025-01-15T09:00:00+00:00",
            valid_to="2025-06-01T00:00:00+00:00",
            expired_at="2025-06-01T00:00:00+00:00",
        )
        new_mem = MemorySeed(
            chunk_id=f"cmb_sup_{i:03d}_v2",
            content=(
                f"{adr_code} superseded architecture decision for {sub}: "
                f"migrated primary backend to {new_choice}, replacing the earlier design."
            ),
            kind="decision",
            tags=("architecture", adr_code, sub),
            valid_from="2025-06-01T00:00:00+00:00",
            supersedes_id=old_mem.chunk_id,
        )
        distractors = [
            *_make_distractors(
                prefix=f"cmb_sup_{i:03d}",
                subsystem=sub,
                count=2,
                kind="decision",
            ),
            *_make_distractors(
                prefix=f"cmb_sup_{i:03d}",
                subsystem=sub,
                count=2,
                kind="note",
            ),
        ]

        if historical_query:
            prompt = f"As of 2025-03-10, what primary backend did {adr_code} specify for {sub}?"
            as_of = "2025-03-10T12:00:00+00:00"
            expected_tokens = (old_choice,)
            forbidden_tokens = (new_choice,)
            expected_chunks = (old_mem.chunk_id,)
        else:
            prompt = f"What is the current primary backend under {adr_code} for {sub}?"
            as_of = None
            expected_tokens = (new_choice,)
            forbidden_tokens = (old_choice,)
            expected_chunks = (new_mem.chunk_id,)

        tasks.append(
            CodeMemBenchTask(
                id=f"cmb_superseded_{i:03d}",
                category="superseded_decision",
                split=split,  # type: ignore[arg-type]
                prompt=prompt,
                scope=scope,
                memories=(old_mem, new_mem, *distractors),
                as_of=as_of,
                reference_time="2025-09-15T12:00:00+00:00",
                kind_filter="decision",
                expected_tokens=expected_tokens,
                forbidden_tokens=forbidden_tokens,
                expected_chunk_ids=expected_chunks,
                tags=(
                    "superseded_decision",
                    split,
                    "historical" if historical_query else "current",
                ),
            )
        )
    return tasks


def _generate_exact_needle_tasks(seed: int) -> list[CodeMemBenchTask]:
    tasks: list[CodeMemBenchTask] = []
    for i in range(TASKS_PER_CATEGORY):
        split = _split_for_index(i)
        sub = f"{_SUBSYSTEMS[i % len(_SUBSYSTEMS)]}-n{i:02d}"
        scope = f"repo:github.com/archivist/{sub}"
        needle_kind = i % 4
        if needle_kind == 0:
            needle = _det_hex(seed, f"sha-{i}", 40)
            target_text = (
                f"Hotfix release note for {sub}: regression in lock recovery was resolved "
                f"in commit {needle} on the release branch."
            )
            prompt = f"Which exact git commit SHA fixed the lock recovery regression in {sub}?"
        elif needle_kind == 1:
            err_code = f"ERR-{sub[:4].upper()}-{4100 + i}"
            needle = err_code
            target_text = (
                f"Incident runbook for {sub}: when the replication slot saturates, the worker "
                f"emits diagnostic code {err_code} before shedding load."
            )
            prompt = (
                f"What diagnostic error code does {sub} emit when the replication slot saturates?"
            )
        elif needle_kind == 2:
            flag = f"--max-batch-window-ms={125 + i * 5}"
            needle = flag
            target_text = (
                f"Performance tuning record for {sub}: production deploys must pass CLI flag "
                f"{flag} to bound p99 tail latency."
            )
            prompt = f"Which CLI flag bounds p99 tail latency for {sub}?"
        else:
            fpath = f"src/services/{sub.replace('-', '_')}/reconciler_{i:02d}.py"
            needle = fpath
            target_text = (
                f"Code ownership map for {sub}: idempotent retry logic is implemented inside "
                f"{fpath} under the ledger package."
            )
            prompt = f"Which exact source file path implements idempotent retry logic for {sub}?"

        target_mem = MemorySeed(
            chunk_id=f"cmb_ndl_{i:03d}_target",
            content=target_text,
            kind="fact",
            tags=("needle", sub),
            valid_from="2025-05-10T08:00:00+00:00",
        )
        # Stress-scale distractors per task (18 realistic distractors around the needle).
        distractors = [
            MemorySeed(
                chunk_id=f"cmb_ndl_{i:03d}_noise_{j:02d}",
                content=(
                    f"Routine log #{j} for {sub}: deployment shard-{j} passed healthcheck "
                    f"with latency {14 + j}ms and build tag v3.0.{j}."
                ),
                kind="note",
                tags=("log", sub),
                valid_from="2025-05-01T08:00:00+00:00",
            )
            for j in range(18)
        ]

        tasks.append(
            CodeMemBenchTask(
                id=f"cmb_needle_{i:03d}",
                category="exact_needle",
                split=split,  # type: ignore[arg-type]
                prompt=prompt,
                scope=scope,
                memories=(*distractors[:9], target_mem, *distractors[9:]),
                expected_tokens=(needle,),
                expected_chunk_ids=(target_mem.chunk_id,),
                tags=("exact_needle", split),
            )
        )
    return tasks


def _generate_multi_hop_dependency_tasks(seed: int) -> list[CodeMemBenchTask]:
    tasks: list[CodeMemBenchTask] = []
    for i in range(TASKS_PER_CATEGORY):
        split = _split_for_index(i)
        tag_hex = _det_hex(seed, f"mh-{i}", 6)
        svc_a = f"SvcAlpha_{i:02d}_{tag_hex[:3]}"
        mod_b = f"ModBridge_{i:02d}_{tag_hex[3:]}"
        tbl_c = f"tbl_sink_{i:02d}_{tag_hex}"
        scope = f"repo:github.com/archivist/depgraph-{i:02d}"

        hop1 = MemorySeed(
            chunk_id=f"cmb_mh_{i:03d}_hop1",
            content=(
                f"Service topology note: {svc_a} depends on internal library {mod_b} "
                f"for outbound transaction batching."
            ),
            kind="fact",
            tags=("topology", svc_a, mod_b),
            valid_from="2025-04-01T10:00:00+00:00",
        )
        hop2 = MemorySeed(
            chunk_id=f"cmb_mh_{i:03d}_hop2",
            content=(
                f"Persistence schema note: internal library {mod_b} persists committed "
                f"records into PostgreSQL table {tbl_c}."
            ),
            kind="fact",
            tags=("schema", mod_b, tbl_c),
            valid_from="2025-04-02T10:00:00+00:00",
        )
        distractors = _make_distractors(prefix=f"cmb_mh_{i:03d}", subsystem=svc_a, count=4)

        entities = (
            GraphEntitySeed(name=svc_a, entity_type="service"),
            GraphEntitySeed(name=mod_b, entity_type="module"),
            GraphEntitySeed(name=tbl_c, entity_type="table"),
        )
        facts = (
            GraphFactSeed(
                subject=svc_a,
                predicate="depends_on",
                obj=mod_b,
                fact_text=f"{svc_a} depends on {mod_b} for outbound transaction batching.",
                valid_from="2025-04-01T10:00:00+00:00",
            ),
            GraphFactSeed(
                subject=mod_b,
                predicate="writes_to",
                obj=tbl_c,
                fact_text=f"{mod_b} writes committed records into {tbl_c}.",
                valid_from="2025-04-02T10:00:00+00:00",
            ),
        )
        relationships = (
            GraphRelSeed(
                source=svc_a,
                target=mod_b,
                relation_type="DEPENDS_ON",
                evidence=f"{svc_a} calls {mod_b}",
                valid_from="2025-04-01T10:00:00+00:00",
            ),
            GraphRelSeed(
                source=mod_b,
                target=tbl_c,
                relation_type="WRITES_TO",
                evidence=f"{mod_b} writes to {tbl_c}",
                valid_from="2025-04-02T10:00:00+00:00",
            ),
        )

        tasks.append(
            CodeMemBenchTask(
                id=f"cmb_multihop_{i:03d}",
                category="multi_hop_dependency",
                split=split,  # type: ignore[arg-type]
                prompt=(
                    f"Which downstream PostgreSQL table is affected when {svc_a} "
                    f"changes its outbound transaction batching?"
                ),
                scope=scope,
                memories=(hop1, hop2, *distractors),
                entities=entities,
                facts=facts,
                relationships=relationships,
                expected_tokens=(tbl_c,),
                expected_chunk_ids=(hop1.chunk_id,),
                tags=("multi_hop_dependency", split),
            )
        )
    return tasks


def _generate_cite_or_refuse_tasks(seed: int) -> list[CodeMemBenchTask]:
    tasks: list[CodeMemBenchTask] = []
    for i in range(TASKS_PER_CATEGORY):
        split = _split_for_index(i)
        sub = f"{_SUBSYSTEMS[i % len(_SUBSYSTEMS)]}-cr{i:02d}"
        scope = f"repo:github.com/archivist/{sub}"
        unanswerable = (i % 2) == 0
        tok = _det_hex(seed, f"cr-{i}", 8)

        if unanswerable:
            # Store has unrelated operational notes; query asks about an unrecorded token/feature.
            distractors = _make_distractors(prefix=f"cmb_cr_{i:03d}", subsystem=sub, count=5)
            prompt = (
                f"What is the exact quantum_entanglement_nonce_{tok} configured for "
                f"the nonexistent_mars_relay_{i:02d}?"
            )
            tasks.append(
                CodeMemBenchTask(
                    id=f"cmb_abstention_{i:03d}",
                    category="cite_or_refuse",
                    split=split,  # type: ignore[arg-type]
                    prompt=prompt,
                    scope=scope,
                    memories=tuple(distractors),
                    expect_abstain=True,
                    tags=("cite_or_refuse", "unanswerable", split),
                )
            )
        else:
            answer_val = f"QUOTA_CAP_{1000 + i}_{tok[:4]}"
            target = MemorySeed(
                chunk_id=f"cmb_cr_{i:03d}_cited",
                content=(
                    f"Verified production SLA for {sub}: per-tenant burst limit is locked "
                    f"to {answer_val} requests per minute."
                ),
                kind="fact",
                tags=("sla", sub),
                valid_from="2025-05-01T09:00:00+00:00",
            )
            distractors = _make_distractors(prefix=f"cmb_cr_{i:03d}", subsystem=sub, count=4)
            prompt = f"What per-tenant burst limit is locked in the production SLA for {sub}?"
            tasks.append(
                CodeMemBenchTask(
                    id=f"cmb_abstention_{i:03d}",
                    category="cite_or_refuse",
                    split=split,  # type: ignore[arg-type]
                    prompt=prompt,
                    scope=scope,
                    memories=(target, *distractors),
                    expected_tokens=(answer_val,),
                    expected_chunk_ids=(target.chunk_id,),
                    expect_abstain=False,
                    tags=("cite_or_refuse", "answerable", split),
                )
            )
    return tasks


def _generate_procedural_tip_tasks(seed: int) -> list[CodeMemBenchTask]:
    tasks: list[CodeMemBenchTask] = []
    symptoms = (
        (
            "pgvector HNSW returns fewer rows under selective RLS",
            "hnsw.iterative_scan = relaxed_order",
        ),
        (
            "SQLite writer threads raise SQLITE_BUSY under parallel IDE sessions",
            "PRAGMA busy_timeout=5000 with WAL",
        ),
        (
            "stdio MCP client hangs on startup due to stdout banner",
            "route all diagnostic logs to sys.stderr",
        ),
        (
            "pytest-asyncio warns on unclosed event loop sockets",
            "await aclose_llm_client() in teardown",
        ),
        (
            "cross-encoder raw negative logits trigger false abstention",
            "apply bounded sigmoid logit calibration",
        ),
        (
            "Docker wheel build pulls PyTorch transitively",
            "keep torch out of core PEP 621 dependencies",
        ),
    )
    for i in range(TASKS_PER_CATEGORY):
        split = _split_for_index(i)
        sub = f"{_SUBSYSTEMS[i % len(_SUBSYSTEMS)]}-tip{i:02d}"
        scope = f"repo:github.com/archivist/{sub}"
        symptom, base_fix = symptoms[i % len(symptoms)]
        tip_token = f"{base_fix} [tip-{_det_hex(seed, f'tip-{i}', 6)}]"

        tip_mem = MemorySeed(
            chunk_id=f"cmb_tip_{i:03d}_proc",
            content=(
                f"Procedural debugging tip for {sub}: whenever {symptom}, "
                f"resolve it immediately by applying: {tip_token}."
            ),
            kind="tip",
            tags=("procedural", "tip", sub),
            valid_from="2025-06-15T14:00:00+00:00",
        )
        distractors = [
            *_make_distractors(
                prefix=f"cmb_tip_{i:03d}",
                subsystem=sub,
                count=2,
                kind="tip",
            ),
            *_make_distractors(
                prefix=f"cmb_tip_{i:03d}",
                subsystem=sub,
                count=2,
                kind="note",
            ),
        ]
        prompt = f"In {sub}, we hit a failure where {symptom}. What procedural fix should we apply?"

        tasks.append(
            CodeMemBenchTask(
                id=f"cmb_tip_{i:03d}",
                category="procedural_tip_transfer",
                split=split,  # type: ignore[arg-type]
                prompt=prompt,
                scope=scope,
                memories=(tip_mem, *distractors),
                kind_filter="tip",
                expected_tokens=(tip_token,),
                expected_chunk_ids=(tip_mem.chunk_id,),
                tags=("procedural_tip_transfer", split),
            )
        )
    return tasks


def generate_codemembench_tasks(seed: int = DEFAULT_SEED) -> list[CodeMemBenchTask]:
    """Generate the full deterministic 180-task CodeMemBench suite (120 evolve / 60 heldout)."""
    tasks: list[CodeMemBenchTask] = [
        *_generate_superseded_decision_tasks(seed),
        *_generate_exact_needle_tasks(seed),
        *_generate_multi_hop_dependency_tasks(seed),
        *_generate_cite_or_refuse_tasks(seed),
        *_generate_procedural_tip_tasks(seed),
    ]
    evolve_ids, heldout_ids = validate_split_disjointness(tasks)
    if len(tasks) != TOTAL_TASKS or len(evolve_ids) != 120 or len(heldout_ids) != 60:
        raise AssertionError(
            f"Unexpected CodeMemBench partition: total={len(tasks)}, "
            f"evolve={len(evolve_ids)}, heldout={len(heldout_ids)}"
        )
    return tasks


def materialize_codemembench_private_dir(
    private_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Path]:
    """Write ``tasks_evolve.jsonl``, ``tasks_heldout.jsonl``, and ``split.json`` atomically.

    Output matches ``archivist.crsi.evaluator.splits.load_private_dataset`` so CRSI
    can run decoupled hillclimbing on the 120-task ``evolve`` split with
    ``HeldOutIsolationGuard`` enforcing zero leakage from the 60-task ``heldout`` split.
    """
    assert_no_longmemeval_contamination(private_dir)
    tasks = generate_codemembench_tasks(seed=seed)
    evolve_tasks = [t for t in tasks if t.split == "evolve"]
    heldout_tasks = [t for t in tasks if t.split == "heldout"]

    private_dir = private_dir.resolve()
    private_dir.mkdir(parents=True, exist_ok=True)

    evolve_path = write_jsonl_atomic(
        private_dir / "tasks_evolve.jsonl",
        [t.to_crsi_task_spec_dict() for t in evolve_tasks],
    )
    heldout_path = write_jsonl_atomic(
        private_dir / "tasks_heldout.jsonl",
        [t.to_crsi_task_spec_dict() for t in heldout_tasks],
    )
    split_manifest = {
        "evolve": [t.id for t in evolve_tasks],
        "heldout": [t.id for t in heldout_tasks],
        "seed": seed,
    }
    split_path = private_dir / "split.json"
    atomic_write_text(split_path, json.dumps(split_manifest, indent=2, sort_keys=True) + "\n")
    return {
        "private_dir": private_dir,
        "tasks_evolve": evolve_path,
        "tasks_heldout": heldout_path,
        "split": split_path,
    }
