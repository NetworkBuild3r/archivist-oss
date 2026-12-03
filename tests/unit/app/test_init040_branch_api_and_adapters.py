"""Unit tests for INIT-040/SPEC-004: Branch MCP resources, hooks, CLI, demo & adapters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import tiktoken

from archivist.adapters import ArchivistClaudeAdapter, ArchivistXaiAdapter
from archivist.app.handlers.v3_coding import (
    CODING_HANDLERS,
    CODING_TOOLS,
    set_local_store,
)
from archivist.app.handlers.v3_resources import (
    get_resource_templates,
    get_static_resources,
    read_resource_uri,
)
from archivist.cli.demo_cmd import format_demo_report, run_demo
from archivist.cli.hooks import run_subagent_start_hook, run_subagent_stop_hook
from archivist.cli.main import main as cli_main
from archivist.lifecycle.branching import StaleReadTracker
from archivist.storage.local_store import LocalMemoryStore

pytestmark = [pytest.mark.unit]


def test_coding_tools_schema_remains_under_900_tokens() -> None:
    serialized = json.dumps([t.model_dump(mode="json") for t in CODING_TOOLS])
    for enc_name in ("cl100k_base", "o200k_base"):
        enc = tiktoken.get_encoding(enc_name)
        toks = len(enc.encode(serialized))
        assert toks < 900, f"{enc_name} schema tokens {toks} exceeded 900 budget"


def test_adapters_stay_under_200_loc() -> None:
    root = Path(__file__).resolve().parents[3] / "src" / "archivist" / "adapters"
    for fname in ("claude_sdk.py", "xai_grok.py"):
        lines = (root / fname).read_text(encoding="utf-8").splitlines()
        assert len(lines) < 200, f"{fname} has {len(lines)} lines (>= 200 LOC cap)"


@pytest.mark.asyncio
async def test_invisible_env_branch_and_mcp_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalMemoryStore(tmp_path / "mcp_br.db", offline_deterministic=True)
    set_local_store(store)
    try:
        scope = "project:demo"
        store.save_memory(
            "Baseline invariant: API runs on port 8080.", scope=scope, kind="decision"
        )
        store.fork_branch("sub/env-worker", scope=scope, owner_agent_id="claude-worker")

        # Worker LLM never passes branch_id — ARCHIVIST_BRANCH routes transparently!
        monkeypatch.setenv("ARCHIVIST_BRANCH", "sub/env-worker")
        monkeypatch.setenv("ARCHIVIST_PREFIX_STABLE", "1")
        save_handler = CODING_HANDLERS["memory_save"]
        ctx_handler = CODING_HANDLERS["memory_context"]
        save_res = await save_handler(  # type: ignore[operator]
            {"content": "Speculative port test on 9090.", "scope": scope, "kind": "fact"},
        )
        save_payload = json.loads(save_res[0].text)
        assert save_payload["branch_id"] == "sub/env-worker"

        ctx_res = await ctx_handler(  # type: ignore[operator]
            {"query": "port 8080 9090", "scope": scope},
        )
        ctx_payload = json.loads(ctx_res[0].text)
        assert ctx_payload["branch_id"] == "sub/env-worker"
        assert ctx_payload["prefix_stable"] is True
        assert ctx_payload["prefix_hash"]
        assert "9090" in ctx_payload["context"]

        # MCP Resources advertise archivist://branches and archivist://branch/{branch_id}/diff.
        static_uris = {str(r.uri) for r in get_static_resources()}
        assert "archivist://branches" in static_uris
        template_uris = {t.uriTemplate for t in get_resource_templates()}
        assert "archivist://branch/{branch_id}/diff" in template_uris

        branches_json = json.loads(read_resource_uri("archivist://branches"))
        assert branches_json["count"] == 1
        assert branches_json["branches"][0]["branch_id"] == "sub/env-worker"

        diff_json = json.loads(read_resource_uri("archivist://branch/sub%2Fenv-worker/diff"))
        assert diff_json["branch_id"] == "sub/env-worker"
        assert diff_json["added_count"] == 1
        assert diff_json["clean"] is True
    finally:
        set_local_store(None)
        store.close()


def test_subagent_hooks_and_cli_branch_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "cli.db"
    store = LocalMemoryStore(db, offline_deterministic=True)
    try:
        scope = "project:hooks"
        store.save_memory("Decision: use uv for Python packaging.", scope=scope, kind="decision")

        start = run_subagent_start_hook(
            store, branch_id="sub/hook-1", scope=scope, owner_agent_id="claude-1"
        )
        assert start["branch_id"] == "sub/hook-1"
        assert start["env"] == {"ARCHIVIST_BRANCH": "sub/hook-1"}
        assert start["llm_calls"] == 0
        assert start["prefix_hash"]

        stop = run_subagent_stop_hook(
            store,
            branch_id="sub/hook-1",
            tests_passed=True,
            payload_text="Decision: always run ruff check before merging PRs.",
            require_verified=True,
        )
        assert stop["merge"]["status"] == "merged"
        assert len(stop["captured_ids"]) == 1
    finally:
        store.close()

    # Exercise CLI `archivist branch fork/list/diff/discard` & `archivist demo --json`.
    rc = cli_main(
        [
            "branch",
            "fork",
            "cli/exp-1",
            "--scope",
            "project:hooks",
            "--db",
            str(db),
            "--offline-embed",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["branch_id"] == "cli/exp-1"

    rc = cli_main(["branch", "list", "--db", str(db), "--offline-embed"])
    assert rc == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["count"] >= 2

    rc = cli_main(["branch", "discard", "cli/exp-1", "--db", str(db), "--offline-embed"])
    assert rc == 0
    discarded = json.loads(capsys.readouterr().out)
    assert discarded["status"] == "discarded"

    rc = cli_main(["demo", "--json"])
    assert rc == 0
    demo_payload = json.loads(capsys.readouterr().out)
    assert demo_payload["status"] == "ok"
    assert demo_payload["prompt_cache"]["cross_worker_prefix_reused"] is True
    assert demo_payload["ci_gate_failed_branch"]["hallucination_leaked_to_main"] is False
    assert demo_payload["tier3_sibling_conflict"]["second_sibling_status"] == "conflicted"


def test_claude_and_xai_adapters_cross_model_handoff_and_cache_control(tmp_path: Path) -> None:
    store = LocalMemoryStore(tmp_path / "swarm.db", offline_deterministic=True)
    tracker = StaleReadTracker()
    scope = "project:swarm"
    try:
        base = store.save_memory(
            "Decision: cache TTL for session tokens is 300s.",
            scope=scope,
            kind="decision",
            tags=["auth", "cache"],
        )
        claude = ArchivistClaudeAdapter(store, default_scope=scope, stale_tracker=tracker)
        grok = ArchivistXaiAdapter(store, default_scope=scope, stale_tracker=tracker)

        # Grok reads baseline on its branch, Claude supersedes it and merges -> Grok gets targeted notice!
        with grok.subagent_branch(
            "grok-reviewer", branch_id="grok/rev-1", require_verified=False
        ) as g_sess:
            g_msgs_1, g_tel_1 = grok.build_messages(
                "What is the session token cache TTL?",
                base_instructions="You are a Grok security reviewer.",
                branch_id=g_sess.branch_id,
                agent_id="grok-reviewer",
            )
            assert g_msgs_1[0]["role"] == "system"
            assert g_tel_1["prefix_hash"]

            with claude.subagent_branch(
                "claude-dev", branch_id="claude/dev-1", require_verified=True
            ) as c_sess:
                c_blocks, c_tel = claude.build_system_blocks(
                    "Update session token cache TTL",
                    base_instructions="You are a Claude systems engineer.",
                    branch_id=c_sess.branch_id,
                    agent_id="claude-dev",
                )
                # Identical stable_prefix hash across Claude AND Grok!
                assert c_tel["prefix_hash"] == g_tel_1["prefix_hash"]
                assert any(b.get("cache_control") == {"type": "ephemeral"} for b in c_blocks)

                claude.save(
                    "Decision: cache TTL for session tokens raised to 900s after load test.",
                    kind="decision",
                    tags=["auth", "cache"],
                    branch_id=c_sess.branch_id,
                    supersedes_id=base.memory_id,
                )
                c_sess.tests_passed = True

            assert c_sess.merge_result is not None
            assert c_sess.merge_result.status == "merged"

            # On Grok's next turn, targeted stale-read notice is injected cleanly!
            g_msgs_2, g_tel_2 = grok.build_messages(
                "Re-verify session token cache TTL",
                branch_id=g_sess.branch_id,
                agent_id="grok-reviewer",
            )
            assert g_tel_2["stale_notices_injected"] == 1
            assert "STALE_READ" in g_msgs_2[-1]["content"]

        # Smoke test human-readable demo formatter too.
        demo_out = format_demo_report(run_demo())
        assert "Archivist v3 Multi-Agent Memory Demo" in demo_out
    finally:
        store.close()


def test_passive_capture_hook_isolates_to_branch_arg_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """INIT-042 QA regression: PreCompact/Stop hooks respect branch_id and ARCHIVIST_BRANCH."""
    from archivist.cli.hooks import run_passive_capture_hook
    from archivist.lifecycle.branching import diff_branch

    store = LocalMemoryStore(
        db_path=tmp_path / "hook_branch_iso.db",
        vector_backend="sqlite-vec",
        offline_deterministic=True,
    )
    try:
        store.fork_branch("feat/hook-iso", scope="project:qa", owner_agent_id="qa")
        res1 = run_passive_capture_hook(
            store,
            hook_name="PreCompact",
            payload_text="Decision: isolate passive hook captures onto the active branch.",
            scope="project:qa",
            branch_id="feat/hook-iso",
        )
        assert res1["branch_id"] == "feat/hook-iso"
        d1 = diff_branch(store, "feat/hook-iso")
        assert len(d1.added) == 1
        assert d1.current_target_epoch == 0

        monkeypatch.setenv("ARCHIVIST_BRANCH", "feat/hook-iso")
        res2 = run_passive_capture_hook(
            store,
            hook_name="Stop",
            payload_text="Architecture decision: honor ARCHIVIST_BRANCH when --branch is omitted.",
            scope="project:qa",
        )
        assert res2["branch_id"] == "feat/hook-iso"
        d2 = diff_branch(store, "feat/hook-iso")
        assert len(d2.added) == 2
        assert d2.current_target_epoch == 0
    finally:
        store.close()
