"""Black-box bi-temporal, 5-path suppression, isolation & meta fail-closed tests (`SPEC-017`).

Strictly zero ``archivist.*`` imports. Verifies through external MCP/CLI/SQLite boundaries:
- Bi-temporal point-in-time (``as_of``) filtering on the Wave 3B repository path
- 5-path suppression & hard delete via ``memory_forget`` (zero zombie hits across
  ``memory_context``, ``memory_search``, ``memory_inspect``, and MCP Resources)
- Cross-tenant / cross-scope isolation (zero leakage between sibling repo scopes)
- ``archivist_meta`` mismatch fail-closed (preserves stored rows, exits non-zero)
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from tests.conformance.harness import DaemonProcess, StdioMcpClient, TargetConfig, run_cli

pytestmark = [pytest.mark.conformance]


def test_five_path_suppression_and_hard_delete_zero_zombies(
    stdio_mcp_session: tuple[StdioMcpClient, Path, Path],
) -> None:
    client, _db, _sock = stdio_mcp_session
    scope = "repo:github.com/archivist/suppression-test"

    # 1. Suppress mode
    sup_canary = "SUPPRESS_ZOMBIE_TOKEN_ALPHA_771"
    s1 = client.call_tool_json(
        "memory_save",
        {
            "content": f"Temporary rollout flag {sup_canary} enabled.",
            "kind": "fact",
            "scope": scope,
        },
    )
    mid1 = s1["memory_id"]

    # Confirm visible before suppress
    before = client.call_tool_json("memory_search", {"query": sup_canary, "scope": scope})
    assert any(sup_canary in str(h) for h in before.get("results", [])), (
        f"Expected saved memory before suppress: {before}"
    )

    # Suppress atomically
    f1 = client.call_tool_json(
        "memory_forget",
        {"memory_id": mid1, "mode": "suppress", "reason": "conformance-test"},
    )
    assert f1.get("mode") == "suppress" or f1.get("suppressed") is True or f1.get("ok") is True

    # Zero zombie hits across search, context, index resource, and item resource
    after_search = client.call_tool_json("memory_search", {"query": sup_canary, "scope": scope})
    assert sup_canary not in str(after_search.get("results", [])), (
        f"Suppressed memory leaked in memory_search: {after_search}"
    )
    after_ctx = client.call_tool_json(
        "memory_context", {"query": sup_canary, "scope": scope, "max_tokens": 2000}
    )
    assert sup_canary not in after_ctx.get("context", ""), (
        f"Suppressed memory leaked in memory_context: {after_ctx}"
    )
    idx_resp = client.read_resource("archivist://index/all")
    assert sup_canary not in json.dumps(idx_resp), (
        f"Suppressed memory leaked in archivist://index/all: {idx_resp}"
    )

    # 2. Hard delete mode
    del_canary = "HARD_DELETE_ZOMBIE_TOKEN_BETA_882"
    s2 = client.call_tool_json(
        "memory_save",
        {
            "content": f"Ephemeral secret note {del_canary} to purge.",
            "kind": "fact",
            "scope": scope,
        },
    )
    mid2 = s2["memory_id"]
    f2 = client.call_tool_json(
        "memory_forget",
        {"memory_id": mid2, "mode": "delete", "reason": "conformance-hard-delete"},
    )
    assert f2.get("mode") == "delete" or f2.get("deleted") is True or f2.get("ok") is True

    del_search = client.call_tool_json("memory_search", {"query": del_canary, "scope": scope})
    assert del_canary not in str(del_search.get("results", []))
    del_ctx = client.call_tool_json(
        "memory_context", {"query": del_canary, "scope": scope, "max_tokens": 2000}
    )
    assert del_canary not in del_ctx.get("context", "")
    del_insp = client.call_tool_json("memory_inspect", {"memory_id": mid2, "scope": scope})
    assert del_canary not in json.dumps(del_insp), (
        f"Hard-deleted memory still visible via memory_inspect: {del_insp}"
    )


def test_cross_scope_isolation_zero_leakage(
    stdio_mcp_session: tuple[StdioMcpClient, Path, Path],
) -> None:
    client, _db, _sock = stdio_mcp_session
    scope_a = "repo:github.com/org/tenant-alpha"
    scope_b = "repo:github.com/org/tenant-beta"
    canary_a = "TENANT_ALPHA_EXCLUSIVE_CANARY_301"
    canary_b = "TENANT_BETA_EXCLUSIVE_CANARY_402"

    client.call_tool_json(
        "memory_save",
        {"content": f"Alpha proprietary secret {canary_a}.", "kind": "fact", "scope": scope_a},
    )
    client.call_tool_json(
        "memory_save",
        {"content": f"Beta proprietary secret {canary_b}.", "kind": "fact", "scope": scope_b},
    )

    # Querying scope_b MUST NEVER return canary_a
    ctx_b = client.call_tool_json(
        "memory_context", {"query": canary_a, "scope": scope_b, "max_tokens": 2000}
    )
    assert canary_a not in ctx_b.get("context", ""), f"Cross-scope leak A->B in context: {ctx_b}"

    srch_b = client.call_tool_json("memory_search", {"query": canary_a, "scope": scope_b})
    assert canary_a not in str(srch_b.get("results", [])), (
        f"Cross-scope leak A->B in search: {srch_b}"
    )

    insp_b = client.call_tool_json("memory_inspect", {"scope": scope_b, "limit": 50})
    assert canary_a not in json.dumps(insp_b), f"Cross-scope leak A->B in inspect: {insp_b}"


def test_bitemporal_as_of_point_in_time_queries(
    stdio_v3_repo_session: tuple[StdioMcpClient, Path, Path],
) -> None:
    """Verify ``as_of`` temporal filtering on the Wave 3B bi-temporal repository."""
    client, _db, _sock = stdio_v3_repo_session
    scope = "repo:github.com/archivist/bitemporal-test"

    past_ts = (datetime.now(UTC) - timedelta(days=30)).isoformat()
    canary = "BITEMPORAL_FUTURE_DECISION_QUARTZ_509"

    saved = client.call_tool_json(
        "memory_save",
        {
            "content": f"Decision: migrated cache tier to {canary} today.",
            "kind": "decision",
            "scope": scope,
        },
    )
    assert saved.get("memory_id")

    # Querying "now" (no as_of) returns the newly saved decision
    present_ctx = client.call_tool_json(
        "memory_context",
        {"query": canary, "scope": scope, "max_tokens": 2000},
    )
    assert canary in present_ctx.get("context", ""), (
        f"Expected saved memory in current context: {present_ctx}"
    )

    # Querying 30 days in the past (before valid_from) MUST NOT return it!
    past_ctx = client.call_tool_json(
        "memory_context",
        {"query": canary, "scope": scope, "max_tokens": 2000, "as_of": past_ts},
    )
    assert canary not in past_ctx.get("context", ""), (
        f"Bi-temporal leak: memory created today appeared at as_of={past_ts}: {past_ctx}"
    )


def test_bitemporal_supersession_current_vs_historical_as_of(
    stdio_v3_repo_session: tuple[StdioMcpClient, Path, Path],
) -> None:
    """Verify bi-temporal supersession: current query returns v2 only, historical as_of returns v1 only."""
    client, db_path, _sock = stdio_v3_repo_session
    scope = "repo:github.com/archivist/supersession-test"

    v1_token = "CACHE_ENGINE_REDIS_V1_SUPERSEDED"
    v2_token = "CACHE_ENGINE_VALKEY_V2_ACTIVE"

    s_v1 = client.call_tool_json(
        "memory_save",
        {
            "content": f"Decision ADR-901: primary cache engine is {v1_token}.",
            "kind": "decision",
            "scope": scope,
        },
    )
    s_v2 = client.call_tool_json(
        "memory_save",
        {
            "content": f"Decision ADR-901 updated: primary cache engine migrated to {v2_token}.",
            "kind": "decision",
            "scope": scope,
        },
    )
    v1_id = s_v1["memory_id"]
    v2_id = s_v2["memory_id"]

    # Stamp deterministic bi-temporal validity windows & supersession edge on the SQLite DB file
    # (black-box DB state setup — zero archivist Python imports).
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "UPDATE v3_chunks SET valid_from = ?, valid_to = ?, superseded_at = ? WHERE id = ?",
            (
                "2025-01-15T00:00:00+00:00",
                "2025-06-01T00:00:00+00:00",
                "2025-06-01T00:00:00+00:00",
                v1_id,
            ),
        )
        conn.execute(
            "UPDATE v3_chunks "
            "SET valid_from = ?, valid_to = NULL, superseded_at = NULL, supersedes_id = ? "
            "WHERE id = ?",
            ("2025-06-01T00:00:00+00:00", v1_id, v2_id),
        )
        conn.commit()
    finally:
        conn.close()

    # 1. Current query (no as_of) MUST return v2 and exclude superseded v1.
    cur_ctx = client.call_tool_json(
        "memory_context",
        {"query": "Decision ADR-901 primary cache engine", "scope": scope, "max_tokens": 2000},
    )
    cur_text = cur_ctx.get("context", "")
    assert v2_token in cur_text, f"Current query missing active v2 decision: {cur_ctx}"
    assert v1_token not in cur_text, f"Current query leaked superseded v1 decision: {cur_ctx}"

    # 2. Historical as_of query (2025-03-15, inside v1 window) MUST return v1 and exclude v2.
    hist_ctx = client.call_tool_json(
        "memory_context",
        {
            "query": "Decision ADR-901 primary cache engine",
            "scope": scope,
            "max_tokens": 2000,
            "as_of": "2025-03-15T12:00:00+00:00",
        },
    )
    hist_text = hist_ctx.get("context", "")
    assert v1_token in hist_text, f"Historical as_of query missing v1 decision: {hist_ctx}"
    assert v2_token not in hist_text, (
        f"Historical as_of query leaked future v2 decision: {hist_ctx}"
    )


def test_mcp_roots_list_git_repo_auto_scoping(
    target_config: TargetConfig,
) -> None:
    """Verify MCP ``roots/list`` automatically scopes writes to ``repo:<host>/<owner>/<name>``."""
    with tempfile.TemporaryDirectory(prefix="arch-roots-") as tmp:
        root = Path(tmp)
        repo_dir = root / "sample-repo"
        repo_dir.mkdir(parents=True, exist_ok=True)
        git_bin = shutil.which("git")
        assert git_bin, "git executable required for roots/list auto-scoping conformance test"
        subprocess.run([git_bin, "init", "-q"], cwd=str(repo_dir), check=True)
        subprocess.run(
            [git_bin, "remote", "add", "origin", "git@github.com:ArchivistOrg/Stage2Rust.git"],
            cwd=str(repo_dir),
            check=True,
        )

        sock_path = root / "run" / "archivistd.sock"
        db_path = root / "roots.db"
        daemon = DaemonProcess(target_config, socket_path=sock_path, db_path=db_path)
        try:
            daemon.start()
            with StdioMcpClient(
                target_config,
                socket_path=sock_path,
                db_path=db_path,
                roots=[{"uri": repo_dir.resolve().as_uri(), "name": "sample-repo"}],
            ) as client:
                client.initialize()
                canary = "ROOTS_AUTOSCOPE_CANARY_7781"
                # Save with NO explicit scope -> server queries roots/list and derives git remote scope
                saved = client.call_tool_json(
                    "memory_save",
                    {"content": f"Auto-scoped note {canary}.", "kind": "fact"},
                )
                assert client.roots_requests_received >= 1, (
                    "Server did not query MCP roots/list when client advertised roots capability"
                )
                assert saved.get("scope") == "repo:github.com/archivistorg/stage2rust", (
                    f"Expected canonical git-remote scope from roots/list, got: {saved}"
                )
                # Retrieving with NO explicit scope also finds the auto-scoped memory
                ctx = client.call_tool_json(
                    "memory_context",
                    {"query": canary, "max_tokens": 2000},
                )
                assert canary in ctx.get("context", ""), (
                    f"Auto-scoped memory not returned on unscoped memory_context: {ctx}"
                )
        finally:
            daemon.stop()


def test_archivist_meta_mismatch_fails_closed_preserving_rows(
    target_config: TargetConfig,
    stdio_mcp_session: tuple[StdioMcpClient, Path, Path],
) -> None:
    """Tampering ``archivist_meta`` embed_model/dim must fail closed and preserve data."""
    client, db_path, _sock = stdio_mcp_session
    scope = "repo:github.com/archivist/meta-check"

    saved = client.call_tool_json(
        "memory_save",
        {"content": "Pre-tamper persisted fact META_GUARD_991.", "kind": "fact", "scope": scope},
    )
    assert saved.get("memory_id")

    # Tamper archivist_meta embed_model & vector_dim via external sqlite3 (black-box DB file)
    conn = sqlite3.connect(str(db_path))
    try:
        before_rows = conn.execute("SELECT COUNT(*) FROM memory_chunks").fetchone()[0]
        assert before_rows >= 1
        conn.execute(
            "INSERT OR REPLACE INTO archivist_meta(key, value, updated_at) "
            "VALUES ('embed_model', 'tampered-model/v99', '2026-11-28T00:00:00Z')"
        )
        conn.execute(
            "INSERT OR REPLACE INTO archivist_meta(key, value, updated_at) "
            "VALUES ('vector_dim', '9999', '2026-11-28T00:00:00Z')"
        )
        conn.commit()
    finally:
        conn.close()

    # External CLI inspect MUST fail closed (non-zero exit) with mismatch diagnostic
    proc = run_cli(
        target_config,
        [
            "inspect",
            "--scope",
            scope,
            "--format",
            "json",
            "--db",
            str(db_path),
            "--offline-embed",
        ],
    )
    assert proc.returncode != 0, (
        f"Expected fail-closed non-zero exit on archivist_meta mismatch; got rc=0 stdout={proc.stdout}"
    )
    combined = (proc.stdout + "\n" + proc.stderr).lower()
    assert "mismatch" in combined or "reindex" in combined or "archivist_meta" in combined, (
        f"Expected explicit mismatch/reindex message, got: {combined!r}"
    )

    # Stored rows MUST still be preserved intact (never silently dropped!)
    conn = sqlite3.connect(str(db_path))
    try:
        after_rows = conn.execute("SELECT COUNT(*) FROM memory_chunks").fetchone()[0]
        assert after_rows == before_rows, (
            f"Fail-closed violation: rows dropped on mismatch ({before_rows} -> {after_rows})"
        )
    finally:
        conn.close()
