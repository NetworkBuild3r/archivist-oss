"""Unified Archivist v3 CLI entrypoint (INIT-024/SPEC-005, SPEC-007, SPEC-009).

Keeps top-level imports strictly to Python stdlib + ``archivist.__version__``
so ``archivist mcp`` / ``archivist-mcp`` and ``archivist --version`` never
import ONNX, numpy, or MCP server internals on the hot ``stdio`` shim path.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from archivist import __version__


def mcp_entrypoint(argv: list[str] | None = None) -> int:
    """Console script entrypoint ``archivist-mcp`` — ultra-fast ``stdio`` shim."""
    from archivist.app.stdio_shim import main as shim_main

    return shim_main(argv)


def _open_store(db_path: Path | None, *, offline_embed: bool = False) -> Any:
    from archivist.storage.local_store import LocalMemoryStore

    backend = os.environ.get("ARCHIVIST_LOCAL_VECTOR_BACKEND", "sqlite-vec").strip()
    offline = offline_embed or os.environ.get(
        "ARCHIVIST_LOCAL_EMBED_OFFLINE", ""
    ).strip().lower() in (
        "1",
        "true",
        "yes",
    )
    return LocalMemoryStore(
        db_path=db_path,
        vector_backend=backend,
        offline_deterministic=offline,
    )


def _cmd_mcp(args: argparse.Namespace) -> int:
    from archivist.app.stdio_shim import run_stdio_bridge

    return run_stdio_bridge(
        socket_path=args.socket,
        db_path=args.db,
        embed_url=args.embed_url or "",
        offline_embed=bool(args.offline_embed),
    )


def _cmd_daemon(args: argparse.Namespace) -> int:
    from archivist.app.daemon import main as daemon_main

    forwarded: list[str] = []
    if args.socket:
        forwarded.extend(["--socket", str(args.socket)])
    if args.db:
        forwarded.extend(["--db", str(args.db)])
    if args.embed_url:
        forwarded.extend(["--embed-url", str(args.embed_url)])
    if args.vector_backend:
        forwarded.extend(["--vector-backend", str(args.vector_backend)])
    if args.offline_embed:
        forwarded.append("--offline-embed")
    return daemon_main(forwarded)


def _cmd_init(args: argparse.Namespace) -> int:
    from archivist.cli.init_cmd import init_ide

    res = init_ide(
        target=args.ide,
        home_dir=args.home,
        project_dir=args.project_dir,
        command=args.command,
        dry_run=bool(args.dry_run),
    )
    sys.stdout.write(json.dumps(res, indent=2) + "\n")
    return 0


def _cmd_auth(args: argparse.Namespace) -> int:
    from archivist.cli.auth_cmd import run_auth_cli

    return run_auth_cli(args)


def _cmd_doctor(args: argparse.Namespace) -> int:
    from archivist.cli.init_cmd import run_doctor

    res = run_doctor(db_path=args.db, socket_path=args.socket, home_dir=args.home)
    if args.json:
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
    else:
        status = "OK" if res["ok"] else "ISSUES DETECTED"
        sys.stdout.write(f"Archivist Doctor ({res['version']}): {status}\n")
        for chk in res["checks"]:
            mark = "PASS" if chk["ok"] else "FAIL"
            sys.stdout.write(f"  [{mark}] {chk['name']}: {chk['detail']}\n")
    return 0 if res["ok"] else 1


def _cmd_inspect(args: argparse.Namespace) -> int:
    from archivist.cli.inspect_cmd import export_shared_jsonl, render_memories_markdown

    store = _open_store(args.db, offline_embed=bool(args.offline_embed))
    try:
        if args.export:
            res = export_shared_jsonl(store, Path(args.export), scope=args.scope)
            sys.stdout.write(json.dumps(res, indent=2) + "\n")
            return 0
        inv = store.inspect_memories(
            scope=args.scope,
            memory_id=args.memory_id,
            limit=args.limit,
        )
        if args.format == "json":
            sys.stdout.write(json.dumps(inv, indent=2, ensure_ascii=False) + "\n")
        else:
            sys.stdout.write(render_memories_markdown(inv))
        return 0
    finally:
        store.close()


def _cmd_import(args: argparse.Namespace) -> int:
    from archivist.cli.import_cmd import import_source

    store = _open_store(args.db, offline_embed=bool(args.offline_embed))
    try:
        res = import_source(
            store,
            Path(args.source),
            fmt=args.format,
            scope=args.scope,
        )
        sys.stdout.write(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
        return 0
    finally:
        store.close()


def _cmd_hook(args: argparse.Namespace) -> int:
    from archivist.cli.hooks import (
        run_passive_capture_hook,
        run_session_start_hook,
        run_subagent_start_hook,
        run_subagent_stop_hook,
    )
    from archivist.security.trust_tiers import RequestContext

    store = _open_store(args.db, offline_embed=bool(args.offline_embed))
    try:
        if args.event == "session-start":
            res = run_session_start_hook(store, scope=args.scope, max_tokens=args.max_tokens)
        elif args.event == "subagent-start":
            res = run_subagent_start_hook(
                store,
                branch_id=args.branch,
                scope=args.scope,
                parent_branch=args.parent_branch,
                owner_agent_id=args.agent_id,
                max_tokens=args.max_tokens,
            )
        elif args.event == "subagent-stop":
            if not args.branch:
                sys.stderr.write("error: --branch is required for subagent-stop hook\n")
                return 2
            payload = args.input_text
            if payload is None and not sys.stdin.isatty():
                payload = sys.stdin.read(262_144)
            uid = os.getuid() if hasattr(os, "getuid") else 0
            ctx = RequestContext.for_local_uid(uid, source_client="hook-subagent-stop")
            tests_passed: bool | None = None
            if args.tests_passed:
                tests_passed = True
            elif args.tests_failed:
                tests_passed = False
            res = run_subagent_stop_hook(
                store,
                branch_id=args.branch,
                tests_passed=tests_passed,
                payload_text=payload or "",
                require_verified=bool(args.require_verified),
                ctx=ctx,
            )
        else:
            payload = args.input_text
            if payload is None and not sys.stdin.isatty():
                # Bound hook stdin to 256 KiB so multi-MB transcripts cannot blow the <100ms budget.
                payload = sys.stdin.read(262_144)
            uid = os.getuid() if hasattr(os, "getuid") else 0
            ctx = RequestContext.for_local_uid(uid, source_client=f"hook-{args.event}")
            hook_label = "PreCompact" if args.event == "pre-compact" else "Stop"
            res = run_passive_capture_hook(
                store,
                hook_name=hook_label,
                payload_text=payload or "",
                scope=args.scope,
                branch_id=args.branch,
                ctx=ctx,
            )
        sys.stdout.write(json.dumps(res, ensure_ascii=False) + "\n")
        return 0
    finally:
        store.close()


def _cmd_branch(args: argparse.Namespace) -> int:
    from archivist.lifecycle.branching import diff_branch, merge_branch

    action = getattr(args, "branch_action", None)
    if not action:
        sys.stderr.write("error: branch subcommand required (fork|list|diff|merge|discard)\n")
        return 2
    store = _open_store(args.db, offline_embed=bool(args.offline_embed))
    try:
        if action == "fork":
            rec = store.fork_branch(
                args.branch_id,
                scope=args.scope or "user:global",
                parent_branch=args.parent,
                owner_agent_id=args.agent_id,
            )
            sys.stdout.write(json.dumps(rec.to_dict(), indent=2, ensure_ascii=False) + "\n")
            return 0
        if action == "list":
            rows = [b.to_dict() for b in store.list_branches(scope=args.scope, status=args.status)]
            sys.stdout.write(
                json.dumps({"count": len(rows), "branches": rows}, indent=2, ensure_ascii=False)
                + "\n"
            )
            return 0
        if action == "diff":
            d = diff_branch(store, args.branch_id, allow_untrusted=bool(args.allow_untrusted))
            if args.format == "md":
                sys.stdout.write(d.to_markdown() + "\n")
            else:
                sys.stdout.write(json.dumps(d.to_dict(), indent=2, ensure_ascii=False) + "\n")
            return 0
        if action == "merge":
            if args.verified:
                store.mark_branch_verification(args.branch_id, "verified_by_test")
            elif args.failed:
                store.mark_branch_verification(args.branch_id, "failed_test")
            res = merge_branch(
                store,
                args.branch_id,
                require_verified=bool(args.require_verified),
                allow_untrusted=bool(args.allow_untrusted),
                auto_discard_on_fail=bool(args.auto_discard_on_fail),
            )
            sys.stdout.write(json.dumps(res.to_dict(), indent=2, ensure_ascii=False) + "\n")
            return 0 if res.status == "merged" else 1
        if action == "discard":
            res = store.discard_branch(args.branch_id)
            sys.stdout.write(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
            return 0 if res.get("found") else 1
        return 2
    finally:
        store.close()


def _cmd_demo(args: argparse.Namespace) -> int:
    from archivist.cli.demo_cmd import format_demo_report, run_demo

    res = run_demo(db_path=args.db, offline_embed=True)
    if args.json:
        sys.stdout.write(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(format_demo_report(res))
    return 0


def _cmd_consolidate(args: argparse.Namespace) -> int:
    """Run one opt-in Wave 3B session consolidation pass via StorageRepository."""
    import asyncio

    from archivist.lifecycle.consolidator import AsyncSessionConsolidator, ConsolidatorConfig
    from archivist.storage.repository import create_storage_repository

    async def _run() -> dict[str, Any]:
        repo = create_storage_repository(
            backend=args.backend or None,
            db_path=args.db,
        )
        await repo.initialize()
        try:
            cfg = ConsolidatorConfig.from_settings()
            if args.enable:
                cfg = ConsolidatorConfig(
                    enabled=True,
                    batch_size=cfg.batch_size,
                    debounce_seconds=cfg.debounce_seconds,
                    session_token_budget=cfg.session_token_budget,
                    daily_token_budget=cfg.daily_token_budget,
                    claim_ttl_seconds=cfg.claim_ttl_seconds,
                    max_retries=cfg.max_retries,
                )
            consolidator = AsyncSessionConsolidator(repo, config=cfg)
            backend_label = (
                "postgres" if type(repo).__name__.lower().startswith("postgres") else "sqlite"
            )
            if args.status:
                return {
                    "enabled": cfg.enabled,
                    "backend": backend_label,
                    "tenant_id": args.tenant,
                    "scope_id": args.scope,
                }
            res = await consolidator.run_once(
                tenant_id=args.tenant,
                scope_id=args.scope,
                session_id=args.session or None,
            )
            return {
                "backend": backend_label,
                "enabled": cfg.enabled,
                "claimed": res.claimed_count,
                "processed": res.processed_chunks,
                "skipped_reason": res.skipped_reason,
                "summaries_updated": res.summaries_updated,
                "entities_upserted": res.entities_upserted,
                "facts_created": res.facts_upserted,
                "facts_superseded": res.supersessions_applied,
                "relationships_upserted": res.relationships_upserted,
                "supersessions_blocked": res.supersessions_blocked,
            }
        finally:
            await repo.close()

    payload = asyncio.run(_run())
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="archivist",
        description="Archivist v3 — single-file local & fleet memory server for AI coding agents",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"archivist {__version__}",
    )
    sub = parser.add_subparsers(dest="subcommand")

    # archivist mcp
    p_mcp = sub.add_parser("mcp", help="Run lightweight stdio MCP shim connecting to archivistd")
    p_mcp.add_argument("--socket", type=Path, default=None)
    p_mcp.add_argument("--db", type=Path, default=None)
    p_mcp.add_argument("--embed-url", default="")
    p_mcp.add_argument("--offline-embed", action="store_true")
    p_mcp.set_defaults(func=_cmd_mcp)

    # archivist daemon
    p_daemon = sub.add_parser("daemon", help="Run local archivistd Unix socket daemon")
    p_daemon.add_argument("--socket", type=Path, default=None)
    p_daemon.add_argument("--db", type=Path, default=None)
    p_daemon.add_argument("--embed-url", default="")
    p_daemon.add_argument(
        "--vector-backend", choices=["sqlite-vec", "usearch"], default="sqlite-vec"
    )
    p_daemon.add_argument("--offline-embed", action="store_true")
    p_daemon.set_defaults(func=_cmd_daemon)

    # archivist init
    p_init = sub.add_parser("init", help="Install Archivist MCP config and passive hooks for IDEs")
    p_init.add_argument(
        "ide", nargs="?", default="auto", choices=["cursor", "claude", "codex", "openclaw", "auto"]
    )
    p_init.add_argument("--home", type=Path, default=None)
    p_init.add_argument("--project-dir", type=Path, default=None)
    p_init.add_argument("--command", default="uvx")
    p_init.add_argument("--dry-run", action="store_true")
    p_init.set_defaults(func=_cmd_init)

    # archivist doctor
    p_doc = sub.add_parser(
        "doctor", help="Check Python, ONNX cache, socket 0600, DB, and IDE configs"
    )
    p_doc.add_argument("--db", type=Path, default=None)
    p_doc.add_argument("--socket", type=Path, default=None)
    p_doc.add_argument("--home", type=Path, default=None)
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

    # archivist inspect
    p_ins = sub.add_parser(
        "inspect", help="Inspect stored memories as Markdown/JSON or export JSONL"
    )
    p_ins.add_argument("--scope", default=None)
    p_ins.add_argument("--memory-id", default=None)
    p_ins.add_argument("--format", choices=["md", "json"], default="md")
    p_ins.add_argument("--export", default=None, help="Export sanitized memories to JSONL path")
    p_ins.add_argument("--limit", type=int, default=50)
    p_ins.add_argument("--db", type=Path, default=None)
    p_ins.add_argument("--offline-embed", action="store_true")
    p_ins.set_defaults(func=_cmd_inspect)

    # archivist import
    p_imp = sub.add_parser(
        "import", help="Import Mem0 JSON, CLAUDE.md, AGENTS.md, or .cursor/rules/*.mdc"
    )
    p_imp.add_argument("source", help="File or directory to import")
    p_imp.add_argument("--format", choices=["auto", "markdown", "mdc", "mem0-json"], default="auto")
    p_imp.add_argument("--scope", default=None)
    p_imp.add_argument("--db", type=Path, default=None)
    p_imp.add_argument("--offline-embed", action="store_true")
    p_imp.set_defaults(func=_cmd_import)

    # archivist hook
    p_hook = sub.add_parser("hook", help="Run zero-LLM deterministic IDE lifecycle hooks")
    p_hook.add_argument(
        "event",
        choices=["session-start", "pre-compact", "stop", "subagent-start", "subagent-stop"],
    )
    p_hook.add_argument("--scope", default=None)
    p_hook.add_argument("--max-tokens", type=int, default=300)
    p_hook.add_argument("--input-text", default=None)
    p_hook.add_argument("--branch", default=None, help="Speculative branch ID for subagent hooks")
    p_hook.add_argument("--parent-branch", default="main")
    p_hook.add_argument("--agent-id", default="subagent")
    p_hook.add_argument("--tests-passed", action="store_true")
    p_hook.add_argument("--tests-failed", action="store_true")
    p_hook.add_argument("--require-verified", action="store_true")
    p_hook.add_argument("--db", type=Path, default=None)
    p_hook.add_argument("--offline-embed", action="store_true")
    p_hook.set_defaults(func=_cmd_hook)

    # archivist branch (INIT-040/SPEC-004)
    p_br = sub.add_parser(
        "branch", help="Manage zero-copy speculative memory branches (Git worktrees for memory)"
    )
    br_sub = p_br.add_subparsers(dest="branch_action")

    p_br_fork = br_sub.add_parser("fork", help="Create an O(1) speculative memory branch")
    p_br_fork.add_argument("branch_id")
    p_br_fork.add_argument("--scope", default="user:global")
    p_br_fork.add_argument("--parent", default="main")
    p_br_fork.add_argument("--agent-id", default="local")
    p_br_fork.add_argument("--db", type=Path, default=None)
    p_br_fork.add_argument("--offline-embed", action="store_true")
    p_br_fork.set_defaults(func=_cmd_branch)

    p_br_list = br_sub.add_parser("list", help="List speculative memory branches")
    p_br_list.add_argument("--scope", default=None)
    p_br_list.add_argument("--status", default=None)
    p_br_list.add_argument("--db", type=Path, default=None)
    p_br_list.add_argument("--offline-embed", action="store_true")
    p_br_list.set_defaults(func=_cmd_branch)

    p_br_diff = br_sub.add_parser("diff", help="Compute 3-way diff and conflicts for a branch")
    p_br_diff.add_argument("branch_id")
    p_br_diff.add_argument("--format", choices=["json", "md"], default="md")
    p_br_diff.add_argument("--allow-untrusted", action="store_true")
    p_br_diff.add_argument("--db", type=Path, default=None)
    p_br_diff.add_argument("--offline-embed", action="store_true")
    p_br_diff.set_defaults(func=_cmd_branch)

    p_br_merge = br_sub.add_parser("merge", help="CI-gated 3-tier merge of a branch into parent")
    p_br_merge.add_argument("branch_id")
    p_br_merge.add_argument("--verified", action="store_true")
    p_br_merge.add_argument("--failed", action="store_true")
    p_br_merge.add_argument("--require-verified", action="store_true")
    p_br_merge.add_argument("--allow-untrusted", action="store_true")
    p_br_merge.add_argument("--auto-discard-on-fail", action="store_true")
    p_br_merge.add_argument("--db", type=Path, default=None)
    p_br_merge.add_argument("--offline-embed", action="store_true")
    p_br_merge.set_defaults(func=_cmd_branch)

    p_br_discard = br_sub.add_parser("discard", help="Atomically purge a speculative branch")
    p_br_discard.add_argument("branch_id")
    p_br_discard.add_argument("--db", type=Path, default=None)
    p_br_discard.add_argument("--offline-embed", action="store_true")
    p_br_discard.set_defaults(func=_cmd_branch)

    # archivist demo (INIT-040/SPEC-004)
    p_demo = sub.add_parser(
        "demo",
        help="Run a 45-second offline multi-agent branching, prompt-cache & CI-gate demo",
    )
    p_demo.add_argument("--db", type=Path, default=None)
    p_demo.add_argument("--json", action="store_true")
    p_demo.set_defaults(func=_cmd_demo)

    # archivist consolidate
    p_cons = sub.add_parser(
        "consolidate",
        help="Run one opt-in Wave 3B async session consolidation pass (SPEC-014)",
    )
    p_cons.add_argument("--tenant", default="local")
    p_cons.add_argument("--scope", default="user:global")
    p_cons.add_argument("--session", default=None)
    p_cons.add_argument("--backend", choices=["sqlite", "postgres"], default=None)
    p_cons.add_argument("--db", type=Path, default=None)
    p_cons.add_argument("--enable", action="store_true", help="Force-enable for this pass")
    p_cons.add_argument("--status", action="store_true", help="Print consolidator status only")
    p_cons.set_defaults(func=_cmd_consolidate)

    # archivist auth (INIT-028/SPEC-004)
    p_auth = sub.add_parser(
        "auth",
        help="Manage zero-trust principals, agent keys, enrollments, and namespace grants",
    )
    auth_sub = p_auth.add_subparsers(dest="auth_action")

    p_init_owner = auth_sub.add_parser(
        "init-owner", help="Bootstrap an owner principal and admin key"
    )
    p_init_owner.add_argument("--principal-id", required=True)
    p_init_owner.add_argument("--display-name", default=None)
    p_init_owner.add_argument("--ttl-days", type=int, default=90)
    p_init_owner.add_argument("--allow-external", action="store_true", default=True)
    p_init_owner.add_argument("--db", type=Path, default=None)
    p_init_owner.set_defaults(func=_cmd_auth)

    p_mint = auth_sub.add_parser("mint-token", help="Mint a scoped agent/admin bearer credential")
    p_mint.add_argument("--actor", required=True, help="Owner principal ID performing the mint")
    p_mint.add_argument("--principal-id", required=True)
    p_mint.add_argument("--display-name", default=None)
    p_mint.add_argument("--role", default="worker_agent")
    p_mint.add_argument("--token-kind", choices=["agent", "admin"], default="agent")
    p_mint.add_argument("--ttl-days", type=int, default=90)
    p_mint.add_argument("--idle-timeout-days", type=int, default=30)
    p_mint.add_argument("--allow-external", action="store_true")
    p_mint.add_argument("--ceiling", default="", help="Comma-separated namespace ceiling globs")
    p_mint.add_argument("--db", type=Path, default=None)
    p_mint.set_defaults(func=_cmd_auth)

    p_enroll = auth_sub.add_parser(
        "enroll", help="Exchange a 1-time arch_en_ token for an arch_ag_ key"
    )
    p_enroll.add_argument("--token", required=True)
    p_enroll.add_argument(
        "--url", default=None, help="Remote Archivist server URL (uses POST /auth/enroll)"
    )
    p_enroll.add_argument("--external", action="store_true")
    p_enroll.add_argument("--db", type=Path, default=None)
    p_enroll.set_defaults(func=_cmd_auth)

    p_grant = auth_sub.add_parser("grant", help="Grant dynamic namespace access to a principal")
    p_grant.add_argument("--actor", required=True)
    p_grant.add_argument("--principal-id", required=True)
    p_grant.add_argument("--namespace", required=True)
    p_grant.add_argument("--permissions", default="read,write")
    p_grant.add_argument("--ttl-days", type=int, default=None)
    p_grant.add_argument("--delegatable", action="store_true")
    p_grant.add_argument("--reason", default="")
    p_grant.add_argument("--db", type=Path, default=None)
    p_grant.set_defaults(func=_cmd_auth)

    p_revoke = auth_sub.add_parser("revoke", help="Revoke a principal (optionally cascading)")
    p_revoke.add_argument("--actor", required=True)
    p_revoke.add_argument("--principal-id", required=True)
    p_revoke.add_argument("--cascade", action="store_true")
    p_revoke.add_argument("--reason", default="")
    p_revoke.add_argument("--db", type=Path, default=None)
    p_revoke.set_defaults(func=_cmd_auth)

    p_auth_inspect = auth_sub.add_parser("inspect", help="Inspect a principal's keys and grants")
    p_auth_inspect.add_argument("--actor", required=True)
    p_auth_inspect.add_argument("--principal-id", default=None)
    p_auth_inspect.add_argument("--db", type=Path, default=None)
    p_auth_inspect.set_defaults(func=_cmd_auth)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Main CLI entrypoint for ``archivist``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
