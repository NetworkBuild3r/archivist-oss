"""Zero-schema-token MCP Resources & Prompts (INIT-024/SPEC-008).

Resources (5):
- ``archivist://index/{scope}``
- ``archivist://{scope}/memory/{id}``
- ``archivist://health``
- ``archivist://stats/savings``
- ``archivist://docs/{topic}``

Prompts (3):
- ``bootstrap-session``
- ``save-session-lessons``
- ``audit-contradictions``
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
from typing import Any
from urllib.parse import unquote

from mcp.types import (
    GetPromptResult,
    Prompt,
    PromptArgument,
    PromptMessage,
    Resource,
    ResourceTemplate,
    TextContent,
)
from pydantic import AnyUrl

from archivist import __version__
from archivist.app.handlers.scope_resolver import resolve_read_scopes, resolve_write_scope
from archivist.app.handlers.tools_docs import list_bundled_doc_topics, read_bundled_doc
from archivist.app.handlers.v3_coding import (
    _resolve_tenant_id,
    _v3_repository_enabled,
    get_local_store,
    get_storage_repository,
)

# ---------------------------------------------------------------------------
# Resource & ResourceTemplate definitions
# ---------------------------------------------------------------------------


def get_static_resources() -> list[Resource]:
    """Static concrete resources advertised via ``resources/list``."""
    return [
        Resource(
            uri=AnyUrl("archivist://health"),
            name="Archivist Health",
            description="Local store health, model metadata, and scope summary.",
            mimeType="application/json",
        ),
        Resource(
            uri=AnyUrl("archivist://stats/savings"),
            name="Archivist Token Savings",
            description="Stored memory volume and token-budget efficiency statistics.",
            mimeType="application/json",
        ),
        Resource(
            uri=AnyUrl("archivist://docs/skill"),
            name="Archivist Reference Docs",
            description="Bundled Archivist MCP skill documentation.",
            mimeType="text/markdown",
        ),
        Resource(
            uri=AnyUrl("archivist://index/all"),
            name="Archivist Scope Index",
            description="Inventory of recent memories across all scopes.",
            mimeType="application/json",
        ),
        Resource(
            uri=AnyUrl("archivist://namespaces"),
            name="Archivist Accessible Namespaces",
            description="Namespaces accessible to the authenticated principal (static + dynamic grants).",
            mimeType="application/json",
        ),
        Resource(
            uri=AnyUrl("archivist://branches"),
            name="Archivist Speculative Memory Branches",
            description="Active and recent speculative memory branches visible to the caller.",
            mimeType="application/json",
        ),
    ]


def get_resource_templates() -> list[ResourceTemplate]:
    """URI templates advertised via ``resources/templates/list``."""
    return [
        ResourceTemplate(
            uriTemplate="archivist://index/{scope}",
            name="Scope Memory Index",
            description="List memories in a specific scope (or 'all').",
            mimeType="application/json",
        ),
        ResourceTemplate(
            uriTemplate="archivist://memory/{scope}/{id}",
            name="Single Memory Record",
            description="Read full content, provenance, and trust tier for one memory (RFC-3986 path form).",
            mimeType="application/json",
        ),
        ResourceTemplate(
            uriTemplate="archivist://{scope}/memory/{id}",
            name="Single Memory Record (Legacy Alias)",
            description="Legacy URI alias for reading one memory record (use archivist://memory/{scope}/{id} for colon-prefixed scopes).",
            mimeType="application/json",
        ),
        ResourceTemplate(
            uriTemplate="archivist://docs/{topic}",
            name="Bundled Reference Documentation",
            description="Read bundled documentation by topic (skill, reference, overview, or section).",
            mimeType="text/markdown",
        ),
        ResourceTemplate(
            uriTemplate="archivist://branch/{branch_id}/diff",
            name="Memory Branch 3-Way Diff",
            description="Compute 3-way diff, firewall taint check, and conflicts for a memory branch.",
            mimeType="application/json",
        ),
    ]


def _authorize_resource_read(
    scope: str | None,
) -> tuple[dict[str, Any] | None, list[str] | None]:
    """Enforce caller authorization for MCP resource reads (INIT-036/SPEC-002).

    Returns ``(error_payload, allowed_scopes)``:
    - ``error_payload`` is non-None when access is denied (fail closed).
    - ``allowed_scopes`` is ``None`` when unrestricted (permissive local mode or
      wildcard/owner read), or a list of readable namespace/scope patterns when
      filtering a wildcard ``all`` / ``*`` resource read under active RBAC / zero-trust.
    """
    from archivist.app.handlers.scope_resolver import get_request_context
    from archivist.core.rbac import (
        check_access,
        is_permissive_mode,
        list_accessible_namespaces,
    )

    ctx = get_request_context()
    if ctx.principal_revoked:
        return (
            {
                "error": "access_denied",
                "reason": f"Principal '{ctx.principal_id}' is revoked",
            },
            None,
        )

    if is_permissive_mode():
        return None, None

    caller = (ctx.principal_id or "").strip()
    if not caller:
        return (
            {
                "error": "access_denied",
                "reason": "Authenticated caller identity is required to read resources.",
            },
            None,
        )

    if scope is not None and scope not in ("", "all", "*"):
        pol = check_access(caller, "read", scope, ctx=ctx)
        if not pol.allowed:
            return (
                {
                    "error": "access_denied",
                    "reason": pol.reason or f"Access denied for read on scope '{scope}'",
                },
                None,
            )
        return None, [scope]

    # Wildcard scope (all / * / None): allow unrestricted only for wildcard/owner holders;
    # otherwise restrict strictly to caller's readable namespaces.
    if check_access(caller, "read", "*", ctx=ctx).allowed:
        return None, None

    accessible = [
        entry["namespace"]
        for entry in list_accessible_namespaces(caller, ctx=ctx)
        if entry.get("can_read")
    ]
    if not accessible:
        return (
            {
                "error": "access_denied",
                "reason": f"Caller '{caller}' has no readable scopes.",
            },
            None,
        )
    return None, accessible


def _scope_matches_allowed(scope_id: str, allowed_scopes: list[str] | None) -> bool:
    if allowed_scopes is None:
        return True
    return any(fnmatch.fnmatchcase(scope_id, pat) for pat in allowed_scopes)


def _repo_stats_payload_from_chunks(
    repo: Any,
    chunks: list[Any],
    *,
    allowed_scopes: list[str] | None,
) -> dict[str, Any]:
    """Compute scoped stats payload from repository chunks (INIT-039/SPEC-004)."""
    from archivist.security.trust_tiers import TrustTier

    scopes_count: dict[str, int] = {}
    active = 0
    quarantined = 0
    suppressed = 0
    total_tokens = 0
    for c in chunks:
        sid = str(getattr(c, "scope_id", ""))
        if not _scope_matches_allowed(sid, allowed_scopes):
            continue
        is_sup = bool(getattr(c, "suppressed", False))
        is_superseded = bool(getattr(c, "superseded_at", None))
        tier = str(getattr(c, "trust_tier", ""))
        if is_sup:
            suppressed += 1
            continue
        if is_superseded:
            continue
        if tier == TrustTier.T3_QUARANTINED.value:
            quarantined += 1
            continue
        active += 1
        total_tokens += int(getattr(c, "token_count", 0) or 0)
        scopes_count[sid] = scopes_count.get(sid, 0) + 1

    payload: dict[str, Any] = {
        "status": "ok",
        "backend": type(repo).__name__,
        "active_memories": active,
        "quarantined_memories": quarantined,
        "suppressed_memories": suppressed,
        "total_stored_tokens": total_tokens,
        "scopes": scopes_count,
    }
    if hasattr(repo, "db_path"):
        payload["db_path"] = str(repo.db_path)
    return payload


def _repo_compact_index_from_inventory(
    inv: Any,
    *,
    scope: str | None,
    allowed_scopes: list[str] | None,
    limit: int = 20,
    top_entities: list[str] | None = None,
) -> dict[str, Any]:
    """Render a compact, quarantine-safe framed index from repository inventory."""
    from archivist.security.firewall import frame_index_markdown, sanitize_index_label

    eff_limit = max(1, min(int(limit), 50))
    filtered_chunks = [
        c
        for c in (inv.chunks or [])
        if _scope_matches_allowed(str(c.scope_id), allowed_scopes)
        and str(c.trust_tier) != "T3_QUARANTINED"
    ][:eff_limit]

    compact_entries: list[dict[str, Any]] = []
    for c in filtered_chunks:
        raw_summary = str(c.l0 or c.content or "")
        safe_summary = sanitize_index_label(raw_summary, max_len=120) or "[memory]"
        compact_entries.append(
            {
                "id": str(c.id),
                "uri": f"archivist://memory/{c.scope_id}/{c.id}",
                "scope": str(c.scope_id),
                "kind": str(c.kind),
                "trust_tier": str(c.trust_tier),
                "summary": safe_summary,
                "created_at": str(c.ingested_at or ""),
            }
        )

    safe_entities = [
        e for e in (sanitize_index_label(x, max_len=48) for x in (top_entities or ())) if e
    ][:12]
    lines = [
        f"Scope: {scope or '*'} | Active: {len(compact_entries)} | Quarantined: {int(inv.quarantined_chunks)}"
    ]
    if safe_entities:
        lines.append("Entities: " + ", ".join(safe_entities))
    for entry in compact_entries[:12]:
        lines.append(f"- [{entry['kind']}] {entry['summary']} ({entry['id']})")

    return {
        "scope": scope or "*",
        "total_shown": len(compact_entries),
        "quarantined_count": int(inv.quarantined_chunks),
        "entities": safe_entities,
        "memories": compact_entries,
        "framed_index": frame_index_markdown("\n".join(lines), scope=scope or "*"),
    }


def _repo_chunk_to_resource_dict(chunk: Any) -> dict[str, Any]:
    return {
        "id": str(chunk.id),
        "scope": str(chunk.scope_id),
        "text": str(chunk.content),
        "l0": str(chunk.l0),
        "l1": str(chunk.l1),
        "l2": str(chunk.content),
        "kind": str(chunk.kind),
        "tags": list(chunk.tags or ()),
        "trust_tier": str(chunk.trust_tier),
        "actor": str(chunk.actor_id),
        "source_client": str(chunk.source_client),
        "created_at": str(chunk.ingested_at),
        "updated_at": str(chunk.updated_at or chunk.ingested_at),
        "valid_at": chunk.valid_from,
        "valid_from": chunk.valid_from,
        "invalid_at": chunk.valid_to,
        "valid_to": chunk.valid_to,
        "superseded_at": chunk.superseded_at,
        "suppressed": bool(chunk.suppressed),
        "quarantine_reasons": list(chunk.quarantine_reasons or ()),
    }


def _sync_sqlite_repo_or_none() -> Any | None:
    """Return active SqliteRepository synchronously when repo mode is enabled."""
    import archivist.app.handlers.v3_coding as v3_coding

    repo = v3_coding._STORAGE_REPO
    if repo is not None and hasattr(repo, "_list_scope_inventory_sync"):
        return repo
    return None


def _sqlite_repo_top_entities(
    repo: Any,
    tenant_id: str,
    scope: str | None,
    allowed_scopes: list[str] | None,
) -> list[str]:
    try:
        with repo._read_lock:
            rconn = repo._rconn()
            if scope:
                rows = rconn.execute(
                    "SELECT name, scope_id FROM v3_entities "
                    "WHERE tenant_id = ? AND scope_id = ? AND mention_count > 0 "
                    "ORDER BY mention_count DESC LIMIT 20",
                    (tenant_id, scope),
                ).fetchall()
            else:
                rows = rconn.execute(
                    "SELECT name, scope_id FROM v3_entities "
                    "WHERE tenant_id = ? AND mention_count > 0 "
                    "ORDER BY mention_count DESC LIMIT 40",
                    (tenant_id,),
                ).fetchall()
        return [
            str(r["name"])
            for r in rows
            if _scope_matches_allowed(str(r["scope_id"]), allowed_scopes)
        ][:12]
    except Exception:
        return []


def _format_health_payload(payload: dict[str, Any]) -> str:
    from archivist.app.handlers.scope_resolver import get_request_context
    from archivist.core.rbac import is_permissive_mode

    ctx = get_request_context()
    # Never expose local filesystem db_path to non-admin callers in strict mode.
    if not is_permissive_mode() and not getattr(ctx, "is_admin", False):
        payload.pop("db_path", None)
    payload["version"] = __version__
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _format_savings_payload(stats: dict[str, Any]) -> str:
    active = int(stats.get("active_memories", 0))
    stored_tokens = int(stats.get("total_stored_tokens", 0))
    estimated_l0_tokens = active * 25
    savings_pct = (
        round((1.0 - (estimated_l0_tokens / stored_tokens)) * 100.0, 1)
        if stored_tokens > 0
        else 0.0
    )
    return json.dumps(
        {
            "active_memories": active,
            "total_stored_tokens": stored_tokens,
            "estimated_l0_index_tokens": estimated_l0_tokens,
            "estimated_tier_savings_pct": max(0.0, savings_pct),
            "schema_profile": "coding",
            "schema_tools": 5,
        },
        indent=2,
        ensure_ascii=False,
    )


def _finalize_memory_record_response(
    record: dict[str, Any] | None,
    *,
    scope_clean: str,
    mem_id_clean: str,
) -> str:
    if record is None or (scope_clean and scope_clean != "*" and record["scope"] != scope_clean):
        return json.dumps(
            {
                "error": "memory_not_found",
                "scope": scope_clean,
                "memory_id": mem_id_clean,
            }
        )
    # Always verify authorization against the record's actual scope (blocks wildcard bypass).
    err_rec, _allowed_rec = _authorize_resource_read(record["scope"])
    if err_rec is not None:
        if not scope_clean or scope_clean == "*":
            # SECFIND-017: do not leak foreign scope names on wildcard ID probes.
            return json.dumps(
                {
                    "error": "access_denied",
                    "reason": "Access denied or memory not found",
                },
                indent=2,
                ensure_ascii=False,
            )
        return json.dumps(err_rec, indent=2, ensure_ascii=False)
    return json.dumps(record, indent=2, ensure_ascii=False)


def read_resource_uri(uri: str | AnyUrl) -> str:
    """Resolve any ``archivist://`` resource URI and return UTF-8 text payload."""
    raw = str(uri).strip()
    if not raw.startswith("archivist://"):
        raise ValueError(f"Unsupported resource URI scheme: {raw!r}")

    remainder = raw[len("archivist://") :]
    sync_repo = _sync_sqlite_repo_or_none()
    tenant_id = _resolve_tenant_id()

    # 1. archivist://health
    if remainder == "health":
        err, allowed_scopes = _authorize_resource_read(None)
        if err is not None:
            return json.dumps(err, indent=2, ensure_ascii=False)
        if sync_repo is not None:
            inv = sync_repo._list_scope_inventory_sync(
                tenant_id=tenant_id,
                scope_id=None,
                limit=5000,
                include_suppressed=True,
                include_quarantined=True,
            )
            payload = _repo_stats_payload_from_chunks(
                sync_repo, inv.chunks, allowed_scopes=allowed_scopes
            )
        else:
            store = get_local_store()
            payload = store.stats(allowed_scopes=allowed_scopes)
        return _format_health_payload(payload)

    # 1b. archivist://namespaces (INIT-029/SPEC-002 — zero-schema-token RBAC inventory)
    if remainder == "namespaces":
        from archivist.app.handlers.scope_resolver import get_request_context
        from archivist.core.rbac import get_namespace_for_agent, list_accessible_namespaces

        ctx = get_request_context()
        return json.dumps(
            {
                "principal_id": ctx.principal_id,
                "role": ctx.role,
                "auth_method": ctx.auth_method,
                "default_namespace": get_namespace_for_agent(ctx.principal_id),
                "accessible_namespaces": list_accessible_namespaces(ctx.principal_id, ctx=ctx),
            },
            indent=2,
            ensure_ascii=False,
        )

    # 1c. archivist://branches (INIT-040/SPEC-004 — zero-schema-token branch inventory)
    if remainder == "branches":
        err, allowed_scopes = _authorize_resource_read(None)
        if err is not None:
            return json.dumps(err, indent=2, ensure_ascii=False)
        store = get_local_store()
        branches = [
            b.to_dict()
            for b in store.list_branches()
            if _scope_matches_allowed(b.scope, allowed_scopes)
        ]
        return json.dumps(
            {"count": len(branches), "branches": branches},
            indent=2,
            ensure_ascii=False,
        )

    # 1d. archivist://branch/{branch_id}/diff (INIT-040/SPEC-004; hardened SECFIND-040)
    if remainder.startswith("branch/") and remainder.endswith("/diff"):
        from archivist.lifecycle.branching import diff_branch

        # Authenticate & verify revocation BEFORE any storage lookup (no pre-auth oracle).
        err_base, allowed_scopes = _authorize_resource_read(None)
        if err_base is not None:
            return json.dumps(err_base, indent=2, ensure_ascii=False)

        raw_bid = unquote(remainder[len("branch/") : -len("/diff")]).strip()
        store = get_local_store()
        try:
            br = store.get_branch(raw_bid)
        except ValueError:
            return json.dumps(
                {"error": "access_denied", "reason": "Access denied or branch not found"},
                indent=2,
                ensure_ascii=False,
            )
        if br is None or not _scope_matches_allowed(br.scope, allowed_scopes):
            # Enumeration-safe denial: never leak branch existence or foreign scope names.
            return json.dumps(
                {"error": "access_denied", "reason": "Access denied or branch not found"},
                indent=2,
                ensure_ascii=False,
            )
        diff = diff_branch(store, raw_bid)
        return json.dumps(diff.to_dict(), indent=2, ensure_ascii=False)

    # 2. archivist://stats/savings
    if remainder == "stats/savings":
        err, allowed_scopes = _authorize_resource_read(None)
        if err is not None:
            return json.dumps(err, indent=2, ensure_ascii=False)
        if sync_repo is not None:
            inv = sync_repo._list_scope_inventory_sync(
                tenant_id=tenant_id,
                scope_id=None,
                limit=5000,
                include_suppressed=True,
                include_quarantined=True,
            )
            stats = _repo_stats_payload_from_chunks(
                sync_repo, inv.chunks, allowed_scopes=allowed_scopes
            )
        else:
            store = get_local_store()
            stats = store.stats(allowed_scopes=allowed_scopes)
        return _format_savings_payload(stats)

    # 3. archivist://docs/{topic}
    if remainder.startswith("docs/"):
        topic = unquote(remainder[len("docs/") :]).strip() or "skill"
        doc_text = read_bundled_doc(topic)
        if doc_text is None:
            return json.dumps(
                {
                    "error": "doc_topic_not_found",
                    "topic": topic,
                    "available_topics": list_bundled_doc_topics(),
                }
            )
        return doc_text

    # 4. archivist://index/{scope} (INIT-036/SPEC-002 — authorized, compact, quarantine-safe)
    if remainder.startswith("index/"):
        scope_part = unquote(remainder[len("index/") :]).strip()
        scope_arg = None if scope_part in ("", "all", "*") else scope_part
        err, allowed_scopes = _authorize_resource_read(scope_arg)
        if err is not None:
            return json.dumps(err, indent=2, ensure_ascii=False)
        if sync_repo is not None:
            inv = sync_repo._list_scope_inventory_sync(
                tenant_id=tenant_id,
                scope_id=scope_arg,
                limit=200 if allowed_scopes is not None else 20,
                include_suppressed=False,
                include_quarantined=False,
            )
            ents = _sqlite_repo_top_entities(sync_repo, tenant_id, scope_arg, allowed_scopes)
            info = _repo_compact_index_from_inventory(
                inv, scope=scope_arg, allowed_scopes=allowed_scopes, limit=20, top_entities=ents
            )
        else:
            store = get_local_store()
            info = store.build_compact_index(
                scope=scope_arg,
                allowed_scopes=allowed_scopes,
                limit=20,
                include_quarantined=False,
            )
        return json.dumps(info, indent=2, ensure_ascii=False)

    # 5. archivist://memory/{scope}/{id} (primary) or archivist://{scope}/memory/{id} (legacy)
    parsed_mem = _parse_memory_resource_remainder(remainder)
    if parsed_mem is not None:
        scope_clean, mem_id_clean = parsed_mem
        if scope_clean and scope_clean != "*":
            err, _allowed = _authorize_resource_read(scope_clean)
            if err is not None:
                return json.dumps(err, indent=2, ensure_ascii=False)
        if sync_repo is not None:
            chunk = sync_repo._get_chunk_sync(
                mem_id_clean, tenant_id=tenant_id, scope_id=None, include_suppressed=False
            )
            record = _repo_chunk_to_resource_dict(chunk) if chunk is not None else None
        else:
            store = get_local_store()
            record = store.get_memory(mem_id_clean)
        return _finalize_memory_record_response(
            record, scope_clean=scope_clean, mem_id_clean=mem_id_clean
        )

    raise ValueError(f"Unknown Archivist resource URI: {raw!r}")


def _parse_memory_resource_remainder(remainder: str) -> tuple[str, str] | None:
    """Parse ``memory/{scope}/{id}`` (RFC-3986 safe) or legacy ``{scope}/memory/{id}``."""
    if remainder.startswith("memory/"):
        rest = remainder[len("memory/") :]
        if "/" in rest:
            scope_part, mem_id = rest.rsplit("/", 1)
            scope_clean, mem_id_clean = unquote(scope_part).strip(), unquote(mem_id).strip()
            if scope_clean and mem_id_clean:
                return scope_clean, mem_id_clean
        return None
    marker = "/memory/"
    if marker in remainder:
        scope_part, mem_id = remainder.rsplit(marker, 1)
        scope_clean, mem_id_clean = unquote(scope_part).strip(), unquote(mem_id).strip()
        if scope_clean and mem_id_clean:
            return scope_clean, mem_id_clean
    return None


async def read_resource_uri_async(uri: str | AnyUrl) -> str:
    """Async MCP resource resolver supporting both SQLite and Postgres repositories (INIT-039/SPEC-004)."""
    raw = str(uri).strip()
    if not raw.startswith("archivist://"):
        raise ValueError(f"Unsupported resource URI scheme: {raw!r}")

    if not _v3_repository_enabled():
        return await asyncio.to_thread(read_resource_uri, uri)

    repo = await get_storage_repository()
    if repo is None or hasattr(repo, "_list_scope_inventory_sync"):
        return await asyncio.to_thread(read_resource_uri, uri)

    remainder = raw[len("archivist://") :]
    tenant_id = _resolve_tenant_id()

    if remainder == "health":
        err, allowed_scopes = _authorize_resource_read(None)
        if err is not None:
            return json.dumps(err, indent=2, ensure_ascii=False)
        inv = await repo.list_scope_inventory(
            tenant_id=tenant_id,
            scope_id=None,
            limit=5000,
            include_suppressed=True,
            include_quarantined=True,
        )
        payload = _repo_stats_payload_from_chunks(repo, inv.chunks, allowed_scopes=allowed_scopes)
        return _format_health_payload(payload)

    if remainder == "stats/savings":
        err, allowed_scopes = _authorize_resource_read(None)
        if err is not None:
            return json.dumps(err, indent=2, ensure_ascii=False)
        inv = await repo.list_scope_inventory(
            tenant_id=tenant_id,
            scope_id=None,
            limit=5000,
            include_suppressed=True,
            include_quarantined=True,
        )
        stats = _repo_stats_payload_from_chunks(repo, inv.chunks, allowed_scopes=allowed_scopes)
        return _format_savings_payload(stats)

    if remainder.startswith("index/"):
        scope_part = unquote(remainder[len("index/") :]).strip()
        scope_arg = None if scope_part in ("", "all", "*") else scope_part
        err, allowed_scopes = _authorize_resource_read(scope_arg)
        if err is not None:
            return json.dumps(err, indent=2, ensure_ascii=False)
        inv = await repo.list_scope_inventory(
            tenant_id=tenant_id,
            scope_id=scope_arg,
            limit=200 if allowed_scopes is not None else 20,
            include_suppressed=False,
            include_quarantined=False,
        )
        info = _repo_compact_index_from_inventory(
            inv, scope=scope_arg, allowed_scopes=allowed_scopes, limit=20
        )
        return json.dumps(info, indent=2, ensure_ascii=False)

    parsed_mem = _parse_memory_resource_remainder(remainder)
    if parsed_mem is not None:
        scope_clean, mem_id_clean = parsed_mem
        if scope_clean and scope_clean != "*":
            err, _allowed = _authorize_resource_read(scope_clean)
            if err is not None:
                return json.dumps(err, indent=2, ensure_ascii=False)
        chunk = await repo.get_chunk(mem_id_clean, tenant_id=tenant_id, include_suppressed=False)
        record = _repo_chunk_to_resource_dict(chunk) if chunk is not None else None
        return _finalize_memory_record_response(
            record, scope_clean=scope_clean, mem_id_clean=mem_id_clean
        )

    return await asyncio.to_thread(read_resource_uri, uri)


# ---------------------------------------------------------------------------
# Prompt definitions (3 zero-schema-token prompts)
# ---------------------------------------------------------------------------

PROMPTS: list[Prompt] = [
    Prompt(
        name="bootstrap-session",
        description="Load compact project context and key conventions at session start.",
        arguments=[
            PromptArgument(
                name="scope",
                description="Optional repository scope (auto-detected if omitted).",
                required=False,
            ),
            PromptArgument(
                name="task",
                description="Optional current task or question to focus retrieval.",
                required=False,
            ),
        ],
    ),
    Prompt(
        name="save-session-lessons",
        description="Distill durable decisions, pitfalls, and fixes from this session into memory.",
        arguments=[
            PromptArgument(
                name="scope",
                description="Optional repository scope (auto-detected if omitted).",
                required=False,
            ),
        ],
    ),
    Prompt(
        name="audit-contradictions",
        description="Audit stored memories for stale facts, contradictions, or quarantined items.",
        arguments=[
            PromptArgument(
                name="scope",
                description="Optional repository scope (auto-detected if omitted).",
                required=False,
            ),
        ],
    ),
]


def get_prompt_by_name(name: str, arguments: dict[str, Any] | None = None) -> GetPromptResult:
    """Render one of the 3 zero-schema-token MCP Prompts."""
    args = arguments or {}
    scope = resolve_write_scope(str(args.get("scope")) if args.get("scope") else None)

    if name == "bootstrap-session":
        task = str(args.get("task") or "project conventions, architecture decisions, and gotchas")
        store = get_local_store()
        read_scopes = resolve_read_scopes(scope)
        ctx = store.build_context(task, scopes=read_scopes, max_tokens=1500, limit=8)
        body = (
            f"Session bootstrap for scope `{scope}`.\n"
            f"Call `memory_context` as needed during work.\n\n"
            f"{ctx['context'] or '(No stored memories yet for this scope.)'}"
        )
        return GetPromptResult(
            description=f"Bootstrap context for {scope}",
            messages=[
                PromptMessage(role="user", content=TextContent(type="text", text=body)),
            ],
        )

    if name == "save-session-lessons":
        body = (
            f"Review this coding session for `{scope}` and persist only durable, reusable "
            "knowledge via `memory_save` (kind='decision', 'fact', or 'tip'):\n"
            "1. Architectural decisions and why alternatives were rejected.\n"
            "2. Non-obvious bug root causes, invariants, or build/test gotchas.\n"
            "3. User preferences that should persist across future sessions.\n"
            "Never save secrets, tokens, or transient one-off debugging noise."
        )
        return GetPromptResult(
            description=f"Save durable session lessons for {scope}",
            messages=[
                PromptMessage(role="user", content=TextContent(type="text", text=body)),
            ],
        )

    if name == "audit-contradictions":
        store = get_local_store()
        inv = store.inspect_memories(scope=scope, limit=30)
        body = (
            f"Audit stored memories for `{scope}` (active shown: {inv['total_shown']}, "
            f"quarantined: {inv['quarantined_count']}).\n"
            "Use `memory_inspect` to review items, flag superseded or conflicting facts, "
            "and call `memory_forget(memory_id=..., mode='suppress', reason=...)` on stale entries."
        )
        return GetPromptResult(
            description=f"Audit contradictions and quarantines in {scope}",
            messages=[
                PromptMessage(role="user", content=TextContent(type="text", text=body)),
            ],
        )

    raise ValueError(f"Unknown prompt: {name!r}")
