"""Consolidated broad-capability MCP tools (INIT-029/SPEC-002, SPEC-003, ADR-016).

Replaces 50+ fragmented micro-tools with 4 orthogonal core memory verbs
(plus 1 multi-agent ``memory_workflow`` tool in SPEC-003):

- ``memory_recall``  — unified read/retrieve (context, search, timeline, entity, contradictions, wake_up, deref)
- ``memory_save``    — unified write/curate (save, pin, unpin, merge, compress)
- ``memory_forget``  — isolated destructive verb (suppress or hard delete)
- ``memory_inspect`` — read-only introspection & docs (index, memory, namespaces, health, savings, audit, quarantine, docs)

Hard CI budget: the entire 5-tool ``fleet`` surface stays ``< 1,200`` tokens
(and ``< 1,500`` tokens with role-gated ``archivist_access`` for head agents).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any, cast

from mcp.types import TextContent, Tool

from archivist.app.handlers._common import error_response, resolve_caller, success_response
from archivist.app.handlers.scope_resolver import _CURRENT_REQUEST_CONTEXT

HandlerFn = Callable[[dict[str, Any]], Awaitable[list[TextContent]]]


async def _invoke(
    handlers: Mapping[str, Any], tool_name: str, payload: dict[str, Any]
) -> list[TextContent]:
    fn = cast(HandlerFn, handlers[tool_name])
    return await fn(payload)


RECALL_MODES: tuple[str, ...] = (
    "context",
    "search",
    "timeline",
    "entity",
    "contradictions",
    "wake_up",
    "deref",
)

SAVE_ACTIONS: tuple[str, ...] = (
    "save",
    "pin",
    "unpin",
    "merge",
    "compress",
)

FORGET_MODES: tuple[str, ...] = ("suppress", "delete")

INSPECT_VIEWS: tuple[str, ...] = (
    "index",
    "memory",
    "namespaces",
    "health",
    "savings",
    "audit",
    "quarantine",
    "docs",
)

# ---------------------------------------------------------------------------
# Crisp, flat tool schemas (ADR-016 budget rules)
# ---------------------------------------------------------------------------

CORE_CONSOLIDATED_TOOLS: list[Tool] = [
    Tool(
        name="memory_recall",
        description=(
            "Retrieve memories: packed context (default), ranked search, timeline, "
            "entity brief, contradictions, wake-up summary, or URI deref."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Query, entity name, or memory URI."},
                "mode": {
                    "type": "string",
                    "enum": list(RECALL_MODES),
                    "default": "context",
                    "description": "Retrieval mode (default: context).",
                },
                "namespace": {"type": "string", "description": "Optional namespace filter."},
                "scope": {"type": "string", "description": "Optional local scope override."},
                "max_tokens": {"type": "integer", "default": 4000, "description": "Token budget."},
                "limit": {"type": "integer", "default": 10, "description": "Max hits."},
                "as_of": {"type": "string", "description": "ISO-8601 point-in-time filter."},
                "params": {"type": "object", "description": "Optional mode-specific extras."},
            },
            "required": [],
        },
    ),
    Tool(
        name="memory_save",
        description="Save a memory (default) or curate via pin, unpin, merge, or compress.",
        inputSchema={
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Memory text to save."},
                "action": {
                    "type": "string",
                    "enum": list(SAVE_ACTIONS),
                    "default": "save",
                    "description": "Write action (default: save).",
                },
                "kind": {
                    "type": "string",
                    "default": "fact",
                    "description": "fact, decision, preference, tip.",
                },
                "namespace": {"type": "string", "description": "Target namespace."},
                "scope": {"type": "string", "description": "Optional local scope override."},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Tags."},
                "memory_id": {"type": "string", "description": "Target ID for pin/unpin."},
                "params": {"type": "object", "description": "Optional action-specific extras."},
            },
            "required": [],
        },
    ),
    Tool(
        name="memory_forget",
        description="Suppress (reversible default) or hard-delete a memory atomically.",
        inputSchema={
            "type": "object",
            "properties": {
                "memory_id": {"type": "string", "description": "Memory ID to forget."},
                "mode": {
                    "type": "string",
                    "enum": list(FORGET_MODES),
                    "default": "suppress",
                    "description": "suppress (default) or delete.",
                },
                "namespace": {"type": "string", "description": "Optional namespace."},
                "reason": {"type": "string", "description": "Optional reason."},
            },
            "required": ["memory_id"],
        },
    ),
    Tool(
        name="memory_inspect",
        description=(
            "Inspect memory index, single record, accessible namespaces, health, "
            "savings, audit trail, quarantines, or bundled docs."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "view": {
                    "type": "string",
                    "enum": list(INSPECT_VIEWS),
                    "default": "index",
                    "description": "Inspection view (default: index).",
                },
                "namespace": {"type": "string", "description": "Optional namespace filter."},
                "scope": {"type": "string", "description": "Optional scope filter."},
                "memory_id": {"type": "string", "description": "Memory ID for memory/audit view."},
                "topic": {"type": "string", "description": "Doc section for docs view."},
                "limit": {"type": "integer", "default": 20, "description": "Max items."},
                "params": {"type": "object", "description": "Optional view-specific extras."},
            },
            "required": [],
        },
    ),
]


def _use_fleet_backend(arguments: dict[str, Any]) -> bool:
    """True when request targets multi-agent namespace/RBAC backend instead of local v3 store."""
    if (arguments.get("namespace") or "").strip():
        return True
    ctx = _CURRENT_REQUEST_CONTEXT.get()
    return ctx is not None and ctx.is_verified_zero_trust


def _merge_params(arguments: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    extra = arguments.get("params")
    if isinstance(extra, dict):
        merged.update(extra)
    for k, v in base.items():
        if v is not None and v != "":
            merged[k] = v
    caller = resolve_caller(arguments)
    if caller and "agent_id" not in merged:
        merged["agent_id"] = caller
    return merged


# ---------------------------------------------------------------------------
# Core Handlers
# ---------------------------------------------------------------------------


def _with_caller_args(payload: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    """Forward caller identity fields when delegating to coding-surface handlers (SECFIND-015)."""
    out = dict(payload)
    for key in ("agent_id", "caller_agent_id"):
        if source.get(key):
            out[key] = source[key]
    return out


async def _handle_memory_recall(arguments: dict[str, Any]) -> list[TextContent]:
    mode = str(arguments.get("mode") or "context").strip().lower()
    if mode not in RECALL_MODES:
        return error_response(
            {
                "error": "invalid_mode",
                "detail": f"Unsupported memory_recall mode '{mode}'.",
                "valid_modes": list(RECALL_MODES),
            }
        )

    query = str(arguments.get("query") or "").strip()
    namespace = str(arguments.get("namespace") or "").strip()

    # Fast local v3 path for context/search when not targeting multi-agent namespaces
    if mode in ("context", "search") and not _use_fleet_backend(arguments):
        from archivist.app.handlers.v3_coding import (
            _handle_memory_context,
            _handle_memory_search,
        )

        if mode == "context":
            return await _handle_memory_context(
                _with_caller_args(
                    {
                        "query": query,
                        "max_tokens": arguments.get("max_tokens", 4000),
                        "scope": arguments.get("scope"),
                        "as_of": arguments.get("as_of"),
                    },
                    arguments,
                )
            )
        return await _handle_memory_search(
            _with_caller_args(
                {
                    "query": query,
                    "limit": arguments.get("limit", 10),
                    "scope": arguments.get("scope"),
                    "kind": (arguments.get("params") or {}).get("kind")
                    if isinstance(arguments.get("params"), dict)
                    else None,
                },
                arguments,
            )
        )

    # Multi-agent / advanced recall delegation
    if mode == "context":
        from archivist.app.handlers.tools_context import HANDLERS as CTX_HANDLERS

        if not query:
            return error_response(
                {"error": "query_required", "detail": "query is required for mode='context'"}
            )
        payload = _merge_params(
            arguments,
            {
                "task_description": query,
                "namespace": namespace,
                "max_tokens": arguments.get("max_tokens", 4000),
                "as_of": arguments.get("as_of"),
            },
        )
        return await _invoke(CTX_HANDLERS, "archivist_get_context", payload)

    from archivist.app.handlers.tools_search import HANDLERS as SEARCH_HANDLERS

    mode_to_tool = {
        "search": "archivist_search",
        "timeline": "archivist_timeline",
        "entity": "archivist_entity_brief",
        "contradictions": "archivist_contradictions",
        "wake_up": "archivist_wake_up",
        "deref": "archivist_deref",
    }
    target_tool = mode_to_tool[mode]

    base: dict[str, Any] = {
        "namespace": namespace,
        "limit": arguments.get("limit", 10),
        "as_of": arguments.get("as_of"),
    }
    if mode == "search":
        if not query:
            return error_response(
                {"error": "query_required", "detail": "query is required for mode='search'"}
            )
        base["query"] = query
    elif mode == "entity":
        if not query:
            return error_response(
                {
                    "error": "query_required",
                    "detail": "query (entity name) is required for mode='entity'",
                }
            )
        base["entity"] = query
    elif mode == "deref":
        if not query:
            return error_response(
                {
                    "error": "query_required",
                    "detail": "query (memory URI/ID) is required for mode='deref'",
                }
            )
        base["uri"] = query
        base["memory_id"] = query
    elif query:
        base["query"] = query

    return await _invoke(SEARCH_HANDLERS, target_tool, _merge_params(arguments, base))


async def _handle_memory_save(arguments: dict[str, Any]) -> list[TextContent]:
    action = str(arguments.get("action") or "save").strip().lower()
    if action not in SAVE_ACTIONS:
        return error_response(
            {
                "error": "invalid_action",
                "detail": f"Unsupported memory_save action '{action}'.",
                "valid_actions": list(SAVE_ACTIONS),
            }
        )

    if action == "save" and not _use_fleet_backend(arguments):
        from archivist.app.handlers.v3_coding import _handle_memory_save as v3_save

        return await v3_save(
            _with_caller_args(
                {
                    "content": arguments.get("content", ""),
                    "kind": arguments.get("kind", "fact"),
                    "scope": arguments.get("scope"),
                    "tags": arguments.get("tags") or [],
                },
                arguments,
            )
        )

    from archivist.app.handlers.tools_storage import HANDLERS as STORAGE_HANDLERS

    if action == "save":
        content = str(arguments.get("content") or "").strip()
        if not content:
            return error_response(
                {"error": "content_required", "detail": "content is required for action='save'"}
            )
        raw_extra = arguments.get("params")
        extra: dict[str, Any] = raw_extra if isinstance(raw_extra, dict) else {}
        explicit_entities = extra.get("entities") or arguments.get("entities")
        payload = _merge_params(
            arguments,
            {
                "text": content,
                "namespace": arguments.get("namespace"),
                "memory_type": arguments.get("kind", "fact"),
                "tags": arguments.get("tags"),
                "entities": explicit_entities,
            },
        )
        return await _invoke(STORAGE_HANDLERS, "archivist_store", payload)

    action_to_tool = {
        "pin": "archivist_pin",
        "unpin": "archivist_unpin",
        "merge": "archivist_merge",
        "compress": "archivist_compress",
    }
    payload = _merge_params(
        arguments,
        {
            "memory_id": arguments.get("memory_id"),
            "namespace": arguments.get("namespace"),
            "content": arguments.get("content"),
        },
    )
    return await _invoke(STORAGE_HANDLERS, action_to_tool[action], payload)


async def _handle_memory_forget(arguments: dict[str, Any]) -> list[TextContent]:
    mode = str(arguments.get("mode") or "suppress").strip().lower()
    if mode not in FORGET_MODES:
        return error_response(
            {
                "error": "invalid_mode",
                "detail": f"Unsupported memory_forget mode '{mode}'.",
                "valid_modes": list(FORGET_MODES),
            }
        )

    memory_id = str(arguments.get("memory_id") or "").strip()
    if not memory_id:
        return error_response({"error": "memory_id_required", "detail": "memory_id is required"})

    if not _use_fleet_backend(arguments):
        from archivist.app.handlers.v3_coding import _handle_memory_forget as v3_forget

        return await v3_forget(
            _with_caller_args(
                {
                    "memory_id": memory_id,
                    "mode": mode,
                    "reason": arguments.get("reason", ""),
                },
                arguments,
            )
        )

    from archivist.app.handlers.tools_storage import HANDLERS as STORAGE_HANDLERS

    payload = _merge_params(
        arguments,
        {
            "memory_id": memory_id,
            "namespace": arguments.get("namespace"),
            "mode": mode,
            "reason": arguments.get("reason"),
        },
    )
    return await _invoke(STORAGE_HANDLERS, "archivist_delete", payload)


async def _handle_memory_inspect(arguments: dict[str, Any]) -> list[TextContent]:
    view = str(arguments.get("view") or "index").strip().lower()
    if view not in INSPECT_VIEWS:
        return error_response(
            {
                "error": "invalid_view",
                "detail": f"Unsupported memory_inspect view '{view}'.",
                "valid_views": list(INSPECT_VIEWS),
            }
        )

    # Docs view works everywhere with zero storage dependencies
    if view == "docs":
        from archivist.app.handlers.tools_docs import HANDLERS as DOCS_HANDLERS

        payload = _merge_params(arguments, {"section": arguments.get("topic") or "overview"})
        return await _invoke(DOCS_HANDLERS, "archivist_get_reference_docs", payload)

    # Namespaces view works everywhere (static YAML + dynamic DB grants)
    if view == "namespaces":
        from archivist.core.rbac import get_namespace_for_agent, list_accessible_namespaces

        caller = resolve_caller(arguments)
        ctx = _CURRENT_REQUEST_CONTEXT.get()
        if not caller and ctx is not None:
            caller = ctx.principal_id
        return success_response(
            {
                "agent_id": caller,
                "default_namespace": get_namespace_for_agent(caller) if caller else "default",
                "accessible_namespaces": list_accessible_namespaces(caller) if caller else [],
                "role": ctx.role if ctx is not None else None,
                "auth_method": ctx.auth_method if ctx is not None else None,
            }
        )

    # Local v3 path for index / memory / quarantine when not targeting fleet namespaces
    if view in ("index", "memory", "quarantine") and not _use_fleet_backend(arguments):
        from archivist.app.handlers.v3_coding import _handle_memory_inspect as v3_inspect

        return await v3_inspect(
            _with_caller_args(
                {
                    "scope": arguments.get("scope"),
                    "memory_id": arguments.get("memory_id"),
                    "limit": arguments.get("limit", 20),
                    "include_quarantined": view == "quarantine",
                },
                arguments,
            )
        )

    if view == "index":
        from archivist.app.handlers.tools_search import HANDLERS as SEARCH_HANDLERS

        payload = _merge_params(
            arguments,
            {
                "namespace": arguments.get("namespace"),
                "limit": arguments.get("limit", 20),
            },
        )
        return await _invoke(SEARCH_HANDLERS, "archivist_index", payload)

    from archivist.app.handlers.tools_admin import HANDLERS as ADMIN_HANDLERS

    view_to_admin = {
        "memory": "archivist_memory_lineage",
        "health": "archivist_health_dashboard",
        "savings": "archivist_savings_dashboard",
        "audit": "archivist_audit_trail",
        "quarantine": "archivist_audit_trail",
    }
    payload = _merge_params(
        arguments,
        {
            "memory_id": arguments.get("memory_id"),
            "namespace": arguments.get("namespace"),
            "limit": arguments.get("limit", 20),
        },
    )
    return await _invoke(ADMIN_HANDLERS, view_to_admin[view], payload)


CORE_CONSOLIDATED_HANDLERS: dict[str, HandlerFn] = {
    "memory_recall": _handle_memory_recall,
    "memory_save": _handle_memory_save,
    "memory_forget": _handle_memory_forget,
    "memory_inspect": _handle_memory_inspect,
}

# ---------------------------------------------------------------------------
# Consolidated Multi-Agent Workflow Tool (INIT-029/SPEC-003)
# Replaces 27 micro-tools: handoff (2), share (5), checkpoint (8), map (6), trajectory (6).
# ---------------------------------------------------------------------------

WORKFLOW_ROUTING: dict[str, dict[str, tuple[str, str]]] = {
    "handoff": {
        "send": ("tools_context", "archivist_handoff"),
        "receive": ("tools_context", "archivist_receive_handoff"),
    },
    "share": {
        "propose": ("tools_coordination", "archivist_share_propose"),
        "accept": ("tools_coordination", "archivist_share_accept"),
        "reject": ("tools_coordination", "archivist_share_reject"),
        "get": ("tools_coordination", "archivist_share_get"),
        "attach_conflict": ("tools_coordination", "archivist_share_attach_conflict"),
    },
    "checkpoint": {
        "save": ("tools_checkpoint", "archivist_checkpoint_save"),
        "list": ("tools_checkpoint", "archivist_checkpoint_list"),
        "get": ("tools_checkpoint", "archivist_checkpoint_get"),
        "resume": ("tools_checkpoint", "archivist_checkpoint_resume"),
        "replay": ("tools_checkpoint", "archivist_checkpoint_replay"),
        "branch": ("tools_checkpoint", "archivist_checkpoint_branch"),
        "interrupt": ("tools_checkpoint", "archivist_checkpoint_interrupt"),
        "approve": ("tools_checkpoint", "archivist_checkpoint_approve"),
    },
    "map": {
        "list": ("tools_memory_product", "archivist_map_list"),
        "get": ("tools_memory_product", "archivist_map_get"),
        "snapshot": ("tools_memory_product", "archivist_map_snapshot"),
        "fork": ("tools_memory_product", "archivist_map_fork"),
        "export": ("tools_memory_product", "archivist_map_export"),
        "import": ("tools_memory_product", "archivist_map_import"),
    },
    "trajectory": {
        "log": ("tools_trajectory", "archivist_log_trajectory"),
        "annotate": ("tools_trajectory", "archivist_annotate"),
        "rate": ("tools_trajectory", "archivist_rate"),
        "tips": ("tools_trajectory", "archivist_tips"),
        "session_end": ("tools_trajectory", "archivist_session_end"),
        "context_check": ("tools_admin", "archivist_context_check"),
    },
}

WORKFLOW_KINDS: tuple[str, ...] = tuple(WORKFLOW_ROUTING.keys())

WORKFLOW_TOOL = Tool(
    name="memory_workflow",
    description=(
        "Multi-agent workflow ops: handoff, share, checkpoint, map, trajectory. "
        "Invalid kind/action returns valid options."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "kind": {
                "type": "string",
                "enum": list(WORKFLOW_KINDS),
                "description": "Workflow domain.",
            },
            "action": {
                "type": "string",
                "description": "Action within kind (invalid value returns valid actions).",
            },
            "namespace": {"type": "string", "description": "Optional namespace."},
            "params": {"type": "object", "description": "Action arguments."},
        },
        "required": ["kind", "action"],
    },
)


def _load_workflow_handler(module_name: str, tool_name: str) -> HandlerFn:
    import importlib

    mod = importlib.import_module(f"archivist.app.handlers.{module_name}")
    return mod.HANDLERS[tool_name]


async def _handle_memory_workflow(arguments: dict[str, Any]) -> list[TextContent]:
    kind = str(arguments.get("kind") or "").strip().lower()
    if kind not in WORKFLOW_ROUTING:
        return error_response(
            {
                "error": "invalid_kind",
                "detail": f"Unsupported memory_workflow kind '{kind}'.",
                "valid_kinds": list(WORKFLOW_KINDS),
            }
        )

    action = str(arguments.get("action") or "").strip().lower()
    kind_actions = WORKFLOW_ROUTING[kind]
    if action not in kind_actions:
        return error_response(
            {
                "error": "invalid_action",
                "detail": f"Unsupported action '{action}' for memory_workflow kind '{kind}'.",
                "valid_actions": list(kind_actions.keys()),
            }
        )

    module_name, target_tool = kind_actions[action]
    handler = _load_workflow_handler(module_name, target_tool)

    # Forward params + top-level namespace/caller (excluding discriminator keys)
    extra: dict[str, Any] = {}
    for k, v in arguments.items():
        if k not in ("kind", "action", "params") and v is not None:
            extra[k] = v
    payload = _merge_params(arguments, extra)
    return await handler(payload)


FLEET_TOOLS: list[Tool] = [*CORE_CONSOLIDATED_TOOLS, WORKFLOW_TOOL]
FLEET_TOOL_NAMES: frozenset[str] = frozenset(t.name for t in FLEET_TOOLS)
FLEET_HANDLERS: dict[str, HandlerFn] = {
    **CORE_CONSOLIDATED_HANDLERS,
    "memory_workflow": _handle_memory_workflow,
}
