"""Central tool registry — aggregates tool definitions and handlers from domain modules.

INIT-024/SPEC-008: ``get_all_tools`` / ``dispatch_tool`` honor
``ARCHIVIST_TOOL_PROFILE`` (coding|core|legacy|ops|full). Default ``coding``
exposes the pruned 5-tool v3 coding surface (<900 schema tokens) with **lazy**
loading of legacy v2.5 modules so default wheel / ``uvx archivist-mcp`` installs
never import optional ``qdrant_client`` or fleet dependencies. Non-allowed tools
fail closed on dispatch.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any, cast

from mcp.types import TextContent, Tool

import archivist.core.config as config
import archivist.core.metrics as m
from archivist.core.observability import get_request_id, tool_span

from ._common import check_caller_identity_binding, error_response, resolve_caller
from .tools_auth_delegation import (
    DELEGATION_MUTATION_TOOL_NAMES,
    DELEGATION_TOOL_NAMES,
)
from .tools_auth_delegation import (
    HANDLERS as DELEGATION_HANDLERS,
)
from .tools_auth_delegation import (
    TOOLS as DELEGATION_TOOLS,
)
from .v3_coding import CODING_HANDLERS, CODING_TOOL_NAMES, CODING_TOOLS
from .v4_consolidated import FLEET_HANDLERS, FLEET_TOOL_NAMES, FLEET_TOOLS

logger = logging.getLogger("archivist.mcp")

HandlerFn = Callable[[dict], Awaitable[list[TextContent]]]

# Legacy v2.5 coach-core surface (INIT-003/SPEC-003, retained under core/legacy).
CORE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "archivist_store",
        "archivist_search",
        "archivist_get_context",
        "archivist_index",
        "archivist_delete",
        "archivist_health_dashboard",
        "archivist_namespaces",
        "archivist_get_reference_docs",
    }
)

# Empty hide list: ops currently equals full until the next unfinished wedge.
_OPS_HIDDEN_PREFIXES: tuple[str, ...] = ()

_legacy_loaded = False
_full_registry: dict[str, HandlerFn] = dict(cast(dict[str, HandlerFn], CODING_HANDLERS))
_full_tools: list[Tool] = list(CODING_TOOLS)


def _ensure_legacy_loaded() -> None:
    """Lazily import legacy v2.5 handlers only when a legacy profile or full table is requested."""
    global _legacy_loaded
    if _legacy_loaded:
        return

    from .tools_admin import HANDLERS as ADMIN_HANDLERS
    from .tools_admin import TOOLS as ADMIN_TOOLS
    from .tools_cache import HANDLERS as CACHE_HANDLERS
    from .tools_cache import TOOLS as CACHE_TOOLS
    from .tools_checkpoint import HANDLERS as CHECKPOINT_HANDLERS
    from .tools_checkpoint import TOOLS as CHECKPOINT_TOOLS
    from .tools_context import HANDLERS as CONTEXT_HANDLERS
    from .tools_context import TOOLS as CONTEXT_TOOLS
    from .tools_coordination import HANDLERS as COORDINATION_HANDLERS
    from .tools_coordination import TOOLS as COORDINATION_TOOLS
    from .tools_docs import HANDLERS as DOCS_HANDLERS
    from .tools_docs import TOOLS as DOCS_TOOLS
    from .tools_memory_product import HANDLERS as MAP_HANDLERS
    from .tools_memory_product import TOOLS as MAP_TOOLS
    from .tools_search import HANDLERS as SEARCH_HANDLERS
    from .tools_search import TOOLS as SEARCH_TOOLS
    from .tools_storage import HANDLERS as STORAGE_HANDLERS
    from .tools_storage import TOOLS as STORAGE_TOOLS
    from .tools_trajectory import HANDLERS as TRAJECTORY_HANDLERS
    from .tools_trajectory import TOOLS as TRAJECTORY_TOOLS

    for handlers in (
        SEARCH_HANDLERS,
        STORAGE_HANDLERS,
        TRAJECTORY_HANDLERS,
        ADMIN_HANDLERS,
        CACHE_HANDLERS,
        CONTEXT_HANDLERS,
        CHECKPOINT_HANDLERS,
        COORDINATION_HANDLERS,
        DOCS_HANDLERS,
        MAP_HANDLERS,
    ):
        _full_registry.update(cast(dict[str, HandlerFn], handlers))

    _full_tools.extend(
        SEARCH_TOOLS
        + STORAGE_TOOLS
        + TRAJECTORY_TOOLS
        + ADMIN_TOOLS
        + CACHE_TOOLS
        + CONTEXT_TOOLS
        + CHECKPOINT_TOOLS
        + COORDINATION_TOOLS
        + DOCS_TOOLS
        + MAP_TOOLS
    )
    _legacy_loaded = True


def __getattr__(name: str) -> Any:
    """Provide lazy backwards-compatible ``ALL_TOOLS`` and ``TOOL_REGISTRY`` exports."""
    if name == "ALL_TOOLS":
        _ensure_legacy_loaded()
        globals()["ALL_TOOLS"] = _full_tools
        return _full_tools
    if name == "TOOL_REGISTRY":
        _ensure_legacy_loaded()
        globals()["TOOL_REGISTRY"] = _full_registry
        return _full_registry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def allowed_tool_names(profile: str | None = None) -> frozenset[str]:
    """Return tool names visible/callable for ``profile`` (default: config)."""
    resolved = (profile if profile is not None else config.TOOL_PROFILE).strip().lower()
    if resolved == "fleet":
        return FLEET_TOOL_NAMES
    if resolved == "full":
        _ensure_legacy_loaded()
        return frozenset(t.name for t in _full_tools)
    if resolved == "ops":
        _ensure_legacy_loaded()
        return frozenset(
            t.name
            for t in _full_tools
            if not any(t.name.startswith(p) for p in _OPS_HIDDEN_PREFIXES)
        )
    if resolved in ("core", "legacy"):
        return CORE_TOOL_NAMES
    # Default / unknown -> coding (fail closed to smallest 5-tool surface, <900 tok)
    return CODING_TOOL_NAMES


def _active_request_ctx():
    from archivist.app.handlers.scope_resolver import _CURRENT_REQUEST_CONTEXT

    return _CURRENT_REQUEST_CONTEXT.get()


def get_all_tools(profile: str | None = None) -> list[Tool]:
    """Tools exposed via MCP ``list_tools`` for the active profile and caller role.

    Role-gated zero-trust visibility (INIT-028/SPEC-005 + INIT-029/SPEC-004/005):
    - ``fleet`` exposes the 5-tool broad-capability surface (<1,200 tokens).
    - Verified ``owner`` / ``head_agent`` callers additionally see 1 collapsed
      ``archivist_access`` tool (+1 tool, <1,500 tokens total on ``fleet``).
    - Verified non-delegating callers never see ``archivist_access`` in ``list_tools()``.
    - Local / legacy callers preserve exact existing profile tool lists.
    """
    resolved = (profile if profile is not None else config.TOOL_PROFILE).strip().lower()
    if resolved == "fleet":
        tools = list(FLEET_TOOLS)
    elif resolved not in ("full", "ops", "core", "legacy"):
        tools = list(CODING_TOOLS)
    else:
        _ensure_legacy_loaded()
        allowed = allowed_tool_names(resolved)
        tools = [t for t in _full_tools if t.name in allowed]

    ctx = _active_request_ctx()
    if ctx is not None and ctx.is_verified_zero_trust:
        existing_names = {t.name for t in tools}
        if ctx.can_delegate:
            for tool in DELEGATION_TOOLS:
                if tool.name not in existing_names:
                    tools.append(tool)
                    existing_names.add(tool.name)
        else:
            tools = [t for t in tools if t.name not in DELEGATION_MUTATION_TOOL_NAMES]
    return tools


def _is_known_hidden_tool(name: str) -> bool:
    """Return True if *name* is a known tool outside the active profile without forcing imports."""
    if (
        name in _full_registry
        or name in CORE_TOOL_NAMES
        or name in CODING_TOOL_NAMES
        or name in FLEET_TOOL_NAMES
        or name in DELEGATION_TOOL_NAMES
    ):
        return True
    return name.startswith("archivist_")


async def dispatch_tool(name: str, arguments: dict) -> list[TextContent]:
    """Look up a handler by tool name and call it, with top-level error handling.

    Hidden-by-profile tools fail closed with a clear error (INIT-024/SPEC-008).
    Zero-trust delegation tools are routed to their role-enforcing handlers for
    verified zero-trust callers (INIT-028/SPEC-005 + INIT-029/SPEC-004).
    """
    ctx = _active_request_ctx()
    resolved_profile = (config.TOOL_PROFILE or "coding").strip().lower()
    if name in DELEGATION_TOOL_NAMES:
        if ctx is not None and ctx.is_verified_zero_trust:
            handler = cast(HandlerFn, DELEGATION_HANDLERS[name])
        else:
            return error_response(
                {
                    "error": "authentication_required",
                    "detail": f"Tool '{name}' requires zero-trust authentication.",
                }
            )
    else:
        allowed = allowed_tool_names()
        if name not in allowed:
            if _is_known_hidden_tool(name):
                return error_response(
                    {
                        "error": (
                            f"Tool '{name}' is not available in tool profile "
                            f"'{config.TOOL_PROFILE}'. Set ARCHIVIST_TOOL_PROFILE=fleet|core|ops|full "
                            "to enable."
                        )
                    }
                )
            return error_response({"error": f"Unknown tool: {name}"})

        if resolved_profile == "fleet" and name in FLEET_HANDLERS:
            handler = FLEET_HANDLERS[name]
        else:
            if name not in _full_registry:
                _ensure_legacy_loaded()

            found_handler = _full_registry.get(name)
            if found_handler is None:
                return error_response({"error": f"Unknown tool: {name}"})
            handler = found_handler

    # Strict zero-trust caller identity binding (INIT-028/SPEC-004):
    # Reject mismatched self-asserted agent_id / caller_agent_id before dispatch.
    if spoof_err := check_caller_identity_binding(arguments):
        return spoof_err

    rid = get_request_id()
    caller = (resolve_caller(arguments) or "")[:64]
    logger.info("tool.started tool=%s caller=%s request_id=%s", name, caller, rid)
    t0 = time.monotonic()

    try:
        with tool_span(name):
            result = await handler(arguments)
        dur = round((time.monotonic() - t0) * 1000, 1)
        logger.info(
            "tool.finished tool=%s caller=%s duration_ms=%.1f request_id=%s",
            name,
            caller,
            dur,
            rid,
        )
        m.observe(m.TOOL_DURATION, dur, {"tool": name})
        return result
    except ValueError as e:
        dur = round((time.monotonic() - t0) * 1000, 1)
        logger.warning(
            "tool.validation_error tool=%s caller=%s duration_ms=%.1f error=%s request_id=%s",
            name,
            caller,
            dur,
            e,
            rid,
        )
        m.inc(m.TOOL_ERRORS, {"tool": name})
        m.observe(m.TOOL_DURATION, dur, {"tool": name})
        from archivist.security.auth_service import redact_archivist_tokens
        from archivist.security.firewall import default_firewall

        safe_msg = redact_archivist_tokens(default_firewall().scan(str(e)).text)[:300]
        return error_response(
            {
                "error": "validation_error",
                "message": safe_msg or f"Invalid arguments for tool '{name}'.",
                "request_id": rid,
            }
        )
    except Exception as e:
        dur = round((time.monotonic() - t0) * 1000, 1)
        logger.error(
            "tool.failed tool=%s caller=%s duration_ms=%.1f error=%s request_id=%s",
            name,
            caller,
            dur,
            e,
            rid,
            exc_info=True,
        )
        m.inc(m.TOOL_ERRORS, {"tool": name})
        m.observe(m.TOOL_DURATION, dur, {"tool": name})
        return error_response(
            {
                "error": "internal_error",
                "message": f"Tool '{name}' failed; see server logs for details.",
                "request_id": rid,
            }
        )
