"""MCP tool handlers — hot cache stats and invalidation."""

from mcp.types import TextContent, Tool

import archivist.retrieval.hot_cache as hot_cache
from archivist.core.rbac import get_namespace_for_agent, is_permissive_mode

from ._common import (
    error_response,
    is_caller_admin_or_owner,
    require_caller,
    require_rbac,
    resolve_caller,
    success_response,
)

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

TOOLS: list[Tool] = [
    Tool(
        name="archivist_cache_stats",
        description="Return hot cache statistics: entries per agent, TTL, hit rate.",
        inputSchema={
            "type": "object",
            "properties": {},
        },
    ),
    Tool(
        name="archivist_cache_invalidate",
        description=("Manually invalidate the hot cache. Useful after bulk writes or migrations."),
        inputSchema={
            "type": "object",
            "properties": {
                "namespace": {
                    "type": "string",
                    "description": "Invalidate entries for this namespace (optional)",
                    "default": "",
                },
                "agent_id": {
                    "type": "string",
                    "description": "Invalidate entries for this agent (optional)",
                    "default": "",
                },
                "all": {
                    "type": "boolean",
                    "description": "Invalidate entire cache",
                    "default": False,
                },
            },
            "required": [],
        },
    ),
]

# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


async def _handle_cache_stats(arguments: dict) -> list[TextContent]:
    """Return hot cache statistics."""
    if not is_permissive_mode():
        caller = resolve_caller(arguments)
        if err := require_caller(caller):
            return err
        if not is_caller_admin_or_owner(caller):
            return error_response(
                {
                    "error": "access_denied",
                    "reason": "Owner or wildcard admin privilege is required for global cache stats",
                }
            )
    return success_response(hot_cache.stats())


async def _handle_cache_invalidate(arguments: dict) -> list[TextContent]:
    """Manually invalidate cache entries."""
    if not is_permissive_mode():
        caller = resolve_caller(arguments)
        if err := require_caller(caller):
            return err
        if arguments.get("all"):
            if not is_caller_admin_or_owner(caller):
                return error_response(
                    {
                        "error": "access_denied",
                        "reason": "Owner or wildcard admin privilege is required to invalidate the entire cache",
                    }
                )
        elif arguments.get("agent_id"):
            target_agent = str(arguments["agent_id"]).strip()
            if target_agent != caller and not is_caller_admin_or_owner(caller):
                return error_response(
                    {
                        "error": "access_denied",
                        "reason": f"Agent '{caller}' cannot invalidate cache for agent '{target_agent}'",
                    }
                )
            target_ns = get_namespace_for_agent(target_agent)
            if denied := require_rbac(caller, "write", target_ns):
                return denied
        elif arguments.get("namespace"):
            if denied := require_rbac(caller, "write", str(arguments["namespace"]).strip()):
                return denied
        elif not is_caller_admin_or_owner(caller):
            return error_response(
                {
                    "error": "access_denied",
                    "reason": "Specify an authorized namespace or agent_id to invalidate cache",
                }
            )

    if arguments.get("all"):
        n = hot_cache.invalidate_all()
        return success_response({"invalidated": n, "scope": "all"})
    if arguments.get("agent_id"):
        n = hot_cache.invalidate_agent(arguments["agent_id"])
        return success_response({"invalidated": n, "scope": f"agent:{arguments['agent_id']}"})
    if arguments.get("namespace"):
        n = hot_cache.invalidate_namespace(arguments["namespace"])
        return success_response({"invalidated": n, "scope": f"namespace:{arguments['namespace']}"})
    return success_response({"invalidated": 0, "hint": "Specify namespace, agent_id, or all=true"})


# ---------------------------------------------------------------------------
# Handler registry
# ---------------------------------------------------------------------------

HANDLERS: dict[str, object] = {
    "archivist_cache_stats": _handle_cache_stats,
    "archivist_cache_invalidate": _handle_cache_invalidate,
}
