"""Role-gated Head-Agent & Owner zero-trust delegation MCP tools (INIT-028/SPEC-005).

Exposes five MCP tools for multi-agent fleet delegation:
- ``archivist_agent_enroll`` — enroll a subordinate agent (returns 1-time ``arch_en_`` token)
- ``archivist_agent_revoke`` — revoke a principal (with optional cascade kill switch)
- ``archivist_namespace_grant`` — grant dynamic namespace access (with prompt-injection containment)
- ``archivist_namespace_revoke`` — revoke a dynamic namespace grant
- ``archivist_access_inspect`` — inspect effective credentials & grants (secret-free)

Visibility in ``list_tools()`` is dynamically filtered to ``owner`` and
``head_agent`` callers, AND every handler enforces server-side role/policy checks
on dispatch so workers cannot bypass ``list_tools()`` hiding.
"""

from __future__ import annotations

from typing import Any

from mcp.types import TextContent, Tool

from archivist.app.handlers._common import error_response, success_response
from archivist.app.handlers.scope_resolver import _CURRENT_REQUEST_CONTEXT
from archivist.security.auth_service import (
    AuthError,
    get_auth_service,
    redact_archivist_tokens,
)
from archivist.security.trust_tiers import RequestContext

DELEGATION_MUTATION_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "archivist_agent_enroll",
        "archivist_agent_revoke",
        "archivist_namespace_grant",
        "archivist_namespace_revoke",
    }
)

DELEGATION_TOOL_NAMES: frozenset[str] = DELEGATION_MUTATION_TOOL_NAMES | frozenset(
    {"archivist_access_inspect"}
)

TOOLS: list[Tool] = [
    Tool(
        name="archivist_agent_enroll",
        description=(
            "Enroll a subordinate agent and issue a single-use enrollment token (arch_en_...) "
            "that the agent exchanges via POST /auth/enroll for its own long-lived key. "
            "Requires owner or head_agent role."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "target_principal_id": {
                    "type": "string",
                    "description": "Unique principal ID for the subordinate agent.",
                },
                "display_name": {"type": "string"},
                "role": {
                    "type": "string",
                    "enum": ["worker_agent", "service", "head_agent", "human", "owner"],
                    "default": "worker_agent",
                },
                "default_namespace": {"type": "string"},
                "initial_grants": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "namespace_pattern": {"type": "string"},
                            "permissions": {"type": "array", "items": {"type": "string"}},
                            "ttl_days": {"type": "integer"},
                            "delegatable": {"type": "boolean"},
                            "reason": {"type": "string"},
                        },
                        "required": ["namespace_pattern", "permissions"],
                    },
                },
                "namespace_ceiling": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "allow_external": {"type": "boolean", "default": False},
                "enroll_ttl_s": {"type": "integer", "default": 900},
                "credential_ttl_days": {"type": "integer"},
                "idle_timeout_days": {"type": "integer"},
            },
            "required": ["target_principal_id"],
        },
    ),
    Tool(
        name="archivist_agent_revoke",
        description=(
            "Revoke a principal (and optionally cascade across all descendant agents, "
            "credentials, enrollment tokens, and delegated grants). Requires owner or head_agent role."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "target_principal_id": {"type": "string"},
                "cascade": {"type": "boolean", "default": False},
                "reason": {"type": "string", "default": ""},
            },
            "required": ["target_principal_id"],
        },
    ),
    Tool(
        name="archivist_namespace_grant",
        description=(
            "Grant dynamic read/write/delete access on a namespace to another agent. "
            "Head agents may only delegate owner-marked delegatable namespaces, with depth=1 "
            "and mandatory bounded TTL (default 7d, max 30d)."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "target_principal_id": {"type": "string"},
                "namespace_pattern": {"type": "string"},
                "permissions": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["read", "write", "delete"]},
                },
                "ttl_days": {"type": "integer"},
                "delegatable": {"type": "boolean", "default": False},
                "reason": {"type": "string", "default": ""},
            },
            "required": ["target_principal_id", "namespace_pattern", "permissions"],
        },
    ),
    Tool(
        name="archivist_namespace_revoke",
        description=(
            "Revoke a previously issued dynamic namespace grant by grant_id. "
            "Head agents may only revoke grants they issued."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "grant_id": {"type": "string"},
                "reason": {"type": "string", "default": ""},
            },
            "required": ["grant_id"],
        },
    ),
    Tool(
        name="archivist_access_inspect",
        description=(
            "Inspect effective credentials (prefix/expiry only, never secrets) and "
            "accessible namespaces for yourself or (for owner/head_agent) a subordinate principal."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "target_principal_id": {
                    "type": "string",
                    "description": "Optional principal ID to inspect (defaults to caller).",
                },
            },
        },
    ),
]


def _require_delegation_ctx(*, require_delegate: bool = True) -> RequestContext | list[TextContent]:
    ctx = _CURRENT_REQUEST_CONTEXT.get()
    if ctx is None:
        return error_response(
            {
                "error": "authentication_required",
                "detail": "Zero-trust authentication context is required for delegation tools.",
            }
        )
    if require_delegate and not ctx.can_delegate:
        return error_response(
            {
                "error": "delegation_denied",
                "detail": (
                    f"Principal '{ctx.principal_id}' with role '{ctx.role}' is not permitted "
                    "to perform delegation operations (requires owner or head_agent)."
                ),
            }
        )
    return ctx


def _handle_auth_error(exc: AuthError) -> list[TextContent]:
    return error_response(
        {
            "error": exc.code,
            "detail": redact_archivist_tokens(exc.message),
            "http_status": exc.http_status,
        }
    )


async def _handle_agent_enroll(arguments: dict[str, Any]) -> list[TextContent]:
    ctx = _require_delegation_ctx(require_delegate=True)
    if isinstance(ctx, list):
        return ctx

    target_id = str(arguments.get("target_principal_id") or "").strip()
    if not target_id:
        return error_response({"error": "invalid_request", "detail": "target_principal_id is required"})

    service = get_auth_service()
    try:
        principal, enroll, raw_enroll, grants = await service.create_enrollment(
            ctx,
            target_principal_id=target_id,
            display_name=arguments.get("display_name") or target_id,
            role=str(arguments.get("role") or "worker_agent"),
            default_namespace=str(arguments.get("default_namespace") or ""),
            initial_grants=arguments.get("initial_grants") or (),
            namespace_ceiling=arguments.get("namespace_ceiling") or (),
            allow_external=bool(arguments.get("allow_external", False)),
            enroll_ttl_s=int(arguments.get("enroll_ttl_s", 900)),
            credential_ttl_days=arguments.get("credential_ttl_days"),
            idle_timeout_days=arguments.get("idle_timeout_days"),
        )
    except AuthError as exc:
        return _handle_auth_error(exc)

    return success_response(
        {
            "principal_id": principal.id,
            "role": principal.role,
            "parent_principal_id": principal.parent_principal_id,
            "enrollment_id": enroll.id,
            "enrollment_token": raw_enroll,
            "enrollment_expires_at": enroll.expires_at,
            "exchange_endpoint": "POST /auth/enroll",
            "initial_grants": [
                {
                    "id": g.id,
                    "namespace_pattern": g.namespace_pattern,
                    "permissions": list(g.permissions),
                    "expires_at": g.expires_at,
                }
                for g in grants
            ],
        }
    )


async def _handle_agent_revoke(arguments: dict[str, Any]) -> list[TextContent]:
    ctx = _require_delegation_ctx(require_delegate=True)
    if isinstance(ctx, list):
        return ctx

    target_id = str(arguments.get("target_principal_id") or "").strip()
    if not target_id:
        return error_response({"error": "invalid_request", "detail": "target_principal_id is required"})

    service = get_auth_service()
    try:
        result = await service.revoke_principal(
            ctx,
            target_principal_id=target_id,
            cascade=bool(arguments.get("cascade", False)),
            reason=str(arguments.get("reason") or ""),
        )
    except AuthError as exc:
        return _handle_auth_error(exc)

    return success_response(
        {
            "target_principal_id": result.target_principal_id,
            "revoked_principals": list(result.revoked_principals),
            "revoked_credentials_count": result.revoked_credentials_count,
            "revoked_enrollment_tokens_count": result.revoked_enrollment_tokens_count,
            "revoked_grants_count": result.revoked_grants_count,
        }
    )


async def _handle_namespace_grant(arguments: dict[str, Any]) -> list[TextContent]:
    ctx = _require_delegation_ctx(require_delegate=True)
    if isinstance(ctx, list):
        return ctx

    target_id = str(arguments.get("target_principal_id") or "").strip()
    ns_pattern = str(arguments.get("namespace_pattern") or "").strip()
    permissions = arguments.get("permissions") or ()
    if not target_id or not ns_pattern or not permissions:
        return error_response(
            {
                "error": "invalid_request",
                "detail": "target_principal_id, namespace_pattern, and permissions are required",
            }
        )

    service = get_auth_service()
    try:
        grant = await service.grant_namespace(
            ctx,
            target_principal_id=target_id,
            namespace_pattern=ns_pattern,
            permissions=permissions,
            ttl_days=arguments.get("ttl_days"),
            delegatable=bool(arguments.get("delegatable", False)),
            reason=str(arguments.get("reason") or ""),
        )
    except AuthError as exc:
        return _handle_auth_error(exc)

    return success_response(
        {
            "grant_id": grant.id,
            "principal_id": grant.principal_id,
            "namespace_pattern": grant.namespace_pattern,
            "permissions": list(grant.permissions),
            "delegatable": grant.delegatable,
            "delegation_depth": grant.delegation_depth,
            "granted_by": grant.granted_by,
            "expires_at": grant.expires_at,
            "reason": grant.reason,
        }
    )


async def _handle_namespace_revoke(arguments: dict[str, Any]) -> list[TextContent]:
    ctx = _require_delegation_ctx(require_delegate=True)
    if isinstance(ctx, list):
        return ctx

    grant_id = str(arguments.get("grant_id") or "").strip()
    if not grant_id:
        return error_response({"error": "invalid_request", "detail": "grant_id is required"})

    service = get_auth_service()
    try:
        revoked = await service.revoke_namespace_grant(
            ctx,
            grant_id=grant_id,
            reason=str(arguments.get("reason") or ""),
        )
    except AuthError as exc:
        return _handle_auth_error(exc)

    if not revoked:
        return error_response({"error": "grant_not_found", "detail": f"Grant '{grant_id}' not found"})

    return success_response({"revoked": True, "grant_id": grant_id})


async def _handle_access_inspect(arguments: dict[str, Any]) -> list[TextContent]:
    ctx = _require_delegation_ctx(require_delegate=False)
    if isinstance(ctx, list):
        return ctx

    target_id = arguments.get("target_principal_id")
    service = get_auth_service()
    try:
        info = await service.inspect_access(ctx, target_principal_id=target_id)
    except AuthError as exc:
        return _handle_auth_error(exc)

    return success_response(info)


HANDLERS = {
    "archivist_agent_enroll": _handle_agent_enroll,
    "archivist_agent_revoke": _handle_agent_revoke,
    "archivist_namespace_grant": _handle_namespace_grant,
    "archivist_namespace_revoke": _handle_namespace_revoke,
    "archivist_access_inspect": _handle_access_inspect,
}
