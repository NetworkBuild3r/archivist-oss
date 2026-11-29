"""Collapsed role-gated zero-trust delegation MCP tool ``archivist_access`` (INIT-028/SPEC-005 + INIT-029/SPEC-004).

Collapses five separate auth/delegation verbs into ONE compact, orthogonal tool
(~210 schema tokens instead of 785):

- ``action="enroll"``       — enroll a subordinate agent (returns 1-time ``arch_en_`` invite)
- ``action="revoke_agent"`` — revoke a principal (+ optional ``cascade=true`` kill switch)
- ``action="grant"``        — grant dynamic namespace access (with prompt-injection guardrails)
- ``action="revoke_grant"`` — revoke a dynamic namespace grant by ``grant_id``
- ``action="inspect"``      — inspect effective credentials & grants (secret-free)

Visibility in ``list_tools()`` is dynamically restricted to verified ``owner`` and
``head_agent`` callers (+1 tool only), and every mutating action enforces
server-side role/containment checks on dispatch so workers cannot bypass hiding.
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

ACCESS_ACTIONS: tuple[str, ...] = (
    "enroll",
    "revoke_agent",
    "grant",
    "revoke_grant",
    "inspect",
)

DELEGATION_TOOL_NAME = "archivist_access"
DELEGATION_MUTATION_TOOL_NAMES: frozenset[str] = frozenset({DELEGATION_TOOL_NAME})
DELEGATION_TOOL_NAMES: frozenset[str] = frozenset({DELEGATION_TOOL_NAME})

ACCESS_TOOL = Tool(
    name=DELEGATION_TOOL_NAME,
    description=(
        "Manage zero-trust agent access (owner/head_agent): enroll subordinate agents, "
        "grant/revoke shared namespaces, revoke agents (cascade), or inspect access."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(ACCESS_ACTIONS),
                "description": "Operation: enroll, revoke_agent, grant, revoke_grant, inspect.",
            },
            "target_principal_id": {
                "type": "string",
                "description": "Target agent/principal ID (optional for self inspect).",
            },
            "namespace_pattern": {
                "type": "string",
                "description": "Namespace or glob pattern for grant.",
            },
            "permissions": {
                "type": "array",
                "items": {"type": "string", "enum": ["read", "write", "delete"]},
                "description": "Permissions for grant.",
            },
            "grant_id": {"type": "string", "description": "Grant ID for revoke_grant."},
            "role": {
                "type": "string",
                "enum": ["worker_agent", "service", "head_agent", "human", "owner"],
                "default": "worker_agent",
                "description": "Role for enroll (head_agent limited to worker_agent/service).",
            },
            "ttl_days": {"type": "integer", "description": "Grant TTL days (head max 30d)."},
            "cascade": {"type": "boolean", "default": False, "description": "Cascade revoke_agent."},
            "delegatable": {
                "type": "boolean",
                "default": False,
                "description": "Owner-only: allow head_agent to re-delegate.",
            },
            "allow_external": {
                "type": "boolean",
                "default": False,
                "description": "Permit credential over public ingress.",
            },
            "reason": {"type": "string", "default": "", "description": "Audit reason."},
            "params": {
                "type": "object",
                "description": "Extra enroll options (initial_grants, namespace_ceiling, enroll_ttl_s).",
            },
        },
        "required": ["action"],
    },
)

TOOLS: list[Tool] = [ACCESS_TOOL]


def _require_delegation_ctx(*, require_delegate: bool = True) -> RequestContext | list[TextContent]:
    ctx = _CURRENT_REQUEST_CONTEXT.get()
    if ctx is None:
        return error_response(
            {
                "error": "authentication_required",
                "detail": "Zero-trust authentication context is required for archivist_access.",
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


def _extra(arguments: dict[str, Any], key: str, default: Any = None) -> Any:
    if key in arguments and arguments[key] is not None:
        return arguments[key]
    params = arguments.get("params")
    if isinstance(params, dict) and key in params and params[key] is not None:
        return params[key]
    return default


async def _handle_enroll(arguments: dict[str, Any]) -> list[TextContent]:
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
            display_name=_extra(arguments, "display_name", target_id),
            role=str(_extra(arguments, "role", "worker_agent")),
            default_namespace=str(_extra(arguments, "default_namespace", "")),
            initial_grants=_extra(arguments, "initial_grants", ()),
            namespace_ceiling=_extra(arguments, "namespace_ceiling", ()),
            allow_external=bool(_extra(arguments, "allow_external", False)),
            enroll_ttl_s=int(_extra(arguments, "enroll_ttl_s", 900)),
            credential_ttl_days=_extra(arguments, "credential_ttl_days"),
            idle_timeout_days=_extra(arguments, "idle_timeout_days"),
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


async def _handle_revoke_agent(arguments: dict[str, Any]) -> list[TextContent]:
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
            cascade=bool(_extra(arguments, "cascade", False)),
            reason=str(_extra(arguments, "reason", "")),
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


async def _handle_grant(arguments: dict[str, Any]) -> list[TextContent]:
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
            ttl_days=_extra(arguments, "ttl_days"),
            delegatable=bool(_extra(arguments, "delegatable", False)),
            reason=str(_extra(arguments, "reason", "")),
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


async def _handle_revoke_grant(arguments: dict[str, Any]) -> list[TextContent]:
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
            reason=str(_extra(arguments, "reason", "")),
        )
    except AuthError as exc:
        return _handle_auth_error(exc)

    if not revoked:
        return error_response({"error": "grant_not_found", "detail": f"Grant '{grant_id}' not found"})

    return success_response({"revoked": True, "grant_id": grant_id})


async def _handle_inspect(arguments: dict[str, Any]) -> list[TextContent]:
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


async def _handle_archivist_access(arguments: dict[str, Any]) -> list[TextContent]:
    action = str(arguments.get("action") or "").strip().lower()
    if action == "enroll":
        return await _handle_enroll(arguments)
    if action == "revoke_agent":
        return await _handle_revoke_agent(arguments)
    if action == "grant":
        return await _handle_grant(arguments)
    if action == "revoke_grant":
        return await _handle_revoke_grant(arguments)
    if action == "inspect":
        return await _handle_inspect(arguments)
    return error_response(
        {
            "error": "invalid_action",
            "detail": f"Unsupported archivist_access action '{action}'.",
            "valid_actions": list(ACCESS_ACTIONS),
        }
    )


HANDLERS = {
    DELEGATION_TOOL_NAME: _handle_archivist_access,
}
