"""CLI handlers for ``archivist auth`` subcommands (INIT-028/SPEC-004).

Supports local SQLite/Postgres auth store bootstrap & operations as well as
remote HTTP enrollment exchange via ``--url``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from archivist.security.auth_service import AuthError, AuthService, redact_archivist_tokens
from archivist.security.trust_tiers import RequestContext
from archivist.storage.auth_repo import SqliteAuthRepository, get_auth_repository


async def _open_auth_service(db_path: Path | None) -> AuthService:
    if db_path is not None:
        repo = SqliteAuthRepository(db_path)
    else:
        repo = get_auth_repository()  # type: ignore[assignment]
    await repo.initialize()
    return AuthService(repo=repo)


async def _actor_context(service: AuthService, actor_id: str) -> RequestContext:
    principal = await service.repo.get_principal(actor_id)
    if principal is None:
        raise AuthError(f"Actor principal '{actor_id}' not found", code="unknown_principal")
    if principal.status != "active":
        raise AuthError(
            f"Actor principal '{actor_id}' is {principal.status}", code="principal_revoked"
        )
    grants = await service.repo.list_namespace_grants(
        principal_id=principal.id, include_revoked=False
    )
    return RequestContext(
        principal_id=principal.id,
        actor_type="verified_human" if principal.role in ("owner", "human") else "verified_agent",
        tenant_id=principal.tenant_id,
        source_client="archivist-cli",
        channel="cli",
        role=principal.role,
        auth_method="admin_key" if principal.role == "owner" else "agent_key",
        effective_grants=tuple((g.namespace_pattern, g.permissions) for g in grants),
        principal_revoked=False,
        default_namespace=principal.default_namespace,
    )


def _split_csv(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _emit_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")


def run_auth_cli(args: argparse.Namespace) -> int:
    """Dispatch ``archivist auth <action>`` subcommand."""
    action = getattr(args, "auth_action", None)
    if not action:
        sys.stderr.write(
            "Missing auth action (init-owner|mint-token|enroll|grant|revoke|inspect)\n"
        )
        return 2

    try:
        if action == "enroll" and getattr(args, "url", None):
            return _run_remote_enroll(args)
        return asyncio.run(_run_local_auth(action, args))
    except AuthError as exc:
        _emit_json({"error": exc.code, "detail": redact_archivist_tokens(exc.message)})
        return 1


def _run_remote_enroll(args: argparse.Namespace) -> int:
    import httpx

    base = str(args.url).rstrip("/")
    url = base if base.endswith("/auth/enroll") else f"{base}/auth/enroll"
    resp = httpx.post(
        url,
        json={"enrollment_token": args.token},
        timeout=30.0,
    )
    try:
        data = resp.json()
    except Exception:
        data = {"status_code": resp.status_code, "body": redact_archivist_tokens(resp.text)}
    _emit_json(data)
    return 0 if resp.status_code in (200, 201) else 1


async def _run_local_auth(action: str, args: argparse.Namespace) -> int:
    service = await _open_auth_service(getattr(args, "db", None))

    if action == "init-owner":
        principal, cred, raw_token = await service.bootstrap_owner(
            principal_id=args.principal_id,
            display_name=args.display_name or args.principal_id,
            allow_external=bool(args.allow_external),
            ttl_days=args.ttl_days,
        )
        _emit_json(
            {
                "principal_id": principal.id,
                "role": principal.role,
                "credential_id": cred.id,
                "key_prefix": cred.key_prefix,
                "token": raw_token,
                "allow_external": cred.allow_external,
                "expires_at": cred.expires_at,
            }
        )
        return 0

    if action == "mint-token":
        actor_ctx = await _actor_context(service, args.actor)
        principal, cred, raw_token = await service.mint_credential(
            actor_ctx,
            principal_id=args.principal_id,
            display_name=args.display_name or args.principal_id,
            role=args.role,
            token_kind=args.token_kind,
            ttl_days=args.ttl_days,
            idle_timeout_days=args.idle_timeout_days,
            allow_external=bool(args.allow_external),
            namespace_ceiling=_split_csv(args.ceiling),
        )
        _emit_json(
            {
                "principal_id": principal.id,
                "role": principal.role,
                "credential_id": cred.id,
                "key_prefix": cred.key_prefix,
                "token": raw_token,
                "allow_external": cred.allow_external,
                "namespace_ceiling": list(cred.namespace_ceiling),
                "expires_at": cred.expires_at,
            }
        )
        return 0

    if action == "enroll":
        principal, cred, raw_token = await service.exchange_enrollment_token(
            args.token,
            ingress="external" if getattr(args, "external", False) else "internal",
        )
        _emit_json(
            {
                "principal_id": principal.id,
                "role": principal.role,
                "credential_id": cred.id,
                "key_prefix": cred.key_prefix,
                "token": raw_token,
                "allow_external": cred.allow_external,
                "expires_at": cred.expires_at,
            }
        )
        return 0

    if action == "grant":
        actor_ctx = await _actor_context(service, args.actor)
        grant = await service.grant_namespace(
            actor_ctx,
            target_principal_id=args.principal_id,
            namespace_pattern=args.namespace,
            permissions=_split_csv(args.permissions) or ("read",),
            ttl_days=args.ttl_days,
            delegatable=bool(args.delegatable),
            reason=args.reason or "",
        )
        _emit_json(
            {
                "id": grant.id,
                "principal_id": grant.principal_id,
                "namespace_pattern": grant.namespace_pattern,
                "permissions": list(grant.permissions),
                "delegatable": grant.delegatable,
                "delegation_depth": grant.delegation_depth,
                "expires_at": grant.expires_at,
            }
        )
        return 0

    if action == "revoke":
        actor_ctx = await _actor_context(service, args.actor)
        result = await service.revoke_principal(
            actor_ctx,
            target_principal_id=args.principal_id,
            cascade=bool(args.cascade),
            reason=args.reason or "",
        )
        _emit_json(
            {
                "target_principal_id": result.target_principal_id,
                "revoked_principals": list(result.revoked_principals),
                "revoked_credentials_count": result.revoked_credentials_count,
                "revoked_enrollment_tokens_count": result.revoked_enrollment_tokens_count,
                "revoked_grants_count": result.revoked_grants_count,
            }
        )
        return 0

    if action == "inspect":
        actor_ctx = await _actor_context(service, args.actor)
        info = await service.inspect_access(
            actor_ctx,
            target_principal_id=args.principal_id,
        )
        _emit_json(info)
        return 0

    sys.stderr.write(f"Unknown auth action: {action}\n")
    return 2
