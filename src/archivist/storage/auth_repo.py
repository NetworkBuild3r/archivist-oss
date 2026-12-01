"""Dual-backend repository for zero-trust multi-agent auth and namespace grants.

Supports both SQLite (local/OSS) and PostgreSQL (production K8s) via native
parameterized SQL. Plaintext secrets are NEVER accepted or persisted here —
only ``key_prefix`` and SHA-256 hex digests.

Provenance: INIT-028/SPEC-002 (ADR-015).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from archivist.storage.migrations import load_migration_sql

logger = logging.getLogger("archivist.auth_repo")

AUTH_INVALIDATE_CHANNEL = "archivist_auth_invalidate"

PrincipalRole = Literal["owner", "human", "head_agent", "worker_agent", "service"]
PrincipalType = Literal["human", "agent", "service"]
PrincipalStatus = Literal["active", "revoked", "suspended"]
TokenKind = Literal["agent", "admin"]
DEFAULT_CREDENTIAL_KIND: str = "agent"

VALID_ROLES: frozenset[str] = frozenset({"owner", "human", "head_agent", "worker_agent", "service"})
VALID_PERMISSIONS: frozenset[str] = frozenset({"read", "write", "delete", "admin"})


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def parse_iso(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _json_list(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(str(x) for x in parsed if x is not None and str(x).strip())


def _json_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


@dataclass(frozen=True)
class AuthPrincipal:
    """One authenticated principal (human, head agent, worker agent, or service)."""

    id: str
    display_name: str
    principal_type: str = "agent"
    role: str = "worker_agent"
    parent_principal_id: str | None = None
    tenant_id: str = "default"
    default_namespace: str = ""
    status: str = "active"
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    revoked_at: str | None = None
    revoke_reason: str = ""

    @property
    def is_active(self) -> bool:
        return self.status == "active" and self.revoked_at is None


@dataclass(frozen=True)
class AuthCredential:
    """One hashed bearer credential bound to a principal (never holds plaintext)."""

    id: str
    principal_id: str
    key_prefix: str
    token_hash: str
    token_kind: str = DEFAULT_CREDENTIAL_KIND
    scopes: tuple[str, ...] = ()
    namespace_ceiling: tuple[str, ...] = ()
    allow_external: bool = False
    expires_at: str | None = None
    idle_timeout_s: int | None = None
    last_used_at: str | None = None
    grace_until: str | None = None
    rotated_from_id: str | None = None
    created_by: str = ""
    created_at: str = ""
    revoked_at: str | None = None
    revoke_reason: str = ""

    @property
    def is_revoked(self) -> bool:
        return self.revoked_at is not None


@dataclass(frozen=True)
class AuthEnrollmentToken:
    """One single-use (or bounded-use) enrollment invite token (hashed only)."""

    id: str
    target_principal_id: str
    token_hash: str
    issued_by: str
    scopes: tuple[str, ...] = ()
    namespace_ceiling: tuple[str, ...] = ()
    allow_external: bool = False
    credential_ttl_s: int | None = None
    idle_timeout_s: int | None = None
    max_uses: int = 1
    uses_count: int = 0
    expires_at: str = ""
    created_at: str = ""
    consumed_at: str | None = None
    revoked_at: str | None = None


@dataclass(frozen=True)
class NamespaceGrant:
    """One dynamic runtime namespace ACL grant."""

    id: str
    principal_id: str
    namespace_pattern: str
    permissions: tuple[str, ...] = ("read",)
    delegatable: bool = False
    granted_by: str = ""
    delegation_depth: int = 0
    reason: str = ""
    expires_at: str | None = None
    created_at: str = ""
    revoked_at: str | None = None
    revoked_by: str | None = None

    def is_active(self, *, now: datetime | None = None) -> bool:
        if self.revoked_at is not None:
            return False
        if self.expires_at:
            ref = now or datetime.now(UTC)
            exp = parse_iso(self.expires_at)
            if exp is not None and exp <= ref:
                return False
        return True


@dataclass(frozen=True)
class AuthAuditEntry:
    """One security audit log row for auth mutations or access denials."""

    id: str
    request_id: str
    actor_principal_id: str
    credential_id: str
    action: str
    target_principal_id: str
    namespace: str
    outcome: str
    detail: dict[str, Any]
    created_at: str


@dataclass(frozen=True)
class CascadeRevokeResult:
    """Summary of entities revoked by ``cascade_revoke_principal``."""

    target_principal_id: str
    revoked_principals: tuple[str, ...]
    revoked_credentials_count: int
    revoked_enrollment_tokens_count: int
    revoked_grants_count: int


def _row_to_principal(row: Any) -> AuthPrincipal:
    d = dict(row)
    return AuthPrincipal(
        id=str(d["id"]),
        display_name=str(d["display_name"]),
        principal_type=str(d["principal_type"]),
        role=str(d["role"]),
        parent_principal_id=str(d["parent_principal_id"]) if d.get("parent_principal_id") else None,
        tenant_id=str(d["tenant_id"]),
        default_namespace=str(d.get("default_namespace") or ""),
        status=str(d["status"]),
        metadata=_json_dict(d.get("metadata_json")),
        created_at=str(d["created_at"]),
        revoked_at=str(d["revoked_at"]) if d.get("revoked_at") else None,
        revoke_reason=str(d.get("revoke_reason") or ""),
    )


def _row_to_credential(row: Any) -> AuthCredential:
    d = dict(row)
    return AuthCredential(
        id=str(d["id"]),
        principal_id=str(d["principal_id"]),
        key_prefix=str(d["key_prefix"]),
        token_hash=str(d["token_hash"]),
        token_kind=str(d.get("token_kind") or "agent"),
        scopes=_json_list(d.get("scopes_json")),
        namespace_ceiling=_json_list(d.get("namespace_ceiling_json")),
        allow_external=bool(d.get("allow_external")),
        expires_at=str(d["expires_at"]) if d.get("expires_at") else None,
        idle_timeout_s=int(d["idle_timeout_s"]) if d.get("idle_timeout_s") is not None else None,
        last_used_at=str(d["last_used_at"]) if d.get("last_used_at") else None,
        grace_until=str(d["grace_until"]) if d.get("grace_until") else None,
        rotated_from_id=str(d["rotated_from_id"]) if d.get("rotated_from_id") else None,
        created_by=str(d.get("created_by") or ""),
        created_at=str(d["created_at"]),
        revoked_at=str(d["revoked_at"]) if d.get("revoked_at") else None,
        revoke_reason=str(d.get("revoke_reason") or ""),
    )


def _row_to_enrollment(row: Any) -> AuthEnrollmentToken:
    d = dict(row)
    return AuthEnrollmentToken(
        id=str(d["id"]),
        target_principal_id=str(d["target_principal_id"]),
        token_hash=str(d["token_hash"]),
        issued_by=str(d["issued_by"]),
        scopes=_json_list(d.get("scopes_json")),
        namespace_ceiling=_json_list(d.get("namespace_ceiling_json")),
        allow_external=bool(d.get("allow_external")),
        credential_ttl_s=(
            int(d["credential_ttl_s"]) if d.get("credential_ttl_s") is not None else None
        ),
        idle_timeout_s=int(d["idle_timeout_s"]) if d.get("idle_timeout_s") is not None else None,
        max_uses=int(d.get("max_uses") or 1),
        uses_count=int(d.get("uses_count") or 0),
        expires_at=str(d["expires_at"]),
        created_at=str(d["created_at"]),
        consumed_at=str(d["consumed_at"]) if d.get("consumed_at") else None,
        revoked_at=str(d["revoked_at"]) if d.get("revoked_at") else None,
    )


def _row_to_grant(row: Any) -> NamespaceGrant:
    d = dict(row)
    return NamespaceGrant(
        id=str(d["id"]),
        principal_id=str(d["principal_id"]),
        namespace_pattern=str(d["namespace_pattern"]),
        permissions=_json_list(d.get("permissions_json")),
        delegatable=bool(d.get("delegatable")),
        granted_by=str(d["granted_by"]),
        delegation_depth=int(d.get("delegation_depth") or 0),
        reason=str(d.get("reason") or ""),
        expires_at=str(d["expires_at"]) if d.get("expires_at") else None,
        created_at=str(d["created_at"]),
        revoked_at=str(d["revoked_at"]) if d.get("revoked_at") else None,
        revoked_by=str(d["revoked_by"]) if d.get("revoked_by") else None,
    )


def _row_to_audit(row: Any) -> AuthAuditEntry:
    d = dict(row)
    return AuthAuditEntry(
        id=str(d["id"]),
        request_id=str(d.get("request_id") or ""),
        actor_principal_id=str(d.get("actor_principal_id") or ""),
        credential_id=str(d.get("credential_id") or ""),
        action=str(d["action"]),
        target_principal_id=str(d.get("target_principal_id") or ""),
        namespace=str(d.get("namespace") or ""),
        outcome=str(d["outcome"]),
        detail=_json_dict(d.get("detail_json")),
        created_at=str(d["created_at"]),
    )


@runtime_checkable
class AuthRepository(Protocol):
    """Async repository interface implemented by SQLite and PostgreSQL backends."""

    async def initialize(self) -> None: ...

    async def create_principal(
        self,
        *,
        principal_id: str,
        display_name: str,
        principal_type: str = "agent",
        role: str = "worker_agent",
        parent_principal_id: str | None = None,
        tenant_id: str = "default",
        default_namespace: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> AuthPrincipal: ...

    async def get_principal(self, principal_id: str) -> AuthPrincipal | None: ...

    async def list_principals(
        self,
        *,
        parent_principal_id: str | None = None,
        include_revoked: bool = False,
    ) -> list[AuthPrincipal]: ...

    async def create_credential(
        self,
        *,
        principal_id: str,
        key_prefix: str,
        token_hash: str,
        token_kind: str = DEFAULT_CREDENTIAL_KIND,
        scopes: Sequence[str] = (),
        namespace_ceiling: Sequence[str] = (),
        allow_external: bool = False,
        expires_at: str | None = None,
        idle_timeout_s: int | None = None,
        grace_until: str | None = None,
        rotated_from_id: str | None = None,
        created_by: str = "",
    ) -> AuthCredential: ...

    async def get_credential_by_prefix(self, key_prefix: str) -> AuthCredential | None: ...

    async def get_credential_by_id(self, credential_id: str) -> AuthCredential | None: ...

    async def list_credentials(
        self,
        *,
        principal_id: str,
        include_revoked: bool = False,
    ) -> list[AuthCredential]: ...

    async def touch_credential_last_used(self, credential_id: str, timestamp: str) -> None: ...

    async def set_credential_grace_until(self, credential_id: str, grace_until: str) -> None: ...

    async def revoke_credential(self, credential_id: str, *, reason: str = "") -> bool: ...

    async def create_enrollment_token(
        self,
        *,
        target_principal_id: str,
        token_hash: str,
        issued_by: str,
        expires_at: str,
        scopes: Sequence[str] = (),
        namespace_ceiling: Sequence[str] = (),
        allow_external: bool = False,
        credential_ttl_s: int | None = None,
        idle_timeout_s: int | None = None,
        max_uses: int = 1,
    ) -> AuthEnrollmentToken: ...

    async def consume_enrollment_token(
        self, token_hash: str, *, now_iso: str | None = None
    ) -> AuthEnrollmentToken | None: ...

    async def create_namespace_grant(
        self,
        *,
        principal_id: str,
        namespace_pattern: str,
        permissions: Sequence[str],
        granted_by: str,
        delegatable: bool = False,
        delegation_depth: int = 0,
        reason: str = "",
        expires_at: str | None = None,
    ) -> NamespaceGrant: ...

    async def list_namespace_grants(
        self,
        *,
        principal_id: str | None = None,
        granted_by: str | None = None,
        include_revoked: bool = False,
    ) -> list[NamespaceGrant]: ...

    async def revoke_namespace_grant(
        self,
        grant_id: str,
        *,
        revoked_by: str,
    ) -> NamespaceGrant | None: ...

    async def cascade_revoke_principal(
        self,
        principal_id: str,
        *,
        actor_principal_id: str,
        reason: str = "",
        cascade: bool = True,
    ) -> CascadeRevokeResult: ...

    async def record_audit(
        self,
        *,
        action: str,
        outcome: str,
        actor_principal_id: str = "",
        credential_id: str = "",
        target_principal_id: str = "",
        namespace: str = "",
        request_id: str = "",
        detail: dict[str, Any] | None = None,
    ) -> AuthAuditEntry: ...

    async def list_audit_entries(
        self,
        *,
        actor_principal_id: str | None = None,
        action: str | None = None,
        limit: int = 100,
    ) -> list[AuthAuditEntry]: ...

    async def count_recent_mutations(
        self,
        *,
        actor_principal_id: str,
        actions: Sequence[str],
        since_iso: str,
    ) -> int: ...

    async def publish_invalidation(self, principal_id: str) -> None: ...


class SqliteAuthRepository:
    """Thread-safe SQLite implementation of :class:`AuthRepository`."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        invalidation_callback: Callable[[str], None] | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._invalidation_callbacks: list[Callable[[str], None]] = []
        if invalidation_callback is not None:
            self._invalidation_callbacks.append(invalidation_callback)
        self._initialized = False

    def register_invalidation_callback(self, cb: Callable[[str], None]) -> None:
        with self._lock:
            self._invalidation_callbacks.append(cb)

    def _connect(self) -> sqlite3.Connection:
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        if self.db_path != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def initialize_sync(self) -> None:
        with self._lock:
            if self._initialized:
                return
            sql = load_migration_sql("sqlite", "002_zero_trust_auth")
            conn = self._connect()
            try:
                conn.executescript(sql)
            finally:
                conn.close()
            self._initialized = True

    async def initialize(self) -> None:
        await asyncio.to_thread(self.initialize_sync)

    def _ensure_init(self) -> None:
        if not self._initialized:
            self.initialize_sync()

    def _emit_invalidation(self, principal_id: str) -> None:
        with self._lock:
            callbacks = list(self._invalidation_callbacks)
        for cb in callbacks:
            try:
                cb(principal_id)
            except Exception as exc:
                logger.debug("auth invalidation callback error: %s", exc)

    async def publish_invalidation(self, principal_id: str) -> None:
        self._emit_invalidation(principal_id)

    def _create_principal_sync(
        self,
        *,
        principal_id: str,
        display_name: str,
        principal_type: str,
        role: str,
        parent_principal_id: str | None,
        tenant_id: str,
        default_namespace: str,
        metadata: dict[str, Any] | None,
    ) -> AuthPrincipal:
        self._ensure_init()
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role {role!r}; expected one of {sorted(VALID_ROLES)}")
        now = utc_now_iso()
        meta_json = json.dumps(metadata or {}, separators=(",", ":"))
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT INTO auth_principals (
                        id, display_name, principal_type, role, parent_principal_id,
                        tenant_id, default_namespace, status, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
                    """,
                    (
                        principal_id,
                        display_name,
                        principal_type,
                        role,
                        parent_principal_id,
                        tenant_id,
                        default_namespace,
                        meta_json,
                        now,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM auth_principals WHERE id = ?",
                    (principal_id,),
                ).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return _row_to_principal(row)

    async def create_principal(
        self,
        *,
        principal_id: str,
        display_name: str,
        principal_type: str = "agent",
        role: str = "worker_agent",
        parent_principal_id: str | None = None,
        tenant_id: str = "default",
        default_namespace: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> AuthPrincipal:
        return await asyncio.to_thread(
            self._create_principal_sync,
            principal_id=principal_id,
            display_name=display_name,
            principal_type=principal_type,
            role=role,
            parent_principal_id=parent_principal_id,
            tenant_id=tenant_id,
            default_namespace=default_namespace,
            metadata=metadata,
        )

    def _get_principal_sync(self, principal_id: str) -> AuthPrincipal | None:
        self._ensure_init()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM auth_principals WHERE id = ?",
                    (principal_id,),
                ).fetchone()
            finally:
                conn.close()
        return _row_to_principal(row) if row is not None else None

    async def get_principal(self, principal_id: str) -> AuthPrincipal | None:
        return await asyncio.to_thread(self._get_principal_sync, principal_id)

    def _list_principals_sync(
        self,
        *,
        parent_principal_id: str | None,
        include_revoked: bool,
    ) -> list[AuthPrincipal]:
        self._ensure_init()
        clauses: list[str] = []
        params: list[Any] = []
        if parent_principal_id is not None:
            clauses.append("parent_principal_id = ?")
            params.append(parent_principal_id)
        if not include_revoked:
            clauses.append("status = 'active' AND revoked_at IS NULL")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"SELECT * FROM auth_principals {where} ORDER BY created_at ASC",
                    tuple(params),
                ).fetchall()
            finally:
                conn.close()
        return [_row_to_principal(r) for r in rows]

    async def list_principals(
        self,
        *,
        parent_principal_id: str | None = None,
        include_revoked: bool = False,
    ) -> list[AuthPrincipal]:
        return await asyncio.to_thread(
            self._list_principals_sync,
            parent_principal_id=parent_principal_id,
            include_revoked=include_revoked,
        )

    def _create_credential_sync(
        self,
        *,
        principal_id: str,
        key_prefix: str,
        token_hash: str,
        token_kind: str,
        scopes: Sequence[str],
        namespace_ceiling: Sequence[str],
        allow_external: bool,
        expires_at: str | None,
        idle_timeout_s: int | None,
        grace_until: str | None,
        rotated_from_id: str | None,
        created_by: str,
    ) -> AuthCredential:
        self._ensure_init()
        cid = str(uuid.uuid4())
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT INTO auth_credentials (
                        id, principal_id, key_prefix, token_hash, token_kind,
                        scopes_json, namespace_ceiling_json, allow_external,
                        expires_at, idle_timeout_s, grace_until, rotated_from_id,
                        created_by, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        principal_id,
                        key_prefix,
                        token_hash,
                        token_kind,
                        json.dumps(list(scopes), separators=(",", ":")),
                        json.dumps(list(namespace_ceiling), separators=(",", ":")),
                        1 if allow_external else 0,
                        expires_at,
                        idle_timeout_s,
                        grace_until,
                        rotated_from_id,
                        created_by,
                        now,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM auth_credentials WHERE id = ?",
                    (cid,),
                ).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return _row_to_credential(row)

    async def create_credential(
        self,
        *,
        principal_id: str,
        key_prefix: str,
        token_hash: str,
        token_kind: str = DEFAULT_CREDENTIAL_KIND,
        scopes: Sequence[str] = (),
        namespace_ceiling: Sequence[str] = (),
        allow_external: bool = False,
        expires_at: str | None = None,
        idle_timeout_s: int | None = None,
        grace_until: str | None = None,
        rotated_from_id: str | None = None,
        created_by: str = "",
    ) -> AuthCredential:
        return await asyncio.to_thread(
            self._create_credential_sync,
            principal_id=principal_id,
            key_prefix=key_prefix,
            token_hash=token_hash,
            token_kind=token_kind,
            scopes=scopes,
            namespace_ceiling=namespace_ceiling,
            allow_external=allow_external,
            expires_at=expires_at,
            idle_timeout_s=idle_timeout_s,
            grace_until=grace_until,
            rotated_from_id=rotated_from_id,
            created_by=created_by,
        )

    def _get_credential_by_prefix_sync(self, key_prefix: str) -> AuthCredential | None:
        self._ensure_init()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM auth_credentials WHERE key_prefix = ?",
                    (key_prefix,),
                ).fetchone()
            finally:
                conn.close()
        return _row_to_credential(row) if row is not None else None

    async def get_credential_by_prefix(self, key_prefix: str) -> AuthCredential | None:
        return await asyncio.to_thread(self._get_credential_by_prefix_sync, key_prefix)

    def _get_credential_by_id_sync(self, credential_id: str) -> AuthCredential | None:
        self._ensure_init()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM auth_credentials WHERE id = ?",
                    (credential_id,),
                ).fetchone()
            finally:
                conn.close()
        return _row_to_credential(row) if row is not None else None

    async def get_credential_by_id(self, credential_id: str) -> AuthCredential | None:
        return await asyncio.to_thread(self._get_credential_by_id_sync, credential_id)

    def _list_credentials_sync(
        self, *, principal_id: str, include_revoked: bool
    ) -> list[AuthCredential]:
        self._ensure_init()
        sql = "SELECT * FROM auth_credentials WHERE principal_id = ?"
        if not include_revoked:
            sql += " AND revoked_at IS NULL"
        sql += " ORDER BY created_at DESC"
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(sql, (principal_id,)).fetchall()
            finally:
                conn.close()
        return [_row_to_credential(r) for r in rows]

    async def list_credentials(
        self, *, principal_id: str, include_revoked: bool = False
    ) -> list[AuthCredential]:
        return await asyncio.to_thread(
            self._list_credentials_sync,
            principal_id=principal_id,
            include_revoked=include_revoked,
        )

    def _touch_credential_sync(self, credential_id: str, timestamp: str) -> None:
        self._ensure_init()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "UPDATE auth_credentials SET last_used_at = ? WHERE id = ?",
                    (timestamp, credential_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    async def touch_credential_last_used(self, credential_id: str, timestamp: str) -> None:
        await asyncio.to_thread(self._touch_credential_sync, credential_id, timestamp)

    def _set_grace_until_sync(self, credential_id: str, grace_until: str) -> None:
        self._ensure_init()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "UPDATE auth_credentials SET grace_until = ? WHERE id = ?",
                    (grace_until, credential_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    async def set_credential_grace_until(self, credential_id: str, grace_until: str) -> None:
        await asyncio.to_thread(self._set_grace_until_sync, credential_id, grace_until)

    def _revoke_credential_sync(self, credential_id: str, *, reason: str) -> tuple[bool, str]:
        self._ensure_init()
        now = utc_now_iso()
        principal_id = ""
        changed = False
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT principal_id, revoked_at FROM auth_credentials WHERE id = ?",
                    (credential_id,),
                ).fetchone()
                if row is not None:
                    principal_id = str(row["principal_id"])
                    if row["revoked_at"] is None:
                        conn.execute(
                            "UPDATE auth_credentials SET revoked_at = ?, revoke_reason = ? "
                            "WHERE id = ?",
                            (now, reason, credential_id),
                        )
                        changed = True
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return changed, principal_id

    async def revoke_credential(self, credential_id: str, *, reason: str = "") -> bool:
        changed, principal_id = await asyncio.to_thread(
            self._revoke_credential_sync, credential_id, reason=reason
        )
        if changed and principal_id:
            await self.publish_invalidation(principal_id)
        return changed

    def _create_enrollment_token_sync(
        self,
        *,
        target_principal_id: str,
        token_hash: str,
        issued_by: str,
        expires_at: str,
        scopes: Sequence[str],
        namespace_ceiling: Sequence[str],
        allow_external: bool,
        credential_ttl_s: int | None,
        idle_timeout_s: int | None,
        max_uses: int,
    ) -> AuthEnrollmentToken:
        self._ensure_init()
        eid = str(uuid.uuid4())
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT INTO auth_enrollment_tokens (
                        id, target_principal_id, token_hash, issued_by,
                        scopes_json, namespace_ceiling_json, allow_external,
                        credential_ttl_s, idle_timeout_s, max_uses, uses_count,
                        expires_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        eid,
                        target_principal_id,
                        token_hash,
                        issued_by,
                        json.dumps(list(scopes), separators=(",", ":")),
                        json.dumps(list(namespace_ceiling), separators=(",", ":")),
                        1 if allow_external else 0,
                        credential_ttl_s,
                        idle_timeout_s,
                        max(1, int(max_uses)),
                        expires_at,
                        now,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM auth_enrollment_tokens WHERE id = ?",
                    (eid,),
                ).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return _row_to_enrollment(row)

    async def create_enrollment_token(
        self,
        *,
        target_principal_id: str,
        token_hash: str,
        issued_by: str,
        expires_at: str,
        scopes: Sequence[str] = (),
        namespace_ceiling: Sequence[str] = (),
        allow_external: bool = False,
        credential_ttl_s: int | None = None,
        idle_timeout_s: int | None = None,
        max_uses: int = 1,
    ) -> AuthEnrollmentToken:
        return await asyncio.to_thread(
            self._create_enrollment_token_sync,
            target_principal_id=target_principal_id,
            token_hash=token_hash,
            issued_by=issued_by,
            expires_at=expires_at,
            scopes=scopes,
            namespace_ceiling=namespace_ceiling,
            allow_external=allow_external,
            credential_ttl_s=credential_ttl_s,
            idle_timeout_s=idle_timeout_s,
            max_uses=max_uses,
        )

    def _consume_enrollment_token_sync(
        self, token_hash: str, *, now_iso: str | None
    ) -> AuthEnrollmentToken | None:
        self._ensure_init()
        ref_now = parse_iso(now_iso) if now_iso else datetime.now(UTC)
        assert ref_now is not None
        now_s = ref_now.isoformat()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT * FROM auth_enrollment_tokens WHERE token_hash = ?",
                    (token_hash,),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return None
                rec = _row_to_enrollment(row)
                exp = parse_iso(rec.expires_at)
                if (
                    rec.revoked_at is not None
                    or rec.uses_count >= rec.max_uses
                    or (exp is not None and exp <= ref_now)
                ):
                    conn.execute("ROLLBACK")
                    return None
                new_uses = rec.uses_count + 1
                consumed = now_s if new_uses >= rec.max_uses else None
                cur = conn.execute(
                    """
                    UPDATE auth_enrollment_tokens
                       SET uses_count = uses_count + 1,
                           consumed_at = COALESCE(consumed_at, ?)
                     WHERE id = ?
                       AND revoked_at IS NULL
                       AND uses_count < max_uses
                    """,
                    (consumed, rec.id),
                )
                if cur.rowcount != 1:
                    conn.execute("ROLLBACK")
                    return None
                updated = conn.execute(
                    "SELECT * FROM auth_enrollment_tokens WHERE id = ?",
                    (rec.id,),
                ).fetchone()
                conn.execute("COMMIT")
                return _row_to_enrollment(updated)
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    async def consume_enrollment_token(
        self, token_hash: str, *, now_iso: str | None = None
    ) -> AuthEnrollmentToken | None:
        return await asyncio.to_thread(
            self._consume_enrollment_token_sync, token_hash, now_iso=now_iso
        )

    def _create_grant_sync(
        self,
        *,
        principal_id: str,
        namespace_pattern: str,
        permissions: Sequence[str],
        granted_by: str,
        delegatable: bool,
        delegation_depth: int,
        reason: str,
        expires_at: str | None,
    ) -> NamespaceGrant:
        self._ensure_init()
        clean_perms = tuple(sorted({p.strip().lower() for p in permissions if p.strip()}))
        if not clean_perms or any(p not in VALID_PERMISSIONS for p in clean_perms):
            raise ValueError(f"Invalid permissions: {permissions!r}")
        gid = str(uuid.uuid4())
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT INTO namespace_grants (
                        id, principal_id, namespace_pattern, permissions_json,
                        delegatable, granted_by, delegation_depth, reason,
                        expires_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        gid,
                        principal_id,
                        namespace_pattern,
                        json.dumps(list(clean_perms), separators=(",", ":")),
                        1 if delegatable else 0,
                        granted_by,
                        int(delegation_depth),
                        reason,
                        expires_at,
                        now,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM namespace_grants WHERE id = ?",
                    (gid,),
                ).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return _row_to_grant(row)

    async def create_namespace_grant(
        self,
        *,
        principal_id: str,
        namespace_pattern: str,
        permissions: Sequence[str],
        granted_by: str,
        delegatable: bool = False,
        delegation_depth: int = 0,
        reason: str = "",
        expires_at: str | None = None,
    ) -> NamespaceGrant:
        grant = await asyncio.to_thread(
            self._create_grant_sync,
            principal_id=principal_id,
            namespace_pattern=namespace_pattern,
            permissions=permissions,
            granted_by=granted_by,
            delegatable=delegatable,
            delegation_depth=delegation_depth,
            reason=reason,
            expires_at=expires_at,
        )
        await self.publish_invalidation(principal_id)
        return grant

    def _list_grants_sync(
        self,
        *,
        principal_id: str | None,
        granted_by: str | None,
        include_revoked: bool,
    ) -> list[NamespaceGrant]:
        self._ensure_init()
        clauses: list[str] = []
        params: list[Any] = []
        if principal_id is not None:
            clauses.append("principal_id = ?")
            params.append(principal_id)
        if granted_by is not None:
            clauses.append("granted_by = ?")
            params.append(granted_by)
        if not include_revoked:
            clauses.append("revoked_at IS NULL")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"SELECT * FROM namespace_grants {where} ORDER BY created_at ASC",
                    tuple(params),
                ).fetchall()
            finally:
                conn.close()
        return [_row_to_grant(r) for r in rows]

    async def list_namespace_grants(
        self,
        *,
        principal_id: str | None = None,
        granted_by: str | None = None,
        include_revoked: bool = False,
    ) -> list[NamespaceGrant]:
        return await asyncio.to_thread(
            self._list_grants_sync,
            principal_id=principal_id,
            granted_by=granted_by,
            include_revoked=include_revoked,
        )

    def _revoke_grant_sync(self, grant_id: str, *, revoked_by: str) -> NamespaceGrant | None:
        self._ensure_init()
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT * FROM namespace_grants WHERE id = ?",
                    (grant_id,),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return None
                conn.execute(
                    "UPDATE namespace_grants SET revoked_at = COALESCE(revoked_at, ?), "
                    "revoked_by = COALESCE(revoked_by, ?) WHERE id = ?",
                    (now, revoked_by, grant_id),
                )
                updated = conn.execute(
                    "SELECT * FROM namespace_grants WHERE id = ?",
                    (grant_id,),
                ).fetchone()
                conn.execute("COMMIT")
                return _row_to_grant(updated)
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    async def revoke_namespace_grant(
        self, grant_id: str, *, revoked_by: str
    ) -> NamespaceGrant | None:
        grant = await asyncio.to_thread(self._revoke_grant_sync, grant_id, revoked_by=revoked_by)
        if grant is not None:
            await self.publish_invalidation(grant.principal_id)
        return grant

    def _cascade_revoke_sync(
        self,
        principal_id: str,
        *,
        actor_principal_id: str,
        reason: str,
        cascade: bool,
    ) -> CascadeRevokeResult:
        self._ensure_init()
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                targets: list[str] = [principal_id]
                if cascade:
                    # Collect full descendant tree of enrolled worker principals.
                    frontier = [principal_id]
                    seen = {principal_id}
                    while frontier:
                        placeholders = ",".join("?" for _ in frontier)
                        rows = conn.execute(
                            f"SELECT id FROM auth_principals WHERE parent_principal_id IN ({placeholders})",
                            tuple(frontier),
                        ).fetchall()
                        next_frontier: list[str] = []
                        for r in rows:
                            cid = str(r["id"])
                            if cid not in seen:
                                seen.add(cid)
                                targets.append(cid)
                                next_frontier.append(cid)
                        frontier = next_frontier

                placeholders = ",".join("?" for _ in targets)
                conn.execute(
                    f"UPDATE auth_principals SET status = 'revoked', "
                    f"revoked_at = COALESCE(revoked_at, ?), "
                    f"revoke_reason = CASE WHEN revoke_reason = '' THEN ? ELSE revoke_reason END "
                    f"WHERE id IN ({placeholders})",
                    (now, reason, *targets),
                )
                cred_cur = conn.execute(
                    f"UPDATE auth_credentials SET revoked_at = COALESCE(revoked_at, ?), "
                    f"revoke_reason = CASE WHEN revoke_reason = '' THEN ? ELSE revoke_reason END "
                    f"WHERE revoked_at IS NULL AND (principal_id IN ({placeholders}) "
                    + (f"OR created_by IN ({placeholders})" if cascade else "")
                    + ")",
                    ((now, reason, *targets, *targets) if cascade else (now, reason, *targets)),
                )
                enroll_cur = conn.execute(
                    f"UPDATE auth_enrollment_tokens SET revoked_at = COALESCE(revoked_at, ?) "
                    f"WHERE revoked_at IS NULL AND (target_principal_id IN ({placeholders}) "
                    + (f"OR issued_by IN ({placeholders})" if cascade else "")
                    + ")",
                    ((now, *targets, *targets) if cascade else (now, *targets)),
                )
                grants_cur = conn.execute(
                    f"UPDATE namespace_grants SET revoked_at = COALESCE(revoked_at, ?), "
                    f"revoked_by = COALESCE(revoked_by, ?) "
                    f"WHERE revoked_at IS NULL AND (principal_id IN ({placeholders}) "
                    + (f"OR granted_by IN ({placeholders})" if cascade else "")
                    + ")",
                    (
                        (now, actor_principal_id, *targets, *targets)
                        if cascade
                        else (now, actor_principal_id, *targets)
                    ),
                )
                audit_id = str(uuid.uuid4())
                detail = json.dumps(
                    {
                        "cascade": cascade,
                        "reason": reason,
                        "revoked_principals": targets,
                        "revoked_credentials": cred_cur.rowcount,
                        "revoked_enrollment_tokens": enroll_cur.rowcount,
                        "revoked_grants": grants_cur.rowcount,
                    },
                    separators=(",", ":"),
                )
                conn.execute(
                    """
                    INSERT INTO auth_audit_log (
                        id, request_id, actor_principal_id, credential_id, action,
                        target_principal_id, namespace, outcome, detail_json, created_at
                    ) VALUES (?, '', ?, '', ?, ?, '', 'allowed', ?, ?)
                    """,
                    (
                        audit_id,
                        actor_principal_id,
                        "cascade_revoke" if cascade else "revoke_principal",
                        principal_id,
                        detail,
                        now,
                    ),
                )
                conn.execute("COMMIT")
                return CascadeRevokeResult(
                    target_principal_id=principal_id,
                    revoked_principals=tuple(targets),
                    revoked_credentials_count=int(cred_cur.rowcount or 0),
                    revoked_enrollment_tokens_count=int(enroll_cur.rowcount or 0),
                    revoked_grants_count=int(grants_cur.rowcount or 0),
                )
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    async def cascade_revoke_principal(
        self,
        principal_id: str,
        *,
        actor_principal_id: str,
        reason: str = "",
        cascade: bool = True,
    ) -> CascadeRevokeResult:
        res = await asyncio.to_thread(
            self._cascade_revoke_sync,
            principal_id,
            actor_principal_id=actor_principal_id,
            reason=reason,
            cascade=cascade,
        )
        # Emit global wildcard invalidation on cascade so grants issued to third parties evict too.
        await self.publish_invalidation("*" if cascade else principal_id)
        return res

    def _record_audit_sync(
        self,
        *,
        action: str,
        outcome: str,
        actor_principal_id: str,
        credential_id: str,
        target_principal_id: str,
        namespace: str,
        request_id: str,
        detail: dict[str, Any] | None,
    ) -> AuthAuditEntry:
        self._ensure_init()
        aid = str(uuid.uuid4())
        now = utc_now_iso()
        detail_json = json.dumps(detail or {}, separators=(",", ":"))
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT INTO auth_audit_log (
                        id, request_id, actor_principal_id, credential_id, action,
                        target_principal_id, namespace, outcome, detail_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        aid,
                        request_id,
                        actor_principal_id,
                        credential_id,
                        action,
                        target_principal_id,
                        namespace,
                        outcome,
                        detail_json,
                        now,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM auth_audit_log WHERE id = ?",
                    (aid,),
                ).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return _row_to_audit(row)

    async def record_audit(
        self,
        *,
        action: str,
        outcome: str,
        actor_principal_id: str = "",
        credential_id: str = "",
        target_principal_id: str = "",
        namespace: str = "",
        request_id: str = "",
        detail: dict[str, Any] | None = None,
    ) -> AuthAuditEntry:
        return await asyncio.to_thread(
            self._record_audit_sync,
            action=action,
            outcome=outcome,
            actor_principal_id=actor_principal_id,
            credential_id=credential_id,
            target_principal_id=target_principal_id,
            namespace=namespace,
            request_id=request_id,
            detail=detail,
        )

    def _list_audit_sync(
        self,
        *,
        actor_principal_id: str | None,
        action: str | None,
        limit: int,
    ) -> list[AuthAuditEntry]:
        self._ensure_init()
        clauses: list[str] = []
        params: list[Any] = []
        if actor_principal_id is not None:
            clauses.append("actor_principal_id = ?")
            params.append(actor_principal_id)
        if action is not None:
            clauses.append("action = ?")
            params.append(action)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"SELECT * FROM auth_audit_log {where} ORDER BY created_at DESC LIMIT ?",
                    tuple(params),
                ).fetchall()
            finally:
                conn.close()
        return [_row_to_audit(r) for r in rows]

    async def list_audit_entries(
        self,
        *,
        actor_principal_id: str | None = None,
        action: str | None = None,
        limit: int = 100,
    ) -> list[AuthAuditEntry]:
        return await asyncio.to_thread(
            self._list_audit_sync,
            actor_principal_id=actor_principal_id,
            action=action,
            limit=limit,
        )

    def _count_recent_mutations_sync(
        self,
        *,
        actor_principal_id: str,
        actions: Sequence[str],
        since_iso: str,
    ) -> int:
        self._ensure_init()
        if not actions:
            return 0
        placeholders = ",".join("?" for _ in actions)
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    f"SELECT COUNT(*) AS c FROM auth_audit_log "
                    f"WHERE actor_principal_id = ? AND action IN ({placeholders}) "
                    f"AND outcome = 'allowed' AND created_at >= ?",
                    (actor_principal_id, *actions, since_iso),
                ).fetchone()
            finally:
                conn.close()
        return int(row["c"]) if row is not None else 0

    async def count_recent_mutations(
        self,
        *,
        actor_principal_id: str,
        actions: Sequence[str],
        since_iso: str,
    ) -> int:
        return await asyncio.to_thread(
            self._count_recent_mutations_sync,
            actor_principal_id=actor_principal_id,
            actions=actions,
            since_iso=since_iso,
        )


class PostgresAuthRepository:
    """Native PostgreSQL (``asyncpg``) implementation of :class:`AuthRepository`.

    Uses ``$1, $2, ...`` parameters and ``pg_notify('archivist_auth_invalidate', ...)``
    for immediate cross-replica cache eviction.
    """

    def __init__(self, pool: Any) -> None:
        self._pool = pool
        self._initialized = False

    async def initialize(self) -> None:
        if self._initialized:
            return
        sql = load_migration_sql("postgres", "002_zero_trust_auth")
        async with self._pool.acquire() as conn:
            await conn.execute(sql)
        self._initialized = True

    async def publish_invalidation(self, principal_id: str) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "SELECT pg_notify($1, $2)",
                AUTH_INVALIDATE_CHANNEL,
                principal_id,
            )

    async def create_principal(
        self,
        *,
        principal_id: str,
        display_name: str,
        principal_type: str = "agent",
        role: str = "worker_agent",
        parent_principal_id: str | None = None,
        tenant_id: str = "default",
        default_namespace: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> AuthPrincipal:
        await self.initialize()
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role {role!r}; expected one of {sorted(VALID_ROLES)}")
        now = utc_now_iso()
        meta_json = json.dumps(metadata or {}, separators=(",", ":"))
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO auth_principals (
                    id, display_name, principal_type, role, parent_principal_id,
                    tenant_id, default_namespace, status, metadata_json, created_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, 'active', $8, $9)
                RETURNING *
                """,
                principal_id,
                display_name,
                principal_type,
                role,
                parent_principal_id,
                tenant_id,
                default_namespace,
                meta_json,
                now,
            )
        return _row_to_principal(row)

    async def get_principal(self, principal_id: str) -> AuthPrincipal | None:
        await self.initialize()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM auth_principals WHERE id = $1",
                principal_id,
            )
        return _row_to_principal(row) if row is not None else None

    async def list_principals(
        self,
        *,
        parent_principal_id: str | None = None,
        include_revoked: bool = False,
    ) -> list[AuthPrincipal]:
        await self.initialize()
        clauses: list[str] = []
        params: list[Any] = []
        if parent_principal_id is not None:
            params.append(parent_principal_id)
            clauses.append(f"parent_principal_id = ${len(params)}")
        if not include_revoked:
            clauses.append("status = 'active' AND revoked_at IS NULL")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT * FROM auth_principals {where} ORDER BY created_at ASC",
                *params,
            )
        return [_row_to_principal(r) for r in rows]

    async def create_credential(
        self,
        *,
        principal_id: str,
        key_prefix: str,
        token_hash: str,
        token_kind: str = DEFAULT_CREDENTIAL_KIND,
        scopes: Sequence[str] = (),
        namespace_ceiling: Sequence[str] = (),
        allow_external: bool = False,
        expires_at: str | None = None,
        idle_timeout_s: int | None = None,
        grace_until: str | None = None,
        rotated_from_id: str | None = None,
        created_by: str = "",
    ) -> AuthCredential:
        await self.initialize()
        cid = str(uuid.uuid4())
        now = utc_now_iso()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO auth_credentials (
                    id, principal_id, key_prefix, token_hash, token_kind,
                    scopes_json, namespace_ceiling_json, allow_external,
                    expires_at, idle_timeout_s, grace_until, rotated_from_id,
                    created_by, created_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
                RETURNING *
                """,
                cid,
                principal_id,
                key_prefix,
                token_hash,
                token_kind,
                json.dumps(list(scopes), separators=(",", ":")),
                json.dumps(list(namespace_ceiling), separators=(",", ":")),
                1 if allow_external else 0,
                expires_at,
                idle_timeout_s,
                grace_until,
                rotated_from_id,
                created_by,
                now,
            )
        return _row_to_credential(row)

    async def get_credential_by_prefix(self, key_prefix: str) -> AuthCredential | None:
        await self.initialize()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM auth_credentials WHERE key_prefix = $1",
                key_prefix,
            )
        return _row_to_credential(row) if row is not None else None

    async def get_credential_by_id(self, credential_id: str) -> AuthCredential | None:
        await self.initialize()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM auth_credentials WHERE id = $1",
                credential_id,
            )
        return _row_to_credential(row) if row is not None else None

    async def list_credentials(
        self, *, principal_id: str, include_revoked: bool = False
    ) -> list[AuthCredential]:
        await self.initialize()
        sql = "SELECT * FROM auth_credentials WHERE principal_id = $1"
        if not include_revoked:
            sql += " AND revoked_at IS NULL"
        sql += " ORDER BY created_at DESC"
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(sql, principal_id)
        return [_row_to_credential(r) for r in rows]

    async def touch_credential_last_used(self, credential_id: str, timestamp: str) -> None:
        await self.initialize()
        async with self._pool.acquire() as conn:
            await conn.execute(
                "UPDATE auth_credentials SET last_used_at = $1 WHERE id = $2",
                timestamp,
                credential_id,
            )

    async def set_credential_grace_until(self, credential_id: str, grace_until: str) -> None:
        await self.initialize()
        async with self._pool.acquire() as conn:
            await conn.execute(
                "UPDATE auth_credentials SET grace_until = $1 WHERE id = $2",
                grace_until,
                credential_id,
            )

    async def revoke_credential(self, credential_id: str, *, reason: str = "") -> bool:
        await self.initialize()
        now = utc_now_iso()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "UPDATE auth_credentials SET revoked_at = $1, revoke_reason = $2 "
                "WHERE id = $3 AND revoked_at IS NULL RETURNING principal_id",
                now,
                reason,
                credential_id,
            )
        if row is not None:
            await self.publish_invalidation(str(row["principal_id"]))
            return True
        return False

    async def create_enrollment_token(
        self,
        *,
        target_principal_id: str,
        token_hash: str,
        issued_by: str,
        expires_at: str,
        scopes: Sequence[str] = (),
        namespace_ceiling: Sequence[str] = (),
        allow_external: bool = False,
        credential_ttl_s: int | None = None,
        idle_timeout_s: int | None = None,
        max_uses: int = 1,
    ) -> AuthEnrollmentToken:
        await self.initialize()
        eid = str(uuid.uuid4())
        now = utc_now_iso()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO auth_enrollment_tokens (
                    id, target_principal_id, token_hash, issued_by,
                    scopes_json, namespace_ceiling_json, allow_external,
                    credential_ttl_s, idle_timeout_s, max_uses, uses_count,
                    expires_at, created_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, 0, $11, $12)
                RETURNING *
                """,
                eid,
                target_principal_id,
                token_hash,
                issued_by,
                json.dumps(list(scopes), separators=(",", ":")),
                json.dumps(list(namespace_ceiling), separators=(",", ":")),
                1 if allow_external else 0,
                credential_ttl_s,
                idle_timeout_s,
                max(1, int(max_uses)),
                expires_at,
                now,
            )
        return _row_to_enrollment(row)

    async def consume_enrollment_token(
        self, token_hash: str, *, now_iso: str | None = None
    ) -> AuthEnrollmentToken | None:
        await self.initialize()
        now_s = now_iso or utc_now_iso()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE auth_enrollment_tokens
                   SET uses_count = uses_count + 1,
                       consumed_at = CASE
                           WHEN uses_count + 1 >= max_uses THEN COALESCE(consumed_at, $2)
                           ELSE consumed_at
                       END
                 WHERE token_hash = $1
                   AND revoked_at IS NULL
                   AND uses_count < max_uses
                   AND expires_at::timestamptz > $2::timestamptz
                RETURNING *
                """,
                token_hash,
                now_s,
            )
        return _row_to_enrollment(row) if row is not None else None

    async def create_namespace_grant(
        self,
        *,
        principal_id: str,
        namespace_pattern: str,
        permissions: Sequence[str],
        granted_by: str,
        delegatable: bool = False,
        delegation_depth: int = 0,
        reason: str = "",
        expires_at: str | None = None,
    ) -> NamespaceGrant:
        await self.initialize()
        clean_perms = tuple(sorted({p.strip().lower() for p in permissions if p.strip()}))
        if not clean_perms or any(p not in VALID_PERMISSIONS for p in clean_perms):
            raise ValueError(f"Invalid permissions: {permissions!r}")
        gid = str(uuid.uuid4())
        now = utc_now_iso()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO namespace_grants (
                    id, principal_id, namespace_pattern, permissions_json,
                    delegatable, granted_by, delegation_depth, reason,
                    expires_at, created_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                RETURNING *
                """,
                gid,
                principal_id,
                namespace_pattern,
                json.dumps(list(clean_perms), separators=(",", ":")),
                1 if delegatable else 0,
                granted_by,
                int(delegation_depth),
                reason,
                expires_at,
                now,
            )
        await self.publish_invalidation(principal_id)
        return _row_to_grant(row)

    async def list_namespace_grants(
        self,
        *,
        principal_id: str | None = None,
        granted_by: str | None = None,
        include_revoked: bool = False,
    ) -> list[NamespaceGrant]:
        await self.initialize()
        clauses: list[str] = []
        params: list[Any] = []
        if principal_id is not None:
            params.append(principal_id)
            clauses.append(f"principal_id = ${len(params)}")
        if granted_by is not None:
            params.append(granted_by)
            clauses.append(f"granted_by = ${len(params)}")
        if not include_revoked:
            clauses.append("revoked_at IS NULL")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT * FROM namespace_grants {where} ORDER BY created_at ASC",
                *params,
            )
        return [_row_to_grant(r) for r in rows]

    async def revoke_namespace_grant(
        self, grant_id: str, *, revoked_by: str
    ) -> NamespaceGrant | None:
        await self.initialize()
        now = utc_now_iso()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "UPDATE namespace_grants SET revoked_at = COALESCE(revoked_at, $1), "
                "revoked_by = COALESCE(revoked_by, $2) WHERE id = $3 RETURNING *",
                now,
                revoked_by,
                grant_id,
            )
        if row is not None:
            grant = _row_to_grant(row)
            await self.publish_invalidation(grant.principal_id)
            return grant
        return None

    async def cascade_revoke_principal(
        self,
        principal_id: str,
        *,
        actor_principal_id: str,
        reason: str = "",
        cascade: bool = True,
    ) -> CascadeRevokeResult:
        await self.initialize()
        now = utc_now_iso()
        async with self._pool.acquire() as conn, conn.transaction():
            targets: list[str] = [principal_id]
            if cascade:
                rows = await conn.fetch(
                    """
                    WITH RECURSIVE tree AS (
                        SELECT id, ARRAY[id] AS path, 0 AS depth
                        FROM auth_principals
                        WHERE id = $1
                        UNION ALL
                        SELECT p.id, t.path || p.id, t.depth + 1
                        FROM auth_principals p
                        JOIN tree t ON p.parent_principal_id = t.id
                        WHERE NOT (p.id = ANY(t.path))
                          AND t.depth < 64
                    )
                    SELECT DISTINCT id FROM tree
                    """,
                    principal_id,
                )
                targets = [str(r["id"]) for r in rows] or [principal_id]

            await conn.execute(
                "UPDATE auth_principals SET status = 'revoked', "
                "revoked_at = COALESCE(revoked_at, $1), "
                "revoke_reason = CASE WHEN revoke_reason = '' THEN $2 ELSE revoke_reason END "
                "WHERE id = ANY($3::text[])",
                now,
                reason,
                targets,
            )
            if cascade:
                cred_rows = await conn.fetch(
                    "UPDATE auth_credentials SET revoked_at = COALESCE(revoked_at, $1), "
                    "revoke_reason = CASE WHEN revoke_reason = '' THEN $2 ELSE revoke_reason END "
                    "WHERE revoked_at IS NULL AND (principal_id = ANY($3::text[]) "
                    "OR created_by = ANY($3::text[])) RETURNING id",
                    now,
                    reason,
                    targets,
                )
                enroll_rows = await conn.fetch(
                    "UPDATE auth_enrollment_tokens SET revoked_at = COALESCE(revoked_at, $1) "
                    "WHERE revoked_at IS NULL AND (target_principal_id = ANY($2::text[]) "
                    "OR issued_by = ANY($2::text[])) RETURNING id",
                    now,
                    targets,
                )
                grant_rows = await conn.fetch(
                    "UPDATE namespace_grants SET revoked_at = COALESCE(revoked_at, $1), "
                    "revoked_by = COALESCE(revoked_by, $2) "
                    "WHERE revoked_at IS NULL AND (principal_id = ANY($3::text[]) "
                    "OR granted_by = ANY($3::text[])) RETURNING id",
                    now,
                    actor_principal_id,
                    targets,
                )
            else:
                cred_rows = await conn.fetch(
                    "UPDATE auth_credentials SET revoked_at = COALESCE(revoked_at, $1), "
                    "revoke_reason = CASE WHEN revoke_reason = '' THEN $2 ELSE revoke_reason END "
                    "WHERE revoked_at IS NULL AND principal_id = ANY($3::text[]) RETURNING id",
                    now,
                    reason,
                    targets,
                )
                enroll_rows = await conn.fetch(
                    "UPDATE auth_enrollment_tokens SET revoked_at = COALESCE(revoked_at, $1) "
                    "WHERE revoked_at IS NULL AND target_principal_id = ANY($2::text[]) RETURNING id",
                    now,
                    targets,
                )
                grant_rows = await conn.fetch(
                    "UPDATE namespace_grants SET revoked_at = COALESCE(revoked_at, $1), "
                    "revoked_by = COALESCE(revoked_by, $2) "
                    "WHERE revoked_at IS NULL AND principal_id = ANY($3::text[]) RETURNING id",
                    now,
                    actor_principal_id,
                    targets,
                )

            detail = json.dumps(
                {
                    "cascade": cascade,
                    "reason": reason,
                    "revoked_principals": targets,
                    "revoked_credentials": len(cred_rows),
                    "revoked_enrollment_tokens": len(enroll_rows),
                    "revoked_grants": len(grant_rows),
                },
                separators=(",", ":"),
            )
            await conn.execute(
                """
                INSERT INTO auth_audit_log (
                    id, request_id, actor_principal_id, credential_id, action,
                    target_principal_id, namespace, outcome, detail_json, created_at
                ) VALUES ($1, '', $2, '', $3, $4, '', 'allowed', $5, $6)
                """,
                str(uuid.uuid4()),
                actor_principal_id,
                "cascade_revoke" if cascade else "revoke_principal",
                principal_id,
                detail,
                now,
            )

        await self.publish_invalidation("*" if cascade else principal_id)
        return CascadeRevokeResult(
            target_principal_id=principal_id,
            revoked_principals=tuple(targets),
            revoked_credentials_count=len(cred_rows),
            revoked_enrollment_tokens_count=len(enroll_rows),
            revoked_grants_count=len(grant_rows),
        )

    async def record_audit(
        self,
        *,
        action: str,
        outcome: str,
        actor_principal_id: str = "",
        credential_id: str = "",
        target_principal_id: str = "",
        namespace: str = "",
        request_id: str = "",
        detail: dict[str, Any] | None = None,
    ) -> AuthAuditEntry:
        await self.initialize()
        aid = str(uuid.uuid4())
        now = utc_now_iso()
        detail_json = json.dumps(detail or {}, separators=(",", ":"))
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO auth_audit_log (
                    id, request_id, actor_principal_id, credential_id, action,
                    target_principal_id, namespace, outcome, detail_json, created_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                RETURNING *
                """,
                aid,
                request_id,
                actor_principal_id,
                credential_id,
                action,
                target_principal_id,
                namespace,
                outcome,
                detail_json,
                now,
            )
        return _row_to_audit(row)

    async def list_audit_entries(
        self,
        *,
        actor_principal_id: str | None = None,
        action: str | None = None,
        limit: int = 100,
    ) -> list[AuthAuditEntry]:
        await self.initialize()
        clauses: list[str] = []
        params: list[Any] = []
        if actor_principal_id is not None:
            params.append(actor_principal_id)
            clauses.append(f"actor_principal_id = ${len(params)}")
        if action is not None:
            params.append(action)
            clauses.append(f"action = ${len(params)}")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT * FROM auth_audit_log {where} ORDER BY created_at DESC LIMIT ${len(params)}",
                *params,
            )
        return [_row_to_audit(r) for r in rows]

    async def count_recent_mutations(
        self,
        *,
        actor_principal_id: str,
        actions: Sequence[str],
        since_iso: str,
    ) -> int:
        await self.initialize()
        if not actions:
            return 0
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT COUNT(*) AS c FROM auth_audit_log "
                "WHERE actor_principal_id = $1 AND action = ANY($2::text[]) "
                "AND outcome = 'allowed' AND created_at >= $3",
                actor_principal_id,
                list(actions),
                since_iso,
            )
        return int(row["c"]) if row is not None else 0


# ---------------------------------------------------------------------------
# Process-level default repository singleton (overridable for tests / DI)
# ---------------------------------------------------------------------------

_default_repo: AuthRepository | None = None
_default_repo_lock = threading.Lock()


def set_auth_repository(repo: AuthRepository | None) -> None:
    """Override the process-level default auth repository (useful for tests & startup)."""
    global _default_repo
    with _default_repo_lock:
        _default_repo = repo


def get_auth_repository() -> AuthRepository:
    """Return the active :class:`AuthRepository`, creating a SQLite default if unset."""
    global _default_repo
    with _default_repo_lock:
        if _default_repo is not None:
            return _default_repo
        db_path = (
            os.environ.get("ARCHIVIST_AUTH_DB_PATH")
            or os.environ.get("GRAPH_DB_PATH")
            or str(Path.home() / ".archivist" / "auth.db")
        )
        _default_repo = SqliteAuthRepository(db_path)
        return _default_repo
