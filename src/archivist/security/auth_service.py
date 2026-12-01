"""Zero-trust identity verification, delegation guardrails & cache invalidation (INIT-028/SPEC-003).

Implements ADR-015:
- Prefixed CSPRNG bearer credentials (``arch_ag_``, ``arch_en_``, ``arch_ad_``)
  stored exclusively as SHA-256 hashes and verified via ``hmac.compare_digest``.
- HMAC-SHA256 gateway human assertions (``X-Archivist-Human-Subject``,
  ``X-Archivist-Human-Timestamp``, ``X-Archivist-Human-Sig``) with ±30s skew
  bound, yielding ``TrustTier.T0_HUMAN``.
- 30-second in-memory credential verification cache with immediate invalidation
  on local mutations and Postgres ``LISTEN archivist_auth_invalidate``.
- Prompt-injection containment for LLM Head Agents:
  1. Owner-marked ``delegatable=True`` namespaces only.
  2. Delegation depth cap = 1 (workers cannot re-delegate).
  3. Mandatory bounded grant TTL (7d default, 30d max).
  4. Hourly mutation rate limit (20/hr default across grants + enrollments).
  5. Cascade revocation kill switch for Head Agents and all descendants/grants.
- Single-use atomic enrollment exchange and self-rotation with immediate prior-key
  revocation on first use of the rotated key (or 10-minute grace expiry).
"""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import hmac
import json
import logging
import re
import secrets
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from archivist.core import rbac
from archivist.security.trust_tiers import RequestContext
from archivist.storage.auth_repo import (
    AuthCredential,
    AuthEnrollmentToken,
    AuthPrincipal,
    AuthRepository,
    CascadeRevokeResult,
    NamespaceGrant,
    get_auth_repository,
)

logger = logging.getLogger("archivist.auth")

# Prefixed credential namespaces (ADR-015)
CREDENTIAL_PREFIX_AGENT = "arch_ag_"
CREDENTIAL_PREFIX_ENROLL = "arch_en_"
CREDENTIAL_PREFIX_ADMIN = "arch_ad_"
CREDENTIAL_KIND_AGENT = "agent"
CREDENTIAL_KIND_ADMIN = "admin"
BEARER_CREDENTIAL_PREFIXES = (CREDENTIAL_PREFIX_AGENT, CREDENTIAL_PREFIX_ADMIN)
ALL_CREDENTIAL_PREFIXES = (
    CREDENTIAL_PREFIX_AGENT,
    CREDENTIAL_PREFIX_ENROLL,
    CREDENTIAL_PREFIX_ADMIN,
)

KEY_PREFIX_LEN = 16

DEFAULT_CREDENTIAL_TTL_DAYS = 90
DEFAULT_IDLE_TIMEOUT_DAYS = 30
DEFAULT_ENROLL_TTL_SECONDS = 900
MAX_ENROLL_TTL_SECONDS = 86400
DEFAULT_HEAD_GRANT_TTL_DAYS = 7
DEFAULT_HEAD_GRANT_MAX_TTL_DAYS = 30
DEFAULT_HEAD_RATE_LIMIT_PER_HOUR = 20
DEFAULT_ROTATION_GRACE_SECONDS = 600
MAX_ROTATION_GRACE_SECONDS = 3600
DEFAULT_GATEWAY_MAX_SKEW_SECONDS = 30
DEFAULT_CACHE_TTL_SECONDS = 30.0
LAST_USED_TOUCH_INTERVAL_S = 60.0

VALID_PERMISSIONS = frozenset({"read", "write", "delete"})
VALID_ROLES = frozenset({"owner", "human", "head_agent", "worker_agent", "service"})
HEAD_ENROLLABLE_ROLES = frozenset({"worker_agent", "service"})

_ARCH_SECRET_RE = re.compile(r"\b(arch_(?:ag|en|ad)_)[A-Za-z0-9_-]{8,}\b")
_WILDCARD_CHARS = frozenset({"*", "?", "["})


class AuthError(Exception):
    """Base error for zero-trust authentication and delegation failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "auth_error",
        http_status: int = 401,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.http_status = http_status


class InvalidTokenError(AuthError):
    """Token is malformed, unknown, or revoked."""

    def __init__(
        self, message: str = "Invalid or revoked credential", *, code: str = "invalid_token"
    ) -> None:
        super().__init__(message, code=code, http_status=401)


class ExpiredTokenError(AuthError):
    """Token has exceeded its lifetime, idle timeout, or rotation grace window."""

    def __init__(
        self, message: str = "Credential expired", *, code: str = "credential_expired"
    ) -> None:
        super().__init__(message, code=code, http_status=401)


class RevokedPrincipalError(AuthError):
    """Principal has been revoked or suspended."""

    def __init__(
        self, message: str = "Principal is revoked", *, code: str = "principal_revoked"
    ) -> None:
        super().__init__(message, code=code, http_status=401)


class ExternalIngressBlockedError(AuthError):
    """Cluster-internal credential presented across external public ingress."""

    def __init__(
        self,
        message: str = "Credential is not permitted over external ingress",
        *,
        code: str = "external_ingress_forbidden",
    ) -> None:
        super().__init__(message, code=code, http_status=403)


class GatewayAssertionError(AuthError):
    """HMAC-signed gateway human assertion failed verification."""

    def __init__(
        self,
        message: str = "Invalid gateway human assertion",
        *,
        code: str = "invalid_gateway_assertion",
    ) -> None:
        super().__init__(message, code=code, http_status=401)


class DelegationDeniedError(AuthError):
    """Principal attempted an unauthorized delegation, escalation, or policy violation."""

    def __init__(
        self,
        message: str = "Delegation denied",
        *,
        code: str = "delegation_denied",
    ) -> None:
        super().__init__(message, code=code, http_status=403)


class RateLimitExceededError(AuthError):
    """Head Agent exceeded hourly enrollment/grant mutation ceiling."""

    def __init__(
        self,
        message: str = "Hourly delegation rate limit exceeded",
        *,
        code: str = "rate_limit_exceeded",
    ) -> None:
        super().__init__(message, code=code, http_status=429)


class EnrollmentError(AuthError):
    """Enrollment token exchange failed (unknown, expired, revoked, or already consumed)."""

    def __init__(
        self,
        message: str = "Enrollment token is invalid, expired, or already consumed",
        *,
        code: str = "enrollment_invalid",
        http_status: int = 401,
    ) -> None:
        super().__init__(message, code=code, http_status=http_status)


def is_archivist_token(raw_token: str) -> bool:
    """Return True iff *raw_token* carries an Archivist zero-trust prefix."""
    return bool(raw_token) and raw_token.startswith(ALL_CREDENTIAL_PREFIXES)


def generate_raw_token(prefix: str) -> tuple[str, str, str]:
    """Generate ``(raw_token, key_prefix, sha256_hex)`` using OS CSPRNG (256-bit entropy)."""
    if prefix not in ALL_CREDENTIAL_PREFIXES:
        raise ValueError(f"Unsupported credential prefix: {prefix!r}")
    raw = f"{prefix}{secrets.token_urlsafe(32)}"
    key_prefix = raw[:KEY_PREFIX_LEN]
    digest = hash_token(raw)
    return raw, key_prefix, digest


def hash_token(raw_token: str) -> str:
    """Return SHA-256 hex digest of *raw_token*."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def redact_archivist_tokens(text: str) -> str:
    """Scrub any ``arch_ag_`` / ``arch_en_`` / ``arch_ad_`` secrets from log/error strings."""
    if not text:
        return text
    return _ARCH_SECRET_RE.sub(r"\1<REDACTED>", text)


def sign_gateway_human_assertion(subject: str, timestamp: int | str, secret: str) -> str:
    """Compute hex HMAC-SHA256 signature for ``X-Archivist-Human-Sig``."""
    payload = f"{subject}:{timestamp}".encode()
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def _format_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _has_wildcard(pattern: str) -> bool:
    return any(ch in pattern for ch in _WILDCARD_CHARS)


def _pattern_is_subset(child_pattern: str, parent_pattern: str) -> bool:
    """Return True if *child_pattern* is covered by *parent_pattern* without broadening.

    - Exact child against exact or glob parent: ``fnmatchcase(child, parent)``.
    - Glob child: only permitted if identical to parent, or parent is ``*``, or
      parent ends with ``*`` and child starts with the parent's literal prefix.
    """
    if not child_pattern or not parent_pattern:
        return False
    if child_pattern == parent_pattern:
        return True
    if parent_pattern == "*":
        return True
    if not _has_wildcard(child_pattern):
        return fnmatch.fnmatchcase(child_pattern, parent_pattern)
    if parent_pattern.endswith("*") and not _has_wildcard(parent_pattern[:-1]):
        return child_pattern.startswith(parent_pattern[:-1])
    return False


def default_auth_metrics_hook(event: str, labels: dict[str, str]) -> None:
    """Emit bounded-cardinality Prometheus counters for auth events (INIT-028/SPEC-006)."""
    from archivist.core import metrics as m

    if event == "request":
        m.inc(
            m.AUTH_REQUESTS_TOTAL,
            {
                "method": labels.get("method", "unknown"),
                "role": labels.get("role", "unknown"),
                "outcome": labels.get("outcome", "ok"),
            },
        )
    elif event == "denial":
        m.inc(m.AUTH_DENIALS_TOTAL, {"reason": labels.get("reason", "unknown")})
    elif event == "mutation":
        m.inc(
            m.AUTH_MUTATIONS_TOTAL,
            {
                "action": labels.get("action", "unknown"),
                "actor_role": labels.get("actor_role", "unknown"),
            },
        )
    elif event == "cache_hit":
        m.inc(m.AUTH_CACHE_HITS_TOTAL)
    elif event == "cache_miss":
        m.inc(m.AUTH_CACHE_MISSES_TOTAL)


class _CachedAuthEntry:
    __slots__ = ("credential", "expires_mono", "grants", "last_touched_mono", "principal")

    def __init__(
        self,
        *,
        credential: AuthCredential,
        principal: AuthPrincipal,
        grants: tuple[NamespaceGrant, ...],
        expires_mono: float,
        last_touched_mono: float,
    ) -> None:
        self.credential = credential
        self.principal = principal
        self.grants = grants
        self.expires_mono = expires_mono
        self.last_touched_mono = last_touched_mono


class AuthService:
    """Zero-trust authentication, delegation, rotation, and cache-invalidation engine."""

    def __init__(
        self,
        repo: AuthRepository,
        *,
        cache_ttl_s: float = DEFAULT_CACHE_TTL_SECONDS,
        gateway_hmac_secret: str = "",
        head_grant_max_ttl_days: int = DEFAULT_HEAD_GRANT_MAX_TTL_DAYS,
        head_rate_limit_per_hour: int = DEFAULT_HEAD_RATE_LIMIT_PER_HOUR,
        default_credential_ttl_days: int = DEFAULT_CREDENTIAL_TTL_DAYS,
        default_idle_timeout_days: int = DEFAULT_IDLE_TIMEOUT_DAYS,
        gateway_max_skew_s: int = DEFAULT_GATEWAY_MAX_SKEW_SECONDS,
        clock: Callable[[], datetime] | None = None,
        mono_clock: Callable[[], float] | None = None,
        metrics_hook: Callable[[str, dict[str, str]], None] | None = None,
    ) -> None:
        self.repo = repo
        self.cache_ttl_s = max(0.0, float(cache_ttl_s))
        self.gateway_hmac_secret = gateway_hmac_secret
        self.head_grant_max_ttl_days = max(1, int(head_grant_max_ttl_days))
        self.head_rate_limit_per_hour = max(1, int(head_rate_limit_per_hour))
        self.default_credential_ttl_days = max(1, int(default_credential_ttl_days))
        self.default_idle_timeout_days = max(1, int(default_idle_timeout_days))
        self.gateway_max_skew_s = max(1, int(gateway_max_skew_s))
        self._clock = clock or (lambda: datetime.now(UTC))
        self._mono = mono_clock or time.monotonic
        self._metrics_hook = metrics_hook if metrics_hook is not None else default_auth_metrics_hook

        self._cache: dict[str, _CachedAuthEntry] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._pg_listen_conn: Any = None
        self._pg_listen_task: asyncio.Task[None] | None = None

        reg_cb = getattr(self.repo, "register_invalidation_callback", None)
        if callable(reg_cb):
            reg_cb(self._on_repo_invalidation)

    def _emit_metric(self, name: str, labels: dict[str, str] | None = None) -> None:
        if self._metrics_hook is not None:
            try:
                self._metrics_hook(name, labels or {})
            except Exception:
                logger.debug("auth metrics hook failed", exc_info=True)

    @property
    def cache_stats(self) -> dict[str, int]:
        return {
            "entries": len(self._cache),
            "hits": self._cache_hits,
            "misses": self._cache_misses,
        }

    def _on_repo_invalidation(self, event: str | dict[str, Any]) -> None:
        if isinstance(event, str):
            cleaned = event.strip()
            if not cleaned or cleaned == "*":
                self.invalidate_cache()
            else:
                self.invalidate_cache(principal_id=cleaned)
            return
        principal_id = event.get("principal_id")
        credential_id = event.get("credential_id")
        if principal_id or credential_id:
            self.invalidate_cache(principal_id=principal_id, credential_id=credential_id)
        else:
            self.invalidate_cache()

    def invalidate_cache(
        self,
        *,
        principal_id: str | None = None,
        credential_id: str | None = None,
    ) -> int:
        """Evict matching cached entries (or all entries if both args are None)."""
        if principal_id is None and credential_id is None:
            count = len(self._cache)
            self._cache.clear()
            return count
        to_drop = [
            key
            for key, entry in self._cache.items()
            if (principal_id is not None and entry.principal.id == principal_id)
            or (credential_id is not None and entry.credential.id == credential_id)
        ]
        for key in to_drop:
            self._cache.pop(key, None)
        return len(to_drop)

    async def start_postgres_invalidation_listener(self, dsn: str) -> bool:
        """Subscribe to Postgres ``LISTEN archivist_auth_invalidate`` for multi-pod eviction."""
        if not dsn or self._pg_listen_conn is not None:
            return False
        try:
            import asyncpg
        except ImportError:
            logger.debug("asyncpg unavailable; skipping Postgres auth invalidation listener")
            return False

        conn = await asyncpg.connect(dsn)

        def _handle_notify(_conn: Any, _pid: int, _channel: str, payload: str) -> None:
            try:
                data = json.loads(payload) if payload else {}
            except Exception:
                data = {}
            self._on_repo_invalidation(data)

        await conn.add_listener("archivist_auth_invalidate", _handle_notify)
        self._pg_listen_conn = conn
        logger.info("Subscribed to Postgres LISTEN archivist_auth_invalidate")
        return True

    async def stop_postgres_invalidation_listener(self) -> None:
        """Close the Postgres ``LISTEN`` connection if active."""
        conn = self._pg_listen_conn
        self._pg_listen_conn = None
        if conn is not None:
            try:
                await conn.close()
            except Exception:
                logger.debug("Error closing Postgres auth invalidation listener", exc_info=True)

    async def _list_active_grants(self, principal_id: str, now: datetime) -> list[NamespaceGrant]:
        all_grants = await self.repo.list_namespace_grants(
            principal_id=principal_id, include_revoked=False
        )
        return [
            g
            for g in all_grants
            if g.revoked_at is None
            and (_parse_iso(g.expires_at) is None or _parse_iso(g.expires_at) > now)  # type: ignore[operator]
        ]

    # ------------------------------------------------------------------
    # Token verification
    # ------------------------------------------------------------------

    async def verify_bearer_token(
        self,
        raw_token: str,
        *,
        ingress: str = "internal",
        source_client: str = "http",
    ) -> RequestContext:
        """Verify an ``arch_ag_`` or ``arch_ad_`` bearer token and return a bound RequestContext."""
        if not raw_token or not raw_token.startswith(BEARER_CREDENTIAL_PREFIXES):
            self._emit_metric("denial", {"reason": "invalid_prefix"})
            raise InvalidTokenError("Malformed credential prefix", code="invalid_prefix")

        if len(raw_token) < KEY_PREFIX_LEN + 8:
            self._emit_metric("denial", {"reason": "invalid_token"})
            raise InvalidTokenError("Credential too short")

        key_prefix = raw_token[:KEY_PREFIX_LEN]
        candidate_hash = hash_token(raw_token)
        now = self._clock()
        now_mono = self._mono()

        cred: AuthCredential
        principal: AuthPrincipal
        cached = self._cache.get(key_prefix)
        if cached is not None and now_mono < cached.expires_mono:
            self._cache_hits += 1
            self._emit_metric("cache_hit", {})
            cred = cached.credential
            principal = cached.principal
            grants = cached.grants
            from_cache = True
        else:
            self._cache_misses += 1
            self._emit_metric("cache_miss", {})
            from_cache = False
            fetched_cred = await self.repo.get_credential_by_prefix(key_prefix)
            if fetched_cred is None:
                self._emit_metric("denial", {"reason": "unknown_credential"})
                raise InvalidTokenError("Unknown credential")
            cred = fetched_cred
            fetched_principal = await self.repo.get_principal(cred.principal_id)
            if fetched_principal is None:
                self._emit_metric("denial", {"reason": "unknown_principal"})
                raise InvalidTokenError("Credential principal not found")
            principal = fetched_principal
            grants_list = await self._list_active_grants(principal.id, now)
            grants = tuple(grants_list)

        # Constant-time hash check
        if not hmac.compare_digest(cred.token_hash, candidate_hash):
            self._emit_metric("denial", {"reason": "hash_mismatch"})
            raise InvalidTokenError("Credential hash mismatch")

        # Principal status check
        if principal.status != "active":
            self._cache.pop(key_prefix, None)
            self._emit_metric("denial", {"reason": "principal_revoked"})
            raise RevokedPrincipalError(f"Principal '{principal.id}' is {principal.status}")

        # Credential revocation check
        if cred.revoked_at is not None:
            self._cache.pop(key_prefix, None)
            self._emit_metric("denial", {"reason": "credential_revoked"})
            raise InvalidTokenError("Credential has been revoked", code="credential_revoked")

        # Expiry check
        exp_dt = _parse_iso(cred.expires_at)
        if exp_dt is not None and exp_dt <= now:
            self._cache.pop(key_prefix, None)
            self._emit_metric("denial", {"reason": "credential_expired"})
            raise ExpiredTokenError("Credential has expired", code="credential_expired")

        # Rotation grace expiry check (on the *old* rotated-out credential)
        grace_dt = _parse_iso(cred.grace_until)
        if grace_dt is not None and grace_dt <= now:
            self._cache.pop(key_prefix, None)
            self._emit_metric("denial", {"reason": "credential_grace_expired"})
            raise ExpiredTokenError(
                "Rotated credential grace window expired", code="credential_grace_expired"
            )

        # Idle timeout check
        if cred.idle_timeout_s is not None and cred.idle_timeout_s > 0:
            reference_dt = _parse_iso(cred.last_used_at) or _parse_iso(cred.created_at)
            if (
                reference_dt is not None
                and (now - reference_dt).total_seconds() > cred.idle_timeout_s
            ):
                self._cache.pop(key_prefix, None)
                self._emit_metric("denial", {"reason": "credential_idle_expired"})
                raise ExpiredTokenError(
                    "Credential exceeded idle timeout", code="credential_idle_expired"
                )

        # External ingress fence
        if ingress == "external" and not cred.allow_external:
            self._emit_metric("denial", {"reason": "external_ingress_forbidden"})
            raise ExternalIngressBlockedError(
                f"Credential '{cred.key_prefix}...' is restricted to internal cluster ingress"
            )

        # First-use revocation of prior key after rotation (ADR-015)
        if cred.rotated_from_id:
            prior = await self.repo.get_credential_by_id(cred.rotated_from_id)
            if prior is not None and prior.revoked_at is None:
                await self.repo.revoke_credential(
                    prior.id,
                    reason="superseded_by_rotated_key",
                )
                await self.repo.record_audit(
                    action="credential_rotation_finalized",
                    outcome="allowed",
                    actor_principal_id=principal.id,
                    credential_id=cred.id,
                    target_principal_id=principal.id,
                    detail={"revoked_prior_credential_id": prior.id},
                )
                self.invalidate_cache(credential_id=prior.id)

        # Populate/refresh cache
        if not from_cache and self.cache_ttl_s > 0:
            self._cache[key_prefix] = _CachedAuthEntry(
                credential=cred,
                principal=principal,
                grants=grants,
                expires_mono=now_mono + self.cache_ttl_s,
                last_touched_mono=now_mono,
            )

        # Throttled last_used_at update
        should_touch = False
        if not from_cache:
            last_dt = _parse_iso(cred.last_used_at)
            if last_dt is None or (now - last_dt).total_seconds() >= LAST_USED_TOUCH_INTERVAL_S:
                should_touch = True
        elif (
            cached is not None
            and (now_mono - cached.last_touched_mono) >= LAST_USED_TOUCH_INTERVAL_S
        ):
            cached.last_touched_mono = now_mono
            should_touch = True

        if should_touch:
            await self.repo.touch_credential_last_used(cred.id, _format_iso(now) or "")

        # Filter active grants against current clock even when served from cache
        active_grants = tuple(
            (g.namespace_pattern, g.permissions)
            for g in grants
            if g.revoked_at is None
            and (_parse_iso(g.expires_at) is None or _parse_iso(g.expires_at) > now)  # type: ignore[operator]
        )

        auth_method = "admin_key" if cred.token_kind == CREDENTIAL_KIND_ADMIN else "agent_key"
        actor_type = "verified_human" if principal.role in ("owner", "human") else "verified_agent"

        self._emit_metric(
            "request", {"method": auth_method, "role": principal.role, "outcome": "ok"}
        )
        return RequestContext(
            principal_id=principal.id,
            actor_type=actor_type,
            tenant_id=principal.tenant_id,
            source_client=source_client,
            channel="mcp",
            role=principal.role,
            credential_id=cred.id,
            auth_method=auth_method,
            namespace_ceiling=cred.namespace_ceiling,
            effective_grants=active_grants,
            principal_revoked=False,
            default_namespace=principal.default_namespace,
        )

    async def verify_gateway_human_assertion(
        self,
        *,
        subject: str,
        timestamp: str,
        signature: str,
        tenant_id: str = "default",
        source_client: str = "oauth-gateway",
    ) -> RequestContext:
        """Verify HMAC-SHA256 signed human identity headers from the OAuth gateway."""
        if not (self.gateway_hmac_secret or "").strip():
            self._emit_metric("denial", {"reason": "gateway_secret_unconfigured"})
            raise GatewayAssertionError(
                "Gateway HMAC verification secret is not configured",
                code="gateway_secret_unconfigured",
            )

        clean_subject = (subject or "").strip()
        clean_ts = (timestamp or "").strip()
        clean_sig = (signature or "").strip()
        if not clean_subject or not clean_ts or not clean_sig:
            self._emit_metric("denial", {"reason": "gateway_headers_incomplete"})
            raise GatewayAssertionError("Incomplete gateway human assertion headers")

        try:
            ts_val = float(clean_ts)
        except ValueError as exc:
            self._emit_metric("denial", {"reason": "gateway_bad_timestamp"})
            raise GatewayAssertionError("Malformed gateway assertion timestamp") from exc

        now = self._clock()
        now_ts = now.timestamp()
        if abs(now_ts - ts_val) > self.gateway_max_skew_s:
            self._emit_metric("denial", {"reason": "gateway_timestamp_skew"})
            raise GatewayAssertionError(
                "Gateway human assertion timestamp outside ±30s skew window",
                code="gateway_timestamp_skew",
            )

        expected_sig = sign_gateway_human_assertion(
            clean_subject, clean_ts, self.gateway_hmac_secret
        )
        if not hmac.compare_digest(expected_sig, clean_sig):
            self._emit_metric("denial", {"reason": "gateway_bad_signature"})
            raise GatewayAssertionError("Gateway human assertion signature mismatch")

        principal = await self.repo.get_principal(clean_subject)
        role = "human"
        default_ns = ""
        effective_grants: tuple[tuple[str, tuple[str, ...]], ...] = ()
        resolved_tenant = tenant_id

        if principal is not None:
            if principal.status != "active":
                self._emit_metric("denial", {"reason": "principal_revoked"})
                raise RevokedPrincipalError(f"Principal '{principal.id}' is {principal.status}")
            role = principal.role
            default_ns = principal.default_namespace
            resolved_tenant = principal.tenant_id or tenant_id
            grants = await self._list_active_grants(principal.id, now)
            effective_grants = tuple((g.namespace_pattern, g.permissions) for g in grants)

        self._emit_metric("request", {"method": "gateway_human", "role": role, "outcome": "ok"})
        return RequestContext(
            principal_id=clean_subject,
            actor_type="verified_human",
            tenant_id=resolved_tenant,
            source_client=source_client,
            channel="mcp",
            role=role,
            credential_id=None,
            auth_method="gateway_human",
            namespace_ceiling=(),
            effective_grants=effective_grants,
            principal_revoked=False,
            default_namespace=default_ns,
        )

    # ------------------------------------------------------------------
    # Bootstrap, Minting, Enrollment, Rotation
    # ------------------------------------------------------------------

    async def bootstrap_owner(
        self,
        *,
        principal_id: str,
        display_name: str = "Archivist Owner",
        tenant_id: str = "default",
        allow_external: bool = True,
        ttl_days: int | None = None,
    ) -> tuple[AuthPrincipal, AuthCredential, str]:
        """Create (or reuse) an ``owner`` principal and mint an ``arch_ad_`` credential."""
        now = self._clock()
        existing = await self.repo.get_principal(principal_id)
        if existing is None:
            principal = await self.repo.create_principal(
                principal_id=principal_id,
                display_name=display_name,
                principal_type="human",
                role="owner",
                tenant_id=tenant_id,
            )
        else:
            if existing.role != "owner":
                raise DelegationDeniedError(
                    f"Existing principal '{principal_id}' has role '{existing.role}', not 'owner'"
                )
            principal = existing

        raw, key_prefix, token_hash = generate_raw_token(CREDENTIAL_PREFIX_ADMIN)
        eff_ttl = ttl_days if ttl_days is not None else self.default_credential_ttl_days
        expires_at = _format_iso(now + timedelta(days=eff_ttl))
        cred = await self.repo.create_credential(
            principal_id=principal.id,
            key_prefix=key_prefix,
            token_hash=token_hash,
            token_kind=CREDENTIAL_KIND_ADMIN,
            scopes=("admin", "mcp"),
            allow_external=allow_external,
            expires_at=expires_at,
            idle_timeout_s=self.default_idle_timeout_days * 86400,
            created_by=principal.id,
        )
        await self.repo.record_audit(
            action="owner_bootstrap",
            outcome="allowed",
            actor_principal_id=principal.id,
            credential_id=cred.id,
            target_principal_id=principal.id,
            detail={"key_prefix": key_prefix, "allow_external": allow_external},
        )
        return principal, cred, raw

    async def mint_credential(
        self,
        actor_ctx: RequestContext,
        *,
        principal_id: str,
        display_name: str | None = None,
        role: str = "worker_agent",
        principal_type: str = "agent",
        default_namespace: str = "",
        token_kind: str = CREDENTIAL_KIND_AGENT,
        ttl_days: int | None = None,
        idle_timeout_days: int | None = None,
        allow_external: bool = False,
        namespace_ceiling: Sequence[str] = (),
        scopes: Sequence[str] = ("mcp",),
    ) -> tuple[AuthPrincipal, AuthCredential, str]:
        """Directly mint a credential (Owner-only)."""
        if not actor_ctx.is_owner:
            raise DelegationDeniedError("Only an owner may directly mint credentials")
        if role not in VALID_ROLES:
            raise DelegationDeniedError(f"Unsupported role: {role!r}", code="invalid_role")
        if token_kind not in (CREDENTIAL_KIND_AGENT, CREDENTIAL_KIND_ADMIN):
            raise DelegationDeniedError(f"Unsupported token_kind: {token_kind!r}")
        if token_kind == CREDENTIAL_KIND_ADMIN and role != "owner":
            raise DelegationDeniedError("Only owner principals may hold admin credentials")

        now = self._clock()
        principal = await self.repo.get_principal(principal_id)
        if principal is None:
            principal = await self.repo.create_principal(
                principal_id=principal_id,
                display_name=display_name or principal_id,
                principal_type=principal_type,
                role=role,
                parent_principal_id=actor_ctx.principal_id,
                tenant_id=actor_ctx.tenant_id or "default",
                default_namespace=default_namespace,
            )
        elif principal.status != "active":
            raise RevokedPrincipalError(f"Target principal '{principal_id}' is {principal.status}")

        prefix = (
            CREDENTIAL_PREFIX_ADMIN
            if token_kind == CREDENTIAL_KIND_ADMIN
            else CREDENTIAL_PREFIX_AGENT
        )
        raw, key_prefix, token_hash = generate_raw_token(prefix)
        eff_ttl_days = ttl_days if ttl_days is not None else self.default_credential_ttl_days
        eff_idle_days = (
            idle_timeout_days if idle_timeout_days is not None else self.default_idle_timeout_days
        )
        expires_at = _format_iso(now + timedelta(days=eff_ttl_days)) if eff_ttl_days > 0 else None
        idle_s = eff_idle_days * 86400 if eff_idle_days > 0 else None

        cred = await self.repo.create_credential(
            principal_id=principal.id,
            key_prefix=key_prefix,
            token_hash=token_hash,
            token_kind=token_kind,
            scopes=scopes,
            namespace_ceiling=namespace_ceiling,
            allow_external=allow_external,
            expires_at=expires_at,
            idle_timeout_s=idle_s,
            created_by=actor_ctx.principal_id,
        )
        await self.repo.record_audit(
            action="credential_mint",
            outcome="allowed",
            actor_principal_id=actor_ctx.principal_id,
            credential_id=actor_ctx.credential_id or "",
            target_principal_id=principal.id,
            detail={
                "minted_credential_id": cred.id,
                "key_prefix": key_prefix,
                "token_kind": token_kind,
                "allow_external": allow_external,
                "namespace_ceiling": list(namespace_ceiling),
            },
        )
        self._emit_metric("mutation", {"action": "credential_mint", "actor_role": actor_ctx.role})
        return principal, cred, raw

    async def _enforce_head_rate_limit(self, actor_ctx: RequestContext, now: datetime) -> None:
        if actor_ctx.role != "head_agent":
            return
        since = now - timedelta(hours=1)
        count = await self.repo.count_recent_mutations(
            actor_principal_id=actor_ctx.principal_id,
            actions=("enroll_issue", "namespace_grant"),
            since_iso=_format_iso(since) or "",
        )
        if count >= self.head_rate_limit_per_hour:
            self._emit_metric("denial", {"reason": "rate_limit_exceeded"})
            raise RateLimitExceededError(
                f"Head agent '{actor_ctx.principal_id}' reached hourly mutation limit "
                f"({self.head_rate_limit_per_hour}/hr)"
            )

    async def _assert_head_can_delegate_namespace(
        self,
        actor_ctx: RequestContext,
        namespace_pattern: str,
        permissions: Sequence[str],
        now: datetime,
    ) -> None:
        """Verify *actor_ctx* (a head_agent) has owner-marked ``delegatable=True`` authority."""
        # Credential ceiling check first
        if actor_ctx.namespace_ceiling:
            if not any(
                _pattern_is_subset(namespace_pattern, ceil) for ceil in actor_ctx.namespace_ceiling
            ):
                raise DelegationDeniedError(
                    f"Namespace '{namespace_pattern}' exceeds head agent credential ceiling",
                    code="namespace_outside_ceiling",
                )

        # 1. Check Owner-marked delegatable static namespace in namespaces.yaml
        cfg = rbac.get_config()
        if not _has_wildcard(namespace_pattern):
            static_ns = cfg.namespaces.get(namespace_pattern)
            if static_ns is not None and static_ns.delegatable:
                has_all_perms = True
                for perm in permissions:
                    allowed_list = (
                        static_ns.write if perm in ("write", "delete") else static_ns.read
                    )
                    if not ("all" in allowed_list or actor_ctx.principal_id in allowed_list):
                        has_all_perms = False
                        break
                if has_all_perms:
                    return

        # 2. Check Owner-issued delegatable dynamic grants (depth == 0) held by this head_agent
        actor_grants = await self._list_active_grants(actor_ctx.principal_id, now)
        for grant in actor_grants:
            if not grant.delegatable:
                continue
            if grant.delegation_depth > 0:
                continue
            if not _pattern_is_subset(namespace_pattern, grant.namespace_pattern):
                continue
            if all(perm in grant.permissions for perm in permissions):
                return

        self._emit_metric("denial", {"reason": "namespace_not_delegatable"})
        raise DelegationDeniedError(
            f"Namespace '{namespace_pattern}' is not delegatable by '{actor_ctx.principal_id}' "
            f"for permissions {list(permissions)}",
            code="namespace_not_delegatable",
        )

    async def create_enrollment(
        self,
        actor_ctx: RequestContext,
        *,
        target_principal_id: str,
        display_name: str | None = None,
        role: str = "worker_agent",
        principal_type: str = "agent",
        default_namespace: str = "",
        initial_grants: Sequence[dict[str, Any]] = (),
        namespace_ceiling: Sequence[str] = (),
        allow_external: bool = False,
        enroll_ttl_s: int = DEFAULT_ENROLL_TTL_SECONDS,
        credential_ttl_days: int | None = None,
        idle_timeout_days: int | None = None,
        scopes: Sequence[str] = ("mcp",),
    ) -> tuple[AuthPrincipal, AuthEnrollmentToken, str, list[NamespaceGrant]]:
        """Create/enroll a subordinate agent and issue a 1-time ``arch_en_`` invite token."""
        if not actor_ctx.can_delegate:
            raise DelegationDeniedError("Only owner or head_agent may enroll agents")
        if role not in VALID_ROLES:
            raise DelegationDeniedError(f"Unsupported role: {role!r}", code="invalid_role")

        now = self._clock()

        if actor_ctx.role == "head_agent":
            if role not in HEAD_ENROLLABLE_ROLES:
                raise DelegationDeniedError(
                    f"Head agent cannot enroll role '{role}' (allowed: worker_agent, service)",
                    code="cannot_escalate_role",
                )
            await self._enforce_head_rate_limit(actor_ctx, now)
            # Head agent cannot broaden ceiling beyond its own ceiling
            if actor_ctx.namespace_ceiling:
                if not namespace_ceiling:
                    namespace_ceiling = actor_ctx.namespace_ceiling
                else:
                    for pat in namespace_ceiling:
                        if not any(_pattern_is_subset(pat, c) for c in actor_ctx.namespace_ceiling):
                            raise DelegationDeniedError(
                                f"Requested ceiling '{pat}' exceeds head agent ceiling",
                                code="namespace_outside_ceiling",
                            )

        # Pre-validate any initial grants before mutating state
        validated_grants: list[tuple[str, tuple[str, ...], int | None, bool, str]] = []
        for g in initial_grants:
            ns_pat = str(g.get("namespace_pattern") or g.get("namespace") or "").strip()
            perms = tuple(str(p).strip() for p in g.get("permissions", ("read",)) if str(p).strip())
            g_ttl = g.get("ttl_days")
            g_delegatable = bool(g.get("delegatable", False))
            g_reason = str(g.get("reason", "initial_enrollment"))
            if not ns_pat or not perms or not set(perms).issubset(VALID_PERMISSIONS):
                raise DelegationDeniedError(
                    f"Invalid initial grant specification: {g!r}", code="invalid_grant"
                )
            if actor_ctx.role == "head_agent":
                if g_delegatable:
                    raise DelegationDeniedError(
                        "Delegation depth limit (1) exceeded: cannot mark worker grant delegatable",
                        code="delegation_depth_exceeded",
                    )
                if g_ttl is None:
                    g_ttl = DEFAULT_HEAD_GRANT_TTL_DAYS
                if int(g_ttl) <= 0 or int(g_ttl) > self.head_grant_max_ttl_days:
                    raise DelegationDeniedError(
                        f"Head agent grant TTL must be between 1 and {self.head_grant_max_ttl_days} days",
                        code="grant_ttl_exceeds_max",
                    )
                await self._assert_head_can_delegate_namespace(actor_ctx, ns_pat, perms, now)
            validated_grants.append(
                (ns_pat, perms, int(g_ttl) if g_ttl is not None else None, g_delegatable, g_reason)
            )

        # Create or verify target principal
        existing = await self.repo.get_principal(target_principal_id)
        if existing is None:
            principal = await self.repo.create_principal(
                principal_id=target_principal_id,
                display_name=display_name or target_principal_id,
                principal_type=principal_type,
                role=role,
                parent_principal_id=actor_ctx.principal_id,
                tenant_id=actor_ctx.tenant_id or "default",
                default_namespace=default_namespace,
            )
        else:
            if existing.status != "active":
                raise RevokedPrincipalError(
                    f"Target principal '{target_principal_id}' is {existing.status}"
                )
            if (
                actor_ctx.role == "head_agent"
                and existing.parent_principal_id != actor_ctx.principal_id
            ):
                raise DelegationDeniedError(
                    f"Head agent '{actor_ctx.principal_id}' does not own principal '{target_principal_id}'",
                    code="not_parent_principal",
                )
            principal = existing

        # Apply validated initial grants
        created_grants: list[NamespaceGrant] = []
        depth = 0 if actor_ctx.role == "owner" else 1
        for ns_pat, perms, g_ttl, g_delegatable, g_reason in validated_grants:
            exp_iso = _format_iso(now + timedelta(days=g_ttl)) if g_ttl is not None else None
            grant = await self.repo.create_namespace_grant(
                principal_id=principal.id,
                namespace_pattern=ns_pat,
                permissions=perms,
                delegatable=g_delegatable,
                granted_by=actor_ctx.principal_id,
                delegation_depth=depth,
                reason=g_reason,
                expires_at=exp_iso,
            )
            created_grants.append(grant)

        # Issue single-use enrollment token
        bounded_enroll_ttl = max(60, min(int(enroll_ttl_s), MAX_ENROLL_TTL_SECONDS))
        eff_cred_ttl_days = (
            credential_ttl_days
            if credential_ttl_days is not None
            else self.default_credential_ttl_days
        )
        eff_idle_days = (
            idle_timeout_days if idle_timeout_days is not None else self.default_idle_timeout_days
        )
        raw_enroll, _prefix, token_hash = generate_raw_token(CREDENTIAL_PREFIX_ENROLL)
        enroll_record = await self.repo.create_enrollment_token(
            target_principal_id=principal.id,
            token_hash=token_hash,
            issued_by=actor_ctx.principal_id,
            expires_at=_format_iso(now + timedelta(seconds=bounded_enroll_ttl)) or "",
            scopes=scopes,
            namespace_ceiling=namespace_ceiling,
            allow_external=allow_external,
            credential_ttl_s=eff_cred_ttl_days * 86400 if eff_cred_ttl_days > 0 else None,
            idle_timeout_s=eff_idle_days * 86400 if eff_idle_days > 0 else None,
            max_uses=1,
        )
        await self.repo.record_audit(
            action="enroll_issue",
            outcome="allowed",
            actor_principal_id=actor_ctx.principal_id,
            credential_id=actor_ctx.credential_id or "",
            target_principal_id=principal.id,
            detail={
                "enrollment_id": enroll_record.id,
                "role": principal.role,
                "allow_external": allow_external,
                "initial_grants": len(created_grants),
            },
        )
        self._emit_metric("mutation", {"action": "enroll_issue", "actor_role": actor_ctx.role})
        return principal, enroll_record, raw_enroll, created_grants

    async def exchange_enrollment_token(
        self,
        raw_enroll_token: str,
        *,
        ingress: str = "internal",
    ) -> tuple[AuthPrincipal, AuthCredential, str]:
        """Atomically exchange a 1-time ``arch_en_`` token for a long-lived ``arch_ag_`` key."""
        if not raw_enroll_token or not raw_enroll_token.startswith(CREDENTIAL_PREFIX_ENROLL):
            self._emit_metric("denial", {"reason": "enrollment_invalid"})
            raise EnrollmentError("Invalid enrollment token format")

        now = self._clock()
        token_hash = hash_token(raw_enroll_token)
        enroll = await self.repo.consume_enrollment_token(token_hash, now_iso=_format_iso(now))
        if enroll is None:
            self._emit_metric("denial", {"reason": "enrollment_consumed_or_expired"})
            raise EnrollmentError("Enrollment token is invalid, expired, revoked, or already used")

        if ingress == "external" and not enroll.allow_external:
            self._emit_metric("denial", {"reason": "external_ingress_forbidden"})
            raise ExternalIngressBlockedError(
                "Enrollment token is not permitted over external ingress"
            )

        principal = await self.repo.get_principal(enroll.target_principal_id)
        if principal is None or principal.status != "active":
            self._emit_metric("denial", {"reason": "principal_revoked"})
            raise RevokedPrincipalError("Target principal is missing or revoked")

        raw_agent, key_prefix, agent_hash = generate_raw_token(CREDENTIAL_PREFIX_AGENT)
        expires_at = (
            _format_iso(now + timedelta(seconds=enroll.credential_ttl_s))
            if enroll.credential_ttl_s
            else _format_iso(now + timedelta(days=self.default_credential_ttl_days))
        )
        cred = await self.repo.create_credential(
            principal_id=principal.id,
            key_prefix=key_prefix,
            token_hash=agent_hash,
            token_kind=CREDENTIAL_KIND_AGENT,
            scopes=enroll.scopes,
            namespace_ceiling=enroll.namespace_ceiling,
            allow_external=enroll.allow_external,
            expires_at=expires_at,
            idle_timeout_s=enroll.idle_timeout_s,
            created_by=enroll.issued_by,
        )
        await self.repo.record_audit(
            action="enroll_exchange",
            outcome="allowed",
            actor_principal_id=principal.id,
            credential_id=cred.id,
            target_principal_id=principal.id,
            detail={"enrollment_id": enroll.id, "key_prefix": key_prefix},
        )
        self._emit_metric("mutation", {"action": "enroll_exchange", "actor_role": principal.role})
        return principal, cred, raw_agent

    async def rotate_credential(
        self,
        actor_ctx: RequestContext,
        *,
        grace_seconds: int = DEFAULT_ROTATION_GRACE_SECONDS,
    ) -> tuple[AuthCredential, str]:
        """Self-rotate the caller's active credential with immediate revocation on first use."""
        if not actor_ctx.credential_id:
            raise InvalidTokenError(
                "Rotation requires an active Archivist bearer credential",
                code="rotation_requires_credential",
            )
        old_cred = await self.repo.get_credential_by_id(actor_ctx.credential_id)
        if old_cred is None or old_cred.revoked_at is not None:
            raise InvalidTokenError("Active credential not found or already revoked")

        now = self._clock()
        prefix = (
            CREDENTIAL_PREFIX_ADMIN
            if old_cred.token_kind == CREDENTIAL_KIND_ADMIN
            else CREDENTIAL_PREFIX_AGENT
        )
        raw_new, key_prefix, new_hash = generate_raw_token(prefix)
        bounded_grace = max(0, min(int(grace_seconds), MAX_ROTATION_GRACE_SECONDS))
        grace_until = _format_iso(now + timedelta(seconds=bounded_grace))
        new_expires_at = _format_iso(now + timedelta(days=self.default_credential_ttl_days))

        new_cred = await self.repo.create_credential(
            principal_id=old_cred.principal_id,
            key_prefix=key_prefix,
            token_hash=new_hash,
            token_kind=old_cred.token_kind,
            scopes=old_cred.scopes,
            namespace_ceiling=old_cred.namespace_ceiling,
            allow_external=old_cred.allow_external,
            expires_at=new_expires_at,
            idle_timeout_s=old_cred.idle_timeout_s,
            rotated_from_id=old_cred.id,
            created_by=actor_ctx.principal_id,
        )
        await self.repo.set_credential_grace_until(old_cred.id, grace_until=grace_until or "")
        await self.repo.record_audit(
            action="credential_rotate",
            outcome="allowed",
            actor_principal_id=actor_ctx.principal_id,
            credential_id=new_cred.id,
            target_principal_id=old_cred.principal_id,
            detail={
                "old_credential_id": old_cred.id,
                "new_credential_id": new_cred.id,
                "grace_until": grace_until,
            },
        )
        self.invalidate_cache(credential_id=old_cred.id)
        self._emit_metric("mutation", {"action": "credential_rotate", "actor_role": actor_ctx.role})
        return new_cred, raw_new

    # ------------------------------------------------------------------
    # Dynamic Namespace Grants & Revocation
    # ------------------------------------------------------------------

    async def grant_namespace(
        self,
        actor_ctx: RequestContext,
        *,
        target_principal_id: str,
        namespace_pattern: str,
        permissions: Sequence[str],
        ttl_days: int | None = None,
        delegatable: bool = False,
        reason: str = "",
    ) -> NamespaceGrant:
        """Grant dynamic namespace permissions with strict prompt-injection containment."""
        if not actor_ctx.can_delegate:
            raise DelegationDeniedError("Only owner or head_agent may grant namespace access")

        ns_pat = (namespace_pattern or "").strip()
        perms = tuple(dict.fromkeys(str(p).strip() for p in permissions if str(p).strip()))
        if not ns_pat:
            raise DelegationDeniedError("namespace_pattern must be non-empty", code="invalid_grant")
        if not perms or not set(perms).issubset(VALID_PERMISSIONS):
            raise DelegationDeniedError(
                f"permissions must be a non-empty subset of {sorted(VALID_PERMISSIONS)}",
                code="invalid_grant",
            )

        now = self._clock()
        target = await self.repo.get_principal(target_principal_id)
        if target is None:
            raise DelegationDeniedError(
                f"Target principal '{target_principal_id}' does not exist",
                code="unknown_principal",
            )
        if target.status != "active":
            raise RevokedPrincipalError(
                f"Target principal '{target_principal_id}' is {target.status}"
            )

        if actor_ctx.role == "owner":
            depth = 0
            eff_ttl_days = ttl_days
            eff_delegatable = bool(delegatable)
        else:
            # head_agent guardrails (ADR-015)
            await self._enforce_head_rate_limit(actor_ctx, now)
            if delegatable:
                raise DelegationDeniedError(
                    "Delegation depth limit (1) exceeded: head agents cannot delegate re-delegation",
                    code="delegation_depth_exceeded",
                )
            eff_ttl_days = DEFAULT_HEAD_GRANT_TTL_DAYS if ttl_days is None else int(ttl_days)
            if eff_ttl_days <= 0 or eff_ttl_days > self.head_grant_max_ttl_days:
                raise DelegationDeniedError(
                    f"Head agent grant TTL must be between 1 and {self.head_grant_max_ttl_days} days",
                    code="grant_ttl_exceeds_max",
                )
            await self._assert_head_can_delegate_namespace(actor_ctx, ns_pat, perms, now)
            depth = 1
            eff_delegatable = False

        expires_at = (
            _format_iso(now + timedelta(days=eff_ttl_days)) if eff_ttl_days is not None else None
        )
        grant = await self.repo.create_namespace_grant(
            principal_id=target.id,
            namespace_pattern=ns_pat,
            permissions=perms,
            delegatable=eff_delegatable,
            granted_by=actor_ctx.principal_id,
            delegation_depth=depth,
            reason=reason,
            expires_at=expires_at,
        )
        await self.repo.record_audit(
            action="namespace_grant",
            outcome="allowed",
            actor_principal_id=actor_ctx.principal_id,
            credential_id=actor_ctx.credential_id or "",
            target_principal_id=target.id,
            namespace=ns_pat,
            detail={
                "grant_id": grant.id,
                "permissions": list(perms),
                "delegatable": eff_delegatable,
                "delegation_depth": depth,
                "expires_at": expires_at,
                "reason": reason,
            },
        )
        self.invalidate_cache(principal_id=target.id)
        self._emit_metric("mutation", {"action": "namespace_grant", "actor_role": actor_ctx.role})
        return grant

    async def revoke_namespace_grant(
        self,
        actor_ctx: RequestContext,
        *,
        grant_id: str,
        reason: str = "",
    ) -> bool:
        """Revoke a dynamic namespace grant (owner: any; head_agent: own issued grants only)."""
        if not actor_ctx.can_delegate:
            raise DelegationDeniedError("Only owner or head_agent may revoke namespace grants")

        all_grants = await self.repo.list_namespace_grants(include_revoked=True)
        grant = next((g for g in all_grants if g.id == grant_id), None)
        if grant is None:
            return False

        if actor_ctx.role == "head_agent" and grant.granted_by != actor_ctx.principal_id:
            raise DelegationDeniedError(
                f"Head agent '{actor_ctx.principal_id}' can only revoke grants it issued",
                code="not_grant_issuer",
            )

        revoked_grant = await self.repo.revoke_namespace_grant(
            grant_id,
            revoked_by=actor_ctx.principal_id,
        )
        if revoked_grant is not None:
            await self.repo.record_audit(
                action="namespace_revoke",
                outcome="allowed",
                actor_principal_id=actor_ctx.principal_id,
                credential_id=actor_ctx.credential_id or "",
                target_principal_id=grant.principal_id,
                namespace=grant.namespace_pattern,
                detail={"grant_id": grant_id, "reason": reason},
            )
            self.invalidate_cache(principal_id=grant.principal_id)
            self._emit_metric(
                "mutation", {"action": "namespace_revoke", "actor_role": actor_ctx.role}
            )
            return True
        return False

    async def revoke_principal(
        self,
        actor_ctx: RequestContext,
        *,
        target_principal_id: str,
        cascade: bool = False,
        reason: str = "",
    ) -> CascadeRevokeResult:
        """Revoke a principal (and optionally cascade across its entire delegation tree)."""
        if not actor_ctx.can_delegate:
            raise DelegationDeniedError("Only owner or head_agent may revoke principals")

        target = await self.repo.get_principal(target_principal_id)
        if target is None:
            raise DelegationDeniedError(
                f"Target principal '{target_principal_id}' does not exist",
                code="unknown_principal",
            )

        if actor_ctx.role == "head_agent":
            if target.role not in HEAD_ENROLLABLE_ROLES:
                raise DelegationDeniedError(
                    f"Head agent cannot revoke principal with role '{target.role}'",
                    code="cannot_revoke_role",
                )
            if target.parent_principal_id != actor_ctx.principal_id:
                raise DelegationDeniedError(
                    f"Head agent '{actor_ctx.principal_id}' can only revoke child principals",
                    code="not_parent_principal",
                )

        result = await self.repo.cascade_revoke_principal(
            target_principal_id,
            actor_principal_id=actor_ctx.principal_id,
            reason=reason,
            cascade=cascade,
        )
        await self.repo.record_audit(
            action="principal_revoke_cascade" if cascade else "principal_revoke",
            outcome="allowed",
            actor_principal_id=actor_ctx.principal_id,
            credential_id=actor_ctx.credential_id or "",
            target_principal_id=target_principal_id,
            detail={
                "cascade": cascade,
                "reason": reason,
                "revoked_principals": list(result.revoked_principals),
                "revoked_credentials": result.revoked_credentials_count,
                "revoked_enrollment_tokens": result.revoked_enrollment_tokens_count,
                "revoked_grants": result.revoked_grants_count,
            },
        )
        self.invalidate_cache()
        self._emit_metric(
            "mutation",
            {"action": "principal_revoke", "actor_role": actor_ctx.role},
        )
        return result

    async def inspect_access(
        self,
        actor_ctx: RequestContext,
        *,
        target_principal_id: str | None = None,
    ) -> dict[str, Any]:
        """Return safe, secret-free inspection of a principal's identity, keys, and grants."""
        target_id = (target_principal_id or actor_ctx.principal_id).strip()
        principal = await self.repo.get_principal(target_id)

        if target_id != actor_ctx.principal_id:
            can_inspect_other = actor_ctx.role == "owner" or (
                actor_ctx.role == "head_agent"
                and principal is not None
                and principal.parent_principal_id == actor_ctx.principal_id
            )
            if not can_inspect_other:
                raise DelegationDeniedError(
                    f"Principal '{actor_ctx.principal_id}' is not authorized to inspect '{target_id}'",
                    code="inspect_forbidden",
                )

        now = self._clock()
        if principal is None:
            return {
                "principal_id": target_id,
                "registered": False,
                "role": actor_ctx.role if target_id == actor_ctx.principal_id else None,
                "auth_method": actor_ctx.auth_method
                if target_id == actor_ctx.principal_id
                else None,
                "credentials": [],
                "dynamic_grants": [],
                "accessible_namespaces": rbac.list_accessible_namespaces(
                    target_id, ctx=actor_ctx if target_id == actor_ctx.principal_id else None
                ),
            }

        creds = await self.repo.list_credentials(principal_id=principal.id, include_revoked=False)
        grants = await self._list_active_grants(principal.id, now)

        inspect_ctx = RequestContext(
            principal_id=principal.id,
            actor_type="verified_human"
            if principal.role in ("owner", "human")
            else "verified_agent",
            tenant_id=principal.tenant_id,
            role=principal.role,
            auth_method="agent_key",
            effective_grants=tuple((g.namespace_pattern, g.permissions) for g in grants),
            principal_revoked=principal.status != "active",
            default_namespace=principal.default_namespace,
        )

        return {
            "principal_id": principal.id,
            "registered": True,
            "display_name": principal.display_name,
            "principal_type": principal.principal_type,
            "role": principal.role,
            "status": principal.status,
            "parent_principal_id": principal.parent_principal_id,
            "tenant_id": principal.tenant_id,
            "default_namespace": principal.default_namespace,
            "credentials": [
                {
                    "id": c.id,
                    "key_prefix": c.key_prefix,
                    "token_kind": c.token_kind,
                    "allow_external": c.allow_external,
                    "namespace_ceiling": list(c.namespace_ceiling),
                    "expires_at": c.expires_at,
                    "last_used_at": c.last_used_at,
                    "grace_until": c.grace_until,
                }
                for c in creds
            ],
            "dynamic_grants": [
                {
                    "id": g.id,
                    "namespace_pattern": g.namespace_pattern,
                    "permissions": list(g.permissions),
                    "delegatable": g.delegatable,
                    "granted_by": g.granted_by,
                    "delegation_depth": g.delegation_depth,
                    "expires_at": g.expires_at,
                    "reason": g.reason,
                }
                for g in grants
            ],
            "accessible_namespaces": rbac.list_accessible_namespaces(principal.id, ctx=inspect_ctx),
        }


# ---------------------------------------------------------------------------
# Process-level singleton
# ---------------------------------------------------------------------------

_auth_service: AuthService | None = None


def set_auth_service(service: AuthService | None) -> None:
    """Install (or clear) the process-level :class:`AuthService`."""
    global _auth_service
    _auth_service = service


def get_auth_service() -> AuthService:
    """Return the process-level :class:`AuthService`, constructing from config on first access."""
    global _auth_service
    if _auth_service is None:
        from archivist.core import config as cfg

        _auth_service = AuthService(
            repo=get_auth_repository(),
            cache_ttl_s=float(
                getattr(cfg, "ARCHIVIST_AUTH_CACHE_TTL_S", DEFAULT_CACHE_TTL_SECONDS)
            ),
            gateway_hmac_secret=str(getattr(cfg, "ARCHIVIST_GATEWAY_HMAC_SECRET", "")),
            head_grant_max_ttl_days=int(
                getattr(cfg, "ARCHIVIST_HEAD_GRANT_MAX_TTL_DAYS", DEFAULT_HEAD_GRANT_MAX_TTL_DAYS)
            ),
            head_rate_limit_per_hour=int(
                getattr(cfg, "ARCHIVIST_HEAD_RATE_LIMIT_PER_HOUR", DEFAULT_HEAD_RATE_LIMIT_PER_HOUR)
            ),
        )
    return _auth_service


# ---------------------------------------------------------------------------
# Fail-closed HTTP ingress classification (INIT-037/SPEC-004, SECFIND-006)
# ---------------------------------------------------------------------------

_LOCAL_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "testclient", "127.0.0.1", "::1"})


def _parse_trusted_proxy_networks(raw: str) -> list[Any]:
    import ipaddress

    nets: list[Any] = []
    for entry in (raw or "").split(","):
        item = entry.strip()
        if not item:
            continue
        try:
            if "/" in item:
                nets.append(ipaddress.ip_network(item, strict=False))
            else:
                ip = ipaddress.ip_address(item)
                prefix = 32 if ip.version == 4 else 128
                nets.append(ipaddress.ip_network(f"{ip}/{prefix}", strict=False))
        except ValueError:
            logger.warning("Ignoring invalid entry in ARCHIVIST_TRUSTED_PROXY_IPS: %r", item)
    return nets


def _is_loopback_peer(client_host: str) -> bool:
    import ipaddress

    host = (client_host or "").strip().lower()
    if host in _LOCAL_LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_trusted_proxy_peer(client_host: str, raw_trusted: str) -> bool:
    import ipaddress

    if not (raw_trusted or "").strip():
        return False
    try:
        peer_ip = ipaddress.ip_address((client_host or "").strip())
    except ValueError:
        return False
    return any(peer_ip in net for net in _parse_trusted_proxy_networks(raw_trusted))


def classify_ingress(
    client_host: str,
    headers: Any,
    *,
    trusted_proxy_ips: str | None = None,
    default_ingress: str | None = None,
) -> str:
    """Classify an HTTP request as ``"internal"`` or ``"external"`` (fail closed).

    - Explicit ``X-Archivist-Ingress: external`` ALWAYS forces ``"external"``.
    - A peer listed in ``ARCHIVIST_TRUSTED_PROXY_IPS`` is trusted to assert
      ``X-Archivist-Ingress: internal``; omitting the header fails closed to ``"external"``.
    - Loopback peers (``127.0.0.1``, ``::1``, ``localhost``, ``testclient``) default
      to ``"internal"`` unless ``ARCHIVIST_DEFAULT_INGRESS=external``.
    - All other non-loopback, non-trusted-proxy peers fail closed to ``"external"``
      (ignoring any spoofed ``X-Archivist-Ingress: internal`` header) unless the
      operator explicitly opts into ``ARCHIVIST_DEFAULT_INGRESS=internal``.
    """
    import os

    raw_hdr = ""
    if headers is not None:
        raw_hdr = str(headers.get("x-archivist-ingress", "") or "").strip().lower()
    if raw_hdr == "external":
        return "external"

    eff_default = (
        (
            os.environ.get("ARCHIVIST_DEFAULT_INGRESS", "")
            if default_ingress is None
            else default_ingress
        )
        .strip()
        .lower()
    )
    eff_trusted = (
        os.environ.get("ARCHIVIST_TRUSTED_PROXY_IPS", "")
        if trusted_proxy_ips is None
        else trusted_proxy_ips
    )

    if _is_trusted_proxy_peer(client_host, eff_trusted):
        return "internal" if raw_hdr == "internal" else "external"

    if _is_loopback_peer(client_host):
        return "external" if eff_default == "external" else "internal"

    if eff_default == "internal":
        return "internal"

    return "external"
