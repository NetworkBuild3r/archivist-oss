"""Unit tests for AuthService zero-trust verification & delegation guardrails (INIT-028/SPEC-003)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from archivist.security.auth_service import (
    AuthService,
    DelegationDeniedError,
    EnrollmentError,
    ExpiredTokenError,
    ExternalIngressBlockedError,
    GatewayAssertionError,
    InvalidTokenError,
    RateLimitExceededError,
    RevokedPrincipalError,
    redact_archivist_tokens,
    sign_gateway_human_assertion,
)
from archivist.security.trust_tiers import TrustTier
from archivist.storage.auth_repo import SqliteAuthRepository

pytestmark = [pytest.mark.unit]


class _FakeClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 11, 29, 12, 0, 0, tzinfo=UTC)
        self.mono = 1000.0

    def __call__(self) -> datetime:
        return self.now

    def monotonic(self) -> float:
        return self.mono

    def advance(self, **kwargs: float) -> None:
        delta = timedelta(**kwargs)
        self.now += delta
        self.mono += delta.total_seconds()


@pytest.fixture
def clock() -> _FakeClock:
    return _FakeClock()


@pytest.fixture
async def auth_service(tmp_path: Path, clock: _FakeClock) -> AuthService:
    repo = SqliteAuthRepository(tmp_path / "auth_service_test.db")
    await repo.initialize()
    return AuthService(
        repo=repo,
        cache_ttl_s=30.0,
        gateway_hmac_secret="super-secret-gateway-key",
        head_grant_max_ttl_days=30,
        head_rate_limit_per_hour=5,
        clock=clock,
        mono_clock=clock.monotonic,
    )


async def test_bootstrap_verify_cache_and_idle_expiry(
    auth_service: AuthService, clock: _FakeClock
) -> None:
    owner, cred, raw_token = await auth_service.bootstrap_owner(
        principal_id="brian@example.com",
        display_name="Brian",
        allow_external=True,
        ttl_days=90,
    )
    assert owner.role == "owner"
    assert raw_token.startswith("arch_ad_")

    ctx1 = await auth_service.verify_bearer_token(raw_token, ingress="external")
    assert ctx1.principal_id == "brian@example.com"
    assert ctx1.role == "owner"
    assert ctx1.trust_tier is TrustTier.T0_HUMAN
    assert ctx1.auth_method == "admin_key"
    assert ctx1.credential_id == cred.id
    assert auth_service.cache_stats["misses"] == 1
    assert auth_service.cache_stats["hits"] == 0

    # Second call within 30s hits in-memory cache
    ctx2 = await auth_service.verify_bearer_token(raw_token, ingress="external")
    assert ctx2.principal_id == "brian@example.com"
    assert auth_service.cache_stats["hits"] == 1

    # Tampered token fails constant-time check
    tampered = raw_token[:-4] + "XXXX"
    with pytest.raises(InvalidTokenError):
        await auth_service.verify_bearer_token(tampered, ingress="external")

    # Idle timeout after 31 days rejects credential
    clock.advance(days=31)
    with pytest.raises(ExpiredTokenError) as exc:
        await auth_service.verify_bearer_token(raw_token, ingress="external")
    assert exc.value.code == "credential_idle_expired"


async def test_external_ingress_fence_blocks_internal_token(auth_service: AuthService) -> None:
    _, _, owner_raw = await auth_service.bootstrap_owner(principal_id="owner-1")
    owner_ctx = await auth_service.verify_bearer_token(owner_raw)

    _, _, internal_raw = await auth_service.mint_credential(
        owner_ctx,
        principal_id="k8s-worker",
        role="worker_agent",
        allow_external=False,
    )

    # Works over internal cluster ingress
    ctx_int = await auth_service.verify_bearer_token(internal_raw, ingress="internal")
    assert ctx_int.principal_id == "k8s-worker"
    assert ctx_int.trust_tier is TrustTier.T1_AGENT

    # Blocked over external public ingress with 403
    with pytest.raises(ExternalIngressBlockedError) as exc:
        await auth_service.verify_bearer_token(internal_raw, ingress="external")
    assert exc.value.http_status == 403


async def test_enrollment_exchange_and_rotation_first_use_revocation(
    auth_service: AuthService, clock: _FakeClock
) -> None:
    _, _, owner_raw = await auth_service.bootstrap_owner(principal_id="owner-1")
    owner_ctx = await auth_service.verify_bearer_token(owner_raw)

    _, _, enroll_raw, _ = await auth_service.create_enrollment(
        owner_ctx,
        target_principal_id="worker-rot",
        role="worker_agent",
        allow_external=True,
    )
    assert enroll_raw.startswith("arch_en_")

    # First exchange succeeds
    principal, cred_v1, raw_v1 = await auth_service.exchange_enrollment_token(
        enroll_raw, ingress="external"
    )
    assert principal.id == "worker-rot"
    assert raw_v1.startswith("arch_ag_")

    # Replay fails
    with pytest.raises(EnrollmentError):
        await auth_service.exchange_enrollment_token(enroll_raw, ingress="external")

    # Self-rotate -> returns v2, sets grace window on v1
    ctx_v1 = await auth_service.verify_bearer_token(raw_v1, ingress="external")
    cred_v2, raw_v2 = await auth_service.rotate_credential(ctx_v1, grace_seconds=600)
    assert cred_v2.rotated_from_id == cred_v1.id

    # Before v2 is used, v1 still works within grace window
    clock.advance(seconds=60)
    await auth_service.verify_bearer_token(raw_v1, ingress="external")

    # First use of v2 immediately revokes v1!
    ctx_v2 = await auth_service.verify_bearer_token(raw_v2, ingress="external")
    assert ctx_v2.credential_id == cred_v2.id

    with pytest.raises(InvalidTokenError) as exc:
        await auth_service.verify_bearer_token(raw_v1, ingress="external")
    assert exc.value.code == "credential_revoked"


async def test_gateway_human_hmac_assertion(auth_service: AuthService, clock: _FakeClock) -> None:
    ts = str(int(clock.now.timestamp()))
    sig = sign_gateway_human_assertion("brian@ibhacked.us", ts, "super-secret-gateway-key")

    ctx = await auth_service.verify_gateway_human_assertion(
        subject="brian@ibhacked.us",
        timestamp=ts,
        signature=sig,
    )
    assert ctx.principal_id == "brian@ibhacked.us"
    assert ctx.trust_tier is TrustTier.T0_HUMAN
    assert ctx.auth_method == "gateway_human"

    # Bad signature rejected
    with pytest.raises(GatewayAssertionError):
        await auth_service.verify_gateway_human_assertion(
            subject="brian@ibhacked.us",
            timestamp=ts,
            signature="0" * 64,
        )

    # Skew > 30s rejected
    clock.advance(seconds=45)
    with pytest.raises(GatewayAssertionError) as exc:
        await auth_service.verify_gateway_human_assertion(
            subject="brian@ibhacked.us",
            timestamp=ts,
            signature=sig,
        )
    assert exc.value.code == "gateway_timestamp_skew"


async def test_prompt_injection_containment_and_cascade_revocation(
    auth_service: AuthService,
) -> None:
    _, _, owner_raw = await auth_service.bootstrap_owner(principal_id="owner-1")
    owner_ctx = await auth_service.verify_bearer_token(owner_raw)

    # Owner creates Head Agent + two grants: one delegatable, one NOT delegatable
    _, _, head_raw = await auth_service.mint_credential(
        owner_ctx, principal_id="head-alpha", role="head_agent", allow_external=True
    )
    await auth_service.grant_namespace(
        owner_ctx,
        target_principal_id="head-alpha",
        namespace_pattern="team-alpha-*",
        permissions=("read", "write"),
        delegatable=True,
        reason="team pool",
    )
    await auth_service.grant_namespace(
        owner_ctx,
        target_principal_id="head-alpha",
        namespace_pattern="owner-secrets",
        permissions=("read",),
        delegatable=False,
        reason="non-delegatable",
    )
    head_ctx = await auth_service.verify_bearer_token(head_raw, ingress="external")

    # 1. Head agent cannot enroll another head_agent or owner
    with pytest.raises(DelegationDeniedError) as exc:
        await auth_service.create_enrollment(
            head_ctx, target_principal_id="rogue-head", role="head_agent"
        )
    assert exc.value.code == "cannot_escalate_role"

    # 2. Head agent CAN enroll worker_agent with delegatable namespace grant
    worker, _, worker_enroll, grants = await auth_service.create_enrollment(
        head_ctx,
        target_principal_id="worker-1",
        role="worker_agent",
        initial_grants=[
            {
                "namespace_pattern": "team-alpha-docs",
                "permissions": ["read", "write"],
                "ttl_days": 7,
            }
        ],
    )
    assert worker.parent_principal_id == "head-alpha"
    assert len(grants) == 1
    assert grants[0].delegation_depth == 1
    assert grants[0].delegatable is False

    _, _, worker_raw = await auth_service.exchange_enrollment_token(worker_enroll)
    worker_ctx = await auth_service.verify_bearer_token(worker_raw)

    # 3. Head agent CANNOT delegate non-delegatable namespace
    with pytest.raises(DelegationDeniedError) as exc:
        await auth_service.grant_namespace(
            head_ctx,
            target_principal_id="worker-1",
            namespace_pattern="owner-secrets",
            permissions=("read",),
            ttl_days=7,
        )
    assert exc.value.code == "namespace_not_delegatable"

    # 4. Head agent CANNOT grant wildcard '*'
    with pytest.raises(DelegationDeniedError) as exc:
        await auth_service.grant_namespace(
            head_ctx,
            target_principal_id="worker-1",
            namespace_pattern="*",
            permissions=("read",),
            ttl_days=7,
        )
    assert exc.value.code == "namespace_not_delegatable"

    # 5. Head agent CANNOT delegate re-delegation (depth > 1)
    with pytest.raises(DelegationDeniedError) as exc:
        await auth_service.grant_namespace(
            head_ctx,
            target_principal_id="worker-1",
            namespace_pattern="team-alpha-ci",
            permissions=("read",),
            ttl_days=7,
            delegatable=True,
        )
    assert exc.value.code == "delegation_depth_exceeded"

    # 6. Head agent CANNOT exceed 30-day max TTL
    with pytest.raises(DelegationDeniedError) as exc:
        await auth_service.grant_namespace(
            head_ctx,
            target_principal_id="worker-1",
            namespace_pattern="team-alpha-ci",
            permissions=("read",),
            ttl_days=45,
        )
    assert exc.value.code == "grant_ttl_exceeds_max"

    # 7. Worker agent CANNOT delegate at all
    with pytest.raises(DelegationDeniedError):
        await auth_service.grant_namespace(
            worker_ctx,
            target_principal_id="worker-1",
            namespace_pattern="team-alpha-docs",
            permissions=("read",),
            ttl_days=1,
        )

    # 8. Hourly rate limit triggers after configured cap (5 in fixture)
    for i in range(4):  # 1 already used by create_enrollment
        await auth_service.grant_namespace(
            head_ctx,
            target_principal_id="worker-1",
            namespace_pattern=f"team-alpha-sub-{i}",
            permissions=("read",),
            ttl_days=7,
        )
    with pytest.raises(RateLimitExceededError) as exc:
        await auth_service.grant_namespace(
            head_ctx,
            target_principal_id="worker-1",
            namespace_pattern="team-alpha-sub-overflow",
            permissions=("read",),
            ttl_days=7,
        )
    assert exc.value.http_status == 429

    # 9. Cascade revocation kill switch immediately invalidates both head AND worker!
    cascade = await auth_service.revoke_principal(
        owner_ctx,
        target_principal_id="head-alpha",
        cascade=True,
        reason="prompt injection containment",
    )
    assert set(cascade.revoked_principals) == {"head-alpha", "worker-1"}

    with pytest.raises(RevokedPrincipalError):
        await auth_service.verify_bearer_token(head_raw, ingress="external")
    with pytest.raises(RevokedPrincipalError):
        await auth_service.verify_bearer_token(worker_raw)


def test_redact_archivist_tokens() -> None:
    msg = (
        "Failed auth with arch_ag_abcdef1234567890 and arch_en_zyxwvu9876543210 "
        "plus arch_ad_0011223344556677"
    )
    redacted = redact_archivist_tokens(msg)
    assert "abcdef1234567890" not in redacted
    assert "zyxwvu9876543210" not in redacted
    assert "0011223344556677" not in redacted
    assert "arch_ag_<REDACTED>" in redacted
    assert "arch_en_<REDACTED>" in redacted
    assert "arch_ad_<REDACTED>" in redacted
