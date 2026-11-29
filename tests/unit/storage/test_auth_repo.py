"""Tests for dual-backend zero-trust auth & namespace grant repository (INIT-028/SPEC-002)."""

from __future__ import annotations

import asyncio
import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from archivist.storage.auth_repo import (
    SqliteAuthRepository,
)
from archivist.storage.migrations import list_migration_versions, load_migration_sql

pytestmark = [pytest.mark.unit, pytest.mark.storage]


def _sha256(val: str) -> str:
    return hashlib.sha256(val.encode("utf-8")).hexdigest()


def test_migrations_registered_and_parity() -> None:
    versions = list_migration_versions()
    assert "002_zero_trust_auth" in versions

    sqlite_sql = load_migration_sql("sqlite", "002_zero_trust_auth")
    pg_sql = load_migration_sql("postgres", "002_zero_trust_auth")
    for table in (
        "auth_principals",
        "auth_credentials",
        "auth_enrollment_tokens",
        "namespace_grants",
        "auth_audit_log",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in sqlite_sql
        assert f"CREATE TABLE IF NOT EXISTS {table}" in pg_sql


@pytest.mark.asyncio
async def test_principal_credential_and_grant_lifecycle(tmp_path: Path) -> None:
    invalidations: list[str] = []
    repo = SqliteAuthRepository(tmp_path / "auth.db", invalidation_callback=invalidations.append)
    await repo.initialize()
    # Idempotent re-init
    await repo.initialize()

    owner = await repo.create_principal(
        principal_id="human:owner@example.com",
        display_name="Owner",
        principal_type="human",
        role="owner",
    )
    assert owner.is_active
    assert owner.role == "owner"

    head = await repo.create_principal(
        principal_id="agent:head-alpha",
        display_name="Head Alpha",
        principal_type="agent",
        role="head_agent",
        parent_principal_id=owner.id,
        default_namespace="team-alpha",
    )
    assert head.parent_principal_id == owner.id

    cred = await repo.create_credential(
        principal_id=head.id,
        key_prefix="a1b2c3d4",
        token_hash=_sha256("arch_ag_a1b2c3d4_secret"),
        namespace_ceiling=["team-alpha", "team-alpha-*"],
        allow_external=False,
        created_by=owner.id,
    )
    fetched = await repo.get_credential_by_prefix("a1b2c3d4")
    assert fetched is not None
    assert fetched.id == cred.id
    assert fetched.allow_external is False
    assert fetched.namespace_ceiling == ("team-alpha", "team-alpha-*")

    grant = await repo.create_namespace_grant(
        principal_id=head.id,
        namespace_pattern="team-alpha",
        permissions=["read", "write", "admin"],
        granted_by=owner.id,
        delegatable=True,
        delegation_depth=0,
        reason="Head of team-alpha",
    )
    assert grant.delegatable is True
    assert grant.permissions == ("admin", "read", "write")
    assert head.id in invalidations

    revoked_grant = await repo.revoke_namespace_grant(grant.id, revoked_by=owner.id)
    assert revoked_grant is not None
    assert revoked_grant.revoked_at is not None
    assert await repo.list_namespace_grants(principal_id=head.id) == []


@pytest.mark.asyncio
async def test_enrollment_token_atomic_20_way_race(tmp_path: Path) -> None:
    """AC-3: 20 concurrent racers against a single-use enrollment invite -> exactly 1 succeeds."""
    repo = SqliteAuthRepository(tmp_path / "race.db")
    await repo.initialize()

    await repo.create_principal(
        principal_id="agent:worker-race",
        display_name="Worker Race",
        role="worker_agent",
    )
    raw_hash = _sha256("arch_en_deadbeef_race_token")
    expires = (datetime.now(UTC) + timedelta(minutes=10)).isoformat()
    await repo.create_enrollment_token(
        target_principal_id="agent:worker-race",
        token_hash=raw_hash,
        issued_by="agent:head-1",
        expires_at=expires,
        max_uses=1,
    )

    results = await asyncio.gather(*[repo.consume_enrollment_token(raw_hash) for _ in range(20)])
    winners = [r for r in results if r is not None]
    assert len(winners) == 1
    assert winners[0].uses_count == 1
    assert winners[0].consumed_at is not None


@pytest.mark.asyncio
async def test_cascade_revoke_principal(tmp_path: Path) -> None:
    """AC-4: Cascade revoking a head agent kills its creds, invites, child workers, and grants."""
    invalidations: list[str] = []
    repo = SqliteAuthRepository(tmp_path / "cascade.db", invalidation_callback=invalidations.append)
    await repo.initialize()

    await repo.create_principal(
        principal_id="human:owner", display_name="Owner", principal_type="human", role="owner"
    )
    await repo.create_principal(
        principal_id="agent:head",
        display_name="Head",
        role="head_agent",
        parent_principal_id="human:owner",
    )
    await repo.create_principal(
        principal_id="agent:worker-1",
        display_name="Worker 1",
        role="worker_agent",
        parent_principal_id="agent:head",
    )
    await repo.create_principal(
        principal_id="agent:other-worker",
        display_name="Other Worker",
        role="worker_agent",
        parent_principal_id="human:owner",
    )

    await repo.create_credential(
        principal_id="agent:head",
        key_prefix="head0001",
        token_hash=_sha256("head-secret"),
        created_by="human:owner",
    )
    await repo.create_credential(
        principal_id="agent:worker-1",
        key_prefix="work0001",
        token_hash=_sha256("worker-secret"),
        created_by="agent:head",
    )
    await repo.create_enrollment_token(
        target_principal_id="agent:worker-1",
        token_hash=_sha256("pending-invite"),
        issued_by="agent:head",
        expires_at=(datetime.now(UTC) + timedelta(minutes=10)).isoformat(),
    )
    # Head granted access to both its own worker AND a third-party worker
    await repo.create_namespace_grant(
        principal_id="agent:worker-1",
        namespace_pattern="team-alpha",
        permissions=["read"],
        granted_by="agent:head",
        delegation_depth=1,
    )
    await repo.create_namespace_grant(
        principal_id="agent:other-worker",
        namespace_pattern="team-alpha",
        permissions=["read"],
        granted_by="agent:head",
        delegation_depth=1,
    )

    res = await repo.cascade_revoke_principal(
        "agent:head",
        actor_principal_id="human:owner",
        reason="suspected prompt injection",
        cascade=True,
    )
    assert set(res.revoked_principals) == {"agent:head", "agent:worker-1"}
    assert res.revoked_credentials_count == 2
    assert res.revoked_enrollment_tokens_count == 1
    assert res.revoked_grants_count == 2
    assert "*" in invalidations

    # Verify child worker and third-party grants are all revoked
    assert not (await repo.get_principal("agent:head")).is_active  # type: ignore[union-attr]
    assert not (await repo.get_principal("agent:worker-1")).is_active  # type: ignore[union-attr]
    assert (await repo.get_principal("agent:other-worker")).is_active  # type: ignore[union-attr]
    assert await repo.list_namespace_grants(principal_id="agent:other-worker") == []
    assert await repo.consume_enrollment_token(_sha256("pending-invite")) is None

    # Audit log captured the cascade revocation
    audits = await repo.list_audit_entries(action="cascade_revoke")
    assert len(audits) == 1
    assert audits[0].target_principal_id == "agent:head"
