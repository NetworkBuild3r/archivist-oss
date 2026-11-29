"""Unit tests for dynamic RBAC, ceilings, revocation override & enumeration safety (INIT-028/SPEC-003)."""

from __future__ import annotations

from pathlib import Path

from archivist.core import rbac
from archivist.security.trust_tiers import RequestContext


def _write_yaml(tmp_path: Path, body: str) -> str:
    p = tmp_path / "namespaces.yaml"
    p.write_text(body, encoding="utf-8")
    return str(p)


def test_dynamic_grants_merge_and_ceiling_intersection(tmp_path: Path) -> None:
    cfg_path = _write_yaml(
        tmp_path,
        """
namespaces:
  - id: shared-docs
    read: [worker-1]
    write: []
    delegatable: true
  - id: finance-secret
    read: [owner-1]
    write: [owner-1]
""",
    )
    cfg = rbac.load_config(cfg_path)
    assert cfg.namespaces["shared-docs"].delegatable is True
    assert cfg.namespaces["finance-secret"].delegatable is False

    ctx = RequestContext(
        principal_id="worker-1",
        actor_type="verified_agent",
        role="worker_agent",
        auth_method="agent_key",
        namespace_ceiling=("shared-*", "team-alpha-*"),
        effective_grants=(
            ("team-alpha-*", ("read", "write")),
            ("finance-secret", ("read",)),  # blocked by namespace_ceiling!
        ),
    )

    assert rbac.check_access("worker-1", "read", "shared-docs", ctx=ctx).allowed is True
    assert rbac.check_access("worker-1", "write", "shared-docs", ctx=ctx).allowed is False
    assert rbac.check_access("worker-1", "write", "team-alpha-ci", ctx=ctx).allowed is True
    assert rbac.check_access("worker-1", "delete", "team-alpha-ci", ctx=ctx).allowed is False
    # Ceiling overrides dynamic grant outside ceiling
    assert rbac.check_access("worker-1", "read", "finance-secret", ctx=ctx).allowed is False

    accessible = rbac.list_accessible_namespaces("worker-1", ctx=ctx)
    names = {item["namespace"] for item in accessible}
    assert names == {"shared-docs", "team-alpha-*"}


def test_principal_revocation_overrides_static_yaml(tmp_path: Path) -> None:
    cfg_path = _write_yaml(
        tmp_path,
        """
namespaces:
  - id: public-all
    read: [all]
    write: [all]
""",
    )
    rbac.load_config(cfg_path)

    revoked_ctx = RequestContext(
        principal_id="ex-agent",
        actor_type="verified_agent",
        role="worker_agent",
        auth_method="agent_key",
        principal_revoked=True,
    )
    pol = rbac.check_access("ex-agent", "read", "public-all", ctx=revoked_ctx)
    assert pol.allowed is False
    assert "revoked" in pol.reason.lower()
    assert rbac.list_accessible_namespaces("ex-agent", ctx=revoked_ctx) == []


def test_strict_zero_trust_fails_closed_without_yaml_and_hides_foreign_namespaces(
    tmp_path: Path,
) -> None:
    # 1. With no namespaces.yaml loaded, verified zero-trust fails closed (never permissive!)
    rbac.load_config("")
    assert rbac.is_permissive_mode() is True

    strict_ctx = RequestContext(
        principal_id="worker-2",
        actor_type="verified_agent",
        role="worker_agent",
        auth_method="agent_key",
        effective_grants=(("lme-bench-run1", ("read", "write")),),
    )
    assert rbac.check_access("worker-2", "write", "lme-bench-run1", ctx=strict_ctx).allowed is True
    denied = rbac.check_access("worker-2", "read", "other-tenant-ns", ctx=strict_ctx)
    assert denied.allowed is False
    assert denied.similar_namespaces == []

    # 2. With namespaces.yaml loaded, probing near-match foreign namespace leaks ZERO names
    cfg_path = _write_yaml(
        tmp_path,
        """
namespaces:
  - id: executive-board-2026
    read: [owner-1]
    write: [owner-1]
  - id: worker-2-scratch
    read: [worker-2]
    write: [worker-2]
""",
    )
    rbac.load_config(cfg_path)
    probe_missing = rbac.check_access("worker-2", "read", "executive-board-2025", ctx=strict_ctx)
    probe_existing = rbac.check_access("worker-2", "read", "executive-board-2026", ctx=strict_ctx)
    assert probe_missing.allowed is False
    assert probe_existing.allowed is False
    assert probe_missing.similar_namespaces == []
    assert probe_existing.similar_namespaces == []
    assert "executive-board-2026" not in (probe_missing.hint or "")
    # Indistinguishable denial shape (enumeration-safe)
    assert "Access denied" in probe_missing.reason
    assert "Access denied" in probe_existing.reason
