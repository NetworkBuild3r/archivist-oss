"""Unit tests for ``archivist auth`` CLI subcommands (INIT-028/SPEC-004)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from archivist.cli.main import main


def test_auth_cli_end_to_end_lifecycle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "cli_auth.db"

    # 1. Bootstrap owner
    rc = main(
        [
            "auth",
            "init-owner",
            "--principal-id",
            "brian@ibhacked.us",
            "--display-name",
            "Brian",
            "--db",
            str(db),
        ]
    )
    assert rc == 0
    owner_out = json.loads(capsys.readouterr().out)
    assert owner_out["principal_id"] == "brian@ibhacked.us"
    assert owner_out["role"] == "owner"
    assert owner_out["token"].startswith("arch_ad_")

    # 2. Mint scoped agent token (e.g. LongMemEval benchmark runner)
    rc = main(
        [
            "auth",
            "mint-token",
            "--actor",
            "brian@ibhacked.us",
            "--principal-id",
            "lme-runner",
            "--role",
            "service",
            "--ttl-days",
            "1",
            "--allow-external",
            "--ceiling",
            "lme-bench-*",
            "--db",
            str(db),
        ]
    )
    assert rc == 0
    mint_out = json.loads(capsys.readouterr().out)
    assert mint_out["token"].startswith("arch_ag_")
    assert mint_out["allow_external"] is True
    assert mint_out["namespace_ceiling"] == ["lme-bench-*"]

    # 3. Grant dynamic namespace
    rc = main(
        [
            "auth",
            "grant",
            "--actor",
            "brian@ibhacked.us",
            "--principal-id",
            "lme-runner",
            "--namespace",
            "lme-bench-*",
            "--permissions",
            "read,write,delete",
            "--ttl-days",
            "1",
            "--db",
            str(db),
        ]
    )
    assert rc == 0
    grant_out = json.loads(capsys.readouterr().out)
    assert grant_out["namespace_pattern"] == "lme-bench-*"
    assert set(grant_out["permissions"]) == {"read", "write", "delete"}

    # 4. Inspect (never contains raw token)
    rc = main(
        [
            "auth",
            "inspect",
            "--actor",
            "brian@ibhacked.us",
            "--principal-id",
            "lme-runner",
            "--db",
            str(db),
        ]
    )
    assert rc == 0
    inspect_raw = capsys.readouterr().out
    assert mint_out["token"] not in inspect_raw
    inspect_out = json.loads(inspect_raw)
    assert inspect_out["principal_id"] == "lme-runner"
    assert len(inspect_out["credentials"]) == 1
    assert len(inspect_out["dynamic_grants"]) == 1

    # 5. Revoke --cascade
    rc = main(
        [
            "auth",
            "revoke",
            "--actor",
            "brian@ibhacked.us",
            "--principal-id",
            "lme-runner",
            "--cascade",
            "--reason",
            "benchmark finished",
            "--db",
            str(db),
        ]
    )
    assert rc == 0
    rev_out = json.loads(capsys.readouterr().out)
    assert "lme-runner" in rev_out["revoked_principals"]
    assert rev_out["revoked_credentials_count"] == 1
    assert rev_out["revoked_grants_count"] == 1
