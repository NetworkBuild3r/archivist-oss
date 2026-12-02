"""Versioned forward SQL migrations for SQLite and PostgreSQL (INIT-026/SPEC-013).

Migrations live as explicit dialect-native ``.sql`` files under
``archivist.storage.migrations.{sqlite,postgres}`` and are tracked in
``schema_migrations (version, applied_at, checksum)``. Zero runtime SQL
rewriting is performed.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import logging
import re
import sqlite3
from datetime import UTC, datetime
from typing import Any, Literal

logger = logging.getLogger("archivist.migrations")

Dialect = Literal["sqlite", "postgres"]

_MIGRATION_VERSIONS: tuple[str, ...] = (
    "001_v3_bitemporal",
    "002_zero_trust_auth",
    "003_speculative_branches",
)


def list_migration_versions() -> tuple[str, ...]:
    """Return ordered tuple of forward migration version identifiers."""
    return _MIGRATION_VERSIONS


def load_migration_sql(dialect: Dialect, version: str) -> str:
    """Load the native SQL text for *(dialect, version)* via ``importlib.resources``."""
    if dialect not in ("sqlite", "postgres"):
        raise ValueError(f"Unsupported migration dialect: {dialect!r}")
    pkg = f"archivist.storage.migrations.{dialect}"
    filename = f"{version}.sql"
    resource = importlib.resources.files(pkg).joinpath(filename)
    return resource.read_text(encoding="utf-8")


def migration_checksum(sql: str) -> str:
    """Return deterministic SHA-256 hex digest of migration SQL."""
    return hashlib.sha256(sql.encode("utf-8")).hexdigest()


def _sqlite_table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def _sqlite_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _upgrade_legacy_sqlite_tables(conn: sqlite3.Connection) -> None:
    """Idempotently add bi-temporal & tenant/scope columns to legacy v2.5.0 SQLite tables."""
    if _sqlite_table_exists(conn, "entities"):
        cols = _sqlite_columns(conn, "entities")
        for col, typedef in (
            ("tenant_id", "TEXT NOT NULL DEFAULT 'local'"),
            ("scope_id", "TEXT NOT NULL DEFAULT 'user:global'"),
        ):
            if col not in cols:
                conn.execute(f"ALTER TABLE entities ADD COLUMN {col} {typedef}")
        if "namespace" in cols:
            conn.execute(
                "UPDATE entities SET scope_id = CASE "
                "WHEN namespace IN ('', 'global') THEN 'user:global' "
                "ELSE namespace END "
                "WHERE scope_id = 'user:global' AND namespace NOT IN ('', 'global')"
            )

    if _sqlite_table_exists(conn, "facts"):
        cols = _sqlite_columns(conn, "facts")
        for col, typedef in (
            ("valid_at", "TEXT"),
            ("invalid_at", "TEXT"),
            ("expired_at", "TEXT"),
            ("supersedes_id", "INTEGER"),
            ("trust_tier", "TEXT NOT NULL DEFAULT 'T1_AGENT'"),
            ("tenant_id", "TEXT NOT NULL DEFAULT 'local'"),
            ("scope_id", "TEXT NOT NULL DEFAULT 'user:global'"),
        ):
            if col not in cols:
                conn.execute(f"ALTER TABLE facts ADD COLUMN {col} {typedef}")
        if "valid_from" in cols:
            conn.execute(
                "UPDATE facts SET valid_at = valid_from "
                "WHERE (valid_at IS NULL OR valid_at = '') AND valid_from <> ''"
            )
        if "valid_until" in cols:
            conn.execute(
                "UPDATE facts SET invalid_at = valid_until "
                "WHERE (invalid_at IS NULL OR invalid_at = '') AND valid_until <> ''"
            )
        if "namespace" in cols:
            conn.execute(
                "UPDATE facts SET scope_id = CASE "
                "WHEN namespace IN ('', 'global') THEN 'user:global' "
                "ELSE namespace END "
                "WHERE scope_id = 'user:global' AND namespace NOT IN ('', 'global')"
            )

    if _sqlite_table_exists(conn, "relationships"):
        cols = _sqlite_columns(conn, "relationships")
        for col, typedef in (
            ("valid_at", "TEXT"),
            ("invalid_at", "TEXT"),
            ("expired_at", "TEXT"),
            ("supersedes_id", "INTEGER"),
            ("trust_tier", "TEXT NOT NULL DEFAULT 'T1_AGENT'"),
            ("tenant_id", "TEXT NOT NULL DEFAULT 'local'"),
            ("scope_id", "TEXT NOT NULL DEFAULT 'user:global'"),
            ("evidence", "TEXT NOT NULL DEFAULT ''"),
            ("agent_id", "TEXT"),
            ("updated_at", "TEXT NOT NULL DEFAULT ''"),
            ("confidence", "REAL NOT NULL DEFAULT 1.0"),
            ("provenance", "TEXT NOT NULL DEFAULT 'unknown'"),
            ("namespace", "TEXT NOT NULL DEFAULT ''"),
        ):
            if col not in cols:
                conn.execute(f"ALTER TABLE relationships ADD COLUMN {col} {typedef}")

        # Replace table-level UNIQUE(source_entity_id, target_entity_id, relation_type)
        # with a partial unique index WHERE expired_at IS NULL so historical superseded
        # edges remain queryable with as_of.
        create_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='relationships'"
        ).fetchone()
        create_sql = str(create_row[0]) if create_row and create_row[0] else ""
        if re.search(
            r"UNIQUE\s*\(\s*source_entity_id\s*,\s*target_entity_id\s*,\s*relation_type\s*\)",
            create_sql,
            re.IGNORECASE,
        ):
            conn.commit()
            conn.execute("PRAGMA foreign_keys=OFF")
            try:
                conn.execute("DROP TABLE IF EXISTS relationships_v3_migr")
                conn.execute(
                    """
                    CREATE TABLE relationships_v3_migr (
                        id               INTEGER PRIMARY KEY AUTOINCREMENT,
                        source_entity_id INTEGER NOT NULL REFERENCES entities(id),
                        target_entity_id INTEGER NOT NULL REFERENCES entities(id),
                        relation_type    TEXT NOT NULL,
                        evidence         TEXT NOT NULL DEFAULT '',
                        agent_id         TEXT,
                        created_at       TEXT NOT NULL,
                        updated_at       TEXT NOT NULL DEFAULT '',
                        confidence       REAL NOT NULL DEFAULT 1.0,
                        provenance       TEXT NOT NULL DEFAULT 'unknown',
                        namespace        TEXT NOT NULL DEFAULT '',
                        tenant_id        TEXT NOT NULL DEFAULT 'local',
                        scope_id         TEXT NOT NULL DEFAULT 'user:global',
                        valid_at         TEXT,
                        invalid_at       TEXT,
                        expired_at       TEXT,
                        supersedes_id    INTEGER,
                        trust_tier       TEXT NOT NULL DEFAULT 'T1_AGENT'
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO relationships_v3_migr (
                        id, source_entity_id, target_entity_id, relation_type,
                        evidence, agent_id, created_at, updated_at, confidence,
                        provenance, namespace, tenant_id, scope_id,
                        valid_at, invalid_at, expired_at, supersedes_id, trust_tier
                    )
                    SELECT
                        id, source_entity_id, target_entity_id, relation_type,
                        COALESCE(evidence, ''), agent_id, created_at, COALESCE(updated_at, created_at),
                        COALESCE(confidence, 1.0), COALESCE(provenance, 'unknown'),
                        COALESCE(namespace, ''), COALESCE(tenant_id, 'local'),
                        CASE
                            WHEN COALESCE(scope_id, '') NOT IN ('', 'user:global') THEN scope_id
                            WHEN COALESCE(namespace, '') NOT IN ('', 'global') THEN namespace
                            ELSE 'user:global'
                        END,
                        valid_at, invalid_at, expired_at, supersedes_id,
                        COALESCE(trust_tier, 'T1_AGENT')
                    FROM relationships
                    """
                )
                conn.execute("DROP TABLE relationships")
                conn.execute("ALTER TABLE relationships_v3_migr RENAME TO relationships")
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_rel_source ON relationships(source_entity_id)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_rel_target ON relationships(target_entity_id)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_relationships_namespace "
                    "ON relationships(namespace)"
                )
                conn.commit()
            finally:
                conn.execute("PRAGMA foreign_keys=ON")

        if "source_entity_id" in _sqlite_columns(conn, "relationships"):
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_relationships_active_unique "
                "ON relationships (source_entity_id, target_entity_id, relation_type) "
                "WHERE expired_at IS NULL"
            )
            conn.commit()

    for table_name, idx_sql in (
        (
            "v3_chunks",
            "CREATE INDEX IF NOT EXISTS idx_v3_chunks_branch_overlay "
            "ON v3_chunks (tenant_id, scope_id, branch_id, branch_epoch)",
        ),
        (
            "memory_chunks",
            "CREATE INDEX IF NOT EXISTS idx_memory_chunks_branch_overlay "
            "ON memory_chunks (scope_id, branch_id, branch_epoch)",
        ),
    ):
        if _sqlite_table_exists(conn, table_name):
            cols = _sqlite_columns(conn, table_name)
            for col, typedef in (
                ("branch_id", "TEXT NOT NULL DEFAULT 'main'"),
                ("lamport_seq", "INTEGER NOT NULL DEFAULT 0"),
                ("branch_epoch", "INTEGER NOT NULL DEFAULT 0"),
                ("tombstone_for_id", "TEXT"),
                ("supersedes_id", "TEXT"),
            ):
                if col not in cols:
                    conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col} {typedef}")
            conn.execute(idx_sql)
            conn.commit()


def apply_sqlite_migrations(conn: sqlite3.Connection) -> list[str]:
    """Apply all pending SQLite forward migrations idempotently.

    Returns the list of migration version names newly applied in this call.
    Verifies ``PRAGMA foreign_key_check`` is clean after upgrading legacy tables.
    """
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version    TEXT PRIMARY KEY,
            applied_at TEXT NOT NULL,
            checksum   TEXT NOT NULL
        )
        """
    )
    conn.commit()

    applied_rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
    already_applied = {str(r[0]) for r in applied_rows}
    newly_applied: list[str] = []

    for version in _MIGRATION_VERSIONS:
        if version in already_applied:
            continue
        sql = load_migration_sql("sqlite", version)
        digest = migration_checksum(sql)
        conn.executescript(sql)
        _upgrade_legacy_sqlite_tables(conn)
        fk_issues = conn.execute("PRAGMA foreign_key_check").fetchall()
        if fk_issues:
            raise RuntimeError(
                f"SQLite migration {version} left {len(fk_issues)} foreign_key_check violation(s)"
            )
        now_iso = datetime.now(UTC).isoformat()
        conn.execute(
            "INSERT INTO schema_migrations (version, applied_at, checksum) "
            "VALUES (?, ?, ?) "
            "ON CONFLICT (version) DO NOTHING",
            (version, now_iso, digest),
        )
        conn.commit()
        newly_applied.append(version)
        logger.info("Applied SQLite migration %s", version)

    return newly_applied


async def apply_postgres_migrations(conn: Any) -> list[str]:
    """Apply all pending PostgreSQL forward migrations idempotently on a raw asyncpg connection.

    Uses native ``$1, $2, $3`` parameter placeholders — zero SQL rewriting.
    """
    await conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version    TEXT PRIMARY KEY,
            applied_at TEXT NOT NULL,
            checksum   TEXT NOT NULL
        )
        """
    )
    rows = await conn.fetch("SELECT version FROM schema_migrations")
    already_applied = {str(r["version"]) for r in rows}
    newly_applied: list[str] = []

    for version in _MIGRATION_VERSIONS:
        if version in already_applied:
            continue
        sql = load_migration_sql("postgres", version)
        digest = migration_checksum(sql)
        await conn.execute(sql)
        now_iso = datetime.now(UTC).isoformat()
        await conn.execute(
            "INSERT INTO schema_migrations (version, applied_at, checksum) "
            "VALUES ($1, $2, $3) "
            "ON CONFLICT (version) DO NOTHING",
            version,
            now_iso,
            digest,
        )
        newly_applied.append(version)
        logger.info("Applied PostgreSQL migration %s", version)

    return newly_applied
