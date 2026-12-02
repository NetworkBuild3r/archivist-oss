"""v2.5.0 -> v3 forward migration integration tests (INIT-026/SPEC-013).

Verifies that ``apply_sqlite_migrations`` cleanly upgrades a legacy v2.5.0
SQLite database with:
- Zero data loss across legacy ``entities``, ``facts``, and ``relationships``.
- Legacy ``namespace = 'global'`` rows migrated to ``'user:global'``.
- Legacy table-level ``UNIQUE(source_entity_id, target_entity_id, relation_type)``
  rebuilt into partial unique index ``WHERE expired_at IS NULL``.
- ``PRAGMA foreign_key_check`` returning 0 violations.
- Full idempotency on repeated migration invocations.
"""

from __future__ import annotations

import sqlite3

import pytest

from archivist.storage.migrations import apply_sqlite_migrations

pytestmark = [pytest.mark.integration, pytest.mark.storage]


def _create_v25_fixture_db(db_path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL COLLATE NOCASE,
            entity_type TEXT NOT NULL DEFAULT 'unknown',
            first_seen TEXT NOT NULL,
            last_seen TEXT NOT NULL,
            mention_count INTEGER NOT NULL DEFAULT 1,
            metadata TEXT DEFAULT '{}',
            retention_class TEXT NOT NULL DEFAULT 'standard',
            aliases TEXT NOT NULL DEFAULT '[]',
            namespace TEXT NOT NULL DEFAULT 'global',
            actor_id TEXT NOT NULL DEFAULT '',
            actor_type TEXT NOT NULL DEFAULT '',
            UNIQUE(name, namespace)
        );
        CREATE TABLE relationships (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_entity_id INTEGER NOT NULL REFERENCES entities(id),
            target_entity_id INTEGER NOT NULL REFERENCES entities(id),
            relation_type TEXT NOT NULL,
            evidence TEXT NOT NULL,
            agent_id TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            confidence REAL NOT NULL DEFAULT 1.0,
            provenance TEXT NOT NULL DEFAULT 'unknown',
            namespace TEXT NOT NULL DEFAULT 'global',
            UNIQUE(source_entity_id, target_entity_id, relation_type)
        );
        CREATE TABLE facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id INTEGER REFERENCES entities(id),
            fact_text TEXT NOT NULL,
            source_file TEXT,
            agent_id TEXT,
            created_at TEXT NOT NULL,
            superseded_by INTEGER REFERENCES facts(id),
            is_active INTEGER NOT NULL DEFAULT 1,
            retention_class TEXT NOT NULL DEFAULT 'standard',
            valid_from TEXT NOT NULL DEFAULT '',
            valid_until TEXT NOT NULL DEFAULT '',
            memory_id TEXT NOT NULL DEFAULT '',
            namespace TEXT NOT NULL DEFAULT 'global',
            confidence REAL NOT NULL DEFAULT 1.0,
            provenance TEXT NOT NULL DEFAULT 'unknown',
            actor_id TEXT NOT NULL DEFAULT ''
        );
        """
    )
    conn.execute(
        "INSERT INTO entities (name, entity_type, first_seen, last_seen, namespace) "
        "VALUES ('Gateway', 'service', '2025-01-01', '2025-01-01', 'global')"
    )
    conn.execute(
        "INSERT INTO entities (name, entity_type, first_seen, last_seen, namespace) "
        "VALUES ('Postgres', 'database', '2025-01-01', '2025-01-01', 'project:core')"
    )
    conn.execute(
        "INSERT INTO facts (entity_id, fact_text, created_at, valid_from, namespace) "
        "VALUES (1, 'Gateway listens on 8443', '2025-01-01T00:00:00Z', '2025-01-01', 'global')"
    )
    conn.execute(
        "INSERT INTO relationships (source_entity_id, target_entity_id, relation_type, "
        "evidence, created_at, updated_at, namespace) "
        "VALUES (1, 2, 'USES', 'legacy link', '2025-01-01T00:00:00Z', '2025-01-01T00:00:00Z', 'global')"
    )
    conn.commit()
    return conn


def test_v25_forward_migration_zero_data_loss_and_idempotent(tmp_path):
    db_path = tmp_path / "legacy_v25.db"
    conn = _create_v25_fixture_db(db_path)
    try:
        applied_first = apply_sqlite_migrations(conn)
        assert "001_v3_bitemporal" in applied_first

        # Re-running is strictly idempotent.
        applied_second = apply_sqlite_migrations(conn)
        assert applied_second == []

        # Zero FK issues.
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []

        # Zero data loss + legacy 'global' mapped into v3 scope_id='user:global'.
        ent_rows = conn.execute("SELECT name, scope_id FROM entities ORDER BY id").fetchall()
        assert [(r["name"], r["scope_id"]) for r in ent_rows] == [
            ("Gateway", "user:global"),
            ("Postgres", "project:core"),
        ]

        fact_row = conn.execute(
            "SELECT fact_text, scope_id, valid_at, trust_tier FROM facts WHERE id = 1"
        ).fetchone()
        assert fact_row["fact_text"] == "Gateway listens on 8443"
        assert fact_row["scope_id"] == "user:global"
        assert fact_row["valid_at"] == "2025-01-01"
        assert fact_row["trust_tier"] == "T1_AGENT"

        # Partial unique index allows expiring the old relationship and inserting a
        # new active one with identical (source_entity_id, target_entity_id, relation_type).
        conn.execute("UPDATE relationships SET expired_at = '2025-06-01T00:00:00Z' WHERE id = 1")
        conn.execute(
            "INSERT INTO relationships (source_entity_id, target_entity_id, relation_type, "
            "evidence, created_at, updated_at, namespace, supersedes_id) "
            "VALUES (1, 2, 'USES', 'v3 link', '2025-06-01T00:00:00Z', '2025-06-01T00:00:00Z', "
            "'user:global', 1)"
        )
        conn.commit()
        rel_count = conn.execute("SELECT COUNT(*) FROM relationships").fetchone()[0]
        assert rel_count == 2

        # v3 tables & schema_migrations exist and are usable.
        mig_rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
        assert [r["version"] for r in mig_rows] == [
            "001_v3_bitemporal",
            "002_zero_trust_auth",
            "003_speculative_branches",
        ]
    finally:
        conn.close()
