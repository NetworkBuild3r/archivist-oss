-- Archivist v3.0 forward migration 001: Bi-Temporal Repository Schema (SQLite)
-- INIT-026 / SPEC-013 & SPEC-014
-- Idempotent DDL: safe to run on fresh databases and upgraded v2.5.0 databases.

CREATE TABLE IF NOT EXISTS schema_migrations (
    version    TEXT PRIMARY KEY,
    applied_at TEXT NOT NULL,
    checksum   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS v3_chunks (
    id                      TEXT PRIMARY KEY,
    tenant_id               TEXT NOT NULL CHECK (tenant_id <> ''),
    scope_id                TEXT NOT NULL CHECK (scope_id <> '' AND lower(scope_id) <> 'global'),
    content                 TEXT NOT NULL,
    l0                      TEXT NOT NULL DEFAULT '',
    l1                      TEXT NOT NULL DEFAULT '',
    kind                    TEXT NOT NULL DEFAULT 'fact',
    tags_json               TEXT NOT NULL DEFAULT '[]',
    trust_tier              TEXT NOT NULL DEFAULT 'T1_AGENT',
    actor_id                TEXT NOT NULL DEFAULT 'local',
    source_client           TEXT NOT NULL DEFAULT 'unknown',
    event_time              TEXT NOT NULL,
    valid_from              TEXT NOT NULL,
    valid_to                TEXT,
    ingested_at             TEXT NOT NULL,
    superseded_at           TEXT,
    supersedes_id           TEXT NOT NULL DEFAULT '',
    suppressed              INTEGER NOT NULL DEFAULT 0,
    suppress_reason         TEXT NOT NULL DEFAULT '',
    quarantine_reasons_json TEXT NOT NULL DEFAULT '[]',
    content_hash            TEXT NOT NULL,
    token_count             INTEGER NOT NULL DEFAULT 0,
    updated_at              TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_v3_chunks_tenant_scope_active
    ON v3_chunks (tenant_id, scope_id, suppressed, trust_tier, ingested_at DESC);

CREATE INDEX IF NOT EXISTS idx_v3_chunks_hash
    ON v3_chunks (tenant_id, scope_id, content_hash);

CREATE INDEX IF NOT EXISTS idx_v3_chunks_bitemporal
    ON v3_chunks (tenant_id, scope_id, valid_from, valid_to, superseded_at);

CREATE VIRTUAL TABLE IF NOT EXISTS v3_chunks_fts USING fts5(
    chunk_id UNINDEXED,
    tenant_id UNINDEXED,
    scope_id UNINDEXED,
    content,
    l0,
    tags,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS v3_needles (
    token       TEXT NOT NULL,
    chunk_id    TEXT NOT NULL REFERENCES v3_chunks (id) ON DELETE CASCADE,
    tenant_id   TEXT NOT NULL CHECK (tenant_id <> ''),
    scope_id    TEXT NOT NULL CHECK (scope_id <> '' AND lower(scope_id) <> 'global'),
    needle_type TEXT NOT NULL DEFAULT 'token',
    chunk_text  TEXT NOT NULL DEFAULT '',
    ingested_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, scope_id, token, chunk_id)
);

CREATE INDEX IF NOT EXISTS idx_v3_needles_lookup
    ON v3_needles (tenant_id, scope_id, token);

CREATE INDEX IF NOT EXISTS idx_v3_needles_chunk
    ON v3_needles (chunk_id);

CREATE TABLE IF NOT EXISTS v3_entities (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL CHECK (tenant_id <> ''),
    scope_id      TEXT NOT NULL CHECK (scope_id <> '' AND lower(scope_id) <> 'global'),
    name          TEXT NOT NULL COLLATE NOCASE,
    entity_type   TEXT NOT NULL DEFAULT 'concept',
    mention_count INTEGER NOT NULL DEFAULT 1,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    first_seen    TEXT NOT NULL,
    last_seen     TEXT NOT NULL,
    UNIQUE (tenant_id, scope_id, name)
);

CREATE INDEX IF NOT EXISTS idx_v3_entities_scope_name
    ON v3_entities (tenant_id, scope_id, name COLLATE NOCASE);

CREATE TABLE IF NOT EXISTS v3_facts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id       TEXT NOT NULL CHECK (tenant_id <> ''),
    scope_id        TEXT NOT NULL CHECK (scope_id <> '' AND lower(scope_id) <> 'global'),
    entity_id       INTEGER NOT NULL REFERENCES v3_entities (id) ON DELETE CASCADE,
    subject         TEXT NOT NULL DEFAULT '',
    predicate       TEXT NOT NULL DEFAULT '',
    object          TEXT NOT NULL DEFAULT '',
    fact_text       TEXT NOT NULL,
    source_chunk_id TEXT NOT NULL DEFAULT '',
    trust_tier      TEXT NOT NULL DEFAULT 'T1_AGENT',
    confidence      REAL NOT NULL DEFAULT 1.0,
    valid_at        TEXT,
    invalid_at      TEXT,
    created_at      TEXT NOT NULL,
    expired_at      TEXT,
    supersedes_id   INTEGER REFERENCES v3_facts (id),
    suppressed      INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_v3_facts_scope_entity
    ON v3_facts (tenant_id, scope_id, entity_id, expired_at, suppressed);

CREATE INDEX IF NOT EXISTS idx_v3_facts_bitemporal
    ON v3_facts (tenant_id, scope_id, valid_at, invalid_at, created_at, expired_at);

CREATE INDEX IF NOT EXISTS idx_v3_facts_source_chunk
    ON v3_facts (source_chunk_id);

CREATE TABLE IF NOT EXISTS v3_relationships (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id        TEXT NOT NULL CHECK (tenant_id <> ''),
    scope_id         TEXT NOT NULL CHECK (scope_id <> '' AND lower(scope_id) <> 'global'),
    source_entity_id INTEGER NOT NULL REFERENCES v3_entities (id) ON DELETE CASCADE,
    target_entity_id INTEGER NOT NULL REFERENCES v3_entities (id) ON DELETE CASCADE,
    relation_type    TEXT NOT NULL,
    evidence         TEXT NOT NULL DEFAULT '',
    source_chunk_id  TEXT NOT NULL DEFAULT '',
    trust_tier       TEXT NOT NULL DEFAULT 'T1_AGENT',
    confidence       REAL NOT NULL DEFAULT 1.0,
    valid_at         TEXT,
    invalid_at       TEXT,
    created_at       TEXT NOT NULL,
    expired_at       TEXT,
    supersedes_id    INTEGER REFERENCES v3_relationships (id),
    suppressed       INTEGER NOT NULL DEFAULT 0
);

-- Partial unique index: only one active (unexpired, unsuppressed) edge per (tenant, scope, src, dst, type),
-- allowing superseded/suppressed historical edges to remain queryable without blocking new edges.
CREATE UNIQUE INDEX IF NOT EXISTS idx_v3_rel_active_unique
    ON v3_relationships (tenant_id, scope_id, source_entity_id, target_entity_id, relation_type)
    WHERE expired_at IS NULL AND suppressed = 0;

CREATE INDEX IF NOT EXISTS idx_v3_rel_source
    ON v3_relationships (tenant_id, scope_id, source_entity_id, expired_at);

CREATE INDEX IF NOT EXISTS idx_v3_rel_target
    ON v3_relationships (tenant_id, scope_id, target_entity_id, expired_at);

CREATE TABLE IF NOT EXISTS v3_audit_events (
    id           TEXT PRIMARY KEY,
    tenant_id    TEXT NOT NULL CHECK (tenant_id <> ''),
    scope_id     TEXT NOT NULL CHECK (scope_id <> '' AND lower(scope_id) <> 'global'),
    actor_id     TEXT NOT NULL,
    action       TEXT NOT NULL,
    target_id    TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    prev_hash    TEXT NOT NULL DEFAULT '',
    entry_hash   TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_v3_audit_scope_time
    ON v3_audit_events (tenant_id, scope_id, created_at DESC);

CREATE TABLE IF NOT EXISTS v3_consolidation_queue (
    id           TEXT PRIMARY KEY,
    tenant_id    TEXT NOT NULL CHECK (tenant_id <> ''),
    scope_id     TEXT NOT NULL CHECK (scope_id <> '' AND lower(scope_id) <> 'global'),
    session_id   TEXT NOT NULL,
    chunk_id     TEXT NOT NULL REFERENCES v3_chunks (id) ON DELETE CASCADE,
    status       TEXT NOT NULL DEFAULT 'pending',
    claimed_by   TEXT NOT NULL DEFAULT '',
    claimed_at   TEXT,
    completed_at TEXT,
    retry_count  INTEGER NOT NULL DEFAULT 0,
    error        TEXT NOT NULL DEFAULT '',
    created_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_v3_cons_queue_pending
    ON v3_consolidation_queue (tenant_id, scope_id, session_id, status, created_at);

CREATE INDEX IF NOT EXISTS idx_v3_cons_queue_claimed
    ON v3_consolidation_queue (status, claimed_at);

CREATE TABLE IF NOT EXISTS v3_consolidation_usage (
    day_utc     TEXT NOT NULL,
    tenant_id   TEXT NOT NULL CHECK (tenant_id <> ''),
    scope_id    TEXT NOT NULL CHECK (scope_id <> '' AND lower(scope_id) <> 'global'),
    session_id  TEXT NOT NULL,
    tokens_used INTEGER NOT NULL DEFAULT 0,
    calls_used  INTEGER NOT NULL DEFAULT 0,
    updated_at  TEXT NOT NULL,
    PRIMARY KEY (day_utc, tenant_id, scope_id, session_id)
);
