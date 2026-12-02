-- Archivist forward migration 003: Zero-Copy Speculative Memory Branches (PostgreSQL)
-- INIT-040/SPEC-001 (BRAIN-010)
-- Idempotent DDL: safe to run on fresh and upgraded databases.

CREATE TABLE IF NOT EXISTS memory_branches (
    branch_id           TEXT PRIMARY KEY,
    scope_id            TEXT NOT NULL DEFAULT 'user:global',
    parent_branch       TEXT NOT NULL DEFAULT 'main',
    base_epoch          INTEGER NOT NULL DEFAULT 0,
    owner_agent_id      TEXT NOT NULL DEFAULT 'local',
    status              TEXT NOT NULL DEFAULT 'active',
    verification_status TEXT NOT NULL DEFAULT 'unverified',
    metadata_json       TEXT NOT NULL DEFAULT '{}',
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_branches_scope_status
    ON memory_branches (scope_id, status);

CREATE TABLE IF NOT EXISTS memory_branch_epochs (
    scope_id   TEXT NOT NULL,
    branch_id  TEXT NOT NULL DEFAULT 'main',
    epoch      INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (scope_id, branch_id)
);

ALTER TABLE v3_chunks ADD COLUMN IF NOT EXISTS branch_id TEXT NOT NULL DEFAULT 'main';
ALTER TABLE v3_chunks ADD COLUMN IF NOT EXISTS lamport_seq INTEGER NOT NULL DEFAULT 0;
ALTER TABLE v3_chunks ADD COLUMN IF NOT EXISTS branch_epoch INTEGER NOT NULL DEFAULT 0;
ALTER TABLE v3_chunks ADD COLUMN IF NOT EXISTS tombstone_for_id TEXT;

CREATE INDEX IF NOT EXISTS idx_v3_chunks_branch_overlay
    ON v3_chunks (tenant_id, scope_id, branch_id, branch_epoch);
