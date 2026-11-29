-- Archivist forward migration 002: Zero-Trust Multi-Agent Auth & Namespace Grants (PostgreSQL)
-- INIT-028/SPEC-002 (ADR-015)
-- Idempotent DDL: safe to run on fresh and upgraded databases.

CREATE TABLE IF NOT EXISTS auth_principals (
    id                  TEXT PRIMARY KEY,
    display_name        TEXT NOT NULL,
    principal_type      TEXT NOT NULL DEFAULT 'agent',
    role                TEXT NOT NULL DEFAULT 'worker_agent',
    parent_principal_id TEXT REFERENCES auth_principals (id),
    tenant_id           TEXT NOT NULL DEFAULT 'default',
    default_namespace   TEXT NOT NULL DEFAULT '',
    status              TEXT NOT NULL DEFAULT 'active',
    metadata_json       TEXT NOT NULL DEFAULT '{}',
    created_at          TEXT NOT NULL,
    revoked_at          TEXT,
    revoke_reason       TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_auth_principals_parent
    ON auth_principals (parent_principal_id);

CREATE INDEX IF NOT EXISTS idx_auth_principals_status_role
    ON auth_principals (status, role);

CREATE TABLE IF NOT EXISTS auth_credentials (
    id                     TEXT PRIMARY KEY,
    principal_id           TEXT NOT NULL REFERENCES auth_principals (id) ON DELETE CASCADE,
    key_prefix             TEXT NOT NULL UNIQUE,
    token_hash             TEXT NOT NULL,
    token_kind             TEXT NOT NULL DEFAULT 'agent',
    scopes_json            TEXT NOT NULL DEFAULT '[]',
    namespace_ceiling_json TEXT NOT NULL DEFAULT '[]',
    allow_external         INTEGER NOT NULL DEFAULT 0,
    expires_at             TEXT,
    idle_timeout_s         INTEGER,
    last_used_at           TEXT,
    grace_until            TEXT,
    rotated_from_id        TEXT REFERENCES auth_credentials (id),
    created_by             TEXT NOT NULL DEFAULT '',
    created_at             TEXT NOT NULL,
    revoked_at             TEXT,
    revoke_reason          TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_auth_credentials_principal
    ON auth_credentials (principal_id, revoked_at);

CREATE INDEX IF NOT EXISTS idx_auth_credentials_prefix
    ON auth_credentials (key_prefix);

CREATE TABLE IF NOT EXISTS auth_enrollment_tokens (
    id                     TEXT PRIMARY KEY,
    target_principal_id    TEXT NOT NULL REFERENCES auth_principals (id) ON DELETE CASCADE,
    token_hash             TEXT NOT NULL UNIQUE,
    issued_by              TEXT NOT NULL,
    scopes_json            TEXT NOT NULL DEFAULT '[]',
    namespace_ceiling_json TEXT NOT NULL DEFAULT '[]',
    allow_external         INTEGER NOT NULL DEFAULT 0,
    credential_ttl_s       INTEGER,
    idle_timeout_s         INTEGER,
    max_uses               INTEGER NOT NULL DEFAULT 1,
    uses_count             INTEGER NOT NULL DEFAULT 0,
    expires_at             TEXT NOT NULL,
    created_at             TEXT NOT NULL,
    consumed_at            TEXT,
    revoked_at             TEXT
);

CREATE INDEX IF NOT EXISTS idx_auth_enroll_issued_by
    ON auth_enrollment_tokens (issued_by, created_at);

CREATE INDEX IF NOT EXISTS idx_auth_enroll_target
    ON auth_enrollment_tokens (target_principal_id);

CREATE TABLE IF NOT EXISTS namespace_grants (
    id                TEXT PRIMARY KEY,
    principal_id      TEXT NOT NULL REFERENCES auth_principals (id) ON DELETE CASCADE,
    namespace_pattern TEXT NOT NULL,
    permissions_json  TEXT NOT NULL DEFAULT '["read"]',
    delegatable       INTEGER NOT NULL DEFAULT 0,
    granted_by        TEXT NOT NULL,
    delegation_depth  INTEGER NOT NULL DEFAULT 0,
    reason            TEXT NOT NULL DEFAULT '',
    expires_at        TEXT,
    created_at        TEXT NOT NULL,
    revoked_at        TEXT,
    revoked_by        TEXT
);

CREATE INDEX IF NOT EXISTS idx_ns_grants_principal_active
    ON namespace_grants (principal_id, revoked_at);

CREATE INDEX IF NOT EXISTS idx_ns_grants_granted_by
    ON namespace_grants (granted_by, created_at);

CREATE INDEX IF NOT EXISTS idx_ns_grants_namespace
    ON namespace_grants (namespace_pattern);

CREATE TABLE IF NOT EXISTS auth_audit_log (
    id                  TEXT PRIMARY KEY,
    request_id          TEXT NOT NULL DEFAULT '',
    actor_principal_id  TEXT NOT NULL DEFAULT '',
    credential_id       TEXT NOT NULL DEFAULT '',
    action              TEXT NOT NULL,
    target_principal_id TEXT NOT NULL DEFAULT '',
    namespace           TEXT NOT NULL DEFAULT '',
    outcome             TEXT NOT NULL,
    detail_json         TEXT NOT NULL DEFAULT '{}',
    created_at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_auth_audit_actor_time
    ON auth_audit_log (actor_principal_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_auth_audit_action_time
    ON auth_audit_log (action, created_at DESC);
