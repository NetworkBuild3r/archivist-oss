# ADR-015: Zero-Trust Multi-Agent Authentication, Credential Lifecycle & Dynamic Namespace Delegation

<!-- INIT-028/SPEC-001 -->

**Status:** Accepted
**Date:** 2026-11-29
**Deciders:** Archivist maintainers
**Source:** `BRAIN-008` (`sdd/brainstorms/BRAIN-008-zero-trust-multi-agent-auth/decision-document.md`)
→ `INIT-028` (`sdd/initiatives/INIT-028-zero-trust-multi-agent-auth/INIT-028-zero-trust-multi-agent-auth-initiative.md`).

---

## Context

Archivist's prior HTTP security posture (`origin/main` @ `f661947`) was perimeter-only:

1. `ArchivistAuthMiddleware` (`src/archivist/app/main.py`) validated only a single shared static `ARCHIVIST_API_KEY` (plus an optional `ARCHIVIST_ADMIN_API_KEY` for `/admin/*`) and did not bind a verified principal into `RequestContext`.
2. MCP tool handlers (`src/archivist/app/handlers/_common.py:resolve_caller`) trusted self-asserted `agent_id` / `caller_agent_id` JSON tool arguments, allowing any caller holding the shared key to impersonate any agent to `src/archivist/core/rbac.py`.
3. `src/archivist/core/rbac.py` loaded static `namespaces.yaml` only, fell back to permissive mode when unset, and leaked all known namespace names in `_similar_namespaces()` denial hints.
4. External Google-SSO OAuth 2.1 gateways (e.g. `apps/archivist-oauth.yaml`) stripped user identity and injected the shared `ARCHIVIST_API_KEY` upstream — simultaneously breaking headless fleet agents/benchmarks (`401`) and flattening human (`T0_HUMAN`) and agent (`T1_AGENT`) provenance.

Meanwhile, Archivist v3 already ships immutable `RequestContext` (`src/archivist/security/trust_tiers.py`) and task-local contextvars (`src/archivist/app/handlers/scope_resolver.py`) for local Unix-socket UIDs, plus dual SQLite/PostgreSQL storage.

---

## Decision

Adopt **Archivist-Native Zero-Trust Identity & Scoped Agent Keys + Hybrid OAuth Gateway** (`BRAIN-008` Option A — Hardened). Archivist itself is the cryptographic identity and authorization policy enforcement point (PEP), with zero net-new cluster infrastructure services.

### 1. Credential Format & Lifecycle

| Prefix | Kind | Entropy | Storage | Default Lifetime |
|--------|------|---------|---------|------------------|
| `arch_ag_<8hex>_<43b64url>` | Agent / service bearer credential | 256-bit CSPRNG | `key_prefix` + `sha256(token)` only | 90d max TTL, 30d idle timeout (configurable) |
| `arch_en_<8hex>_<43b64url>` | Single-use enrollment invite | 256-bit CSPRNG | `sha256(token)` only | 10 min TTL, `max_uses=1`, atomic SQL consume |
| `arch_ad_<8hex>_<43b64url>` | Owner / admin bearer credential | 256-bit CSPRNG | `key_prefix` + `sha256(token)` only | 90d max TTL, 30d idle timeout |

- **Zero plaintext persistence:** Raw tokens are returned **once** at creation/exchange/rotation and never stored or logged. Prefix-aware redaction strips `arch_(ag|en|ad)_[A-Za-z0-9_-]+` from logs and error payloads.
- **Constant-time verification:** Lookup by `key_prefix`, verify with `hmac.compare_digest(sha256(raw), stored_hash)`.
- **Safe long-lasting connections:**
  - Head Agent mints a single-use `arch_en_...` invite; the new worker calls `POST /auth/enroll` on connect and receives its own unique `arch_ag_...` token (even the Head Agent never sees the worker's final secret).
  - Long-lived agents self-rotate via `POST /auth/rotate`; the rotated key records `rotated_from_id` and a 10-minute `grace_until`, and the prior credential is **immediately revoked on first successful use of the new key** (or when `grace_until` expires, whichever comes first).
  - Ephemeral scripts/benchmarks (e.g. `benchmarks/academic/longmemeval/remote_client.py`) may use `mode="direct_token"` with a short TTL (e.g. 24h) and tight `namespace_ceiling` (e.g. `["lme-bench-*"]`).

### 2. Principal Hierarchy & Trust Tiers

| Role | `actor_type` | `TrustTier` | Capabilities |
|------|--------------|-------------|--------------|
| `owner` / `human` | `verified_human` | `T0_HUMAN` | Full admin; creates `head_agent`s; marks namespaces `delegatable`; unrestricted grant/revoke + cascade kill switch |
| `head_agent` | `verified_agent` | `T1_AGENT` | Enrolls `worker_agent`s under itself; grants/revokes `read`/`write` on owned `delegatable` namespaces (depth=1, bounded TTL, rate-limited); revokes its own child workers |
| `worker_agent` | `verified_agent` | `T1_AGENT` | Read/write only within granted namespaces intersected with `namespace_ceiling`; cannot enroll or delegate; delegation tools hidden from `list_tools()` |
| `service` | `verified_agent` | `T1_AGENT` | Headless/benchmark principal; scoped `namespace_ceiling` + short TTL |

### 3. Dynamic Namespace Grants & Five Non-Negotiable Guardrails

Dynamic `namespace_grants` (SQLite + PostgreSQL) merge cleanly with static `namespaces.yaml` (declarative baseline):

```text
effective_access(principal, action, namespace) =
  NOT principal.revoked
  AND ((yaml_allows(principal, action, namespace) OR db_grant_allows(principal, action, namespace)))
  AND matches_ceiling(credential.namespace_ceiling, namespace)
```

Five mandatory security guardrails:
1. **Prompt-Injection Containment on LLM Head Agents:** A `head_agent` may ONLY grant `read` or `write` (never `admin`) on namespaces explicitly marked `delegatable=true` by an `owner`, strictly at `delegation_depth = 1` (workers cannot re-delegate), with mandatory bounded TTL (default 7 days, hard cap `ARCHIVIST_HEAD_GRANT_MAX_TTL_DAYS=30`) and hourly mutation rate limit (`ARCHIVIST_HEAD_RATE_LIMIT_PER_HOUR=60`).
2. **Cascade Revocation Kill Switch:** Revoking a principal with `cascade=true` atomically revokes the principal, all its credentials, all pending `arch_en_...` invites it issued, all child principals/credentials it enrolled, and all `namespace_grants` it issued — plus emits cross-pod cache invalidation (`NOTIFY archivist_auth_invalidate`).
3. **Internal vs. External Ingress Fence (`allow_external`):** Every credential carries `allow_external: bool` (default `false` for in-cluster pods; explicit `true` for workstations/benchmarks). When `X-Archivist-Ingress: external` is present, Archivist rejects `allow_external=false` credentials with HTTP `403`.
4. **Principal Revocation Overrides YAML + Enumeration-Safe Hints:** A revoked principal (`status='revoked'`) is denied even if listed in static `namespaces.yaml`. In `strict` mode, `_similar_namespaces()` in `rbac.py` suggests ONLY namespaces the caller already has `read` access to, and unreachable auth storage fails closed.
5. **Reversible Three-Stage Rollout (`ARCHIVIST_AUTH_MODE`):**
   - `legacy` *(default for OSS local dev)*: existing `ARCHIVIST_API_KEY` + `namespaces.yaml` behavior preserved.
   - `hybrid`: accepts `arch_ag_...`/`arch_ad_...` tokens, signed gateway human assertions, AND legacy `ARCHIVIST_API_KEY` (emitting `archivist_auth_legacy_compat_total` telemetry for every legacy caller).
   - `strict`: rejects legacy `ARCHIVIST_API_KEY` on `/mcp`, enforces `RequestContext.principal_id` (rejecting mismatched `agent_id`/`caller_agent_id` with `403 identity_mismatch`), keeps `ARCHIVIST_ADMIN_API_KEY` strictly for break-glass `/admin/*`.

### 4. Hybrid OAuth Gateway Contract (v1)

A single public MCP URL (e.g. `https://mcp-archivist.ibhacked.us/mcp`) serves both human IDEs and fleet agents:

1. **Agent Token Pass-Through:** If `Authorization: Bearer arch_...` or `X-API-Key: arch_...` is present, the gateway forwards the credential verbatim to Archivist and adds `X-Archivist-Ingress: external`. If Archivist returns `401`, the gateway MUST return `401` JSON **without** `WWW-Authenticate: Bearer resource_metadata=...` so headless MCP SDKs never trigger browser OAuth loops.
2. **Signed Human OAuth Assertion:** For valid Google SSO OAuth 2.1 access tokens, the gateway strips the OAuth token, does NOT inject `ARCHIVIST_API_KEY`, and adds:
   - `X-Archivist-Gateway-User: <verified-lowercase-email>`
   - `X-Archivist-Gateway-Ts: <unix-epoch-seconds>`
   - `X-Archivist-Gateway-Sig: v1=<hex(HMAC-SHA256(secret, "v1\n" + email + "\n" + ts))>`
   - `X-Archivist-Ingress: external`
   Archivist verifies the signature in constant time against `ARCHIVIST_GATEWAY_HMAC_SECRET` with a `±30s` timestamp skew window and binds `RequestContext(principal_id="human:<email>", actor_type="verified_human", role="owner", auth_method="gateway_oauth")` (`T0_HUMAN`). If `ARCHIVIST_GATEWAY_HMAC_SECRET` is unset, these headers are ignored completely.
3. **Unauthenticated `/mcp` Request:** Gateway returns `401` with `WWW-Authenticate: Bearer resource_metadata="..."` so Cursor/Claude IDE auto-launches Google SSO OAuth 2.1 as before.

### 5. Relational Schema & Cache Invalidation

Five tables ship identically across SQLite (`002_zero_trust_auth.sql`) and PostgreSQL (`002_zero_trust_auth.sql` + `schema_postgres.sql`):
- `auth_principals`
- `auth_credentials`
- `auth_enrollment_tokens`
- `namespace_grants`
- `auth_audit_log`

Auth lookups are cached in memory (default 30s TTL, `ARCHIVIST_AUTH_CACHE_TTL_S`). Every revocation, rotation, or grant mutation immediately evicts local cache and publishes `NOTIFY archivist_auth_invalidate, '<principal_id>'` on PostgreSQL for sub-500ms cross-pod invalidation. `last_used_at` writes are debounced (every 5 minutes) and DB audit rows record auth mutations and `401`/`403` denials to avoid write amplification.

### 6. Future Extension Seam (Phase 2)

Because `ArchivistAuthMiddleware` normalizes every credential into `RequestContext`, Kubernetes projected ServiceAccount JWT exchange (`POST /auth/exchange/k8s` via K8s `TokenReview`) or OIDC JWT verification can be added later as a thin authenticator adapter feeding the exact same `auth_principals` + `namespace_grants` engine.

---

## Consequences

- **Positive:** True zero-trust per-agent cryptographic identity; $0 net-new cluster infra; works identically on SQLite (OSS) and PostgreSQL (K8s); Head Agents safely onboard workers and share namespaces at runtime; LongMemEval unblocked safely with a scoped 24h `lme-bench-*` token; Cursor keeps 1-click Google SSO.
- **Negative / Accepted Trade-offs:** Archivist maintains ~1,500–2,000 LOC of native auth/grant code; Head Agents must work within Owner-marked `delegatable` ceilings and bounded grant TTLs (intentional friction against prompt injection).
- **Non-Goals (this INIT):** External IdP (Keycloak/Authentik/SPIRE), human SSO UI inside Archivist, K8s SA JWT exchange, and `/admin/ui/` auth panels (deferred to Phase 2).
