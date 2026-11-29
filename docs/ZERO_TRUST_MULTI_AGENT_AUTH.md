# Zero-Trust Multi-Agent Auth & Head-Agent Delegation

> Architecture Decision Record: [`docs/adr/ADR-015-zero-trust-multi-agent-auth.md`](adr/ADR-015-zero-trust-multi-agent-auth.md)

Archivist supports **zero-trust, per-principal authentication and least-privilege namespace delegation** across both local SQLite and production PostgreSQL deployments — coexisting on the same public URL as an interactive Google SSO OAuth 2.1 gateway.

---

## 1. Credential Taxonomy

Every credential is generated with 256-bit OS CSPRNG entropy, persisted **only as a SHA-256 hash**, and verified in constant time (`hmac.compare_digest`):

| Prefix | Kind | Typical Holder | Default Lifetime | Notes |
| --- | --- | --- | --- | --- |
| `arch_ad_` | Admin key | `owner` | 90d max / 30d idle | Required for `/admin/*` and direct key minting |
| `arch_ag_` | Agent / service key | `head_agent`, `worker_agent`, `service` | 90d max / 30d idle | Scoped by role, dynamic grants, `namespace_ceiling`, and `allow_external` |
| `arch_en_` | Single-use enrollment invite | Newly onboarded agent | 15m (max 24h) | Atomically consumed once at `POST /auth/enroll` → returns `arch_ag_` |

Raw tokens are returned **once** at mint/enroll/rotate time and are automatically scrubbed from errors/logs via `redact_archivist_tokens()`.

---

## 2. Prompt-Injection Containment for LLM Head Agents

Because a `head_agent` is an LLM agent that processes untrusted inputs, Archivist enforces five hard architectural guardrails server-side:

1. **Owner-marked `delegatable: true` namespaces only** — a Head Agent can only delegate namespaces explicitly marked `delegatable: true` in `namespaces.yaml` or granted by an `owner` with `delegatable=true`.
2. **Delegation depth cap = 1** — Worker agents can never re-delegate (`delegatable=true` is rejected on Head-Agent grants; workers cannot call delegation tools).
3. **Mandatory bounded grant TTL** — Head-Agent grants default to **7 days** and are capped at **`ARCHIVIST_HEAD_GRANT_MAX_TTL_DAYS`** (default `30`).
4. **Hourly mutation rate limit** — Head Agents are capped at **`ARCHIVIST_HEAD_RATE_LIMIT_PER_HOUR`** (default `20/hr`) across enrollments and namespace grants (`429 rate_limit_exceeded`).
5. **Cascade revocation kill switch** — `archivist auth revoke --cascade` or `POST /admin/auth/principals/{id}/revoke` (`{"cascade": true}`) atomically revokes a compromised Head Agent, all subordinate workers, all credentials, all unused enrollment tokens, and all grants it issued, and immediately broadcasts cache eviction via Postgres `NOTIFY archivist_auth_invalidate`.

---

## 3. Single-URL Hybrid Gateway Contract (OAuth 2.1 + Agent Keys)

When fronting Archivist behind an OAuth 2.1 gateway (e.g. `apps/archivist-oauth.yaml` in `ibhacked/myaifitness-gitops` at `https://mcp-archivist.ibhacked.us/mcp`), route requests on the **same URL**:

1. **Always strip** client-supplied `X-Archivist-Human-Subject`, `X-Archivist-Human-Timestamp`, `X-Archivist-Human-Sig`, and `X-Archivist-Ingress` before evaluating auth.
2. **If `Authorization` starts with `Bearer arch_ag_`, `Bearer arch_ad_`, or `Bearer arch_en_`:**
   - Pass `Authorization` through verbatim to Archivist (`127.0.0.1:3100`).
   - Add `X-Archivist-Ingress: external` (so Archivist blocks leaked in-cluster K8s keys where `allow_external=false`).
   - Return upstream `401`/`403` directly as plain JSON — **never** rewrite into an OAuth `WWW-Authenticate` browser challenge.
3. **Otherwise (interactive Cursor / Claude Desktop OAuth 2.1 session):**
   - Validate Google SSO OAuth token at the gateway.
   - Strip `Authorization` (do **not** inject shared `ARCHIVIST_API_KEY`).
   - Inject signed `T0_HUMAN` headers using shared `ARCHIVIST_GATEWAY_HMAC_SECRET`:
     - `X-Archivist-Human-Subject: <verified-email>`
     - `X-Archivist-Human-Timestamp: <unix-epoch-seconds>`
     - `X-Archivist-Human-Sig: hex(HMAC-SHA256(secret, "<subject>:<timestamp>"))`
     - `X-Archivist-Ingress: external`

Reference implementation: [`src/archivist/security/gateway_contract.py`](../src/archivist/security/gateway_contract.py) (`route_gateway_request_headers`).

### Example Gateway Patch (`apps/archivist-oauth.yaml`)

```python
import hashlib, hmac, os, time

ARCH_PREFIXES = ("Bearer arch_ag_", "Bearer arch_ad_", "Bearer arch_en_")
GATEWAY_HMAC_SECRET = os.environ["ARCHIVIST_GATEWAY_HMAC_SECRET"]

# Inside the /mcp reverse-proxy handler:
for h in ("x-archivist-human-subject", "x-archivist-human-timestamp", "x-archivist-human-sig", "x-archivist-ingress"):
    upstream_headers.pop(h, None)

auth_hdr = request.headers.get("authorization", "")
if auth_hdr.startswith(ARCH_PREFIXES):
    # Agent/admin/enrollment key passthrough — skip OAuth challenge
    upstream_headers["Authorization"] = auth_hdr
    upstream_headers["X-Archivist-Ingress"] = "external"
    return await proxy_to_archivist(request, upstream_headers, raw_status_passthrough=True)

# Interactive human OAuth 2.1 path:
subject = await verify_google_oauth_session(request)  # returns 401 + WWW-Authenticate if unauthenticated
ts = str(int(time.time()))
sig = hmac.new(GATEWAY_HMAC_SECRET.encode(), f"{subject}:{ts}".encode(), hashlib.sha256).hexdigest()
upstream_headers.pop("Authorization", None)
upstream_headers["X-Archivist-Human-Subject"] = subject
upstream_headers["X-Archivist-Human-Timestamp"] = ts
upstream_headers["X-Archivist-Human-Sig"] = sig
upstream_headers["X-Archivist-Ingress"] = "external"
return await proxy_to_archivist(request, upstream_headers)
```

---

## 4. Three-Stage Reversible Rollout Runbook

Configure `ARCHIVIST_AUTH_MODE` via environment variable:

| Stage | `ARCHIVIST_AUTH_MODE` | Behavior | Exit Criterion |
| --- | --- | --- | --- |
| **1. Bootstrap** | `legacy` (default) | Legacy `ARCHIVIST_API_KEY` continues working untouched; `arch_ag_`/`arch_ad_` and HMAC human assertions also accepted. | Owner bootstrapped (`archivist auth init-owner`), Head Agents + fleet keys minted, gateway patched. |
| **2. Burn-in** | `hybrid` | Zero-trust credentials + gateway HMAC + legacy key all accepted; legacy key usage increments `archivist_auth_legacy_compat_total` and logs `auth.legacy_compat_used`. | `increase(archivist_auth_legacy_compat_total[24h]) == 0` in Prometheus. |
| **3. Enforce** | `strict` | Legacy shared `ARCHIVIST_API_KEY` / `ARCHIVIST_ADMIN_API_KEY` rejected with `401`. Strict verified `principal_id` binding (`identity_mismatch` on spoofed `agent_id`), enumeration-safe RBAC denials, and fail-closed default when `NAMESPACES_CONFIG_PATH` is unset. | Rollback at any time by flipping `ARCHIVIST_AUTH_MODE=hybrid` without DB rollback. |

### Prometheus Alerts & Queries

- `archivist_auth_requests_total{method, role, outcome}`
- `archivist_auth_denials_total{reason}` (watch `external_ingress_forbidden`, `rate_limit_exceeded`, `principal_revoked`, `gateway_timestamp_skew`)
- `archivist_auth_mutations_total{action, actor_role}`
- `archivist_auth_legacy_compat_total{scope}` (burn-down gauge during `hybrid` stage)
- `archivist_auth_cache_hits_total` / `archivist_auth_cache_misses_total`

---

## 5. Recipe: 24-Hour Scoped LongMemEval Benchmark Token

To run `benchmarks/academic/longmemeval/run_remote_mcp.py` against `https://mcp-archivist.ibhacked.us/mcp` safely without weakening OAuth for human sessions:

```bash
# 1. Bootstrap owner (once per environment)
archivist auth init-owner --principal-id brian@ibhacked.us --display-name "Brian"

# 2. Mint a 1-day externally callable key fenced strictly to lme-bench-*
archivist auth mint-token \
  --actor brian@ibhacked.us \
  --principal-id longmemeval-bench \
  --role service \
  --ttl-days 1 \
  --allow-external \
  --ceiling "lme-bench-*"

# 3. Grant read/write/delete on lme-bench-* for 1 day
archivist auth grant \
  --actor brian@ibhacked.us \
  --principal-id longmemeval-bench \
  --namespace "lme-bench-*" \
  --permissions "read,write,delete" \
  --ttl-days 1 \
  --reason "LongMemEval live run"

# 4. Run LongMemEval using the minted arch_ag_ token:
export ARCHIVIST_API_KEY="arch_ag_..."
python benchmarks/academic/longmemeval/run_remote_mcp.py --archivist-url https://mcp-archivist.ibhacked.us

# 5. Revoke immediately when finished (optional — auto-expires after 24h):
archivist auth revoke --actor brian@ibhacked.us --principal-id longmemeval-bench --cascade --reason "benchmark complete"
```
