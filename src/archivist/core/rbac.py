"""RBAC middleware for memory namespace access control.

Uses a namespaces.yaml config file to define per-namespace read/write ACLs.
Falls back to permissive mode if the config is missing (safe default for
single-user / development deployments).
"""

from __future__ import annotations

import fnmatch
import logging
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

import yaml

from archivist.core.config import NAMESPACES_CONFIG_PATH, TEAM_MAP

if TYPE_CHECKING:
    from archivist.security.trust_tiers import RequestContext

logger = logging.getLogger("archivist.rbac")


@dataclass
class NamespaceConfig:
    id: str
    read: list[str]
    write: list[str]
    consistency: str = "eventual"
    ttl_days: int | None = None
    profile: str = "standard"
    chunk_size: int | None = None
    latency_budget_ms: int | None = None
    delegatable: bool = False


@dataclass
class AccessPolicy:
    allowed: bool
    reason: str = ""
    hint: str | None = None
    next_steps: list[str] = field(default_factory=list)
    similar_namespaces: list[str] = field(default_factory=list)


@dataclass
class RBACConfig:
    namespaces: dict[str, NamespaceConfig] = field(default_factory=dict)
    agent_namespaces: dict[str, str] = field(default_factory=dict)


_config: RBACConfig | None = None
_permissive_fallback = False


def load_config(path: str | None = None) -> RBACConfig:
    """Load namespace + RBAC config from YAML.

    When *path* is empty/unset, runs in permissive mode (documented single-user /
    local-dev default). When *path* is explicitly configured but unreadable,
    malformed, or non-mapping YAML, fails closed (denies all access) so a
    typo or broken config mount never silently disables RBAC (SEC-4, MIN-3).
    """
    global _config, _permissive_fallback

    effective_path = NAMESPACES_CONFIG_PATH if path is None else path
    if not (effective_path or "").strip():
        logger.info(
            "RBAC: NAMESPACES_CONFIG_PATH not set — permissive mode (no namespace ACL file)",
        )
        _permissive_fallback = True
        _config = RBACConfig()
        return _config

    try:
        with open(effective_path) as f:
            raw = yaml.safe_load(f)
    except Exception as e:
        logger.error(
            "SECURITY: Failed to load namespace config from %s: %s — FAILING CLOSED (denying all access)",
            effective_path,
            e,
        )
        _permissive_fallback = False
        _config = RBACConfig()
        return _config

    if not isinstance(raw, dict):
        logger.error(
            "SECURITY: Namespace config %s must be a YAML mapping (got %s) — FAILING CLOSED",
            effective_path,
            type(raw).__name__,
        )
        _permissive_fallback = False
        _config = RBACConfig()
        return _config

    _PROFILE_DEFAULTS = {
        "lite": {"chunk_size": 400, "latency_budget_ms": 200},
        "standard": {"chunk_size": 800, "latency_budget_ms": 500},
        "heavy": {"chunk_size": 1200, "latency_budget_ms": 800},
    }

    _permissive_fallback = False
    ns_map: dict[str, NamespaceConfig] = {}
    for ns_raw in raw.get("namespaces", []):
        profile = ns_raw.get("profile", "standard")
        profile_defaults = _PROFILE_DEFAULTS.get(profile, _PROFILE_DEFAULTS["standard"])
        ns = NamespaceConfig(
            id=ns_raw["id"],
            read=ns_raw.get("read", []),
            write=ns_raw.get("write", []),
            consistency=ns_raw.get("consistency", "eventual"),
            ttl_days=ns_raw.get("ttl_days"),
            profile=profile,
            chunk_size=ns_raw.get("chunk_size", profile_defaults.get("chunk_size")),
            latency_budget_ms=ns_raw.get(
                "latency_budget_ms", profile_defaults.get("latency_budget_ms")
            ),
            delegatable=bool(ns_raw.get("delegatable", False)),
        )
        ns_map[ns.id] = ns

    agent_ns = raw.get("agent_namespaces", {})

    _config = RBACConfig(namespaces=ns_map, agent_namespaces=agent_ns)
    logger.info(
        "Loaded RBAC config: %d namespaces, %d agent mappings",
        len(ns_map),
        len(agent_ns),
    )
    return _config


def get_config() -> RBACConfig:
    global _config
    if _config is None:
        return load_config()
    return _config


def get_namespace_for_agent(agent_id: str) -> str:
    """Resolve the default namespace for an agent.

    Priority: namespaces.yaml agent_namespaces → TEAM_MAP → 'default'.
    """
    cfg = get_config()
    if agent_id in cfg.agent_namespaces:
        return cfg.agent_namespaces[agent_id]
    team = TEAM_MAP.get(agent_id, "default")
    return team


def get_namespace_config(namespace: str) -> NamespaceConfig | None:
    cfg = get_config()
    return cfg.namespaces.get(namespace)


def _similar_namespaces(candidate: str, known: list[str], top_n: int = 3) -> list[str]:
    """Return up to *top_n* known namespaces that are lexically close to *candidate*.

    Uses SequenceMatcher ratio (0–1).  Threshold 0.4 surfaces obvious typos and
    prefix-mismatches (e.g. "athena-identity" → "athena-identities", "agent-nova"
    → "agents-nova") without returning completely unrelated names.
    """
    scored = [(SequenceMatcher(None, candidate.lower(), ns.lower()).ratio(), ns) for ns in known]
    scored.sort(reverse=True)
    return [ns for ratio, ns in scored if ratio >= 0.4][:top_n]


# Standard next-step recommendations appended to every denial response.
# Agents that follow these will self-correct without human intervention.
_NEXT_STEPS_UNKNOWN_NS = [
    "Call archivist_index(agent_id='<your_agent_id>') to list all namespaces "
    "and memories you currently have access to.",
    "Call archivist_namespaces(agent_id='<your_agent_id>') for a quick namespace "
    "access summary without full memory listing.",
    "Call archivist_get_reference_docs(section='storage') for the complete "
    "archivist_store parameter reference including valid namespace formats.",
]

_NEXT_STEPS_NO_PERMISSION = [
    "Call archivist_namespaces(agent_id='<your_agent_id>') to see which "
    "namespaces you can read and write.",
    "Call archivist_index(agent_id='<your_agent_id>') to browse your accessible "
    "namespaces and their current memory counts.",
    "Call archivist_get_reference_docs(section='admin') for namespace access "
    "configuration guidance.",
]

_NEXT_STEPS_MISSING_CALLER = [
    "Re-issue the call with agent_id='<your_agent_id>' (your unique identifier).",
    "Call archivist_get_reference_docs() to see the full parameter reference for "
    "every tool including required fields.",
]


def _active_request_context() -> RequestContext | None:
    """Return the bound task-local RequestContext when explicitly set, else None."""
    try:
        from archivist.app.handlers.scope_resolver import _CURRENT_REQUEST_CONTEXT

        return _CURRENT_REQUEST_CONTEXT.get()
    except Exception:
        return None


def _match_namespace_pattern(pattern: str, namespace: str) -> bool:
    """Match *namespace* against an exact namespace or fnmatch glob *pattern*."""
    if not pattern:
        return False
    return fnmatch.fnmatchcase(namespace, pattern)


def _allowed_by_ceiling(ceiling: tuple[str, ...], namespace: str) -> bool:
    """Return True when *namespace* falls within the credential's namespace ceiling."""
    if not ceiling:
        return True
    return any(_match_namespace_pattern(pattern, namespace) for pattern in ceiling)


def _dynamic_grants_allow(
    grants: tuple[tuple[str, tuple[str, ...]], ...],
    action: str,
    namespace: str,
) -> bool:
    """Return True when any dynamic grant pattern covers *namespace* for *action*."""
    for pattern, perms in grants:
        if _match_namespace_pattern(pattern, namespace) and action in perms:
            return True
    return False


def check_access(
    agent_id: str,
    action: str,
    namespace: str,
    *,
    ctx: RequestContext | None = None,
) -> AccessPolicy:
    """Check if agent_id has permission for action (read/write/delete) on namespace.

    Evaluates zero-trust principal revocation, credential namespace ceilings,
    owner role, dynamic DB namespace grants, and static ``namespaces.yaml`` ACLs.
    In verified zero-trust mode, fails closed when ``NAMESPACES_CONFIG_PATH`` is
    unset and returns enumeration-safe denials (zero foreign namespace names).
    """
    cfg = get_config()
    effective_ctx = ctx if ctx is not None else _active_request_context()
    ctx_matches_agent = (
        effective_ctx is not None
        and effective_ctx.is_verified_zero_trust
        and effective_ctx.principal_id == agent_id
    )
    is_strict_zero_trust = effective_ctx is not None and effective_ctx.is_verified_zero_trust

    # 1. Principal revocation ALWAYS wins — even over static namespaces.yaml or permissive mode.
    if effective_ctx is not None and effective_ctx.principal_revoked:
        return AccessPolicy(
            allowed=False,
            reason=f"Principal '{effective_ctx.principal_id}' is revoked",
            hint="Your principal has been revoked. Contact the Archivist owner.",
            next_steps=[],
            similar_namespaces=[],
        )

    # 2. Credential namespace ceiling constrains ALL grants (static + dynamic + owner).
    if (
        ctx_matches_agent
        and effective_ctx is not None
        and effective_ctx.namespace_ceiling
        and not _allowed_by_ceiling(effective_ctx.namespace_ceiling, namespace)
    ):
        return AccessPolicy(
            allowed=False,
            reason=f"Access denied for action '{action}' on namespace '{namespace}'",
            hint=(
                f"Namespace '{namespace}' is outside this credential's allowed namespace ceiling. "
                "Call archivist_namespaces() to inspect your accessible namespaces."
            ),
            next_steps=_NEXT_STEPS_NO_PERMISSION,
            similar_namespaces=[],
        )

    # 3. Verified owner role has full access within its credential ceiling.
    if ctx_matches_agent and effective_ctx is not None and effective_ctx.role == "owner":
        return AccessPolicy(allowed=True, reason="owner_role")

    # 4. Dynamic DB grants attached to the verified RequestContext.
    if (
        ctx_matches_agent
        and effective_ctx is not None
        and effective_ctx.effective_grants
        and _dynamic_grants_allow(effective_ctx.effective_grants, action, namespace)
    ):
        return AccessPolicy(allowed=True, reason="dynamic_namespace_grant")

    # 5. Permissive fallback applies ONLY outside verified zero-trust mode.
    if _permissive_fallback:
        if is_strict_zero_trust:
            return AccessPolicy(
                allowed=False,
                reason=f"Access denied for action '{action}' on namespace '{namespace}'",
                hint=(
                    f"You do not have '{action}' permission for namespace '{namespace}'. "
                    "Call archivist_namespaces() to see your accessible namespaces."
                ),
                next_steps=_NEXT_STEPS_NO_PERMISSION,
                similar_namespaces=[],
            )
        return AccessPolicy(allowed=True, reason="permissive fallback — config not loaded")

    ns = cfg.namespaces.get(namespace)
    if ns is None:
        if is_strict_zero_trust:
            # Uniform enumeration-safe denial: never disclose whether namespace exists
            # or leak any unauthorized namespace names (INIT-028/SPEC-003).
            return AccessPolicy(
                allowed=False,
                reason=f"Access denied for action '{action}' on namespace '{namespace}'",
                hint=(
                    f"You do not have '{action}' permission for namespace '{namespace}'. "
                    "Call archivist_namespaces() to see your accessible namespaces."
                ),
                next_steps=_NEXT_STEPS_NO_PERMISSION,
                similar_namespaces=[],
            )

        accessible = list_accessible_namespaces(agent_id, ctx=effective_ctx)
        accessible_names = [entry["namespace"] for entry in accessible]
        # Compute fuzzy suggestions strictly over the caller's own accessible
        # namespaces so unknown-namespace errors never leak foreign tenant names
        # (INIT-023/SPEC-003).
        similar = _similar_namespaces(namespace, accessible_names)

        _MAX_HINT_NS = 6
        if len(accessible_names) > _MAX_HINT_NS:
            ns_list = ", ".join(accessible_names[:_MAX_HINT_NS]) + ", ..."
        elif accessible_names:
            ns_list = ", ".join(accessible_names)
        else:
            ns_list = "(none configured — run archivist_index to discover available namespaces)"

        hint_parts = [f"Namespace '{namespace}' does not exist."]
        if similar:
            hint_parts.append(f"Did you mean: {', '.join(similar)}?")
        hint_parts.append(f"Namespaces accessible to '{agent_id}': {ns_list}.")

        return AccessPolicy(
            allowed=False,
            reason=f"Unknown namespace: {namespace}",
            hint=" ".join(hint_parts),
            next_steps=_NEXT_STEPS_UNKNOWN_NS,
            similar_namespaces=similar,
        )

    if action in ("write", "delete"):
        allowed_list = ns.write
    else:
        allowed_list = ns.read

    if "all" in allowed_list:
        return AccessPolicy(allowed=True)

    if agent_id in allowed_list:
        return AccessPolicy(allowed=True)

    if is_strict_zero_trust:
        return AccessPolicy(
            allowed=False,
            reason=f"Access denied for action '{action}' on namespace '{namespace}'",
            hint=(
                f"You do not have '{action}' permission for namespace '{namespace}'. "
                "Call archivist_namespaces() to see your accessible namespaces."
            ),
            next_steps=_NEXT_STEPS_NO_PERMISSION,
            similar_namespaces=[],
        )

    action_label = "write to" if action in ("write", "delete") else "read from"
    return AccessPolicy(
        allowed=False,
        reason=f"Agent '{agent_id}' lacks {action} permission for namespace '{namespace}'",
        hint=(
            f"You do not have permission to {action_label} '{namespace}'. "
            f"Call archivist_namespaces(agent_id='{agent_id}') to see your "
            f"accessible namespaces, or archivist_index(agent_id='{agent_id}') "
            f"for a full inventory."
        ),
        next_steps=_NEXT_STEPS_NO_PERMISSION,
        similar_namespaces=[],
    )


def filter_agents_for_read(
    caller_agent_id: str, target_agent_ids: list[str]
) -> tuple[list[str], list[str]]:
    """Return (allowed, denied) target agent IDs for memory read.

    Caller must have read access to each target agent's default namespace.
    """
    allowed: list[str] = []
    denied: list[str] = []
    for tid in target_agent_ids:
        if not tid:
            continue
        ns = get_namespace_for_agent(tid)
        pol = check_access(caller_agent_id, "read", ns)
        if pol.allowed:
            allowed.append(tid)
        else:
            denied.append(tid)
    return allowed, denied


def is_permissive_mode() -> bool:
    """True when NAMESPACES_CONFIG_PATH is unset and no verified zero-trust context is active.

    Under verified zero-trust authentication (``RequestContext.is_verified_zero_trust``),
    access control ALWAYS fails closed against dynamic grants / roles / ceilings even
    when ``NAMESPACES_CONFIG_PATH`` is unset (INIT-036/SPEC-001).
    """
    get_config()
    effective_ctx = _active_request_context()
    if effective_ctx is not None and effective_ctx.is_verified_zero_trust:
        return False
    return _permissive_fallback


def can_read_agent_memory(
    caller_agent_id: str,
    target_agent_id: str,
    *,
    ctx: RequestContext | None = None,
) -> bool:
    """True if caller may read memories/facts attributed to target_agent_id."""
    cfg = get_config()
    effective_ctx = ctx if ctx is not None else _active_request_context()
    if effective_ctx is not None and effective_ctx.principal_revoked:
        return False
    if _permissive_fallback and not (
        effective_ctx is not None and effective_ctx.is_verified_zero_trust
    ):
        return True
    if not (target_agent_id or "").strip():
        if (
            effective_ctx is not None
            and effective_ctx.is_verified_zero_trust
            and effective_ctx.role == "owner"
        ):
            return True
        # Fail closed on empty/unattributed target_agent_id under active RBAC
        # unless the caller explicitly holds wildcard ("*") admin read.
        wildcard_ns = cfg.namespaces.get("*")
        if wildcard_ns is not None and (
            "all" in wildcard_ns.read or caller_agent_id in wildcard_ns.read
        ):
            return True
        if (
            effective_ctx is not None
            and effective_ctx.is_verified_zero_trust
            and effective_ctx.principal_id == caller_agent_id
        ):
            return _dynamic_grants_allow(effective_ctx.effective_grants, "read", "*")
        return False
    ns = get_namespace_for_agent(target_agent_id)
    return check_access(caller_agent_id, "read", ns, ctx=effective_ctx).allowed


def list_accessible_namespaces(
    agent_id: str,
    *,
    ctx: RequestContext | None = None,
) -> list[dict]:
    """Return namespaces the agent can access (static YAML merged with dynamic grants)."""
    cfg = get_config()
    effective_ctx = ctx if ctx is not None else _active_request_context()
    if effective_ctx is not None and effective_ctx.principal_revoked:
        return []

    ctx_matches = (
        effective_ctx is not None
        and effective_ctx.is_verified_zero_trust
        and effective_ctx.principal_id == agent_id
    )
    ceiling = effective_ctx.namespace_ceiling if ctx_matches and effective_ctx is not None else ()
    is_owner = ctx_matches and effective_ctx is not None and effective_ctx.role == "owner"

    merged: dict[str, dict] = {}
    for ns_id, ns in cfg.namespaces.items():
        if ceiling and not _allowed_by_ceiling(ceiling, ns_id):
            continue
        can_read = is_owner or "all" in ns.read or agent_id in ns.read
        can_write = is_owner or "all" in ns.write or agent_id in ns.write
        if can_read or can_write:
            merged[ns_id] = {
                "namespace": ns_id,
                "can_read": can_read,
                "can_write": can_write,
                "can_delete": can_write,
                "consistency": ns.consistency,
                "ttl_days": ns.ttl_days,
                "delegatable": ns.delegatable,
                "source": "static",
            }

    if ctx_matches and effective_ctx is not None:
        for pattern, perms in effective_ctx.effective_grants:
            if ceiling and not _allowed_by_ceiling(ceiling, pattern):
                continue
            can_read = "read" in perms
            can_write = "write" in perms
            can_delete = "delete" in perms
            if not (can_read or can_write or can_delete):
                continue
            existing = merged.get(pattern)
            if existing is not None:
                existing["can_read"] = bool(existing["can_read"] or can_read)
                existing["can_write"] = bool(existing["can_write"] or can_write)
                existing["can_delete"] = bool(existing.get("can_delete") or can_delete)
                existing["source"] = "static+dynamic"
            else:
                merged[pattern] = {
                    "namespace": pattern,
                    "can_read": can_read,
                    "can_write": can_write,
                    "can_delete": can_delete,
                    "consistency": "eventual",
                    "ttl_days": None,
                    "delegatable": False,
                    "source": "dynamic",
                }

    return list(merged.values())
