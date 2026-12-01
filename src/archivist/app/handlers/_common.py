"""Shared helpers for MCP tool handlers."""

import json
import logging

from mcp.types import TextContent

from archivist.core.rbac import (
    can_read_agent_memory,
    check_access,
    is_permissive_mode,
    list_accessible_namespaces,
)

logger = logging.getLogger("archivist.mcp")

# Always-present guidance appended to every error response so agents can
# self-correct without human intervention.
_UNIVERSAL_NEXT_STEP = (
    "Call archivist_get_reference_docs() (or archivist_get_reference_docs"
    "(section='<topic>')) to read the full tool reference for this operation."
)


def _rbac_gate(agent_id: str, action: str, namespace: str) -> str | None:
    """Return error JSON string if access denied, None if allowed.

    The JSON payload includes:
    - ``hint``              — one-line actionable message
    - ``similar_namespaces`` — fuzzy-matched alternative namespace names
    - ``next_steps``        — ordered list of tool calls the agent should make
                              to diagnose and fix the problem
    - ``get_help``          — always points to archivist_get_reference_docs
    """
    policy = check_access(agent_id, action, namespace)
    if not policy.allowed:
        payload: dict = {"error": "access_denied", "reason": policy.reason}
        if policy.hint:
            payload["hint"] = policy.hint
        if policy.similar_namespaces:
            payload["similar_namespaces"] = policy.similar_namespaces
        if policy.next_steps:
            payload["next_steps"] = policy.next_steps
        payload["get_help"] = _UNIVERSAL_NEXT_STEP
        return json.dumps(payload)
    return None


def require_rbac(agent_id: str, action: str, namespace: str) -> list[TextContent] | None:
    """Return an error response when RBAC denies ``action`` on ``namespace``.

    Wraps ``_rbac_gate`` in the ``list[TextContent]`` shape every handler
    needs, so callers can do
    ``if denied := require_rbac(agent_id, action, namespace): return denied``.

    Extracted (INIT-022/SPEC-009, M9) from ~12 hand-copied call sites across
    ``tools_storage.py``/``tools_search.py``/``tools_admin.py``
    that each did ``denied = _rbac_gate(...); if denied: return
    [TextContent(type="text", text=denied)]`` inline — this is the single
    chokepoint replacing all of them, with zero behavioral change.
    """
    denied = _rbac_gate(agent_id, action, namespace)
    if denied:
        return [TextContent(type="text", text=denied)]
    return None


def _active_zero_trust_ctx():
    """Return active verified zero-trust RequestContext when bound, else None."""
    try:
        from archivist.app.handlers.scope_resolver import _CURRENT_REQUEST_CONTEXT

        ctx = _CURRENT_REQUEST_CONTEXT.get()
        if ctx is not None and ctx.is_verified_zero_trust:
            return ctx
    except Exception:
        return None
    return None


def check_caller_identity_binding(arguments: dict) -> list[TextContent] | None:
    """Reject spoofed ``agent_id`` / ``caller_agent_id`` under verified zero-trust auth.

    When authenticated via a per-principal zero-trust credential (``arch_ag_``,
    ``arch_ad_``, or verified gateway HMAC human assertion), omitting ``agent_id``
    is allowed (it defaults to ``ctx.principal_id``), while passing a mismatched
    non-empty ``agent_id`` or ``caller_agent_id`` is rejected with ``identity_mismatch``
    (INIT-028/SPEC-004).
    """
    ctx = _active_zero_trust_ctx()
    if ctx is None:
        return None
    for field_name in ("caller_agent_id", "agent_id"):
        claimed = (arguments.get(field_name) or "").strip()
        if claimed and claimed != ctx.principal_id:
            return error_response(
                {
                    "error": "identity_mismatch",
                    "reason": (
                        f"Argument '{field_name}' ('{claimed}') does not match "
                        f"authenticated principal '{ctx.principal_id}'."
                    ),
                    "hint": (
                        f"Omit '{field_name}' or set it to your authenticated principal "
                        f"'{ctx.principal_id}'."
                    ),
                }
            )
    return None


def resolve_caller(arguments: dict) -> str:
    """Return the effective caller agent_id from verified RequestContext or tool arguments.

    Under verified zero-trust auth, always returns the cryptographically verified
    ``RequestContext.principal_id`` (never trusting self-asserted JSON arguments).
    Outside zero-trust mode, prefers ``caller_agent_id`` over ``agent_id``.
    """
    ctx = _active_zero_trust_ctx()
    if ctx is not None:
        return ctx.principal_id
    agent_id = (arguments.get("agent_id") or "").strip()
    return (arguments.get("caller_agent_id") or "").strip() or agent_id


def resolve_actor(arguments: dict) -> tuple[str, str]:
    """Return ``(actor_id, actor_type)`` from tool arguments.

    ``actor_id`` defaults to ``agent_id`` for backward compatibility.
    ``actor_type`` defaults to ``"agent"`` when not provided.
    """
    agent_id = (arguments.get("agent_id") or "").strip()
    actor_id = (arguments.get("actor_id") or "").strip() or agent_id
    actor_type = (arguments.get("actor_type") or "").strip() or "agent"
    return actor_id, actor_type


def require_caller(caller: str) -> list[TextContent] | None:
    """Return an error response when caller is missing in strict RBAC mode.

    Returns ``None`` when the caller is present or when permissive mode is
    active (so callers can do ``if err := require_caller(caller): return err``).
    """
    if not is_permissive_mode() and not caller:
        return error_response(
            {
                "error": "caller_required",
                "reason": "agent_id is required — Archivist needs to know which agent is making this call.",
                "hint": "Add agent_id='<your_agent_id>' to your tool call arguments.",
                "next_steps": _MISSING_CALLER_NEXT_STEPS,
                "get_help": _UNIVERSAL_NEXT_STEP,
            }
        )
    return None


_MISSING_CALLER_NEXT_STEPS = [
    "Re-issue the call with agent_id='<your_agent_id>' set to your unique agent identifier.",
    "Call archivist_get_reference_docs() to see required parameters for every tool.",
]


def is_unrestricted_owner(caller: str) -> bool:
    """Return True when *caller* is a verified zero-trust owner with no namespace ceiling."""
    ctx = _active_zero_trust_ctx()
    return (
        ctx is not None
        and not ctx.principal_revoked
        and ctx.principal_id == caller
        and ctx.role == "owner"
        and not ctx.namespace_ceiling
    )


def is_caller_admin_or_owner(caller: str) -> bool:
    """Return True when *caller* holds owner/wildcard-admin privileges (INIT-037)."""
    if is_permissive_mode():
        return True
    ctx = _active_zero_trust_ctx()
    if ctx is not None and not ctx.principal_revoked and ctx.principal_id == caller:
        if ctx.role == "owner":
            return True
    return check_access(caller, "write", "*").allowed


def readable_namespaces_for_caller(caller: str) -> list[str]:
    """Return all namespace names/patterns *caller* is allowed to read (INIT-037)."""
    readable = [
        str(entry["namespace"])
        for entry in list_accessible_namespaces(caller)
        if entry.get("can_read") and entry.get("namespace")
    ]
    ctx = _active_zero_trust_ctx()
    if (
        ctx is not None
        and not ctx.principal_revoked
        and ctx.principal_id == caller
        and ctx.role == "owner"
        and ctx.namespace_ceiling
    ):
        for pat in ctx.namespace_ceiling:
            if pat and pat not in readable:
                readable.append(pat)
    return readable


def can_caller_read_hit(caller: str, *, namespace: str = "", agent_id: str = "") -> bool:
    """Return True iff *caller* is authorized to read a hit from (*namespace*, *agent_id*)."""
    if is_permissive_mode():
        return True
    ns = (namespace or "").strip()
    if ns:
        return check_access(caller, "read", ns).allowed
    return can_read_agent_memory(caller, (agent_id or "").strip())


def is_quarantined_hit(item: dict) -> bool:
    """Return True if a retrieval hit is marked quarantined / T3_QUARANTINED (SECFIND-013)."""
    if not isinstance(item, dict):
        return False
    raw_prov = item.get("provenance")
    prov = raw_prov if isinstance(raw_prov, dict) else {}
    return bool(item.get("quarantined") or prov.get("quarantined")) or (
        str(item.get("trust_tier") or prov.get("trust_tier") or "") == "T3_QUARANTINED"
    )


def filter_retrieval_result_for_caller(
    caller: str,
    result: dict,
    *,
    namespace: str = "",
) -> dict:
    """Post-filter a retrieval result dict against quarantine and *caller* RBAC without mutating caches."""
    if not isinstance(result, dict):
        return result

    from archivist.retrieval.retrieval_filters import build_stable_memories

    permissive = is_permissive_mode()
    out = dict(result)
    dropped = False

    def _hit_allowed(ns: str, aid: str, item: dict) -> bool:
        if is_quarantined_hit(item):
            return False
        if permissive:
            return True
        return can_caller_read_hit(caller, namespace=ns, agent_id=aid)

    if "sources" in out and isinstance(out["sources"], list):
        orig_sources = out["sources"]
        kept_sources = []
        for src in orig_sources:
            if not isinstance(src, dict):
                continue
            ns = str(src.get("namespace") or "")
            aid = str(src.get("agent_id") or src.get("agent") or "")
            if _hit_allowed(ns, aid, src):
                kept_sources.append(src)
        if len(kept_sources) != len(orig_sources):
            dropped = True
            out["sources"] = kept_sources
            out["chunks_relevant"] = len(kept_sources)
            out["memories"] = build_stable_memories(kept_sources)
    elif "memories" in out and isinstance(out["memories"], list):
        orig_mems = out["memories"]
        kept_mems = []
        for mem in orig_mems:
            if not isinstance(mem, dict):
                continue
            raw_prov = mem.get("provenance")
            prov = raw_prov if isinstance(raw_prov, dict) else {}
            ns = str(mem.get("namespace") or prov.get("namespace") or "")
            aid = str(mem.get("agent_id") or prov.get("agent_id") or prov.get("agent") or "")
            if _hit_allowed(ns, aid, mem):
                kept_mems.append(mem)
        if len(kept_mems) != len(orig_mems):
            dropped = True
            out["memories"] = kept_mems
            out["chunks_relevant"] = len(kept_mems)

    # SECFIND-012: filter or strip unscoped retrieval_trace.graph_context for non-owners.
    if not permissive and isinstance(out.get("retrieval_trace"), dict):
        rt = dict(out["retrieval_trace"])
        gc = rt.get("graph_context")
        if isinstance(gc, list) and gc:
            if not (namespace or "").strip() and not is_unrestricted_owner(caller):
                filtered_gc = [
                    item
                    for item in gc
                    if isinstance(item, dict)
                    and not is_quarantined_hit(item)
                    and (item.get("namespace") or item.get("agent_id"))
                    and can_caller_read_hit(
                        caller,
                        namespace=str(item.get("namespace") or ""),
                        agent_id=str(item.get("agent_id") or ""),
                    )
                ]
                rt["graph_context"] = filtered_gc
                out["retrieval_trace"] = rt
            else:
                filtered_gc = [
                    item
                    for item in gc
                    if not isinstance(item, dict)
                    or (
                        not is_quarantined_hit(item)
                        and (
                            not (item.get("namespace") or item.get("agent_id"))
                            or can_caller_read_hit(
                                caller,
                                namespace=str(item.get("namespace") or ""),
                                agent_id=str(item.get("agent_id") or ""),
                            )
                        )
                    )
                ]
                if len(filtered_gc) != len(gc):
                    rt["graph_context"] = filtered_gc
                    out["retrieval_trace"] = rt

    if dropped:
        # Never leak an LLM synthesis derived from unauthorized or quarantined sources.
        out["answer"] = ""

    return out


def error_response(data: dict, **json_kw) -> list[TextContent]:
    """Return a single-element TextContent list with a JSON error payload."""
    return [TextContent(type="text", text=json.dumps(data, **json_kw))]


def success_response(data: dict, **json_kw) -> list[TextContent]:
    """Return a single-element TextContent list with a JSON success payload."""
    json_kw.setdefault("indent", 2)
    return [TextContent(type="text", text=json.dumps(data, **json_kw))]
