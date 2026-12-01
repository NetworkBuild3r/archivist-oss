"""MCP tool handlers — high-level context assembly and agent handoff (Phase 4)."""

from __future__ import annotations

import dataclasses
import logging

from mcp.types import TextContent, Tool

from ._common import (
    can_caller_read_hit,
    error_response,
    is_unrestricted_owner,
    readable_namespaces_for_caller,
    require_caller,
    require_rbac,
    resolve_caller,
    success_response,
)

logger = logging.getLogger("archivist.mcp")

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

TOOLS: list[Tool] = [
    Tool(
        name="archivist_get_context",
        description=(
            "Assemble token-budgeted, tier-aware context for an agent task in a single call. "
            "Replaces the pattern of calling archivist_search + archivist_tips + archivist_context_check "
            "separately. Returns a stable recall payload with canonical "
            "memories[{id,text,score,provenance}] (usable text when hits exist; empty memories[] is "
            "success when nothing matches — cite-or-refuse, do not invent). "
            "mode=normal (default) uses a tighter coach-oriented token budget; "
            "mode=bootstrap returns a compact session-start payload (~200–400 tokens: identity, "
            "critical pointers, map slice) without promoting archivist_wake_up into core. "
            "Legacy sources/answer keys, ranked chunks packed to max_tokens, graph facts, and tips "
            "remain. Pre-rank filters omit suppressed/superseded; optional "
            "subject/purpose/sensitivity narrow within the namespace. "
            "Metadata includes token savings, tier distribution, and safe provenance IDs. "
            "Explicit max_tokens always overrides the mode default."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "agent_id": {
                    "type": "string",
                    "description": "The agent requesting context (required).",
                },
                "task_description": {
                    "type": "string",
                    "description": "The agent's current task or query.",
                },
                "mode": {
                    "type": "string",
                    "description": (
                        "'normal' (default) — budgeted turn recall; "
                        "'bootstrap' — compact session-start identity/pointers/map "
                        "(INIT-004/SPEC-004)."
                    ),
                    "default": "normal",
                    "enum": ["normal", "bootstrap"],
                },
                "max_tokens": {
                    "type": "integer",
                    "description": (
                        "Hard token budget for packed context. Defaults: 2000 (normal), "
                        "400 (bootstrap). Explicit values always win."
                    ),
                },
                "namespace": {
                    "type": "string",
                    "description": "Restrict retrieval to this namespace (RBAC-gated when set).",
                    "default": "",
                },
                "subject": {
                    "type": "string",
                    "description": "Optional pre-rank subject filter (exact). Narrows within namespace.",
                    "default": "",
                },
                "purpose": {
                    "type": "string",
                    "description": "Optional pre-rank purpose filter. Empty = no purpose restriction.",
                    "default": "",
                },
                "sensitivity": {
                    "type": "string",
                    "description": "Optional pre-rank sensitivity filter.",
                    "default": "",
                },
                "tier_policy": {
                    "type": "string",
                    "description": "'adaptive' (default), 'l0_first', or 'l2_first'.",
                    "default": "adaptive",
                    "enum": ["adaptive", "l0_first", "l2_first"],
                },
                "include_graph": {
                    "type": "boolean",
                    "description": "Include entity facts from the knowledge graph (default true).",
                    "default": True,
                },
                "include_tips": {
                    "type": "boolean",
                    "description": "Include procedural tips for this agent (default true).",
                    "default": True,
                },
                "extra_memory_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Pin additional memory IDs into the context window (e.g. from a handoff packet).",
                },
                "format_for_prompt": {
                    "type": "boolean",
                    "description": "When true, also return a pre-formatted prompt string (default false).",
                    "default": False,
                },
            },
            "required": ["agent_id", "task_description"],
        },
    ),
    Tool(
        name="archivist_handoff",
        description=(
            "Package an agent session's goals, progress, key memories, and ephemeral notes "
            "into a HandoffPacket for transfer to another agent. "
            "Call this at the end of a session when handing off to a peer or successor agent. "
            "The receiving agent should call archivist_receive_handoff with the returned packet."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "agent_id": {
                    "type": "string",
                    "description": "The agent initiating the handoff (sender).",
                },
                "session_id": {
                    "type": "string",
                    "description": "The session ID being handed off.",
                },
                "receiving_agent_id": {
                    "type": "string",
                    "description": "The agent ID that will receive this handoff.",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Token budget for the handoff packet (default 4000).",
                    "default": 4000,
                },
                "namespace": {
                    "type": "string",
                    "description": "Namespace scope for knowledge snapshot (empty = global).",
                    "default": "",
                },
            },
            "required": ["agent_id", "session_id", "receiving_agent_id"],
        },
    ),
    Tool(
        name="archivist_receive_handoff",
        description=(
            "Inject a HandoffPacket from a peer agent into the current session's ephemeral memory. "
            "Call this at the start of a session when picking up work from another agent. "
            "Active goals, open questions, and ephemeral notes are injected as session-scoped "
            "memory so they are immediately available to archivist_get_context. "
            "Returns the list of injected keys and pinned memory IDs to pass to archivist_get_context."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "agent_id": {
                    "type": "string",
                    "description": "The receiving agent's ID.",
                },
                "session_id": {
                    "type": "string",
                    "description": "The new session ID for the receiving agent.",
                },
                "handoff_packet": {
                    "type": "object",
                    "description": "The raw JSON object returned by archivist_handoff.",
                },
            },
            "required": ["agent_id", "session_id", "handoff_packet"],
        },
    ),
]


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


async def _handle_get_context(arguments: dict) -> list[TextContent]:
    """Assemble token-budgeted context for one agent query."""
    from archivist.core.rbac import (
        can_read_agent_memory,
        check_access,
        get_namespace_for_agent,
        is_permissive_mode,
    )
    from archivist.retrieval.context_api import (
        RelevantContext,
        format_context_for_prompt,
        get_relevant_context,
        resolve_context_max_tokens,
    )

    caller = resolve_caller(arguments)
    if err := require_caller(caller):
        return err

    agent_id = (arguments.get("agent_id") or "").strip() or caller
    task = (arguments.get("task_description") or "").strip()
    namespace = (arguments.get("namespace") or "").strip()
    mode = (arguments.get("mode") or "normal").strip().lower()
    if mode not in ("normal", "bootstrap"):
        mode = "normal"

    if not task:
        return error_response({"error": "task_description is required"})

    # INIT-004/SPEC-007 M1 + INIT-037/SPEC-001 — always resolve bootstrap home namespace
    # so RBAC is checked unconditionally when mode == "bootstrap".
    if mode == "bootstrap" and not namespace and agent_id:
        namespace = get_namespace_for_agent(agent_id)

    if not is_permissive_mode():
        if agent_id != caller and not can_read_agent_memory(caller, agent_id):
            return error_response(
                {
                    "error": "access_denied",
                    "reason": f"Agent '{caller}' lacks read access for agent '{agent_id}'",
                    "caller_agent_id": caller,
                }
            )

        if namespace:
            denied = require_rbac(caller, "read", namespace)
            if denied:
                return denied
        elif not is_unrestricted_owner(caller):
            readable = readable_namespaces_for_caller(caller)
            if not readable:
                return error_response(
                    {
                        "error": "access_denied",
                        "reason": f"Agent '{caller}' lacks read permission for any namespace",
                        "caller_agent_id": caller,
                    }
                )
            concrete = [ns for ns in readable if not any(ch in ns for ch in "*?[")]
            if len(readable) == 1 and len(concrete) == 1:
                namespace = concrete[0]
            else:
                home_ns = get_namespace_for_agent(agent_id)
                if home_ns and check_access(caller, "read", home_ns).allowed:
                    namespace = home_ns
    elif namespace:
        denied = require_rbac(caller, "read", namespace)
        if denied:
            return denied

    # Explicit max_tokens wins; omitted → mode default (INIT-004/SPEC-004)
    raw_max = arguments.get("max_tokens")
    explicit_max: int | None
    if raw_max is None or raw_max == "":
        explicit_max = None
    else:
        try:
            explicit_max = int(raw_max)
        except (TypeError, ValueError):
            return error_response({"error": "max_tokens must be an integer"})

    budget = resolve_context_max_tokens(mode=mode, max_tokens=explicit_max)

    try:
        ctx: RelevantContext = await get_relevant_context(
            agent_id=agent_id,
            task_description=task,
            max_tokens=budget,
            namespace=namespace,
            tier_policy=(arguments.get("tier_policy") or "adaptive"),
            include_graph=bool(arguments.get("include_graph", True)),
            include_tips=bool(arguments.get("include_tips", True)),
            extra_memory_ids=arguments.get("extra_memory_ids") or [],
            subject=(arguments.get("subject") or ""),
            purpose=(arguments.get("purpose") or ""),
            sensitivity=(arguments.get("sensitivity") or ""),
            mode=mode,
        )
    except Exception:
        logger.exception("archivist_get_context failed")
        return error_response({"error": "internal_error", "message": "Context retrieval failed"})

    sources = list(ctx.sources)
    memories = list(ctx.memories)
    provenance = list(ctx.provenance)
    answer = ctx.answer
    graph_facts = list(ctx.graph_facts)

    # SECFIND-013: always exclude quarantined memories from default context reads.
    def _is_quarantined_memory_dict(m: dict) -> bool:
        raw_prov = m.get("provenance")
        prov = raw_prov if isinstance(raw_prov, dict) else {}
        return bool(m.get("quarantined") or prov.get("quarantined")) or (
            str(m.get("trust_tier") or prov.get("trust_tier") or "") == "T3_QUARANTINED"
        )

    quarantined_ids = {
        str(m.get("id") or "")
        for m in memories
        if isinstance(m, dict) and _is_quarantined_memory_dict(m)
    }
    if quarantined_ids:
        sources = [c for c in sources if c.memory_id not in quarantined_ids]
        memories = [
            m for m in memories if isinstance(m, dict) and not _is_quarantined_memory_dict(m)
        ]
        provenance = [pid for pid in provenance if pid not in quarantined_ids]
        answer = ""

    if not is_permissive_mode():
        filtered_sources = [
            c
            for c in sources
            if can_caller_read_hit(caller, namespace=c.namespace, agent_id=c.agent_id)
        ]
        filtered_memories = []
        for m in memories:
            if not isinstance(m, dict):
                continue
            raw_prov = m.get("provenance")
            prov = raw_prov if isinstance(raw_prov, dict) else {}
            m_ns = str(m.get("namespace") or prov.get("namespace") or "")
            m_aid = str(m.get("agent_id") or prov.get("agent_id") or prov.get("agent") or "")
            if can_caller_read_hit(caller, namespace=m_ns, agent_id=m_aid):
                filtered_memories.append(m)
        if len(filtered_sources) != len(sources) or len(filtered_memories) != len(memories):
            sources = filtered_sources
            memories = filtered_memories
            allowed_ids = {c.memory_id for c in sources} | {
                str(m.get("id") or "") for m in memories
            }
            provenance = [pid for pid in provenance if pid in allowed_ids]
            answer = ""
        # SECFIND-012: unscoped graph_facts come from a global graph query and lack
        # per-fact namespace attribution — unconditionally clear for non-owners.
        if not namespace and not is_unrestricted_owner(caller):
            graph_facts = []

    payload: dict = {
        "agent_id": agent_id,
        "task_description": task,
        "mode": ctx.mode or mode,
        "answer": answer,
        # INIT-003/SPEC-005 — canonical stable recall shape
        # INIT-004/SPEC-004 — empty memories[] is success (GR-CE-003)
        "memories": memories,
        "sources": [
            {
                "memory_id": c.memory_id,
                "text": c.text,
                "score": round(c.score, 4),
                "tier": c.tier,
                "file_path": c.file_path,
                "date": c.date,
                "agent_id": c.agent_id,
            }
            for c in sources
        ],
        "graph_facts": graph_facts,
        "tips": ctx.tips,
        # Safe id list only — never secrets
        "provenance": provenance,
        "context_status": {
            "mode": ctx.mode or mode,
            "total_tokens": ctx.total_tokens,
            "budget_tokens": ctx.budget_tokens,
            "over_budget": ctx.over_budget,
            "tier_distribution": ctx.tier_distribution,
            "token_savings_pct": round(ctx.token_savings_pct, 1),
            "pack_policy": ctx.pack_policy,
        },
    }

    if arguments.get("format_for_prompt"):
        from dataclasses import replace

        # SECFIND-012: always format the post-filtered context, never the raw ctx.
        filtered_ctx = replace(
            ctx,
            answer=answer,
            sources=sources,
            graph_facts=graph_facts,
            provenance=provenance,
            memories=memories,
        )
        payload["prompt_text"] = format_context_for_prompt(filtered_ctx)

    return success_response(payload, default=str)


async def _handle_handoff(arguments: dict) -> list[TextContent]:
    """Create a HandoffPacket for agent-to-agent task transfer."""
    from archivist.core.rbac import (
        can_read_agent_memory,
        get_namespace_for_agent,
        is_permissive_mode,
    )
    from archivist.retrieval.context_api import HandoffPacket, create_handoff_packet

    caller = resolve_caller(arguments)
    if err := require_caller(caller):
        return err

    agent_id = (arguments.get("agent_id") or "").strip() or caller
    session_id = (arguments.get("session_id") or "").strip()
    receiving = (arguments.get("receiving_agent_id") or "").strip()
    namespace = (arguments.get("namespace") or "").strip()

    if not session_id:
        return error_response({"error": "session_id is required"})
    if not receiving:
        return error_response({"error": "receiving_agent_id is required"})

    effective_ns = namespace
    if not is_permissive_mode():
        if agent_id != caller and not can_read_agent_memory(caller, agent_id):
            return error_response(
                {
                    "error": "access_denied",
                    "reason": f"Agent '{caller}' lacks read access for agent '{agent_id}'",
                    "caller_agent_id": caller,
                }
            )
        effective_ns = namespace or get_namespace_for_agent(agent_id)
        if denied := require_rbac(caller, "read", effective_ns):
            return denied

    try:
        packet: HandoffPacket = await create_handoff_packet(
            agent_id=agent_id,
            session_id=session_id,
            receiving_agent_id=receiving,
            max_tokens=int(arguments.get("max_tokens") or 4000),
            namespace=effective_ns,
        )
    except Exception:
        logger.exception("archivist_handoff failed")
        return error_response({"error": "internal_error", "message": "Handoff creation failed"})

    return success_response(dataclasses.asdict(packet), default=str)


def _screen_handoff_text(value: str, field_name: str) -> tuple[str, str | None]:
    """Run MemoryFirewall over a handoff text field; return (sanitized, reject_reason)."""
    from archivist.security.firewall import screen_and_sanitize
    from archivist.security.trust_tiers import TrustTier

    text = str(value or "")
    if not text.strip():
        return text, None
    fw = screen_and_sanitize(text, trust_tier=TrustTier.T2_EXTERNAL)
    if fw.quarantined or not fw.allowed:
        reasons = ", ".join(fw.quarantine_reasons) or "policy_blocked"
        return "", f"Handoff field '{field_name}' blocked by MemoryFirewall ({reasons})"
    return fw.text, None


async def _handle_receive_handoff(arguments: dict) -> list[TextContent]:
    """Inject a HandoffPacket into the receiving agent's ephemeral session memory."""
    from archivist.core.rbac import get_namespace_for_agent, is_permissive_mode
    from archivist.retrieval.context_api import HandoffPacket, receive_handoff_packet

    caller = resolve_caller(arguments)
    if err := require_caller(caller):
        return err

    agent_id = (arguments.get("agent_id") or "").strip() or caller
    session_id = (arguments.get("session_id") or "").strip()
    raw_packet = arguments.get("handoff_packet") or {}

    if not session_id:
        return error_response({"error": "session_id is required"})
    if not raw_packet or not isinstance(raw_packet, dict):
        return error_response({"error": "handoff_packet is required"})

    if not is_permissive_mode():
        target_ns = get_namespace_for_agent(agent_id)
        if denied := require_rbac(caller, "write", target_ns):
            return denied
        pkt_to = str(raw_packet.get("to_agent") or "").strip()
        if pkt_to and pkt_to != agent_id:
            return error_response(
                {
                    "error": "access_denied",
                    "reason": (
                        f"Handoff packet target '{pkt_to}' does not match receiving agent '{agent_id}'"
                    ),
                    "caller_agent_id": caller,
                }
            )

    summary, reject = _screen_handoff_text(raw_packet.get("session_summary", ""), "session_summary")
    if reject:
        return error_response({"error": "firewall_quarantined", "reason": reject})

    sanitized_goals: list[str] = []
    for idx, goal in enumerate(raw_packet.get("active_goals", []) or []):
        clean, reject = _screen_handoff_text(str(goal), f"active_goals[{idx}]")
        if reject:
            return error_response({"error": "firewall_quarantined", "reason": reject})
        sanitized_goals.append(clean)

    sanitized_questions: list[str] = []
    for idx, q in enumerate(raw_packet.get("open_questions", []) or []):
        clean, reject = _screen_handoff_text(str(q), f"open_questions[{idx}]")
        if reject:
            return error_response({"error": "firewall_quarantined", "reason": reject})
        sanitized_questions.append(clean)

    sanitized_notes: list[dict] = []
    for idx, note in enumerate(raw_packet.get("ephemeral_notes", []) or []):
        if not isinstance(note, dict):
            continue
        clean_val, reject = _screen_handoff_text(
            str(note.get("value", "")), f"ephemeral_notes[{idx}].value"
        )
        if reject:
            return error_response({"error": "firewall_quarantined", "reason": reject})
        clean_note = dict(note)
        clean_note["value"] = clean_val
        sanitized_notes.append(clean_note)

    raw_snapshot = raw_packet.get("knowledge_snapshot", {})
    sanitized_snapshot = dict(raw_snapshot) if isinstance(raw_snapshot, dict) else {}
    if isinstance(sanitized_snapshot.get("facts"), list):
        clean_facts: list[str] = []
        for idx, fact in enumerate(sanitized_snapshot["facts"]):
            clean_fact, reject = _screen_handoff_text(str(fact), f"knowledge_snapshot.facts[{idx}]")
            if reject:
                return error_response({"error": "firewall_quarantined", "reason": reject})
            clean_facts.append(clean_fact)
        sanitized_snapshot["facts"] = clean_facts

    try:
        packet = HandoffPacket(
            from_agent=raw_packet.get("from_agent", ""),
            to_agent=raw_packet.get("to_agent", agent_id),
            session_summary=summary,
            active_goals=sanitized_goals,
            open_questions=sanitized_questions,
            key_memory_ids=raw_packet.get("key_memory_ids", []),
            knowledge_snapshot=sanitized_snapshot,
            token_count=raw_packet.get("token_count", 0),
            created_at=raw_packet.get("created_at", ""),
            ephemeral_notes=sanitized_notes,
        )
        result = await receive_handoff_packet(
            packet=packet,
            receiving_agent_id=agent_id,
            session_id=session_id,
        )
    except Exception:
        logger.exception("archivist_receive_handoff failed")
        return error_response({"error": "internal_error", "message": "Handoff receive failed"})

    return success_response(result, default=str)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

HANDLERS: dict[str, object] = {
    "archivist_get_context": _handle_get_context,
    "archivist_handoff": _handle_handoff,
    "archivist_receive_handoff": _handle_receive_handoff,
}
