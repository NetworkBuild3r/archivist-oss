"""MCP tool handlers — trajectory logging, annotations, ratings, tips, session end."""

import json
import logging

from mcp.types import TextContent, Tool

from archivist.core.rbac import (
    can_read_agent_memory,
    get_namespace_for_agent,
    is_permissive_mode,
)
from archivist.core.trajectory import (
    add_annotation,
    add_rating,
    attribute_decisions,
    extract_tips,
    get_annotations,
    get_rating_summary,
    log_trajectory,
    search_tips,
    session_end_summary,
)
from archivist.security.firewall import screen_and_sanitize
from archivist.security.trust_tiers import TrustTier

from ._common import (
    error_response,
    is_caller_admin_or_owner,
    require_caller,
    require_rbac,
    resolve_caller,
    success_response,
)
from .tools_storage import _handle_store

logger = logging.getLogger("archivist.mcp")

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

TOOLS: list[Tool] = [
    Tool(
        name="archivist_log_trajectory",
        description=(
            "Log an execution trajectory (task + actions + outcome). "
            "Optionally include memory_ids_used so outcome-aware retrieval can boost/warn linked memories. "
            "Auto-extracts actionable tips via LLM post-mortem."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "Agent that executed the trajectory"},
                "task_description": {
                    "type": "string",
                    "description": "What the agent was trying to accomplish",
                },
                "actions": {
                    "type": "array",
                    "items": {"oneOf": [{"type": "object"}, {"type": "string"}]},
                    "description": 'Ordered list of actions taken. Each item can be a string or an object, e.g. ["searched for X"] or [{"action": "search", "result": "found X"}]',
                },
                "outcome": {
                    "type": "string",
                    "enum": ["success", "partial", "failure", "unknown"],
                    "description": "Overall outcome of the task",
                },
                "outcome_score": {
                    "type": "number",
                    "description": "Optional 0.0-1.0 quality score",
                },
                "memory_ids_used": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Memory point IDs that informed decisions during this trajectory",
                },
                "session_id": {
                    "type": "string",
                    "description": "Session grouping key (optional)",
                    "default": "",
                },
            },
            "required": ["agent_id", "task_description", "actions", "outcome"],
        },
    ),
    Tool(
        name="archivist_annotate",
        description=(
            "Add a quality annotation or note to a memory point. "
            "Use to record observations about memory accuracy, relevance, or staleness."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "memory_id": {"type": "string", "description": "Qdrant point ID to annotate"},
                "agent_id": {"type": "string", "description": "Annotating agent"},
                "content": {"type": "string", "description": "Annotation text"},
                "annotation_type": {
                    "type": "string",
                    "enum": ["note", "correction", "stale", "verified", "quality"],
                    "description": "Type of annotation",
                    "default": "note",
                },
                "quality_score": {
                    "type": "number",
                    "description": "Optional 0.0-1.0 quality assessment",
                },
            },
            "required": ["memory_id", "agent_id", "content"],
        },
    ),
    Tool(
        name="archivist_rate",
        description=(
            "Rate a memory as helpful (+1) or unhelpful (-1). "
            "Ratings feed into analytics and can inform future retrieval ranking."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "memory_id": {"type": "string", "description": "Qdrant point ID to rate"},
                "agent_id": {"type": "string", "description": "Rating agent"},
                "rating": {
                    "type": "integer",
                    "enum": [-1, 1],
                    "description": "+1 (helpful) or -1 (unhelpful)",
                },
                "context": {
                    "type": "string",
                    "description": "Optional context for the rating",
                    "default": "",
                },
            },
            "required": ["memory_id", "agent_id", "rating"],
        },
    ),
    Tool(
        name="archivist_tips",
        description=(
            "Retrieve actionable tips extracted from past trajectories. "
            "Tips are categorized as strategy, recovery, or optimization."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "Agent whose tips to retrieve"},
                "category": {
                    "type": "string",
                    "enum": ["strategy", "recovery", "optimization", ""],
                    "description": "Filter by tip category (optional)",
                    "default": "",
                },
                "limit": {"type": "integer", "description": "Max tips to return", "default": 10},
            },
            "required": ["agent_id"],
        },
    ),
    Tool(
        name="archivist_session_end",
        description=(
            "Summarize a work session into a durable memory. "
            "Aggregates all trajectories logged under a session_id and produces a concise summary."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "Agent whose session to summarize"},
                "session_id": {"type": "string", "description": "Session identifier to summarize"},
                "store_as_memory": {
                    "type": "boolean",
                    "description": "If true, also store the summary as a durable memory via archivist_store",
                    "default": True,
                },
            },
            "required": ["agent_id", "session_id"],
        },
    ),
]

# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


def _normalize_actions(raw: list) -> list[dict]:
    """Accept both string and dict items — normalise strings to {"action": s}."""
    return [a if isinstance(a, dict) else {"action": str(a)} for a in raw]


def _screen_trajectory_text(value: str, field_name: str) -> tuple[str, list[TextContent] | None]:
    """Screen trajectory/annotation/rating text via MemoryFirewall (INIT-037/SPEC-005)."""
    text = str(value or "")
    if not text.strip():
        return text, None
    fw = screen_and_sanitize(text, trust_tier=TrustTier.T1_AGENT)
    if fw.quarantined or not fw.allowed:
        reasons = ", ".join(fw.quarantine_reasons) or "policy_blocked"
        return "", error_response(
            {
                "error": "firewall_quarantined",
                "reason": f"Field '{field_name}' blocked by MemoryFirewall ({reasons})",
            }
        )
    return fw.text, None


async def _authorize_memory_target(caller: str, memory_id: str) -> list[TextContent] | None:
    """Verify caller has write access to *memory_id*'s owning namespace in strict mode."""
    if is_permissive_mode():
        return None
    from archivist.app.lineage import resolve_memory_namespace

    try:
        mem_ns = (await resolve_memory_namespace(memory_id) or "").strip()
    except Exception:
        mem_ns = ""
    if mem_ns:
        return require_rbac(caller, "write", mem_ns)
    return None


async def _handle_log_trajectory(arguments: dict) -> list[TextContent]:
    """Log a trajectory, run attribution + tip extraction."""
    caller = resolve_caller(arguments)
    if err := require_caller(caller):
        return err

    agent_id = (arguments.get("agent_id") or "").strip() or caller
    if not is_permissive_mode():
        if agent_id != caller and not is_caller_admin_or_owner(caller):
            return error_response(
                {
                    "error": "access_denied",
                    "reason": f"Agent '{caller}' cannot log trajectories for agent '{agent_id}'",
                }
            )
        target_ns = get_namespace_for_agent(agent_id)
        if denied := require_rbac(caller, "write", target_ns):
            return denied

    task_desc, fw_err = _screen_trajectory_text(
        arguments.get("task_description", ""), "task_description"
    )
    if fw_err:
        return fw_err

    sanitized_actions: list[dict] = []
    for idx, act in enumerate(_normalize_actions(arguments["actions"])):
        clean_act = dict(act)
        for key in ("action", "result", "detail", "observation", "error"):
            if key in clean_act and isinstance(clean_act[key], str):
                clean_val, fw_err = _screen_trajectory_text(clean_act[key], f"actions[{idx}].{key}")
                if fw_err:
                    return fw_err
                clean_act[key] = clean_val
        sanitized_actions.append(clean_act)

    result = await log_trajectory(
        agent_id=agent_id,
        task_description=task_desc,
        actions=sanitized_actions,
        outcome=arguments["outcome"],
        outcome_score=arguments.get("outcome_score"),
        memory_ids_used=arguments.get("memory_ids_used"),
        session_id=arguments.get("session_id", ""),
        metadata=arguments.get("metadata"),
    )
    traj_id = result["trajectory_id"]

    mem_ids = arguments.get("memory_ids_used")
    attributions = []
    if mem_ids:
        try:
            attributions = await attribute_decisions(traj_id)
        except Exception as e:
            logger.warning("Attribution failed for trajectory %s: %s", traj_id, e)

    tips = []
    try:
        tips = await extract_tips(traj_id)
    except Exception as e:
        logger.warning("Tip extraction failed for trajectory %s: %s", traj_id, e)

    from archivist.core.audit import log_memory_event

    await log_memory_event(
        agent_id=agent_id,
        action="log_trajectory",
        memory_id=traj_id,
        namespace=get_namespace_for_agent(agent_id),
        text_hash="",
        metadata={"outcome": arguments["outcome"], "tips_extracted": len(tips)},
    )

    return success_response({**result, "attributions": attributions, "tips": tips}, default=str)


async def _handle_annotate(arguments: dict) -> list[TextContent]:
    """Add a quality annotation to a memory point."""
    caller = resolve_caller(arguments)
    if err := require_caller(caller):
        return err

    agent_id = (arguments.get("agent_id") or "").strip() or caller
    memory_id = str(arguments.get("memory_id") or "").strip()
    if not is_permissive_mode():
        if agent_id != caller and not is_caller_admin_or_owner(caller):
            return error_response(
                {
                    "error": "access_denied",
                    "reason": f"Agent '{caller}' cannot annotate as agent '{agent_id}'",
                }
            )
        if denied := require_rbac(caller, "write", get_namespace_for_agent(agent_id)):
            return denied
        if mem_denied := await _authorize_memory_target(caller, memory_id):
            return mem_denied

    clean_content, fw_err = _screen_trajectory_text(arguments.get("content", ""), "content")
    if fw_err:
        return fw_err

    ann_id = await add_annotation(
        memory_id=memory_id,
        agent_id=agent_id,
        content=clean_content,
        annotation_type=arguments.get("annotation_type", "note"),
        quality_score=arguments.get("quality_score"),
    )

    from archivist.core.audit import log_memory_event

    await log_memory_event(
        agent_id=agent_id,
        action="annotate",
        memory_id=memory_id,
        namespace="",
        text_hash="",
        metadata={"annotation_id": ann_id, "type": arguments.get("annotation_type", "note")},
    )

    return success_response(
        {
            "annotation_id": ann_id,
            "memory_id": memory_id,
            "annotations": await get_annotations(memory_id),
        },
        default=str,
    )


async def _handle_rate(arguments: dict) -> list[TextContent]:
    """Rate a memory as helpful or unhelpful."""
    caller = resolve_caller(arguments)
    if err := require_caller(caller):
        return err

    agent_id = (arguments.get("agent_id") or "").strip() or caller
    memory_id = str(arguments.get("memory_id") or "").strip()
    if not is_permissive_mode():
        if agent_id != caller and not is_caller_admin_or_owner(caller):
            return error_response(
                {
                    "error": "access_denied",
                    "reason": f"Agent '{caller}' cannot rate as agent '{agent_id}'",
                }
            )
        if denied := require_rbac(caller, "write", get_namespace_for_agent(agent_id)):
            return denied
        if mem_denied := await _authorize_memory_target(caller, memory_id):
            return mem_denied

    clean_context, fw_err = _screen_trajectory_text(arguments.get("context", ""), "context")
    if fw_err:
        return fw_err

    rating_id = await add_rating(
        memory_id=memory_id,
        agent_id=agent_id,
        rating=arguments["rating"],
        context=clean_context,
    )

    from archivist.core.audit import log_memory_event

    await log_memory_event(
        agent_id=agent_id,
        action="rate",
        memory_id=memory_id,
        namespace="",
        text_hash="",
        metadata={"rating_id": rating_id, "rating": arguments["rating"]},
    )

    summary = await get_rating_summary(memory_id)
    return success_response({"rating_id": rating_id, **summary})


async def _handle_tips(arguments: dict) -> list[TextContent]:
    """Retrieve tips from past trajectories."""
    caller = resolve_caller(arguments)
    if err := require_caller(caller):
        return err

    agent_id = (arguments.get("agent_id") or "").strip() or caller
    if not is_permissive_mode():
        if not can_read_agent_memory(caller, agent_id):
            return error_response(
                {
                    "error": "access_denied",
                    "reason": f"Agent '{caller}' lacks read access to tips for agent '{agent_id}'",
                }
            )

    tips = await search_tips(
        agent_id=agent_id,
        category=arguments.get("category", ""),
        limit=arguments.get("limit", 10),
    )
    return success_response(
        {
            "agent_id": agent_id,
            "tips": tips,
            "count": len(tips),
        },
        default=str,
    )


async def _handle_session_end(arguments: dict) -> list[TextContent]:
    """Summarize a session and optionally store as durable memory."""
    caller = resolve_caller(arguments)
    if err := require_caller(caller):
        return err

    agent_id = (arguments.get("agent_id") or "").strip() or caller
    session_id = arguments["session_id"]

    if not is_permissive_mode():
        if agent_id != caller and not is_caller_admin_or_owner(caller):
            return error_response(
                {
                    "error": "access_denied",
                    "reason": f"Agent '{caller}' cannot close session for agent '{agent_id}'",
                }
            )
        if denied := require_rbac(caller, "write", get_namespace_for_agent(agent_id)):
            return denied

    result = await session_end_summary(
        agent_id=agent_id,
        session_id=session_id,
    )

    if result.get("error"):
        return error_response(result)

    store = arguments.get("store_as_memory", True)
    stored_id = None
    if store and result.get("summary"):
        store_result = await _handle_store(
            {
                "text": f"[Session summary — {session_id}]\n{result['summary']}",
                "agent_id": agent_id,
                "importance_score": 0.8,
            }
        )
        try:
            stored_data = json.loads(store_result[0].text)
            stored_id = stored_data.get("memory_id")
        except (json.JSONDecodeError, IndexError, AttributeError, TypeError) as exc:
            logger.warning("session_end: failed to parse summary store response: %s", exc)

    # Flush ephemeral session store: persist promoted entries when store=True
    flushed_ids: list[str] = []
    try:
        from archivist.retrieval.session_store import get_session_store

        _ss = get_session_store()
        entries = _ss.flush(agent_id, session_id)
        persist = arguments.get("persist_ephemeral", True)
        if persist and entries:
            for entry in entries:
                if not entry.get("promoted"):
                    continue
                ep_result = await _handle_store(
                    {
                        "text": f"[Ephemeral session note — {session_id}/{entry['key']}]\n{entry['value']}",
                        "agent_id": agent_id,
                        "importance_score": 0.6,
                    }
                )
                try:
                    ep_data = json.loads(ep_result[0].text)
                    ep_id = ep_data.get("memory_id")
                    if ep_id:
                        flushed_ids.append(ep_id)
                except (json.JSONDecodeError, IndexError, AttributeError, TypeError) as exc:
                    logger.warning(
                        "session_end: failed to parse ephemeral store response for %s: %s",
                        entry.get("key"),
                        exc,
                    )
    except Exception as _se:
        logger.warning("session_store flush failed: %s", _se)

    result["stored_memory_id"] = stored_id
    result["flushed_ephemeral_count"] = len(flushed_ids)
    return success_response(result)


# ---------------------------------------------------------------------------
# Handler registry
# ---------------------------------------------------------------------------

HANDLERS: dict[str, object] = {
    "archivist_log_trajectory": _handle_log_trajectory,
    "archivist_annotate": _handle_annotate,
    "archivist_rate": _handle_rate,
    "archivist_tips": _handle_tips,
    "archivist_session_end": _handle_session_end,
}
