"""MCP tool handlers — core search and retrieval."""

import asyncio
import logging
from datetime import UTC

from mcp.types import TextContent, Tool

from archivist.core.archivist_uri import memory_uri
from archivist.core.rbac import (
    can_read_agent_memory,
    check_access,
    filter_agents_for_read,
    get_namespace_for_agent,
    is_permissive_mode,
)
from archivist.retrieval.rlm_retriever import recursive_retrieve, search_vectors
from archivist.storage.compressed_index import (
    build_namespace_index_payload,
    cache_wake_up,
    format_wake_up_text,
    get_cached_wake_up,
)
from archivist.storage.graph import (
    add_entity_alias,
    get_entity_facts,
    get_entity_relationships,
    search_entities,
)
from archivist.storage.graph_retrieval import detect_contradictions, get_entity_brief

from ._common import (
    can_caller_read_hit,
    error_response,
    filter_retrieval_result_for_caller,
    is_quarantined_hit,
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
        name="archivist_search",
        description=(
            "Semantic search across agent memories with RLM recursive retrieval. "
            "Supports fleet-wide search or a list of agent_ids (multi-agent memory). "
            "Set caller_agent_id when reading other agents' memories so RBAC can apply. "
            "Returns a stable recall payload: canonical memories[{id,text,score,provenance}] "
            "with usable text when hits exist (answer may be empty when refine=false), "
            "plus legacy sources/answer keys. Pre-rank filters omit suppressed/superseded "
            "memories; optional subject/purpose/sensitivity narrow within the namespace."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query"},
                "agent_id": {
                    "type": "string",
                    "description": "Filter to one agent's memories (optional)",
                    "default": "",
                },
                "agent_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Search only these agents' memories (OR). Omit for fleet-wide or use agent_id for a single agent.",
                },
                "caller_agent_id": {
                    "type": "string",
                    "description": "Identity of the invoking agent — used for RBAC when reading others' namespaces. Defaults to agent_id if set.",
                },
                "namespace": {
                    "type": "string",
                    "description": "Memory namespace to search (optional, auto-detect from agent_id). When set, results are hard-scoped to this tenant.",
                    "default": "",
                },
                "team": {
                    "type": "string",
                    "description": "Filter by team (optional)",
                    "default": "",
                },
                "subject": {
                    "type": "string",
                    "description": "Optional pre-rank subject filter (exact). Narrows within namespace; cannot widen tenants.",
                    "default": "",
                },
                "purpose": {
                    "type": "string",
                    "description": "Optional pre-rank purpose filter. Empty = no purpose restriction within namespace.",
                    "default": "",
                },
                "sensitivity": {
                    "type": "string",
                    "description": "Optional pre-rank sensitivity filter (e.g. standard, sensitive).",
                    "default": "",
                },
                "refine": {
                    "type": "boolean",
                    "description": "Use LLM refinement for higher quality (slower). Default false. When false, answer may be empty — use memories[].text.",
                    "default": False,
                },
                "limit": {
                    "type": "integer",
                    "description": "Max chunks to refine/synthesize after retrieval",
                    "default": 20,
                },
                "min_score": {
                    "type": "number",
                    "description": "Minimum vector similarity (0–1). Overrides RETRIEVAL_THRESHOLD for this call; omit to use env default. Use 0 to disable filtering.",
                },
                "tier": {
                    "type": "string",
                    "enum": ["l0", "l1", "l2"],
                    "description": "Context tier: l0 (abstract ~100 tokens), l1 (overview ~500 tokens), l2 (full detail). Default l2.",
                    "default": "l2",
                },
                "date_from": {
                    "type": "string",
                    "description": "ISO date lower bound (inclusive), e.g. 2026-01-01",
                    "default": "",
                },
                "date_to": {
                    "type": "string",
                    "description": "ISO date upper bound (inclusive)",
                    "default": "",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Approximate token budget for context returned (caps chunk count). Omit for unlimited.",
                },
                "memory_type": {
                    "type": "string",
                    "enum": ["experience", "skill", "general", ""],
                    "description": "Filter by memory type: experience, skill, or general. Omit for all types.",
                    "default": "",
                },
                "actor_type": {
                    "type": "string",
                    "enum": ["agent", "human", "system", "tool", ""],
                    "description": "Filter by actor type. Omit for all types.",
                    "default": "",
                },
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="archivist_recall",
        description=(
            "Graph-based multi-hop recall. Finds entities and their relationships/facts. "
            "Use for questions like 'What do we know about X?' or 'How does X relate to Y?'. "
            "Use as_of to see facts valid at a specific date."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "entity": {"type": "string", "description": "Entity name to look up"},
                "related_to": {
                    "type": "string",
                    "description": "Optional second entity to find connections",
                    "default": "",
                },
                "as_of": {
                    "type": "string",
                    "description": "ISO date (YYYY-MM-DD) — only return facts valid at this date. Omit for current facts.",
                    "default": "",
                },
                "agent_id": {
                    "type": "string",
                    "description": "Calling agent for RBAC (optional)",
                    "default": "",
                },
                "caller_agent_id": {
                    "type": "string",
                    "description": "Identity for read access checks (defaults to agent_id). Required when RBAC namespaces are configured.",
                },
                "namespace": {
                    "type": "string",
                    "description": "Memory namespace scope (optional)",
                    "default": "",
                },
            },
            "required": ["entity"],
        },
    ),
    Tool(
        name="archivist_timeline",
        description=(
            "Get a chronological timeline of memories about a topic. "
            "Use for questions like 'What happened with X over the last 2 weeks?'. "
            "Use as_of to anchor the timeline to a specific date."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Topic to build timeline for"},
                "agent_id": {
                    "type": "string",
                    "description": "Filter to specific agent (optional)",
                    "default": "",
                },
                "caller_agent_id": {
                    "type": "string",
                    "description": "Invoker identity for RBAC (defaults to agent_id when set).",
                },
                "namespace": {
                    "type": "string",
                    "description": "Memory namespace to search (optional)",
                    "default": "",
                },
                "days": {
                    "type": "integer",
                    "description": "How many days back to search",
                    "default": 14,
                },
                "as_of": {
                    "type": "string",
                    "description": "ISO date (YYYY-MM-DD) — anchor the timeline to this date for entity facts. Omit for current.",
                    "default": "",
                },
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="archivist_insights",
        description=(
            "Get curated cross-agent insights for a topic. "
            "Searches across all accessible namespaces to find shared knowledge and patterns."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Topic to get insights on"},
                "agent_id": {
                    "type": "string",
                    "description": "Calling agent for RBAC (optional)",
                    "default": "",
                },
                "caller_agent_id": {
                    "type": "string",
                    "description": "Invoker identity for RBAC when reading cross-agent insights (defaults to agent_id).",
                },
                "namespace": {
                    "type": "string",
                    "description": "Namespace scope (optional)",
                    "default": "",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max insights to return",
                    "default": 10,
                },
            },
            "required": ["topic"],
        },
    ),
    Tool(
        name="archivist_deref",
        description=(
            "Dereference a memory point by ID. Returns the full L2 text and metadata for a specific memory. "
            "Use after an L0/L1 search to get full detail on a relevant hit."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "memory_id": {"type": "string", "description": "Qdrant point ID to retrieve"},
                "agent_id": {
                    "type": "string",
                    "description": "Calling agent for RBAC",
                    "default": "",
                },
            },
            "required": ["memory_id"],
        },
    ),
    Tool(
        name="archivist_index",
        # INIT-004/SPEC-003 — progressive-disclosure map (ADR-004 GR-CE-001/002)
        description=(
            "Get a progressive-disclosure MEMORY INDEX map for a namespace (~500 tokens). "
            "Returns JSON {markdown, map}: entity/type pointers + search hints for "
            "discovery — NOT citable evidence. Do not treat the TOC as facts; use "
            "archivist_search / archivist_get_context memories[] for provenance-bearing "
            "recall. No key-fact prose; no synchronous LLM on this path. "
            "Freshness (INIT-003/SPEC-006): rebuilt from the live graph every call "
            "(no TTL cache). After archivist_store, the next index reflects new entities; "
            "store also invalidates the search hot cache (≤ HOT_CACHE_TTL)."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "agent_id": {
                    "type": "string",
                    "description": "Calling agent for RBAC and default namespace resolution",
                },
                "namespace": {
                    "type": "string",
                    "description": "Namespace to index (default: auto-detect)",
                    "default": "",
                },
            },
            "required": ["agent_id"],
        },
    ),
    Tool(
        name="archivist_contradictions",
        description=(
            "Surface contradicting facts about an entity from different agents. "
            "Uses heuristic keyword detection on the knowledge graph."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "entity": {
                    "type": "string",
                    "description": "Entity name to check for contradictions",
                },
                "agent_id": {
                    "type": "string",
                    "description": "Calling agent for RBAC",
                    "default": "",
                },
            },
            "required": ["entity"],
        },
    ),
    Tool(
        name="archivist_entity_brief",
        description=(
            "Get a structured knowledge card for an entity: all known facts, relationships, "
            "retention class, mention count, timeline. Use for questions like "
            "'What do we know about prod-db-01?' or 'Show me everything about Alice'. "
            "Returns structured data — better than grep through markdown files. "
            "Use as_of to see facts valid at a specific date (e.g. 'What was true on 2025-01-15?')."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "entity": {"type": "string", "description": "Entity name to look up"},
                "add_alias": {
                    "type": "string",
                    "description": "Optional alias to register for this entity (e.g. 'k8s' for 'Kubernetes')",
                    "default": "",
                },
                "as_of": {
                    "type": "string",
                    "description": "ISO date (YYYY-MM-DD) — only return facts valid at this date. Omit for current facts.",
                    "default": "",
                },
                "agent_id": {
                    "type": "string",
                    "description": "Calling agent for RBAC",
                    "default": "",
                },
                "caller_agent_id": {
                    "type": "string",
                    "description": "Invoker identity for RBAC (defaults to agent_id).",
                },
            },
            "required": ["entity"],
        },
    ),
    Tool(
        name="archivist_wake_up",
        description=(
            "Load session context for an agent — identity, critical facts, "
            "and namespace overview in ~200 tokens. Call once at session start "
            "to bootstrap the agent's working memory."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "agent_id": {
                    "type": "string",
                    "description": "Agent identity for namespace resolution and fact scoping",
                },
                "namespace": {
                    "type": "string",
                    "description": "Namespace to load (default: auto-detect from agent_id)",
                    "default": "",
                },
            },
            "required": ["agent_id"],
        },
    ),
]

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _filter_facts_rels_for_caller(caller: str, facts: list[dict], rels: list[dict]):
    """Drop graph rows the caller is not allowed to read (namespace + agent_id)."""
    ff = [
        f
        for f in facts
        if not is_quarantined_hit(f)
        and can_caller_read_hit(
            caller,
            namespace=str(f.get("namespace") or ""),
            agent_id=(f.get("agent_id") or "").strip(),
        )
    ]
    rr = [
        r
        for r in rels
        if not is_quarantined_hit(r)
        and can_caller_read_hit(
            caller,
            namespace=str(r.get("namespace") or ""),
            agent_id=(r.get("agent_id") or "").strip(),
        )
    ]
    return ff, rr


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


async def _handle_search(arguments: dict) -> list[TextContent]:
    agent_id = arguments.get("agent_id", "")
    namespace = arguments.get("namespace", "")

    raw_ids = arguments.get("agent_ids")
    agent_ids: list[str] | None = None
    if raw_ids is not None:
        if isinstance(raw_ids, str):
            agent_ids = [x.strip() for x in raw_ids.split(",") if x.strip()]
        else:
            agent_ids = [str(x).strip() for x in raw_ids if str(x).strip()]

    caller = resolve_caller(arguments)
    if err := require_caller(caller):
        return err

    if namespace:
        denied = require_rbac(caller, "read", namespace)
        if denied:
            return denied

    if agent_ids:
        allowed, denied_list = filter_agents_for_read(caller, agent_ids)
        if not allowed:
            return error_response(
                {
                    "error": "access_denied",
                    "reason": "Caller cannot read any of the requested agents' namespaces",
                    "hint": (
                        f"Use archivist_namespaces(agent_id='{caller}') to see your"
                        " accessible namespaces."
                    ),
                    "denied_agents": denied_list,
                    "caller_agent_id": caller,
                }
            )
        agent_ids = allowed
    elif agent_id:
        allowed, denied_list = filter_agents_for_read(caller, [agent_id])
        if not allowed:
            resolved_ns = get_namespace_for_agent(agent_id)
            return error_response(
                {
                    "error": "access_denied",
                    "reason": (
                        f"Cannot read memories for agent '{agent_id}' — resolved to"
                        f" namespace '{resolved_ns}', caller lacks read access"
                    ),
                    "hint": (
                        f"To search your own namespace, pass namespace='{resolved_ns}'"
                        f" directly instead of agent_id='{agent_id}', or omit agent_id"
                        " entirely."
                    ),
                    "denied_agents": denied_list,
                    "caller_agent_id": caller,
                }
            )

    effective_namespace = namespace
    if not is_permissive_mode() and not effective_namespace and not is_unrestricted_owner(caller):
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
            effective_namespace = concrete[0]

    min_score = arguments.get("min_score")
    threshold = float(min_score) if min_score is not None else None

    # INIT-003/SPEC-005 — optional pre-rank axes (narrow only; no widen/bypass args)
    result = await recursive_retrieve(
        query=arguments["query"],
        agent_id="" if agent_ids else agent_id,
        agent_ids=agent_ids,
        team=arguments.get("team", ""),
        namespace=effective_namespace,
        limit=arguments.get("limit", 20),
        refine=arguments.get("refine", False),
        threshold=threshold,
        tier=arguments.get("tier", "l2"),
        date_from=arguments.get("date_from", ""),
        date_to=arguments.get("date_to", ""),
        max_tokens=arguments.get("max_tokens"),
        memory_type=arguments.get("memory_type", ""),
        actor_type=arguments.get("actor_type", ""),
        subject=(arguments.get("subject") or ""),
        purpose=(arguments.get("purpose") or ""),
        sensitivity=(arguments.get("sensitivity") or ""),
    )
    result = filter_retrieval_result_for_caller(caller, result, namespace=effective_namespace)
    return success_response(result)


async def _handle_recall(arguments: dict) -> list[TextContent]:
    entity_name = arguments["entity"]
    related_name = arguments.get("related_to", "")
    namespace = arguments.get("namespace", "")
    as_of = (arguments.get("as_of") or "").strip()

    caller = resolve_caller(arguments)
    if err := require_caller(caller):
        return err

    if namespace and caller:
        denied = require_rbac(caller, "read", namespace)
        if denied:
            return denied

    entities = await search_entities(entity_name, namespace=namespace)
    if not entities:
        return error_response({"error": "entity_not_found", "entity": entity_name})

    ent = entities[0]
    ent_ns = (ent.get("namespace") or namespace or "").strip()
    if not is_permissive_mode() and ent_ns and ent_ns != "global":
        denied = require_rbac(caller, "read", ent_ns)
        if denied:
            return denied

    eid = ent["id"]
    facts = await get_entity_facts(eid, as_of=as_of)
    rels = await get_entity_relationships(eid)

    facts, rels = _filter_facts_rels_for_caller(caller, facts, rels)

    result = {
        "entity": ent,
        "facts": facts[:20],
        "relationships": rels[:20],
    }

    if related_name:
        rel_entities = await search_entities(related_name, namespace=namespace)
        if rel_entities:
            rel_ent = rel_entities[0]
            rel_ent_ns = (rel_ent.get("namespace") or namespace or "").strip()
            if (
                is_permissive_mode()
                or not rel_ent_ns
                or rel_ent_ns == "global"
                or check_access(caller, "read", rel_ent_ns).allowed
            ):
                rel_eid = rel_ent["id"]
                rel_facts = await get_entity_facts(rel_eid, as_of=as_of)
                rel_facts, _ = _filter_facts_rels_for_caller(caller, rel_facts, [])
                result["related_entity"] = rel_ent
                result["related_facts"] = rel_facts[:10]
                shared = [
                    r
                    for r in rels
                    if r["target_entity_id"] == rel_eid or r["source_entity_id"] == rel_eid
                ]
                result["shared_relationships"] = shared

    return success_response(result, default=str)


async def _handle_timeline(arguments: dict) -> list[TextContent]:
    from datetime import datetime, timedelta

    query = arguments["query"]
    agent_id = arguments.get("agent_id", "")
    namespace = arguments.get("namespace", "")
    try:
        days = int(arguments.get("days", 14))
    except (TypeError, ValueError):
        return error_response({"error": "invalid_days", "message": "days must be an integer"})
    as_of = (arguments.get("as_of") or "").strip()
    caller = resolve_caller(arguments)
    if err := require_caller(caller):
        return err

    if namespace and caller:
        denied = require_rbac(caller, "read", namespace)
        if denied:
            return denied

    if agent_id:
        allowed, denied_list = filter_agents_for_read(caller, [agent_id])
        if not allowed:
            resolved_ns = get_namespace_for_agent(agent_id)
            return error_response(
                {
                    "error": "access_denied",
                    "reason": (
                        f"Cannot read timeline for agent '{agent_id}' — resolved to"
                        f" namespace '{resolved_ns}', caller lacks read access"
                    ),
                    "hint": (
                        f"Use archivist_namespaces(agent_id='{caller}') to see your"
                        " accessible namespaces."
                    ),
                    "denied_agents": denied_list,
                }
            )

    if as_of:
        try:
            anchor = datetime.strptime(as_of, "%Y-%m-%d").replace(tzinfo=UTC)
        except ValueError:
            return error_response({"error": "invalid_as_of", "message": "as_of must be YYYY-MM-DD"})
        date_to = as_of
        date_from = (anchor - timedelta(days=days)).strftime("%Y-%m-%d") if days > 0 else ""
    else:
        now = datetime.now(UTC)
        date_to = ""
        date_from = (now - timedelta(days=days)).strftime("%Y-%m-%d") if days > 0 else ""

    results = await search_vectors(
        query,
        agent_id=agent_id,
        namespace=namespace,
        date_from=date_from,
        date_to=date_to,
        limit=50,
    )
    results = [
        r
        for r in results
        if not is_quarantined_hit(r)
        and can_caller_read_hit(
            caller,
            namespace=str(r.get("namespace") or ""),
            agent_id=str(r.get("agent_id") or ""),
        )
    ]
    results.sort(key=lambda x: x.get("date", ""))

    timeline = [
        {
            "date": r["date"],
            "agent": r["agent_id"],
            "source": r["file_path"],
            "namespace": r.get("namespace", ""),
            "text": r["text"][:500],
            "score": r["score"],
        }
        for r in results
    ]

    return success_response({"query": query, "timeline": timeline[:30]})


async def _handle_insights(arguments: dict) -> list[TextContent]:
    topic = arguments["topic"]
    limit = arguments.get("limit", 10)
    namespace = arguments.get("namespace", "")
    caller = resolve_caller(arguments)
    if err := require_caller(caller):
        return err

    if namespace and caller:
        denied = require_rbac(caller, "read", namespace)
        if denied:
            return denied

    results = await search_vectors(topic, namespace=namespace, limit=limit * 3)
    results = [
        r
        for r in results
        if not is_quarantined_hit(r)
        and can_caller_read_hit(
            caller,
            namespace=str(r.get("namespace") or ""),
            agent_id=str(r.get("agent_id") or ""),
        )
    ]

    agents_seen: set[str] = set()
    insights = []
    teams_seen: set[str] = set()
    for r in results:
        key = f"{r['agent_id']}:{r['text'][:100]}"
        if key not in agents_seen:
            agents_seen.add(key)
            teams_seen.add(r["team"])
            insights.append(
                {
                    "agent": r["agent_id"],
                    "team": r["team"],
                    "date": r["date"],
                    "namespace": r.get("namespace", ""),
                    "text": r["text"][:500],
                    "source": r["file_path"],
                    "score": r["score"],
                }
            )
        if len(insights) >= limit:
            break

    return success_response(
        {
            "topic": topic,
            "teams_represented": list(teams_seen),
            "insights": insights,
        }
    )


async def _handle_deref(arguments: dict) -> list[TextContent]:
    """Dereference a single memory point by ID — returns full L2 text + metadata."""
    from archivist.storage.collection_router import collections_for_query
    from archivist.storage.qdrant import qdrant_client

    memory_id = arguments["memory_id"]
    namespace_hint = (arguments.get("namespace") or "").strip()
    caller = resolve_caller(arguments)
    if not is_permissive_mode():
        if err := require_caller(caller):
            return err

    client = qdrant_client()
    points = []
    last_err: Exception | None = None
    colls = collections_for_query(namespace_hint)
    for coll_name in colls:
        try:
            # Offloaded off the event loop — qdrant-client's HTTP/gRPC calls are
            # synchronous and would otherwise block the whole MCP server for the
            # duration of the round trip (INIT-022/SPEC-009, H4-search).
            found = await asyncio.to_thread(
                client.retrieve,
                collection_name=coll_name,
                ids=[memory_id],
                with_payload=True,
            )
            if found:
                points = found
                break
        except Exception as e:
            last_err = e

    if not points:
        if last_err is not None:
            logger.exception(
                "archivist_deref failed for memory_id=%s", memory_id, exc_info=last_err
            )
            return error_response(
                {"error": "internal_error", "message": "Failed to retrieve memory"}
            )
        return error_response({"error": "not_found", "memory_id": memory_id})

    p = points[0]
    payload = p.payload or {}

    if not is_permissive_mode():
        ns = str(payload.get("namespace") or "").strip()
        aid = str(payload.get("agent_id") or "").strip()
        if ns:
            denied = require_rbac(caller, "read", ns)
            if denied:
                return denied
        elif not can_caller_read_hit(caller, namespace="", agent_id=aid):
            return error_response({"error": "access_denied", "memory_id": memory_id})

    return success_response(
        {
            "memory_id": str(p.id),
            "uri": memory_uri(payload.get("namespace", ""), str(p.id)),
            "text": payload.get("text", ""),
            "l0": payload.get("l0", ""),
            "l1": payload.get("l1", ""),
            "agent_id": payload.get("agent_id", ""),
            "namespace": payload.get("namespace", ""),
            "file_path": payload.get("file_path", ""),
            "file_type": payload.get("file_type", ""),
            "date": payload.get("date", ""),
            "parent_id": payload.get("parent_id"),
            "is_parent": payload.get("is_parent", False),
            "importance_score": payload.get("importance_score", 0.5),
            "retention_class": payload.get("retention_class", "standard"),
            "version": payload.get("version", 1),
        }
    )


async def _handle_index(arguments: dict) -> list[TextContent]:
    """Return progressive-disclosure index map for a namespace.

    INIT-004/SPEC-003: dual shape ``{markdown, map}`` under one tool — navigational
    pointers + search hints only (ADR-004 GR-CE-001). No synchronous LLM
    (GR-CE-002). INIT-003/SPEC-006: live rebuild each call (no index TTL).
    INIT-036/SPEC-001: fail-closed caller & RBAC enforcement under active RBAC
    or verified zero-trust authentication (no bypass when ``agent_id`` omitted).
    """
    caller = resolve_caller(arguments)
    namespace = (arguments.get("namespace") or "").strip()

    if not is_permissive_mode():
        if err := require_caller(caller):
            return err
        if not caller:
            return error_response(
                {
                    "error": "caller_required",
                    "reason": (
                        "agent_id is required — Archivist needs to know which agent "
                        "is making this call."
                    ),
                }
            )
        if not namespace:
            namespace = get_namespace_for_agent(caller)
        target_ns = namespace or "*"
        denied = require_rbac(caller, "read", target_ns)
        if denied:
            return denied
    elif not namespace and caller:
        namespace = get_namespace_for_agent(caller)

    payload = await build_namespace_index_payload(namespace, agent_ids=[caller] if caller else None)
    return success_response(payload)


async def _handle_contradictions(arguments: dict) -> list[TextContent]:
    """Surface contradicting facts about an entity from different agents."""
    entity_name = arguments["entity"]
    namespace = (arguments.get("namespace") or "").strip()
    caller = resolve_caller(arguments)

    if not is_permissive_mode():
        if err := require_caller(caller):
            return err
        if namespace:
            denied = require_rbac(caller, "read", namespace)
            if denied:
                return denied

    entities = await search_entities(entity_name, limit=1, namespace=namespace)
    if not entities:
        return success_response(
            {
                "entity": entity_name,
                "contradictions": [],
                "note": "Entity not found in knowledge graph",
            }
        )

    ent = entities[0]
    eid = ent["id"]
    ent_ns = (ent.get("namespace") or namespace or "").strip()
    if not is_permissive_mode() and ent_ns and ent_ns != "global":
        denied = require_rbac(caller, "read", ent_ns)
        if denied:
            return denied

    contradictions = await detect_contradictions(eid)
    if not is_permissive_mode():

        def _fact_readable(aid: str, ns: str) -> bool:
            has_ns = bool(ns and ns != "global")
            has_aid = bool(aid)
            if not has_ns and not has_aid:
                return False
            if has_ns and not check_access(caller, "read", ns).allowed:
                return False
            return not has_aid or can_read_agent_memory(caller, aid)

        filtered_c = []
        for c in contradictions:
            if not isinstance(c, dict):
                continue
            aid_a = (c.get("fact_a_agent") or "").strip()
            aid_b = (c.get("fact_b_agent") or "").strip()
            ns_a = (c.get("fact_a_namespace") or "").strip()
            ns_b = (c.get("fact_b_namespace") or "").strip()
            if _fact_readable(aid_a, ns_a) and _fact_readable(aid_b, ns_b):
                filtered_c.append(c)
        contradictions = filtered_c

    return success_response(
        {
            "entity": entity_name,
            "entity_id": eid,
            "contradictions": contradictions,
            "count": len(contradictions),
        }
    )


async def _handle_entity_brief(arguments: dict) -> list[TextContent]:
    """Structured knowledge card for a single entity."""
    entity_name = arguments["entity"]
    alias = (arguments.get("add_alias") or "").strip()
    as_of = (arguments.get("as_of") or "").strip()
    namespace = (arguments.get("namespace") or "").strip()

    caller = resolve_caller(arguments)

    if not is_permissive_mode():
        if err := require_caller(caller):
            return err
        if namespace:
            denied = require_rbac(caller, "read", namespace)
            if denied:
                return denied

    entities = await search_entities(entity_name, limit=1, namespace=namespace)
    if not entities:
        return error_response(
            {
                "error": f"Entity '{entity_name}' not found in knowledge graph",
                "hint": "Use archivist_recall or archivist_search first to discover entities.",
            }
        )

    ent = entities[0]
    eid = ent["id"]
    ent_ns = (ent.get("namespace") or namespace or "").strip()

    if not is_permissive_mode() and ent_ns and ent_ns != "global":
        denied = require_rbac(caller, "read", ent_ns)
        if denied:
            return denied

    if alias:
        if not is_permissive_mode():
            write_ns = ent_ns or get_namespace_for_agent(caller)
            denied = require_rbac(caller, "write", write_ns)
            if denied:
                return denied
        await add_entity_alias(eid, alias)

    brief = await get_entity_brief(eid, as_of=as_of)
    if not brief:
        return error_response({"error": "Failed to build entity brief"})

    if caller and not is_permissive_mode():
        brief["facts"] = [
            f
            for f in brief.get("facts", [])
            if not is_quarantined_hit(f)
            and can_caller_read_hit(
                caller,
                namespace=str(f.get("namespace") or ""),
                agent_id=str(f.get("agent_id") or ""),
            )
        ]
        brief["fact_count"] = len(brief["facts"])
        if isinstance(brief.get("relationships"), list):
            brief["relationships"] = [
                r
                for r in brief["relationships"]
                if not is_quarantined_hit(r)
                and can_caller_read_hit(
                    caller,
                    namespace=str(r.get("namespace") or ""),
                    agent_id=str(r.get("agent_id") or ""),
                )
            ]

    return success_response(brief)


async def _handle_wake_up(arguments: dict) -> list[TextContent]:
    """Session bootstrap — return compact identity + critical facts + TOC."""
    caller = resolve_caller(arguments)
    namespace = (arguments.get("namespace") or "").strip()

    if not is_permissive_mode():
        if err := require_caller(caller):
            return err
        if not caller:
            return error_response(
                {
                    "error": "caller_required",
                    "reason": (
                        "agent_id is required — Archivist needs to know which agent "
                        "is making this call."
                    ),
                }
            )
        if not namespace:
            namespace = get_namespace_for_agent(caller)
        target_ns = namespace or "*"
        denied = require_rbac(caller, "read", target_ns)
        if denied:
            return denied
    elif not namespace and caller:
        namespace = get_namespace_for_agent(caller)

    ctx = await get_cached_wake_up(namespace, agent_id=caller)
    if not ctx:
        ctx = await cache_wake_up(namespace, agent_id=caller)

    return [TextContent(type="text", text=format_wake_up_text(ctx, agent_id=caller))]


# ---------------------------------------------------------------------------
# Handler registry
# ---------------------------------------------------------------------------

HANDLERS: dict[str, object] = {
    "archivist_search": _handle_search,
    "archivist_recall": _handle_recall,
    "archivist_timeline": _handle_timeline,
    "archivist_insights": _handle_insights,
    "archivist_deref": _handle_deref,
    "archivist_index": _handle_index,
    "archivist_contradictions": _handle_contradictions,
    "archivist_entity_brief": _handle_entity_brief,
    "archivist_wake_up": _handle_wake_up,
}
