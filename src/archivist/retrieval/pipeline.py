"""Unified <120ms 4-stage hybrid retrieval pipeline (INIT-026/SPEC-014).

Replaces multi-branch retrieval drift with one deterministic, zero-LLM read
pipeline over any :class:`StorageRepository` (SQLite or PostgreSQL):

1. **Stage 1 (<2ms):** Deterministic temporal window & exact needle parsing
   anchored on ``reference_time`` / explicit ``as_of``.
2. **Stage 2:** Concurrent hybrid recall via ``asyncio.gather``:
   dense vector + FTS/BM25 + exact needle index, followed by hit-seeded
   2-hop bi-temporal graph neighborhood expansion (excluding suppressed and
   ``T3_QUARANTINED`` rows by default, honoring ``kind`` and temporal windows).
3. **Stage 3:** RRF fusion (``k=60``) with exact-needle boost + optional
   bounded cross-encoder rerank over L1 windows (top-20, ``<=256`` tokens,
   offloaded to a worker thread so the event loop never stalls, with sigmoid
   calibration for raw unbounded logits).
4. **Stage 4:** Adaptive tier-aware :func:`pack_context`, structural
   :func:`frame_memories` wrapping (Memory Firewall), and calibrated
   abstention gating (``abstain_recommended``).
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from archivist.retrieval.context_packer import PackedContext, pack_context
from archivist.retrieval.temporal_parser import ParsedTemporalQuery, parse_temporal_query
from archivist.security.firewall import (
    MemoryFirewall,
    default_firewall,
    frame_memories,
)
from archivist.security.trust_tiers import TrustTier
from archivist.storage.repository import (
    ChunkHit,
    GraphNeighborhood,
    StorageRepository,
    normalize_utc_iso,
)
from archivist.write.tiering import extract_l1_query_window

logger = logging.getLogger("archivist.retrieval.pipeline")

EmbedFn = Callable[[str], Sequence[float] | Awaitable[Sequence[float]]]
RerankFn = Callable[[str, list[str]], Sequence[float] | Awaitable[Sequence[float]]]


@dataclass(frozen=True)
class RetrievalRequest:
    """Input specification for :meth:`UnifiedRetrievalPipeline.retrieve`."""

    query: str
    tenant_id: str
    scopes: Sequence[str]
    max_tokens: int = 4000
    limit: int = 12
    as_of: str | None = None
    valid_at: str | None = None
    reference_time: datetime | str | None = None
    kind: str | None = None
    include_quarantined: bool = False
    enable_graph: bool = True
    graph_max_hops: int = 2
    tier_policy: str = "adaptive"
    abstention_threshold: float = 0.008
    include_context: bool = True


@dataclass
class RetrievalResponse:
    """Structured result from :meth:`UnifiedRetrievalPipeline.retrieve`."""

    query: str
    tenant_id: str
    scopes: list[str]
    context: str
    sources: list[dict[str, Any]]
    graph_facts: list[dict[str, Any]]
    graph_relationships: list[dict[str, Any]]
    temporal: ParsedTemporalQuery
    total_tokens: int
    budget_tokens: int
    token_savings_pct: float
    dropped_count: int
    top_score: float
    abstain_recommended: bool
    abstention_reason: str
    latency_ms: float
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    llm_calls: int = 0


async def _invoke_maybe_async(fn: Callable[..., Any], *args: Any) -> Any:
    """Invoke *fn*; run sync callables in a worker thread to keep the loop stall-free."""
    if inspect.iscoroutinefunction(fn):
        return await fn(*args)
    result = await asyncio.to_thread(fn, *args)
    if inspect.isawaitable(result):
        return await result
    return result


def _in_temporal_window(
    start_ts: str | None,
    *,
    end_ts: str | None = None,
    window_start: str | None,
    window_end: str | None,
    interval_overlap: bool = False,
) -> bool:
    """Check whether a record's validity aligns with ``[window_start, window_end]`` (UTC).

    - When ``interval_overlap=True`` (historical queries such as *"in March 2025"*),
      a record active over ``[start_ts, end_ts)`` matches iff it overlaps the
      requested window: ``start_ts <= window_end`` and ``(end_ts is None or end_ts > window_start)``.
    - When ``interval_overlap=False`` (recency/since windows such as *"since 2025-01-01"*
      or *"last 14 days"*), ``start_ts`` itself must lie inside ``[window_start, window_end]``.
    """
    if window_start is None and window_end is None:
        return True
    try:
        norm_start = normalize_utc_iso(start_ts)
    except ValueError:
        norm_start = None
    if norm_start is None:
        return False
    if interval_overlap:
        try:
            norm_end = normalize_utc_iso(end_ts)
        except ValueError:
            norm_end = None
        if window_end is not None and norm_start > window_end:
            return False
        return not (window_start is not None and norm_end is not None and norm_end <= window_start)
    if window_start is not None and norm_start < window_start:
        return False
    return not (window_end is not None and norm_start > window_end)


def _calibrate_rerank_scores(raw_scores: Sequence[float]) -> list[float]:
    """Normalize reranker outputs to ``[0.0, 1.0]``.

    Cross-encoders such as MiniLM/BGE emit unbounded raw logits (which are
    frequently negative even for relevant passages). Applying a bounded sigmoid
    when any score falls outside ``[0, 1]`` prevents negative logits from
    triggering false abstention while preserving ``[0, 1]`` probability scorers.
    """
    floats = [float(s) for s in raw_scores]
    is_raw_logits = any(v < 0.0 or v > 1.0 for v in floats)
    if not is_raw_logits:
        return floats
    calibrated: list[float] = []
    for v in floats:
        clamped = max(-30.0, min(30.0, v))
        calibrated.append(1.0 / (1.0 + math.exp(-clamped)))
    return calibrated


class UnifiedRetrievalPipeline:
    """Zero-LLM 4-stage unified retrieval pipeline over :class:`StorageRepository`."""

    def __init__(
        self,
        repository: StorageRepository,
        *,
        embed_fn: EmbedFn | None = None,
        rerank_fn: RerankFn | None = None,
        firewall: MemoryFirewall | None = None,
        rrf_k: float = 60.0,
        rerank_top_k: int = 20,
        rerank_max_tokens: int = 256,
        needle_boost: float = 0.03,
        graph_weight: float = 0.014,
        cache_max_entries: int = 256,
        cache_ttl_s: float = 30.0,
    ) -> None:
        self.repository = repository
        self.embed_fn = embed_fn
        self.rerank_fn = rerank_fn
        self.firewall = firewall or default_firewall()
        self.rrf_k = float(rrf_k)
        self.rerank_top_k = max(2, int(rerank_top_k))
        self.rerank_max_tokens = max(64, int(rerank_max_tokens))
        self.needle_boost = float(needle_boost)
        self.graph_weight = float(graph_weight)
        self._cache_max_entries = max(0, int(cache_max_entries))
        self._cache_ttl_s = max(0.0, float(cache_ttl_s))
        self._result_cache: OrderedDict[tuple[Any, ...], tuple[float, RetrievalResponse]] = (
            OrderedDict()
        )
        self._embed_cache: OrderedDict[str, list[float]] = OrderedDict()

    def clear_cache(self) -> None:
        """Clear in-process retrieval and query-embedding caches."""
        self._result_cache.clear()
        self._embed_cache.clear()

    def _build_cache_key(self, request: RetrievalRequest) -> tuple[Any, ...] | None:
        """Build a security-strict cache key bound to repository write_epoch (INIT-039/SPEC-003).

        Returns ``None`` (disabling cache) if the repository does not expose a
        monotonic ``write_epoch`` or caching is configured off (fail-closed).
        """
        if self._cache_max_entries <= 0 or self._cache_ttl_s <= 0.0:
            return None
        repo_epoch = getattr(self.repository, "write_epoch", None)
        if not isinstance(repo_epoch, int):
            return None
        return (
            repo_epoch,
            request.tenant_id,
            tuple(sorted(str(s) for s in request.scopes)),
            request.query,
            int(request.max_tokens),
            int(request.limit),
            request.as_of or "",
            request.valid_at or "",
            str(request.reference_time or ""),
            request.kind or "",
            bool(request.include_quarantined),
            bool(request.enable_graph),
            int(request.graph_max_hops),
            request.tier_policy,
            bool(request.include_context),
            float(request.abstention_threshold),
        )

    async def _embed_query_cached(self, query: str) -> Sequence[float]:
        """Compute or reuse cached query embedding (bounded 128-entry LRU)."""
        if self.embed_fn is None:
            return ()
        cached = self._embed_cache.get(query)
        if cached is not None:
            self._embed_cache.move_to_end(query)
            return cached
        q_vec = await _invoke_maybe_async(self.embed_fn, query)
        if not q_vec:
            return ()
        vec_list = list(q_vec)
        self._embed_cache[query] = vec_list
        if len(self._embed_cache) > 128:
            self._embed_cache.popitem(last=False)
        return vec_list

    def _sanitize_rendered_text(self, text: str, trust_tier: str) -> str:
        """Defense-in-depth firewall redaction on rendered graph/chunk strings."""
        if not text:
            return text
        try:
            tier = TrustTier(trust_tier)
        except ValueError:
            tier = TrustTier.T2_EXTERNAL
        fw = self.firewall.scan(text, trust_tier=tier)
        return fw.text

    def _batch_graph_fields_clean(self, neighborhood: GraphNeighborhood) -> bool:
        """Single-pass firewall pre-screen over all graph fields (INIT-039/SPEC-001).

        Avoids 5*facts + 4*rels separate firewall scans on the common clean path;
        falls back to per-field redaction if anything matches.
        """
        parts: list[str] = []
        for fact in neighborhood.facts:
            for val in (
                fact.fact_text,
                fact.entity_name,
                fact.subject,
                fact.predicate,
                fact.object,
            ):
                if val:
                    parts.append(val)
        for rel in neighborhood.relationships:
            for val in (rel.source_name, rel.target_name, rel.relation_type, rel.evidence):
                if val:
                    parts.append(val)
        if not parts:
            return True
        combined = "\n".join(parts)
        res = self.firewall.scan(combined, trust_tier=TrustTier.T2_EXTERNAL)
        return res.redacted_count == 0 and not res.quarantined

    async def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        """Execute the full 4-stage retrieval pipeline with zero read-time LLM calls."""
        t_start = time.perf_counter()
        timings: dict[str, float] = {}

        # Security-strict, write-epoch-bound LRU cache lookup (INIT-039/SPEC-003).
        cache_key = self._build_cache_key(request)
        if cache_key is not None:
            entry = self._result_cache.get(cache_key)
            if entry is not None:
                cached_at, cached_resp = entry
                if (time.monotonic() - cached_at) <= self._cache_ttl_s:
                    self._result_cache.move_to_end(cache_key)
                    hit_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
                    return RetrievalResponse(
                        query=cached_resp.query,
                        tenant_id=cached_resp.tenant_id,
                        scopes=list(cached_resp.scopes),
                        context=cached_resp.context,
                        sources=[dict(s) for s in cached_resp.sources],
                        graph_facts=[dict(f) for f in cached_resp.graph_facts],
                        graph_relationships=[dict(r) for r in cached_resp.graph_relationships],
                        temporal=cached_resp.temporal,
                        total_tokens=cached_resp.total_tokens,
                        budget_tokens=cached_resp.budget_tokens,
                        token_savings_pct=cached_resp.token_savings_pct,
                        dropped_count=cached_resp.dropped_count,
                        top_score=cached_resp.top_score,
                        abstain_recommended=cached_resp.abstain_recommended,
                        abstention_reason=cached_resp.abstention_reason,
                        latency_ms=hit_ms,
                        stage_timings_ms={"cache_hit_ms": hit_ms},
                        llm_calls=0,
                    )
                self._result_cache.pop(cache_key, None)

        # ── Stage 1: Deterministic temporal & needle parse (<2ms, 0 LLM calls) ──
        t1 = time.perf_counter()
        parsed = parse_temporal_query(
            request.query,
            explicit_as_of=request.as_of,
            reference_time=request.reference_time,
        )
        eff_as_of = request.as_of or parsed.as_of
        eff_valid_at = request.valid_at
        win_start = normalize_utc_iso(parsed.window_start)
        win_end = normalize_utc_iso(parsed.window_end)
        has_window = win_start is not None or win_end is not None
        timings["stage1_parse_ms"] = round((time.perf_counter() - t1) * 1000.0, 3)

        # ── Stage 2: Fused or concurrent multi-channel recall + conditional graph ──
        t2 = time.perf_counter()
        recall_limit = max(request.limit * (6 if has_window else 3), 48 if has_window else 24)
        graph_limit = max(request.limit * 2, 20)
        neighborhood = GraphNeighborhood(entities=[], facts=[], relationships=[])
        graph_already_fetched = False

        recall_hybrid_fn = getattr(self.repository, "recall_hybrid", None)
        if callable(recall_hybrid_fn):
            q_vec = (
                await self._embed_query_cached(request.query) if self.embed_fn is not None else ()
            )
            vec_hits, fts_hits, needle_hits, neighborhood = await recall_hybrid_fn(
                query=request.query,
                query_vector=q_vec or None,
                needles=parsed.needles,
                tenant_id=request.tenant_id,
                scopes=request.scopes,
                recall_limit=recall_limit,
                as_of=eff_as_of,
                valid_at=eff_valid_at,
                include_quarantined=request.include_quarantined,
                kind=request.kind,
                enable_graph=request.enable_graph,
                seed_terms=parsed.seed_terms,
                graph_max_hops=request.graph_max_hops,
                graph_limit=graph_limit,
                run_graph_inline=not has_window,
            )
            graph_already_fetched = not has_window
        else:

            async def _vec_recall() -> list[ChunkHit]:
                if self.embed_fn is None:
                    return []
                q_vec = await self._embed_query_cached(request.query)
                if not q_vec:
                    return []
                return await self.repository.search_vector(
                    q_vec,
                    tenant_id=request.tenant_id,
                    scopes=request.scopes,
                    limit=recall_limit,
                    as_of=eff_as_of,
                    valid_at=eff_valid_at,
                    include_quarantined=request.include_quarantined,
                    kind=request.kind,
                )

            async def _fts_recall() -> list[ChunkHit]:
                return await self.repository.search_fts(
                    request.query,
                    tenant_id=request.tenant_id,
                    scopes=request.scopes,
                    limit=recall_limit,
                    as_of=eff_as_of,
                    valid_at=eff_valid_at,
                    include_quarantined=request.include_quarantined,
                    kind=request.kind,
                )

            async def _needle_recall() -> list[ChunkHit]:
                if not parsed.needles:
                    return []
                return await self.repository.search_needles(
                    parsed.needles,
                    tenant_id=request.tenant_id,
                    scopes=request.scopes,
                    limit=recall_limit,
                    as_of=eff_as_of,
                    valid_at=eff_valid_at,
                    include_quarantined=request.include_quarantined,
                    kind=request.kind,
                )

            vec_hits, fts_hits, needle_hits = await asyncio.gather(
                _vec_recall(),
                _fts_recall(),
                _needle_recall(),
            )

        # Enforce parsed temporal window [window_start, window_end] on recalled chunks.
        use_interval_overlap = parsed.temporal_intent == "historical"
        if has_window:
            vec_hits = [
                h
                for h in vec_hits
                if _in_temporal_window(
                    h.chunk.valid_from or h.chunk.event_time or h.chunk.ingested_at,
                    end_ts=h.chunk.valid_to or h.chunk.superseded_at,
                    window_start=win_start,
                    window_end=win_end,
                    interval_overlap=use_interval_overlap,
                )
            ]
            fts_hits = [
                h
                for h in fts_hits
                if _in_temporal_window(
                    h.chunk.valid_from or h.chunk.event_time or h.chunk.ingested_at,
                    end_ts=h.chunk.valid_to or h.chunk.superseded_at,
                    window_start=win_start,
                    window_end=win_end,
                    interval_overlap=use_interval_overlap,
                )
            ]
            needle_hits = [
                h
                for h in needle_hits
                if _in_temporal_window(
                    h.chunk.valid_from or h.chunk.event_time or h.chunk.ingested_at,
                    end_ts=h.chunk.valid_to or h.chunk.superseded_at,
                    window_start=win_start,
                    window_end=win_end,
                    interval_overlap=use_interval_overlap,
                )
            ]

        # Hit-seeded 2-hop bi-temporal graph expansion (skip if already fetched inline
        # or if repo confirms O(1) that requested scopes have no graph data).
        if not graph_already_fetched and request.enable_graph:
            has_graph_fn = getattr(self.repository, "has_graph_data_for_scopes", None)
            should_query_graph = (
                bool(has_graph_fn(request.tenant_id, request.scopes))
                if callable(has_graph_fn)
                else True
            )
            if should_query_graph:
                seed_chunk_ids: list[str] = []
                seen_seed: set[str] = set()
                for hit_list in (needle_hits, vec_hits, fts_hits):
                    for hit in hit_list[:8]:
                        if hit.chunk.id not in seen_seed:
                            seen_seed.add(hit.chunk.id)
                            seed_chunk_ids.append(hit.chunk.id)
                if seed_chunk_ids or parsed.seed_terms:
                    neighborhood = await self.repository.query_graph_neighborhood(
                        tenant_id=request.tenant_id,
                        scopes=request.scopes,
                        seed_terms=parsed.seed_terms,
                        seed_chunk_ids=seed_chunk_ids,
                        max_hops=request.graph_max_hops,
                        limit=graph_limit,
                        as_of=eff_as_of,
                        valid_at=eff_valid_at,
                        include_quarantined=request.include_quarantined,
                    )
        timings["stage2_recall_ms"] = round((time.perf_counter() - t2) * 1000.0, 3)

        # ── Stage 3: RRF (k=60) fusion + bounded L1 cross-encoder rerank ──
        t3 = time.perf_counter()
        rrf_scores: dict[str, float] = {}
        chunks_by_id: dict[str, dict[str, Any]] = {}
        channel_hits: dict[str, set[str]] = {}

        def _accumulate(hits: list[ChunkHit], *, boost: float = 0.0) -> None:
            for rank, hit in enumerate(hits, start=1):
                c = hit.chunk
                if request.kind and c.kind != request.kind:
                    continue
                cid = c.id
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (self.rrf_k + rank)) + boost
                channel_hits.setdefault(cid, set()).add(hit.channel)
                if cid not in chunks_by_id:
                    chunks_by_id[cid] = {
                        "id": c.id,
                        "scope": c.scope_id,
                        "text": c.content,
                        "l0": c.l0,
                        "l1": c.l1,
                        "l2": c.content,
                        "kind": c.kind,
                        "tags": list(c.tags),
                        "trust_tier": c.trust_tier,
                        "actor": c.actor_id,
                        "source_client": c.source_client,
                        "valid_at": c.valid_from,
                        "valid_from": c.valid_from,
                        "valid_to": c.valid_to,
                        "ingested_at": c.ingested_at,
                        "superseded_at": c.superseded_at,
                        "source_type": "chunk",
                    }

        _accumulate(vec_hits)
        _accumulate(fts_hits)
        _accumulate(needle_hits, boost=self.needle_boost)

        # Inject bi-temporal graph facts & relationships (honoring temporal window & kind).
        graph_facts_out: list[dict[str, Any]] = []
        graph_rels_out: list[dict[str, Any]] = []
        synthetic_candidates: list[dict[str, Any]] = []
        graph_all_clean = (
            self._batch_graph_fields_clean(neighborhood)
            if (neighborhood.facts or neighborhood.relationships)
            else True
        )

        for fact in neighborhood.facts:
            if has_window and not _in_temporal_window(
                fact.valid_at or fact.created_at,
                end_ts=fact.invalid_at or fact.expired_at,
                window_start=win_start,
                window_end=win_end,
                interval_overlap=use_interval_overlap,
            ):
                continue
            if graph_all_clean:
                safe_fact_text = fact.fact_text
                safe_entity_name = fact.entity_name
                safe_subject = fact.subject
                safe_predicate = fact.predicate
                safe_object = fact.object
            else:
                safe_fact_text = self._sanitize_rendered_text(fact.fact_text, fact.trust_tier)
                safe_entity_name = self._sanitize_rendered_text(fact.entity_name, fact.trust_tier)
                safe_subject = self._sanitize_rendered_text(fact.subject, fact.trust_tier)
                safe_predicate = self._sanitize_rendered_text(fact.predicate, fact.trust_tier)
                safe_object = self._sanitize_rendered_text(fact.object, fact.trust_tier)
            fact_dict = {
                "id": fact.id,
                "entity_id": fact.entity_id,
                "entity_name": safe_entity_name,
                "fact_text": safe_fact_text,
                "subject": safe_subject,
                "predicate": safe_predicate,
                "object": safe_object,
                "source_chunk_id": fact.source_chunk_id,
                "trust_tier": fact.trust_tier,
                "confidence": fact.confidence,
                "valid_at": fact.valid_at,
                "invalid_at": fact.invalid_at,
                "scope": fact.scope_id,
            }
            graph_facts_out.append(fact_dict)
            if fact.source_chunk_id and fact.source_chunk_id in rrf_scores:
                rrf_scores[fact.source_chunk_id] += self.graph_weight * 0.5
                channel_hits.setdefault(fact.source_chunk_id, set()).add("graph")
            if request.kind and request.kind != "fact":
                continue
            label = f"[{safe_entity_name}] {safe_fact_text}" if safe_entity_name else safe_fact_text
            synthetic_candidates.append(
                {
                    "id": f"fact:{fact.id}",
                    "scope": fact.scope_id,
                    "text": label,
                    "l0": label,
                    "l1": label,
                    "l2": label,
                    "kind": "fact",
                    "trust_tier": fact.trust_tier,
                    "valid_at": fact.valid_at or fact.created_at,
                    "created_at": fact.created_at,
                    "score": round(self.graph_weight * max(0.2, fact.confidence), 6),
                    "channels": ["graph"],
                    "source_type": "graph_fact",
                }
            )

        for rel in neighborhood.relationships:
            if has_window and not _in_temporal_window(
                rel.valid_at or rel.created_at,
                end_ts=rel.invalid_at or rel.expired_at,
                window_start=win_start,
                window_end=win_end,
                interval_overlap=use_interval_overlap,
            ):
                continue
            if graph_all_clean:
                safe_src = rel.source_name
                safe_tgt = rel.target_name
                safe_rtype = rel.relation_type
                safe_ev = rel.evidence
            else:
                safe_src = self._sanitize_rendered_text(rel.source_name, rel.trust_tier)
                safe_tgt = self._sanitize_rendered_text(rel.target_name, rel.trust_tier)
                safe_rtype = self._sanitize_rendered_text(rel.relation_type, rel.trust_tier)
                safe_ev = self._sanitize_rendered_text(rel.evidence, rel.trust_tier)
            rel_text = f"{safe_src} --[{safe_rtype}]--> {safe_tgt}"
            if safe_ev:
                rel_text = f"{rel_text}: {safe_ev}"
            rel_dict = {
                "id": rel.id,
                "source": safe_src,
                "target": safe_tgt,
                "relation_type": safe_rtype,
                "evidence": safe_ev,
                "source_chunk_id": rel.source_chunk_id,
                "trust_tier": rel.trust_tier,
                "confidence": rel.confidence,
                "valid_at": rel.valid_at,
                "invalid_at": rel.invalid_at,
                "hop": rel.hop,
                "scope": rel.scope_id,
            }
            graph_rels_out.append(rel_dict)
            if rel.source_chunk_id and rel.source_chunk_id in rrf_scores:
                rrf_scores[rel.source_chunk_id] += self.graph_weight * 0.5
                channel_hits.setdefault(rel.source_chunk_id, set()).add("graph")
            if request.kind and request.kind != "relationship":
                continue
            hop_decay = 1.0 / (1.0 + 0.5 * rel.hop)
            synthetic_candidates.append(
                {
                    "id": f"rel:{rel.id}",
                    "scope": rel.scope_id,
                    "text": rel_text,
                    "l0": rel_text,
                    "l1": rel_text,
                    "l2": rel_text,
                    "kind": "relationship",
                    "trust_tier": rel.trust_tier,
                    "valid_at": rel.valid_at or rel.created_at,
                    "created_at": rel.created_at,
                    "score": round(self.graph_weight * hop_decay * max(0.2, rel.confidence), 6),
                    "channels": ["graph"],
                    "source_type": "graph_relationship",
                }
            )

        # Build ranked candidate list with exact-phrase precision, kind priority,
        # and undated recency tie-breaker (INIT-039/SPEC-004).
        _KIND_PRIORITY: dict[str, float] = {
            "decision": 0.004,
            "preference": 0.003,
            "tip": 0.002,
        }
        norm_phrase = " ".join(request.query.lower().split())
        apply_phrase_boost = " " in norm_phrase and len(norm_phrase) >= 6

        ranked: list[dict[str, Any]] = []
        for cid, base_score in sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True):
            item = chunks_by_id[cid]
            adj_score = base_score + _KIND_PRIORITY.get(str(item.get("kind", "")).lower(), 0.0)
            if apply_phrase_boost and norm_phrase in str(item.get("text", "")).lower():
                adj_score += 0.015
            item["score"] = round(adj_score, 6)
            item["channels"] = sorted(channel_hits.get(cid, set()))
            ranked.append(item)

        # Gentle recency tie-breaker for undated queries (strictly <= 0.002 so it breaks
        # ties in favor of fresher facts without overriding stronger semantic/FTS matches).
        if not has_window and not eff_as_of and not eff_valid_at and len(ranked) > 1:
            by_recency = sorted(
                range(len(ranked)),
                key=lambda idx: str(
                    ranked[idx].get("valid_from")
                    or ranked[idx].get("ingested_at")
                    or ranked[idx].get("created_at")
                    or ""
                ),
                reverse=True,
            )
            n_ranked = len(ranked)
            for rec_rank, idx in enumerate(by_recency):
                bonus = 0.002 * (1.0 - (rec_rank / n_ranked))
                ranked[idx]["score"] = round(float(ranked[idx]["score"]) + bonus, 6)

        # Append bounded graph synthetic candidates so graph-only facts/edges
        # participate even if no chunk matched directly.
        ranked.extend(synthetic_candidates[: max(6, request.limit)])
        ranked.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
        candidates = ranked[: max(request.limit, self.rerank_top_k)]

        # Optional bounded cross-encoder rerank over L1 windows (offloaded to thread).
        reranked = False
        if self.rerank_fn is not None and len(candidates) >= 1:
            to_rerank = candidates[: self.rerank_top_k]
            l1_windows = [
                str(
                    item.get("l1")
                    or extract_l1_query_window(
                        str(item.get("text", "")),
                        request.query,
                        max_tokens=self.rerank_max_tokens,
                    )
                )
                for item in to_rerank
            ]
            raw_scores = await _invoke_maybe_async(self.rerank_fn, request.query, l1_windows)
            if len(raw_scores) == len(to_rerank):
                norm_scores = _calibrate_rerank_scores(raw_scores)
                for item, raw_s, norm_s in zip(to_rerank, raw_scores, norm_scores):
                    item["rerank_score"] = round(float(raw_s), 6)
                    item["rerank_prob"] = round(float(norm_s), 6)
                    item["score"] = round(
                        0.75 * float(norm_s) + 0.25 * float(item.get("score", 0.0)),
                        6,
                    )
                to_rerank.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
                candidates = to_rerank + candidates[self.rerank_top_k :]
                reranked = True

        selected = candidates[: max(1, request.limit)] if request.limit > 0 else []
        timings["stage3_fuse_rerank_ms"] = round((time.perf_counter() - t3) * 1000.0, 3)

        # ── Stage 4: Adaptive pack + Memory Firewall framing + abstention gate ──
        t4 = time.perf_counter()
        top_score = float(selected[0]["score"]) if selected else 0.0
        abstain = False
        abstention_reason = ""
        if not selected:
            abstain = True
            abstention_reason = "no_matching_memories"
        elif top_score < request.abstention_threshold:
            abstain = True
            abstention_reason = (
                f"low_confidence_top_score({top_score:.4f}<{request.abstention_threshold:.4f})"
            )

        if request.include_context:
            packed: PackedContext = pack_context(
                selected,
                max_tokens=request.max_tokens,
                tier_policy=request.tier_policy,
                query=request.query,
                reference_time=str(request.reference_time or request.as_of or ""),
            )
            framed_context = frame_memories(packed.sources) if packed.sources else ""
            source_rows = packed.sources
            total_tokens = packed.total_tokens
            budget_tokens = packed.budget_tokens
            token_savings_pct = packed.token_savings_pct
            dropped_count = packed.dropped_count
        else:
            # INIT-039/SPEC-003: skip wasted packing & framing on search-only queries.
            framed_context = ""
            source_rows = selected
            total_tokens = 0
            budget_tokens = request.max_tokens
            token_savings_pct = 0.0
            dropped_count = 0
        timings["stage4_pack_frame_ms"] = round((time.perf_counter() - t4) * 1000.0, 3)

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        sources_out = [
            {
                "id": s.get("id", ""),
                "scope": s.get("scope", ""),
                "kind": s.get("kind", "fact"),
                "source_type": s.get("source_type", "chunk"),
                "trust_tier": s.get("trust_tier", "T1_AGENT"),
                "valid_at": s.get("valid_at", ""),
                "created_at": s.get("ingested_at") or s.get("created_at") or s.get("valid_at", ""),
                "score": s.get("score", 0.0),
                "channels": s.get("channels", []),
                "tier_used": s.get("_packed_tier", s.get("tier_used", "l2")),
                "text": s.get("tier_text", s.get("text", "")),
                "summary": s.get("l0") or str(s.get("tier_text", s.get("text", "")))[:160],
                "reranked": reranked,
            }
            for s in source_rows
        ]

        response = RetrievalResponse(
            query=request.query,
            tenant_id=request.tenant_id,
            scopes=list(request.scopes),
            context=framed_context,
            sources=sources_out,
            graph_facts=graph_facts_out,
            graph_relationships=graph_rels_out,
            temporal=parsed,
            total_tokens=total_tokens,
            budget_tokens=budget_tokens,
            token_savings_pct=token_savings_pct,
            dropped_count=dropped_count,
            top_score=round(top_score, 6),
            abstain_recommended=abstain,
            abstention_reason=abstention_reason,
            latency_ms=total_ms,
            stage_timings_ms=timings,
            llm_calls=0,
        )
        if cache_key is not None:
            self._result_cache[cache_key] = (time.monotonic(), response)
            if len(self._result_cache) > self._cache_max_entries:
                self._result_cache.popitem(last=False)
        return response
