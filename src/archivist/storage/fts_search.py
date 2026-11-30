"""BM25/FTS5 hybrid search — keyword retrieval fused with vector results.

v1.10: Dual-mode BM25 (AND + OR), stopword filtering, RRF fusion.
v1.11: Non-stemmed exact table for identifier/IP token matching.
"""

import logging
import re
import time

import archivist.core.health as health
import archivist.core.metrics as m
from archivist.core.config import BM25_ENABLED, BM25_WEIGHT
from archivist.retrieval.rank_fusion import rrf_merge
from archivist.storage.graph import search_fts, search_fts_exact

logger = logging.getLogger("archivist.fts")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "can",
        "could",
        "i",
        "me",
        "my",
        "we",
        "our",
        "you",
        "your",
        "he",
        "she",
        "it",
        "they",
        "them",
        "their",
        "this",
        "that",
        "these",
        "those",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "as",
        "into",
        "about",
        "between",
        "through",
        "after",
        "before",
        "and",
        "or",
        "but",
        "not",
        "no",
        "nor",
        "so",
        "if",
        "then",
        "what",
        "which",
        "who",
        "whom",
        "how",
        "when",
        "where",
        "why",
        "all",
        "each",
        "every",
        "any",
        "some",
    }
)

_EXACT_TOKEN_RE = re.compile(
    r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}"  # IP addresses
    r"|[A-Z]{2,}-\d{4,}"  # ticket/employee IDs
    r"|[0-9a-f]{8}-[0-9a-f]{4}"  # UUID prefix
    r"|:\d{2,5}\b"  # port numbers
    r"|[\d,]+\s*(?:MiB|GiB|KiB|ms|KB|MB|GB)",  # numeric with units
    re.I,
)


def _clean_token(t: str) -> str:
    return t.strip("\"'()[]{}*:!?,.")


def _fts5_safe_query(raw_query: str) -> str:
    """OR-mode: each content token quoted, joined with OR. High recall."""
    tokens = raw_query.strip().split()
    if not tokens:
        return ""
    safe = []
    for t in tokens:
        cleaned = _clean_token(t).replace('"', '""')
        if cleaned and len(cleaned) >= 1:
            safe.append(f'"{cleaned}"')
    return " OR ".join(safe) if safe else ""


def _fts5_and_query(raw_query: str) -> str:
    """AND-mode: stopwords removed, remaining tokens ANDed. High precision."""
    tokens = raw_query.strip().split()
    if not tokens:
        return ""
    content_tokens = []
    for t in tokens:
        cleaned = _clean_token(t).lower().replace('"', '""')
        if cleaned and len(cleaned) >= 2 and cleaned not in _STOPWORDS:
            content_tokens.append(f'"{cleaned}"')
    if len(content_tokens) < 2:
        return ""
    return " AND ".join(content_tokens)


def _fts5_phrase_query(raw_query: str) -> str:
    """Phrase-mode: entire query as a phrase match. Highest precision."""
    tokens = raw_query.strip().split()
    if not tokens:
        return ""
    content_tokens = []
    for t in tokens:
        cleaned = _clean_token(t).lower().replace('"', '""')
        if cleaned and len(cleaned) >= 2 and cleaned not in _STOPWORDS:
            content_tokens.append(cleaned)
    if len(content_tokens) < 2:
        return ""
    return '"' + " ".join(content_tokens) + '"'


# ---------------------------------------------------------------------------
# Postgres tsquery builders (parallel to the FTS5 builders above)
# ---------------------------------------------------------------------------


def _pg_escape_token(t: str) -> str:
    """Escape a single token for use inside a tsquery literal.

    Strips punctuation that would break ``to_tsquery`` parsing and wraps the
    token in single quotes so Postgres treats it as a lexeme regardless of
    special characters.
    """
    cleaned = _clean_token(t)
    # Remove internal single-quotes and backslashes that would break to_tsquery literals.
    cleaned = cleaned.replace("\\", "").replace("'", "")
    return cleaned


def _pg_tsquery_or(raw_query: str) -> str:
    """OR-mode Postgres tsquery: tokens joined with ``|``.

    Equivalent of :func:`_fts5_safe_query` for the Postgres backend.
    High recall — matches any chunk containing at least one query token.

    Args:
        raw_query: Raw user query string.

    Returns:
        A ``to_tsquery``-compatible expression such as ``'k8s' | 'deploy'``,
        or an empty string if no usable tokens are found.
    """
    tokens = raw_query.strip().split()
    if not tokens:
        return ""
    parts = []
    for t in tokens:
        escaped = _pg_escape_token(t)
        if escaped and len(escaped) >= 1:
            parts.append(f"'{escaped}'")
    return " | ".join(parts) if parts else ""


def _pg_tsquery_and(raw_query: str) -> str:
    """AND-mode Postgres tsquery: non-stopword tokens joined with ``&``.

    Equivalent of :func:`_fts5_and_query` for the Postgres backend.
    High precision — matches only chunks that contain ALL significant tokens.

    Args:
        raw_query: Raw user query string.

    Returns:
        A ``to_tsquery``-compatible expression such as ``'kubernetes' & 'pod'``,
        or an empty string when fewer than two content tokens remain after
        stopword removal.
    """
    tokens = raw_query.strip().split()
    if not tokens:
        return ""
    parts = []
    for t in tokens:
        escaped = _pg_escape_token(t).lower()
        if escaped and len(escaped) >= 2 and escaped not in _STOPWORDS:
            parts.append(f"'{escaped}'")
    if len(parts) < 2:
        return ""
    return " & ".join(parts)


def _pg_tsquery_phrase(raw_query: str) -> str:
    """Phrase-mode Postgres tsquery: tokens joined with the ``<->`` operator.

    Equivalent of :func:`_fts5_phrase_query` for the Postgres backend.
    Highest precision — matches only chunks where tokens appear in sequence.

    Args:
        raw_query: Raw user query string.

    Returns:
        A ``to_tsquery``-compatible phrase expression such as
        ``'kubernetes' <-> 'pod' <-> 'restart'``, or an empty string when
        fewer than two content tokens remain after stopword removal.
    """
    tokens = raw_query.strip().split()
    if not tokens:
        return ""
    parts = []
    for t in tokens:
        escaped = _pg_escape_token(t).lower()
        if escaped and len(escaped) >= 2 and escaped not in _STOPWORDS:
            parts.append(f"'{escaped}'")
    if len(parts) < 2:
        return ""
    return " <-> ".join(parts)


async def search_bm25(
    query: str,
    namespace: str = "",
    agent_id: str = "",
    memory_type: str = "",
    limit: int = 30,
    actor_type: str = "",
    agent_ids: list[str] | None = None,
) -> list[dict]:
    """Run BM25 keyword search via FTS5 (SQLite) or tsvector (Postgres) in dual AND+OR mode.

    Returns results from both AND (high precision) and OR (high recall)
    queries, merged via RRF to balance precision and recall.

    For SQLite the pre-built FTS5 query strings are forwarded to
    :func:`~archivist.storage.graph.search_fts`.  For Postgres the raw query
    is forwarded and ``search_fts`` builds the appropriate ``tsquery``
    expression internally using the Postgres query builders.
    """
    if not BM25_ENABLED or not health.is_healthy("fts5"):
        return []

    _t0 = time.monotonic()
    rankings: list[list[dict]] = []

    _agent_kw: dict = {"agent_ids": agent_ids} if agent_ids else {}

    or_hits: list[dict] = []
    or_q = _fts5_safe_query(query)
    if or_q:
        or_hits = await search_fts(
            query=or_q,
            raw_query=query,
            fts_mode="or",
            namespace=namespace,
            agent_id=agent_id,
            memory_type=memory_type,
            limit=limit,
            actor_type=actor_type,
            **_agent_kw,
        )
        if or_hits:
            rankings.append(or_hits)

    # Run high-precision AND/phrase modes whenever OR returns multiple hits
    # (INIT-031/SPEC-002): even in small namespaces (~50 memories) where OR
    # returns < limit, AND + phrase RRF fusion lifts sessions matching all
    # query terms above broad single-term OR matches.
    _run_extra_modes = len(or_hits) >= 2

    if _run_extra_modes:
        and_q = _fts5_and_query(query)
        if and_q:
            try:
                and_hits = await search_fts(
                    query=and_q,
                    raw_query=query,
                    fts_mode="and",
                    namespace=namespace,
                    agent_id=agent_id,
                    memory_type=memory_type,
                    limit=limit,
                    actor_type=actor_type,
                    **_agent_kw,
                )
                if and_hits:
                    rankings.append(and_hits)
            except Exception as _e:
                logger.warning("BM25 AND-mode search failed: %s", _e)

        phrase_q = _fts5_phrase_query(query)
        if phrase_q and phrase_q != and_q:
            try:
                phrase_hits = await search_fts(
                    query=phrase_q,
                    raw_query=query,
                    fts_mode="phrase",
                    namespace=namespace,
                    agent_id=agent_id,
                    memory_type=memory_type,
                    limit=limit,
                    actor_type=actor_type,
                    **_agent_kw,
                )
                if phrase_hits:
                    rankings.append(phrase_hits)
            except Exception as _e:
                logger.warning("BM25 phrase-mode search failed: %s", _e)

        if _EXACT_TOKEN_RE.search(query):
            exact_q = _fts5_safe_query(query)
            if exact_q:
                try:
                    exact_hits = await search_fts_exact(
                        query=exact_q,
                        raw_query=query,
                        namespace=namespace,
                        agent_id=agent_id,
                        memory_type=memory_type,
                        limit=limit,
                        actor_type=actor_type,
                        **_agent_kw,
                    )
                    if exact_hits:
                        rankings.append(exact_hits)
                except Exception as _e:
                    logger.warning("BM25 exact search (large-index path) failed: %s", _e)
    else:
        # Always run exact-token search even on small indices (needle recall)
        if _EXACT_TOKEN_RE.search(query):
            exact_q = _fts5_safe_query(query)
            if exact_q:
                try:
                    exact_hits = await search_fts_exact(
                        query=exact_q,
                        raw_query=query,
                        namespace=namespace,
                        agent_id=agent_id,
                        memory_type=memory_type,
                        limit=limit,
                        actor_type=actor_type,
                        **_agent_kw,
                    )
                    if exact_hits:
                        rankings.append(exact_hits)
                except Exception as _e:
                    logger.warning("BM25 exact search (small-index path) failed: %s", _e)

    if not rankings:
        return []

    merged = rrf_merge(rankings, k=20, id_key="qdrant_id", limit=limit)
    for r in merged:
        if "bm25_score" not in r:
            r["bm25_score"] = r.get("rrf_score", 0)

    m.observe(m.FTS_SEARCH_DURATION_MS, (time.monotonic() - _t0) * 1000.0, {"backend": "bm25"})
    return merged


def merge_vector_and_bm25(
    vector_results: list[dict],
    bm25_results: list[dict],
) -> list[dict]:
    """Fuse vector and BM25 results using RRF with vector-priority rescue.

    Preserves original vector scores through fusion so downstream stages
    operate on meaningful signal instead of flat RRF noise.
    """
    if not bm25_results:
        return vector_results[:20]
    if not vector_results:
        out = []
        for r in bm25_results:
            entry = dict(r)
            entry["score"] = entry.get("bm25_score", 0) * BM25_WEIGHT
            out.append(entry)
        return sorted(out, key=lambda x: x["score"], reverse=True)

    vector_id_scores: dict[str, float] = {}
    matched_passages: dict[str, str] = {}
    bm25_ranks: dict[str, int] = {}
    for rank, r in enumerate(bm25_results, start=1):
        rid = r.get("id") or r.get("qdrant_id", "")
        if rid and rid not in bm25_ranks:
            bm25_ranks[rid] = rank
        mp = r.get("matched_passage")
        if rid and mp:
            matched_passages[rid] = str(mp)
    for r in vector_results:
        rid = r.get("id") or r.get("qdrant_id", "")
        if rid:
            vector_id_scores[rid] = r.get("score", 0)
            mp = r.get("matched_passage")
            if mp:
                matched_passages[rid] = str(mp)

    rankings = [vector_results, bm25_results]
    merged = rrf_merge(rankings, k=20)

    # Preserve vector-priority rescue above retrieval threshold while genuinely
    # incorporating BM25 rank agreement (INIT-031): previously max(rrf, vec+0.5)
    # completely ignored BM25 among top vector hits because rrf <= 0.10 << 0.5.
    vector_top_ids = {(r.get("id") or r.get("qdrant_id", "")) for r in vector_results[:12]}
    for r in merged:
        rid = r.get("id") or r.get("qdrant_id", "")
        r["vector_score"] = vector_id_scores.get(rid, 0)
        r["score"] = r["rrf_score"]
        if rid in vector_top_ids:
            bm25_rank = bm25_ranks.get(rid)
            bm25_bonus = (2.0 / (20 + bm25_rank)) if bm25_rank is not None else 0.0
            r["score"] = max(r["score"], r["vector_score"] + 0.5 + bm25_bonus)
        if "bm25_score" not in r:
            r["bm25_score"] = 0
        if rid in matched_passages and not r.get("matched_passage"):
            r["matched_passage"] = matched_passages[rid]

    merged.sort(key=lambda x: x["score"], reverse=True)
    return merged[:20]
