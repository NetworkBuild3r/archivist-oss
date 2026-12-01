"""Merge and deduplicate hits from multi-agent vector search."""

import hashlib


def dedupe_vector_hits(hits: list[dict]) -> list[dict]:
    """Drop near-duplicate chunks (same file + chunk index, or same text prefix).

    When a synthetic question point and its source chunk both match, they share
    the same (file_path, chunk_index, text[:240]) key.  We keep the copy with
    the higher score so the best semantic match wins regardless of which
    representation produced it.  The winner is tagged with
    ``synthetic_match=True`` if either copy was a synthetic question hit.
    """
    best: dict[str, dict] = {}
    for h in hits:
        fp = str(h.get("file_path", ""))
        idx = h.get("chunk_index", 0)
        text = str(h.get("text", ""))[:240]
        key = hashlib.sha256(f"{fp}\0{idx}\0{text}".encode()).hexdigest()

        is_synth = h.get("representation_type") == "synthetic_question"

        existing = best.get(key)
        if existing is None:
            entry = dict(h)
            if is_synth:
                entry["synthetic_match"] = True
            best[key] = entry
        else:
            if is_synth:
                existing["synthetic_match"] = True
            if h.get("score", 0) > existing.get("score", 0):
                new_entry = dict(h)
                new_entry["synthetic_match"] = existing.get("synthetic_match", False) or is_synth
                best[key] = new_entry

    return list(best.values())


async def collapse_children_to_parents(
    hits: list[dict],
    *,
    namespace: str = "",
) -> list[dict]:
    """Collapse child passage/micro-chunk hits back to their canonical parent memory.

    INIT-031/SPEC-002:
    1. Resolves parent IDs from ``parent_id`` payload fields (Qdrant) and a single
       batched ``memory_points`` lookup for FTS5 child hits (``chunk_index > 0``).
    2. Hydrates missing parent ``text`` + provenance from ``memory_chunks`` in one
       namespace-scoped query (excluding suppressed parents).
    3. Deduplicates multiple child hits for the same parent, keeping ``max(score)``,
       ``max(bm25_score)``, ``max(vector_score)``, and attaching ``matched_passage``
       (the highest-scoring child snippet) so downstream context packing centers on
       the semantically matched region.
    """
    if not hits:
        return []

    from archivist.storage.graph_points import (
        fetch_parent_chunks_batch,
        resolve_parent_ids_batch,
    )

    # Identify FTS5 / payload-less child hits that need parent_id lookup via memory_points.
    need_parent_lookup: list[str] = []
    for h in hits:
        if h.get("parent_id"):
            continue
        if (h.get("chunk_index") or 0) > 0:
            hid = str(h.get("id") or h.get("qdrant_id") or "")
            if hid:
                need_parent_lookup.append(hid)

    resolved_parents = (
        await resolve_parent_ids_batch(need_parent_lookup) if need_parent_lookup else {}
    )

    # Fast path: no child hits present in this batch.
    has_any_child = bool(resolved_parents) or any(
        bool(h.get("parent_id")) and not h.get("is_parent") for h in hits
    )
    if not has_any_child:
        return hits

    # Collect parent hits already present in *hits* so child hits that outrank
    # their parent adopt the parent's full text/metadata immediately without
    # dropping the higher child score (INIT-031/SPEC-002).
    present_parent_hits: dict[str, dict] = {}
    parent_ids_to_hydrate: list[str] = []
    for h in hits:
        hid = str(h.get("id") or h.get("qdrant_id") or "")
        pid = str(h.get("parent_id") or resolved_parents.get(hid) or "")
        if not pid or pid == hid:
            if hid and hid not in present_parent_hits:
                present_parent_hits[hid] = h
        else:
            parent_ids_to_hydrate.append(pid)

    missing_parents = [p for p in parent_ids_to_hydrate if p not in present_parent_hits]
    hydrated = (
        await fetch_parent_chunks_batch(missing_parents, namespace=namespace)
        if missing_parents
        else {}
    )

    def _effective_rank_score(item: dict) -> float:
        return max(
            float(item.get("score") or 0.0),
            float(item.get("bm25_score") or 0.0),
            float(item.get("rrf_score") or 0.0),
        )

    # Group by canonical parent ID (or own ID for standalone memories).
    grouped: dict[str, dict] = {}
    best_child_info: dict[str, tuple[float, str]] = {}

    for h in hits:
        hid = str(h.get("id") or h.get("qdrant_id") or "")
        pid = str(h.get("parent_id") or resolved_parents.get(hid) or "")
        is_child = bool(pid) and pid != hid
        canonical_id = pid if is_child else hid
        if not canonical_id:
            continue

        h_score = float(h.get("score") or 0.0)
        h_bm25 = float(h.get("bm25_score") or 0.0)
        h_vec = float(h.get("vector_score") or 0.0)
        h_rank = _effective_rank_score(h)

        if is_child:
            child_text = str(h.get("text") or "").strip()
            if child_text:
                prev = best_child_info.get(canonical_id)
                if prev is None or h_rank > prev[0]:
                    best_child_info[canonical_id] = (h_rank, child_text)

        existing = grouped.get(canonical_id)
        if existing is None:
            if is_child:
                p_present = present_parent_hits.get(canonical_id)
                p_row = hydrated.get(canonical_id)
                if p_present is not None:
                    # Parent hit is also in *hits* (usually at a lower rank);
                    # start from the authoritative parent hit and preserve the
                    # child's higher vector/BM25 score.
                    entry = dict(p_present)
                    entry["id"] = canonical_id
                    entry["qdrant_id"] = canonical_id
                    entry["parent_id"] = None
                    entry["is_parent"] = True
                    entry["chunk_index"] = 0
                    entry["score"] = max(h_score, float(p_present.get("score") or 0.0))
                    max_bm25 = max(h_bm25, float(p_present.get("bm25_score") or 0.0))
                    if max_bm25 > 0:
                        entry["bm25_score"] = max_bm25
                    max_vec = max(h_vec, float(p_present.get("vector_score") or 0.0))
                    if max_vec > 0:
                        entry["vector_score"] = max_vec
                    if h.get("source_trace") and not entry.get("source_trace"):
                        entry["source_trace"] = h["source_trace"]
                elif p_row is None:
                    # Parent missing or suppressed — if namespace-scoped hydration
                    # found no active parent row for a store passage chunk, skip
                    # suppressed/orphaned children rather than leaking raw child text
                    # unless it's a legacy indexed chunk not in memory_chunks.
                    if h.get("chunk_type") == "passage":
                        continue
                    entry = dict(h)
                    entry["id"] = canonical_id
                    entry["qdrant_id"] = canonical_id
                else:
                    # Start from child metadata (keeps source_trace, team, etc.) and
                    # overlay authoritative parent text + envelope from memory_chunks.
                    entry = dict(h)
                    _parent_text = p_row.get("text") or h.get("text", "")
                    _parent_date = p_row.get("date") or h.get("date", "")
                    _parent_cdate = h.get("content_date", "")
                    if not _parent_cdate and _parent_text:
                        from archivist.retrieval.temporal_parser import (
                            extract_content_date_from_text,
                        )

                        _parent_cdate = extract_content_date_from_text(_parent_text)
                    entry.update(
                        {
                            "id": canonical_id,
                            "qdrant_id": canonical_id,
                            "text": _parent_text,
                            "file_path": p_row.get("file_path") or h.get("file_path", ""),
                            "date": _parent_date,
                            "content_date": _parent_cdate,
                            "agent_id": p_row.get("agent_id") or h.get("agent_id", ""),
                            "namespace": p_row.get("namespace") or h.get("namespace", ""),
                            "memory_type": p_row.get("memory_type") or h.get("memory_type", ""),
                            "actor_id": p_row.get("actor_id") or h.get("actor_id", ""),
                            "actor_type": p_row.get("actor_type") or h.get("actor_type", ""),
                            "tier_label": p_row.get("tier_label") or h.get("tier_label", "l2"),
                            "parent_id": None,
                            "is_parent": True,
                            "chunk_index": 0,
                        }
                    )
                    for env_key in (
                        "source",
                        "subject",
                        "confidence",
                        "sensitivity",
                        "purpose",
                        "statement_kind",
                    ):
                        if p_row.get(env_key) is not None and p_row.get(env_key) != "":
                            entry[env_key] = p_row[env_key]
            else:
                entry = dict(h)
                entry["id"] = canonical_id
                entry["qdrant_id"] = canonical_id
            grouped[canonical_id] = entry
        else:
            # If the real parent hit arrives after a child hit, adopt parent text/fields
            # while keeping the higher score across parent and children.
            if not is_child:
                prev_score = float(existing.get("score") or 0.0)
                prev_bm25 = float(existing.get("bm25_score") or 0.0)
                prev_vec = float(existing.get("vector_score") or 0.0)
                merged = dict(h)
                merged["id"] = canonical_id
                merged["qdrant_id"] = canonical_id
                merged["score"] = max(h_score, prev_score)
                if max(h_bm25, prev_bm25) > 0:
                    merged["bm25_score"] = max(h_bm25, prev_bm25)
                if max(h_vec, prev_vec) > 0:
                    merged["vector_score"] = max(h_vec, prev_vec)
                grouped[canonical_id] = merged
            else:
                if h_score > float(existing.get("score") or 0.0):
                    existing["score"] = h_score
                if h_bm25 > float(existing.get("bm25_score") or 0.0):
                    existing["bm25_score"] = h_bm25
                if h_vec > float(existing.get("vector_score") or 0.0):
                    existing["vector_score"] = h_vec
                if h.get("source_trace") and not existing.get("source_trace"):
                    existing["source_trace"] = h["source_trace"]

    for cid, (_, passage) in best_child_info.items():
        if cid in grouped:
            grouped[cid]["matched_passage"] = passage

    return sorted(grouped.values(), key=_effective_rank_score, reverse=True)
