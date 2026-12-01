"""Tiered context abstraction — L0 (abstract), L1 (overview), L2 (full text).

On ingest, optionally generates compact L0 (~100 tokens) and L1 (~500 tokens)
summaries stored alongside the full L2 text. When ``TIERED_CONTEXT_ENABLED`` is
False (the v3 zero-LLM default), deterministic extractive helpers produce L0
headlines and query-centered L1 windows with zero LLM/network calls.
"""

from __future__ import annotations

import logging
import math
import re

from archivist.core.config import L0_MAX_TOKENS, L1_MAX_TOKENS, TIERED_CONTEXT_ENABLED
from archivist.features.llm import llm_query
from archivist.utils.tokenizer import count_tokens

logger = logging.getLogger("archivist.tiering")

_L0_SYSTEM = (
    "Summarize the following text in one short sentence (~20 words). "
    "Capture the single most important idea. Return ONLY the sentence, no preamble."
)

_L1_SYSTEM = (
    "Produce a concise overview of the following text in 2-4 sentences. "
    "Include key entities, dates, and actionable facts. "
    "Return ONLY the overview, no preamble or markdown."
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_RE = re.compile(r"[\w./:-]{2,}")
_HEADING_PREFIX_RE = re.compile(r"^#{1,6}\s+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def _truncate_chars_to_tokens(text: str, max_tokens: int) -> str:
    """Binary-search a character prefix whose token count is ``<= max_tokens``."""
    if not text or max_tokens <= 0:
        return ""
    lo, hi = 1, len(text)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].strip()
        if not candidate or count_tokens(candidate) <= max_tokens:
            if candidate:
                best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate *text* on a word boundary so ``count_tokens(result) <= max_tokens``."""
    cleaned = text.strip()
    if not cleaned or max_tokens <= 0:
        return ""
    if count_tokens(cleaned) <= max_tokens:
        return cleaned

    words = cleaned.split()
    if not words:
        return _truncate_chars_to_tokens(cleaned, max_tokens)

    lo, hi = 1, len(words)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = " ".join(words[:mid])
        if count_tokens(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    if best:
        return best
    # Single word/run (e.g., CJK or emoji) exceeds max_tokens — binary-search characters.
    return _truncate_chars_to_tokens(cleaned, max_tokens)


def extract_l0_deterministic(text: str, max_tokens: int = 100) -> str:
    """Extract a deterministic, zero-LLM L0 headline/first-sentence summary.

    Uses the first markdown heading and/or first sentence, capped strictly at
    *max_tokens*. Performs zero network or LLM calls.
    """
    cleaned = (text or "").strip()
    if not cleaned or max_tokens <= 0:
        return ""

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return ""

    first_line = lines[0]
    is_heading = bool(_HEADING_PREFIX_RE.match(first_line))
    heading = _HEADING_PREFIX_RE.sub("", first_line).strip() if is_heading else ""

    if is_heading and len(lines) > 1:
        rest = " ".join(lines[1:])
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(rest) if s.strip()]
        lead = f"{heading}: {sentences[0]}" if sentences else heading
        return _truncate_to_tokens(lead, max_tokens)

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    first = _HEADING_PREFIX_RE.sub("", sentences[0]).strip() if sentences else cleaned
    return _truncate_to_tokens(first, max_tokens)


def _extract_query_terms(query: str) -> list[str]:
    raw = [tok.lower() for tok in _TOKEN_RE.findall(query or "")]
    if not raw:
        return []
    filtered = [tok for tok in raw if tok not in _STOPWORDS]
    return filtered or raw


def _window_around_single_segment(segment: str, terms: set[str], max_tokens: int) -> str:
    """Slice a single long segment around the first matching query term, keeping the anchor."""
    words = segment.split()
    if not words or max_tokens <= 0:
        return ""
    anchor = 0
    if terms:
        for idx, word in enumerate(words):
            low = word.lower()
            if any(t in low for t in terms):
                anchor = idx
                break

    if count_tokens(words[anchor]) > max_tokens:
        return _truncate_to_tokens(words[anchor], max_tokens)

    # Expand outward symmetrically around *anchor* while staying strictly within max_tokens.
    left = anchor
    right = anchor
    while True:
        expanded = False
        if right + 1 < len(words):
            cand = " ".join(words[left : right + 2])
            if count_tokens(cand) <= max_tokens:
                right += 1
                expanded = True
        if left - 1 >= 0:
            cand = " ".join(words[left - 1 : right + 1])
            if count_tokens(cand) <= max_tokens:
                left -= 1
                expanded = True
        if not expanded:
            break
    return " ".join(words[left : right + 1])


def _strip_leading_heading(text: str) -> str:
    """Drop a prepended markdown heading line from a passage snippet for anchor matching."""
    lines = (text or "").strip().splitlines()
    if len(lines) >= 2 and _HEADING_PREFIX_RE.match(lines[0].strip()):
        return "\n".join(lines[1:]).strip()
    return (text or "").strip()


def extract_l1_query_window(
    text: str,
    query: str,
    max_tokens: int = 300,
    anchor_hint: str = "",
) -> str:
    """Extract a deterministic BM25/term-centered L1 snippet around query terms.

    When *anchor_hint* (e.g. a semantically matched child passage snippet from
    INIT-031/SPEC-002) is supplied, segments overlapping *anchor_hint* receive a
    strong anchor boost so semantic-only vector hits still center on the
    relevant passage even with zero lexical overlap against *query*.

    When both *query* and *anchor_hint* have no overlap with *text*, returns
    leading sentences up to *max_tokens*. Performs zero network or LLM calls.
    """
    cleaned = (text or "").strip()
    if not cleaned or max_tokens <= 0:
        return ""
    if count_tokens(cleaned) <= max_tokens:
        return cleaned

    segments = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    if not segments:
        return _truncate_to_tokens(cleaned, max_tokens)

    q_terms = _extract_query_terms(query)
    anchor_body = _strip_leading_heading(anchor_hint) if anchor_hint else ""
    anchor_terms = set(_extract_query_terms(anchor_body)) if anchor_body else set()
    anchor_lower = anchor_body.lower()

    if len(segments) == 1:
        return _window_around_single_segment(segments[0], set(q_terms) | anchor_terms, max_tokens)

    if not q_terms and not anchor_terms:
        chosen: list[str] = []
        used = 0
        for seg in segments:
            seg_toks = count_tokens(seg)
            if chosen and used + seg_toks > max_tokens:
                break
            if not chosen and seg_toks > max_tokens:
                return _truncate_to_tokens(seg, max_tokens)
            chosen.append(seg)
            used += seg_toks
        return _truncate_to_tokens(" ".join(chosen), max_tokens)

    # Document-internal IDF + BM25-like TF saturation across segments.
    q_unique = set(q_terms)
    seg_tokens_list = [[tok.lower() for tok in _TOKEN_RE.findall(seg)] for seg in segments]
    n_segs = len(segments)
    df: dict[str, int] = {}
    for toks in seg_tokens_list:
        for t in set(toks) & q_unique:
            df[t] = df.get(t, 0) + 1

    query_lower = (query or "").strip().lower()
    scores: list[float] = []
    for idx, (seg, toks) in enumerate(zip(segments, seg_tokens_list)):
        if not toks:
            scores.append(0.0)
            continue
        tf_counts: dict[str, int] = {}
        for tok in toks:
            if tok in q_unique:
                tf_counts[tok] = tf_counts.get(tok, 0) + 1
        score = 0.0
        for term, tf in tf_counts.items():
            idf = math.log(1.0 + (n_segs / (1.0 + df.get(term, 0))))
            score += idf * (tf / (tf + 1.2))
        seg_lower = seg.lower()
        if len(query_lower) >= 4 and query_lower in seg_lower:
            score += 2.0
        # INIT-031/SPEC-003 + INIT-032: semantic passage anchor boost (skip leading header).
        # Give full boost when the segment also matches query terms, and a bounded
        # fallback boost when lexical score is 0 so semantic paraphrases still anchor
        # cleanly without letting unrelated assistant chunks override a direct query match.
        if anchor_lower and not (idx == 0 and _HEADING_PREFIX_RE.match(seg)):
            if len(seg_lower) >= 15 and seg_lower in anchor_lower:
                score += 3.0 if score > 0.0 else 1.5
            elif anchor_terms:
                seg_set = set(toks)
                overlap = len(seg_set & anchor_terms)
                if overlap >= 2:
                    factor = 2.0 if score > 0.0 else 1.0
                    score += factor * (overlap / max(len(seg_set), 1))
        scores.append(score)

    best_idx = max(range(n_segs), key=lambda i: scores[i])
    if scores[best_idx] <= 0.0:
        # No query terms or anchor hint matched — return leading sentences.
        return extract_l1_query_window(cleaned, "", max_tokens=max_tokens)

    # INIT-030/SPEC-001 + INIT-032/SPEC-001: always preserve a leading markdown
    # heading (e.g. session date/title) when the query-centered window starts
    # mid-document so temporal ordering and event dates are never stripped.
    lead_heading = ""
    heading_reserve = 0
    if best_idx > 0 and _HEADING_PREFIX_RE.match(segments[0]) and max_tokens >= 32:
        h_cap = min(max(16, max_tokens // 3), 40)
        h_cand = segments[0]
        h_toks = count_tokens(h_cand)
        if h_toks > h_cap:
            h_cand = _truncate_to_tokens(h_cand, h_cap)
            h_toks = count_tokens(h_cand)
        if h_cand and h_toks + 1 < max_tokens:
            lead_heading = h_cand
            heading_reserve = h_toks + 1

    anchor_toks = count_tokens(segments[best_idx])
    if anchor_toks > max_tokens - heading_reserve:
        window = _window_around_single_segment(
            segments[best_idx], q_unique, max_tokens - heading_reserve
        )
        return f"{lead_heading}\n{window}" if lead_heading else window

    # Expand a contiguous window around the highest-scoring anchor sentence
    # in O(N) using cached per-segment token counts rather than re-tokenizing
    # the growing joined prefix on every step.
    seg_tok_cache: dict[int, int] = {best_idx: anchor_toks}

    def _seg_tokens(idx: int) -> int:
        cached = seg_tok_cache.get(idx)
        if cached is None:
            cached = count_tokens(segments[idx])
            seg_tok_cache[idx] = cached
        return cached

    def _expand_window(
        anchor: int,
        budget: int,
        min_idx: int = 0,
        max_idx: int = n_segs - 1,
        start_state: tuple[int, int, int, int, int] | None = None,
    ) -> tuple[int, int, int, int, int]:
        """Expand a balanced left/right window around *anchor* within *budget* tokens."""
        if start_state is not None:
            left, right, used, left_tokens, right_tokens = start_state
        else:
            a_toks = _seg_tokens(anchor)
            if a_toks > budget:
                return anchor, anchor, a_toks, 0, 0
            left = anchor
            right = anchor
            left_tokens = 0
            right_tokens = 0
            used = a_toks
        while True:
            expanded = False
            can_right = right + 1 <= max_idx
            can_left = left - 1 >= min_idx
            # Prefer the higher-scoring neighbor; on ties (e.g. both 0.0), expand
            # whichever side has fewer tokens so the window stays genuinely centered
            # around the query anchor rather than skewing 100% right.
            neighbors: list[tuple[float, int, str]] = []
            if can_right:
                neighbors.append((scores[right + 1], -right_tokens, "right"))
            if can_left:
                neighbors.append((scores[left - 1], -left_tokens, "left"))
            neighbors.sort(key=lambda item: (item[0], item[1]), reverse=True)

            for _, _, direction in neighbors:
                next_idx = right + 1 if direction == "right" else left - 1
                # +1 token headroom for the joining space between segments.
                added = _seg_tokens(next_idx) + 1
                if used + added <= budget:
                    if direction == "right":
                        right = next_idx
                        right_tokens += added
                    else:
                        left = next_idx
                        left_tokens += added
                    used += added
                    expanded = True
                    break
            if not expanded:
                break
        return left, right, used, left_tokens, right_tokens

    avail_tokens = max_tokens - heading_reserve

    # Multi-anchor passage extraction (INIT-030/SPEC-001): in long documents
    # where query terms appear in two distant regions (e.g., an early user
    # statement and a later assistant recap), allocate ~60% of the window to
    # the primary anchor and ~40% to a strong distant secondary anchor
    # (score >= 0.5 * best) instead of filling the budget with zero-score
    # adjacent boilerplate.
    windows: list[tuple[int, int]]
    if avail_tokens >= 140:
        primary_budget = max(anchor_toks, int(avail_tokens * 0.60))
        state1 = _expand_window(best_idx, primary_budget)
        l1, r1, used1, _, _ = state1
        threshold = scores[best_idx] * 0.5
        best_second = -1
        best_second_score = 0.0
        for idx, sc in enumerate(scores):
            if l1 <= idx <= r1:
                continue
            if sc >= threshold and sc > best_second_score:
                best_second = idx
                best_second_score = sc
        rem_for_second = avail_tokens - used1 - 2  # reserve 2 tokens for "\n...\n"
        if best_second >= 0 and rem_for_second >= _seg_tokens(best_second):
            if best_second < l1:
                l2, r2, _, _, _ = _expand_window(
                    best_second, rem_for_second, min_idx=0, max_idx=l1 - 1
                )
            else:
                l2, r2, _, _, _ = _expand_window(
                    best_second, rem_for_second, min_idx=r1 + 1, max_idx=n_segs - 1
                )
            windows = sorted([(l1, r1), (l2, r2)], key=lambda span: span[0])
        else:
            l_full, r_full, _, _, _ = _expand_window(best_idx, avail_tokens, start_state=state1)
            windows = [(l_full, r_full)]
    else:
        l_full, r_full, _, _, _ = _expand_window(best_idx, avail_tokens)
        windows = [(l_full, r_full)]

    # Merge contiguous/adjacent spans cleanly; join distant spans with "\n...\n".
    merged: list[tuple[int, int]] = []
    for span in windows:
        if merged and span[0] <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], span[1]))
        else:
            merged.append(span)

    body = "\n...\n".join(" ".join(segments[lo : hi + 1]) for lo, hi in merged)
    if lead_heading and merged[0][0] > 0:
        return _truncate_to_tokens(f"{lead_heading}\n{body}", max_tokens)
    return _truncate_to_tokens(body, max_tokens)


async def generate_tiers(text: str) -> dict:
    """Return {"l0": str, "l1": str, "l2": str} for a chunk of text.

    When tiering is disabled or LLM fails, l0 and l1 use deterministic
    zero-LLM extractive summaries.
    """
    l2 = text

    if not TIERED_CONTEXT_ENABLED or len(text.strip()) < 80:
        return {
            "l0": extract_l0_deterministic(text, max_tokens=L0_MAX_TOKENS),
            "l1": extract_l1_query_window(text, "", max_tokens=L1_MAX_TOKENS),
            "l2": l2,
        }

    try:
        l0 = await llm_query(text[:3000], system=_L0_SYSTEM, max_tokens=60)
        l0 = l0.strip()
    except Exception as e:
        logger.warning("L0 generation failed, falling back to deterministic L0: %s", e)
        l0 = extract_l0_deterministic(text, max_tokens=L0_MAX_TOKENS)

    try:
        l1 = await llm_query(text[:4000], system=_L1_SYSTEM, max_tokens=200)
        l1 = l1.strip()
    except Exception as e:
        logger.warning("L1 generation failed, falling back to deterministic L1: %s", e)
        l1 = extract_l1_query_window(text, "", max_tokens=L1_MAX_TOKENS)

    return {"l0": l0, "l1": l1, "l2": l2}


def select_tier(hit: dict, tier: str = "l2", query: str = "") -> str:
    """Extract the requested tier text from a search hit's payload.

    Falls back deterministically to extractive L0/L1 from full text (``l2`` or
    ``text``) when pre-computed tier text is absent.
    """
    full_text = hit.get("l2") or hit.get("text", "")
    if tier == "l0":
        return hit.get("l0") or extract_l0_deterministic(full_text, max_tokens=L0_MAX_TOKENS)
    if tier == "l1":
        return hit.get("l1") or extract_l1_query_window(
            full_text,
            query,
            max_tokens=L1_MAX_TOKENS,
            anchor_hint=str(hit.get("matched_passage") or ""),
        )
    return full_text
