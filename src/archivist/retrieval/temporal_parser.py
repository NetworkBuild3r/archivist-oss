"""Deterministic <2ms temporal window and needle extractor (INIT-026/SPEC-014).

Zero LLM calls. Extracts:
- Explicit or relative point-in-time / window bounds anchored on ``reference_time``
  (e.g. ``"as of 2025-03-15"``, ``"in March 2025"``, ``"Q1 2025"``,
  ``"yesterday"``, ``"last week"``, ``"last 30 days"``, ``"between 2025-01-01 and 2025-06-01"``).
- Exact technical needles (UUIDs, ports, paths, error codes, identifiers) using
  ``NEEDLE_PATTERNS``.
- Query entity seed terms (non-stopword tokens & multi-word phrases) for
  hit-seeded graph lookup.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from archivist.utils.chunking import NEEDLE_PATTERNS

_MONTH_MAP: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})(?:T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})?)?\b")
_AS_OF_RE = re.compile(
    r"\b(?:as\s+of|on|at|in)\s+(\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})?)?)\b",
    re.IGNORECASE,
)
_BETWEEN_RE = re.compile(
    r"\bbetween\s+(\d{4}-\d{2}-\d{2})\s+and\s+(\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
_BEFORE_RE = re.compile(r"\b(?:before|prior\s+to|until)\s+(\d{4}-\d{2}-\d{2})\b", re.IGNORECASE)
_AFTER_RE = re.compile(r"\b(?:after|since|from)\s+(\d{4}-\d{2}-\d{2})\b", re.IGNORECASE)
_MONTH_YEAR_RE = re.compile(
    r"\b(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|"
    r"august|aug|september|sep|sept|october|oct|november|nov|december|dec)\s+(\d{4})\b",
    re.IGNORECASE,
)
_QUARTER_RE = re.compile(r"\bQ([1-4])\s+(\d{4})\b", re.IGNORECASE)
_IN_YEAR_RE = re.compile(r"\b(?:in|during|for)\s+(19\d{2}|20\d{2})\b", re.IGNORECASE)
_LAST_N_RE = re.compile(
    r"\b(?:last|past)\s+(\d{1,3})\s+(day|days|week|weeks|month|months|year|years)\b",
    re.IGNORECASE,
)
_HISTORICAL_HINT_RE = re.compile(
    r"\b(?:previously|formerly|used\s+to|historically|earlier|originally|was\s+originally|back\s+in)\b",
    re.IGNORECASE,
)
_RECENCY_HINT_RE = re.compile(
    r"\b(?:currently|latest|now|today|recent|recently|newest|current)\b",
    re.IGNORECASE,
)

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
        "not",
        "no",
        "and",
        "but",
        "or",
        "if",
        "then",
        "when",
        "where",
        "why",
        "how",
        "what",
        "which",
        "who",
        "this",
        "that",
        "these",
        "those",
        "of",
        "in",
        "to",
        "for",
        "with",
        "on",
        "at",
        "from",
        "by",
        "as",
        "into",
        "about",
        "between",
        "before",
        "after",
        "during",
        "since",
        "until",
        "last",
        "past",
        "yesterday",
        "today",
        "week",
        "month",
        "year",
        "days",
        "weeks",
        "months",
        "years",
        "tell",
        "show",
        "find",
        "get",
        "give",
        "me",
        "my",
        "our",
        "your",
        "we",
        "they",
        "it",
        "its",
    }
)
_WORD_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{1,63}")


@dataclass(frozen=True)
class ParsedTemporalQuery:
    """Deterministic Stage-1 parse output for a retrieval query."""

    raw_query: str
    as_of: str | None = None
    window_start: str | None = None
    window_end: str | None = None
    temporal_intent: str = "neutral"  # "historical" | "recency" | "neutral"
    needles: tuple[str, ...] = ()
    seed_terms: tuple[str, ...] = ()


def _parse_reference_dt(reference_time: datetime | str | None) -> datetime:
    if reference_time is None:
        return datetime.now(UTC)
    if isinstance(reference_time, datetime):
        return reference_time if reference_time.tzinfo else reference_time.replace(tzinfo=UTC)
    raw = str(reference_time).strip()
    if not raw:
        return datetime.now(UTC)
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return datetime.now(UTC)


_FILE_PATH_NEEDLE_RE = re.compile(r"(?:^|[\s'\"(])(/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+)")


def _extract_needles(query: str) -> tuple[str, ...]:
    seen: set[str] = set()
    needles: list[str] = []
    for pat in NEEDLE_PATTERNS:
        for m in pat.finditer(query):
            tok = m.group().strip()
            if tok and len(tok) >= 3 and tok not in seen:
                seen.add(tok)
                needles.append(tok)
    for m in _FILE_PATH_NEEDLE_RE.finditer(query):
        tok = m.group(1).strip()
        if tok and tok not in seen:
            seen.add(tok)
            needles.append(tok)
    return tuple(needles[:16])


def _extract_seed_terms(query: str) -> tuple[str, ...]:
    seen: set[str] = set()
    terms: list[str] = []
    for m in _WORD_TOKEN_RE.finditer(query):
        tok = m.group()
        low = tok.lower()
        if low in _STOPWORDS or len(low) < 2:
            continue
        if low not in seen:
            seen.add(low)
            terms.append(tok)
    return tuple(terms[:12])


def parse_temporal_query(
    query: str,
    *,
    explicit_as_of: str | None = None,
    reference_time: datetime | str | None = None,
) -> ParsedTemporalQuery:
    """Parse temporal intent, valid-time point/window, and needles in <2ms.

    Args:
        query: User or agent query string.
        explicit_as_of: Caller-supplied ISO timestamp/date. Always wins over
            heuristically inferred timestamps.
        reference_time: Anchor clock for relative phrases (``yesterday``,
            ``last week``, ``last N days``). Defaults to current UTC time.
    """
    q = query or ""
    ref_dt = _parse_reference_dt(reference_time)
    needles = _extract_needles(q)
    seed_terms = _extract_seed_terms(q)

    as_of: str | None = explicit_as_of.strip() if explicit_as_of else None
    window_start: str | None = None
    window_end: str | None = None
    intent = "neutral"

    if as_of:
        intent = "historical"
        return ParsedTemporalQuery(
            raw_query=q,
            as_of=as_of,
            window_start=window_start,
            window_end=window_end,
            temporal_intent=intent,
            needles=needles,
            seed_terms=seed_terms,
        )

    lower = q.lower()

    # 1. Explicit date range: "between YYYY-MM-DD and YYYY-MM-DD"
    m_between = _BETWEEN_RE.search(q)
    if m_between:
        d1, d2 = m_between.group(1), m_between.group(2)
        window_start = f"{d1}T00:00:00+00:00"
        window_end = f"{d2}T23:59:59+00:00"
        as_of = window_end
        intent = "historical"
    # 2. Explicit point-in-time: "as of YYYY-MM-DD..."
    elif m_as_of := _AS_OF_RE.search(q):
        raw_ts = m_as_of.group(1)
        as_of = raw_ts if "T" in raw_ts else f"{raw_ts}T23:59:59+00:00"
        intent = "historical"
    # 3. Before / until YYYY-MM-DD
    elif m_before := _BEFORE_RE.search(q):
        d = m_before.group(1)
        window_end = f"{d}T00:00:00+00:00"
        as_of = window_end
        intent = "historical"
    # 4. After / since YYYY-MM-DD
    elif m_after := _AFTER_RE.search(q):
        d = m_after.group(1)
        window_start = f"{d}T00:00:00+00:00"
        intent = "recency"
    # 5. Month + Year: "in March 2025"
    elif m_my := _MONTH_YEAR_RE.search(q):
        month = _MONTH_MAP[m_my.group(1).lower()]
        year = int(m_my.group(2))
        last_day = calendar.monthrange(year, month)[1]
        window_start = f"{year:04d}-{month:02d}-01T00:00:00+00:00"
        window_end = f"{year:04d}-{month:02d}-{last_day:02d}T23:59:59+00:00"
        as_of = window_end
        intent = "historical"
    # 6. Quarter + Year: "Q1 2025"
    elif m_q := _QUARTER_RE.search(q):
        quarter = int(m_q.group(1))
        year = int(m_q.group(2))
        start_month = (quarter - 1) * 3 + 1
        end_month = start_month + 2
        last_day = calendar.monthrange(year, end_month)[1]
        window_start = f"{year:04d}-{start_month:02d}-01T00:00:00+00:00"
        window_end = f"{year:04d}-{end_month:02d}-{last_day:02d}T23:59:59+00:00"
        as_of = window_end
        intent = "historical"
    # 7. Year mention: "in 2024"
    elif m_yr := _IN_YEAR_RE.search(q):
        year = int(m_yr.group(1))
        window_start = f"{year:04d}-01-01T00:00:00+00:00"
        window_end = f"{year:04d}-12-31T23:59:59+00:00"
        as_of = window_end
        intent = "historical"
    # 8. Relative windows anchored on reference_time
    elif m_last_n := _LAST_N_RE.search(lower):
        count = int(m_last_n.group(1))
        unit = m_last_n.group(2)
        days = count
        if unit.startswith("week"):
            days = count * 7
        elif unit.startswith("month"):
            days = count * 30
        elif unit.startswith("year"):
            days = count * 365
        window_start = (ref_dt - timedelta(days=days)).isoformat()
        window_end = ref_dt.isoformat()
        intent = "recency"
    elif "yesterday" in lower:
        y_day = (ref_dt - timedelta(days=1)).date()
        window_start = f"{y_day.isoformat()}T00:00:00+00:00"
        window_end = f"{y_day.isoformat()}T23:59:59+00:00"
        as_of = window_end
        intent = "historical"
    elif "last week" in lower:
        window_start = (ref_dt - timedelta(days=7)).isoformat()
        window_end = ref_dt.isoformat()
        intent = "recency"
    elif "last month" in lower:
        window_start = (ref_dt - timedelta(days=30)).isoformat()
        window_end = ref_dt.isoformat()
        intent = "recency"
    elif m_iso := _ISO_DATE_RE.search(q):
        raw_ts = m_iso.group(0)
        as_of = raw_ts if "T" in raw_ts else f"{raw_ts}T23:59:59+00:00"
        intent = "historical"

    if intent == "neutral":
        if _HISTORICAL_HINT_RE.search(q):
            intent = "historical"
        elif _RECENCY_HINT_RE.search(q):
            intent = "recency"

    return ParsedTemporalQuery(
        raw_query=q,
        as_of=as_of,
        window_start=window_start,
        window_end=window_end,
        temporal_intent=intent,
        needles=needles,
        seed_terms=seed_terms,
    )


_HEADER_DATE_RE = re.compile(
    r"(?<![0-9])((?:19|20)\d{2})[-/](0[1-9]|1[0-2])[-/](0[1-9]|[12]\d|3[01])(?![0-9])"
)


def normalize_date_str(raw: object) -> str:
    """Validate and normalize a ``YYYY-MM-DD`` or ``YYYY/MM/DD`` date string.

    Returns ``"YYYY-MM-DD"`` on valid calendar dates, or ``""`` otherwise.
    """
    if not raw or not isinstance(raw, str):
        return ""
    m = _HEADER_DATE_RE.search(raw.strip()[:32])
    if not m:
        return ""
    candidate = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    try:
        datetime.strptime(candidate, "%Y-%m-%d")
    except ValueError:
        return ""
    return candidate


def extract_content_date_from_text(text: str) -> str:
    """Extract a ``YYYY-MM-DD`` content date from the leading header line of *text*.

    INIT-032/SPEC-001: explicitly stored sessions, daily logs, and dated notes
    frequently carry their true event date in a leading heading/header line
    (e.g. ``# Session 14 (id) — 2023/05/09 (Tue) 19:21`` or ``Date: 2023-05-09``).
    Only the first non-empty line (up to 240 chars) is inspected so arbitrary
    dates mentioned mid-body are never mistaken for the document's own date.
    """
    if not text:
        return ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        m = _HEADER_DATE_RE.search(stripped[:240])
        if not m:
            return ""
        candidate = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        try:
            datetime.strptime(candidate, "%Y-%m-%d")
        except ValueError:
            return ""
        return candidate
    return ""
