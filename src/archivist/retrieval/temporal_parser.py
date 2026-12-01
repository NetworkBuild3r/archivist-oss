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
_WORD_NUM_MAP: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "couple": 2,
    "few": 3,
}
_AGO_N_RE = re.compile(
    r"\b(\d{1,3}|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
    r"(day|days|week|weeks|month|months)\s+ago\b",
    re.IGNORECASE,
)
_WEEKDAY_MAP: dict[str, int] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}
_LAST_WEEKDAY_RE = re.compile(
    r"\blast\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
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
    target_date: str | None = None  # YYYY-MM-DD for relative target-point queries (INIT-033)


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
        pass
    norm = normalize_date_str(raw)
    if norm:
        return datetime.strptime(norm, "%Y-%m-%d").replace(tzinfo=UTC)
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


def _parse_ago_target_date(lower: str, ref_dt: datetime) -> tuple[str | None, int]:
    """Extract a target YYYY-MM-DD date from ``N days/weeks/months ago`` or ``last <weekday>``."""
    m_ago = _AGO_N_RE.search(lower)
    if m_ago:
        raw_n = m_ago.group(1).lower()
        count = int(raw_n) if raw_n.isdigit() else _WORD_NUM_MAP.get(raw_n, 0)
        unit = m_ago.group(2).lower()
        if count > 0:
            if unit.startswith("day"):
                days = count
                pad = 3
            elif unit.startswith("week"):
                days = count * 7
                pad = 5
            else:
                days = count * 30
                pad = 10
            target = (ref_dt - timedelta(days=days)).date().isoformat()
            return target, pad

    m_wd = _LAST_WEEKDAY_RE.search(lower)
    if m_wd:
        wd = _WEEKDAY_MAP[m_wd.group(1).lower()]
        ref_d = ref_dt.date()
        delta = (ref_d.weekday() - wd) % 7
        if delta == 0:
            delta = 7
        target = (ref_d - timedelta(days=delta)).isoformat()
        return target, 3

    return None, 0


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
            ``last week``, ``last N days``, ``N days/weeks/months ago``).
            Defaults to current UTC time.
    """
    q = query or ""
    ref_dt = _parse_reference_dt(reference_time)
    needles = _extract_needles(q)
    seed_terms = _extract_seed_terms(q)
    lower = q.lower()
    target_date, target_pad = _parse_ago_target_date(lower, ref_dt)

    as_of: str | None = explicit_as_of.strip() if explicit_as_of else None
    window_start: str | None = None
    window_end: str | None = None
    intent = "neutral"

    if as_of:
        intent = "historical"
        if target_date:
            t_dt = datetime.strptime(target_date, "%Y-%m-%d").replace(tzinfo=UTC)
            window_start = (
                t_dt - timedelta(days=target_pad)
            ).date().isoformat() + "T00:00:00+00:00"
            window_end = (t_dt + timedelta(days=target_pad)).date().isoformat() + "T23:59:59+00:00"
        return ParsedTemporalQuery(
            raw_query=q,
            as_of=as_of,
            window_start=window_start,
            window_end=window_end,
            temporal_intent=intent,
            needles=needles,
            seed_terms=seed_terms,
            target_date=target_date,
        )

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
    elif target_date:
        t_dt = datetime.strptime(target_date, "%Y-%m-%d").replace(tzinfo=UTC)
        window_start = (t_dt - timedelta(days=target_pad)).date().isoformat() + "T00:00:00+00:00"
        window_end = (t_dt + timedelta(days=target_pad)).date().isoformat() + "T23:59:59+00:00"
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
        target_date=target_date,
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


def format_temporal_delta(content_date: str, reference_time: str) -> str:
    """Compute a deterministic calendar offset between *content_date* and *reference_time*.

    INIT-033/SPEC-002: eliminates downstream LLM calendar-subtraction errors on
    ``how many days/weeks/months ago`` queries. Returns ``""`` when either date
    cannot be normalized to a valid ``YYYY-MM-DD`` calendar date.
    """
    c_iso = normalize_date_str(content_date)
    r_iso = normalize_date_str(reference_time)
    if not c_iso or not r_iso:
        return ""
    c_d = datetime.strptime(c_iso, "%Y-%m-%d").date()
    r_d = datetime.strptime(r_iso, "%Y-%m-%d").date()
    delta = (r_d - c_d).days
    if delta == 0:
        return f"same day as {r_iso}"
    if delta < 0:
        ahead = -delta
        unit = "day" if ahead == 1 else "days"
        return f"{ahead} {unit} after {r_iso}"
    if delta == 1:
        return f"1 day before {r_iso}"
    if delta < 7:
        return f"{delta} days before {r_iso}"
    weeks = delta / 7.0
    week_str = (
        f"{int(weeks)} {'week' if int(weeks) == 1 else 'weeks'}"
        if delta % 7 == 0
        else f"~{weeks:.1f} weeks"
    )
    if delta >= 28:
        months = delta / 30.4375
        return f"{delta} days ({week_str}, ~{months:.1f} months) before {r_iso}"
    return f"{delta} days ({week_str}) before {r_iso}"


_CODE_FENCE_SPLIT_RE = re.compile(r"(```[\s\S]*?```)")
_REL_DATE_CUE_RE = re.compile(
    r"(?:"
    r"\b(?P<dby>the\s+day\s+before\s+yesterday)\b"
    r"|\b(?P<dat>the\s+day\s+after\s+tomorrow)\b"
    r"|\b(?P<yest>yesterday)\b"
    r"|\b(?P<lnight>last\s+night)\b"
    r"|\b(?P<today>today|this\s+morning|this\s+afternoon|this\s+evening|tonight)\b"
    r"|\b(?P<tom>tomorrow)\b"
    r"|\b(?:a\s+)?(?P<ago_n>\d{1,2}|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|couple|few)"
    r"(?:\s+of)?\s+(?P<ago_u>day|days|week|weeks)\s+ago\b"
    r"|\b(?:last|this\s+past)\s+(?P<lwd>monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
    r"|\bnext\s+(?P<nwd>monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
    r")(?!\s*\[\d{4}-\d{2}-\d{2}\])",
    re.IGNORECASE,
)


def annotate_relative_dates(text: str, content_date: str) -> str:
    """Non-destructively annotate unambiguous relative-day cues with ``[YYYY-MM-DD]``.

    INIT-033/SPEC-002 + INIT-035/SPEC-001: resolves exact day/weekday phrases
    such as ``today``, ``this morning``, ``yesterday``, ``last night``,
    ``tomorrow``, ``the day after tomorrow``, ``two days ago``, ``a couple of
    weeks ago``, ``last Friday``, ``this past Wednesday``, and ``next Monday``
    against *content_date*. Intentionally skips fuzzy calendar ranges
    (``last month`` / ``last week``) so exact day anchors are never fabricated.
    Skips fenced code blocks and is idempotent on already annotated text.
    """
    if not text:
        return text
    c_iso = normalize_date_str(content_date)
    if not c_iso:
        return text
    anchor = datetime.strptime(c_iso, "%Y-%m-%d").date()

    def _replace(m: re.Match[str]) -> str:
        raw = m.group(0)
        if m.group("dby"):
            resolved = anchor - timedelta(days=2)
        elif m.group("dat"):
            resolved = anchor + timedelta(days=2)
        elif m.group("yest") or m.group("lnight"):
            resolved = anchor - timedelta(days=1)
        elif m.group("today"):
            resolved = anchor
        elif m.group("tom"):
            resolved = anchor + timedelta(days=1)
        elif m.group("ago_n") and m.group("ago_u"):
            tok = m.group("ago_n").lower()
            n = int(tok) if tok.isdigit() else _WORD_NUM_MAP.get(tok, 0)
            if n <= 0:
                return raw
            unit = m.group("ago_u").lower()
            days = n * 7 if unit.startswith("week") else n
            resolved = anchor - timedelta(days=days)
        elif m.group("lwd"):
            wd = _WEEKDAY_MAP[m.group("lwd").lower()]
            delta = (anchor.weekday() - wd) % 7
            if delta == 0:
                delta = 7
            resolved = anchor - timedelta(days=delta)
        elif m.group("nwd"):
            wd = _WEEKDAY_MAP[m.group("nwd").lower()]
            delta = (wd - anchor.weekday()) % 7
            if delta == 0:
                delta = 7
            resolved = anchor + timedelta(days=delta)
        else:
            return raw
        return f"{raw} [{resolved.isoformat()}]"

    parts = _CODE_FENCE_SPLIT_RE.split(text)
    for idx in range(0, len(parts), 2):
        if parts[idx]:
            parts[idx] = _REL_DATE_CUE_RE.sub(_replace, parts[idx])
    return "".join(parts)
