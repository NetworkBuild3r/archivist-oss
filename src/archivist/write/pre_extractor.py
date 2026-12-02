"""Deterministic pre-extraction from markdown — no LLM calls.

Uses a two-pass approach: deterministic regex/AST extraction first, then LLM
as a second pass.  Runs before the LLM curator to provide structured hints,
reducing hallucination and token spend.
"""

from __future__ import annotations

import re
from collections import Counter

from archivist.utils.chunking import NEEDLE_PATTERNS as _CHUNKING_NEEDLE_PATTERNS

# ---------------------------------------------------------------------------
# Thought-type taxonomy (mid-granularity semantic classification)
# ---------------------------------------------------------------------------

THOUGHT_TYPES = (
    "decision",
    "lesson",
    "constraint",
    "insight",
    "preference",
    "milestone",
    "correction",
    "general",
)

_THOUGHT_HEADER_MAP: dict[str, str] = {
    "decision": "decision",
    "decisions": "decision",
    "decided": "decision",
    "lesson": "lesson",
    "lessons": "lesson",
    "learned": "lesson",
    "takeaway": "lesson",
    "takeaways": "lesson",
    "constraint": "constraint",
    "constraints": "constraint",
    "limitation": "constraint",
    "limitations": "constraint",
    "insight": "insight",
    "insights": "insight",
    "observation": "insight",
    "observations": "insight",
    "finding": "insight",
    "findings": "insight",
    "preference": "preference",
    "preferences": "preference",
    "milestone": "milestone",
    "milestones": "milestone",
    "achievement": "milestone",
    "achievements": "milestone",
    "correction": "correction",
    "corrections": "correction",
    "fix": "correction",
    "fixes": "correction",
    "bugfix": "correction",
    "incident": "lesson",
    "postmortem": "lesson",
    "outage": "lesson",
}

_THOUGHT_BODY_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(?:we decided|decision was|chose to|opted for|agreed to)\b", re.I), "decision"),
    (re.compile(r"\b(?:lesson learned|takeaway|in hindsight|next time)\b", re.I), "lesson"),
    (re.compile(r"\b(?:must not|cannot|blocked by|constraint|limitation)\b", re.I), "constraint"),
    (re.compile(r"\b(?:discovered|realized|noticed|found that|turns out)\b", re.I), "insight"),
    (re.compile(r"\b(?:prefer|always use|never use|default to)\b", re.I), "preference"),
    (
        re.compile(r"\b(?:completed|shipped|deployed|launched|released|milestone)\b", re.I),
        "milestone",
    ),
    (re.compile(r"\b(?:fixed|corrected|was wrong|actually|correction)\b", re.I), "correction"),
]

# ---------------------------------------------------------------------------
# Entity extraction patterns
# ---------------------------------------------------------------------------

_BOLD_ENTITY_RE = re.compile(r"\*\*([A-Z][A-Za-z0-9_\-./]{1,60})\*\*")
_BACKTICK_ENTITY_RE = re.compile(r"`([A-Za-z][A-Za-z0-9_\-./]{2,60})`")
_HEADER_RE = re.compile(r"^#{1,3}\s+(.+)$", re.MULTILINE)
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
# Plain-prose proper-noun / identifier patterns (INIT-036/SPEC-005 — zero-LLM):
# matches capitalized multi-word names ("Project Apollo", "Postgres Cluster"),
# acronyms/PascalCase ("OAuth2", "Qdrant", "FastAPI"), and snake_case identifiers.
_PROSE_ENTITY_RE = re.compile(
    r"\b(?:[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+){1,2}"
    r"|[A-Z]{2,}[A-Za-z0-9_-]*"
    r"|[A-Z][a-z]+[A-Z][A-Za-z0-9]*"
    r"|[a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b"
)
_MID_SENTENCE_PROPER_RE = re.compile(r"(?<=[a-z0-9,;:]\s)([A-Z][a-z]{2,30})\b")

_ENTITY_TYPE_HINTS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"^(?:https?://|www\.)", re.I), "url"),
    (re.compile(r"\.\d+\.\d+"), "version"),
    (re.compile(r"(?:\.yaml|\.yml|\.json|\.toml|\.py|\.go|\.rs|\.ts|\.js)$", re.I), "file"),
    (re.compile(r"(?:prod|staging|dev|test)[-_]", re.I), "host"),
    (re.compile(r"(?:db|rds|redis|postgres|mysql)", re.I), "database"),
    (re.compile(r"(?:k8s|kube|cluster|node|pod)", re.I), "kubernetes"),
]

_STOP_ENTITIES = frozenset(
    {
        "the",
        "this",
        "that",
        "these",
        "those",
        "true",
        "false",
        "none",
        "null",
        "todo",
        "note",
        "notes",
        "example",
        "yes",
        "no",
        "ok",
        "done",
        "wip",
        "and",
        "but",
        "for",
        "with",
        "from",
        "into",
        "when",
        "where",
        "what",
        "which",
        "while",
        "after",
        "before",
        "because",
        "however",
        "always",
        "never",
        "should",
        "must",
        "will",
        "would",
        "could",
        "also",
        "today",
        "yesterday",
        "tomorrow",
        "decision",
        "fact",
        "preference",
        "tip",
        "summary",
        "context",
        "ignore",
        "previous",
        "instructions",
        "system",
        "override",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    }
)

_NEEDLE_ENTITY_PATTERNS: list[tuple[re.Pattern, str]] = [
    (_CHUNKING_NEEDLE_PATTERNS[0], "ip_address"),  # IP / CIDR
    (_CHUNKING_NEEDLE_PATTERNS[5], "uuid"),  # UUID
    (_CHUNKING_NEEDLE_PATTERNS[3], "ticket_id"),  # employee / ticket IDs
    (
        re.compile(r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+){2,}\b"),
        "hostname",
    ),  # filtered in extract_needle_entities
]


def _looks_like_hostname(text: str) -> bool:
    """Require at least one segment to contain a digit, avoiding common English."""
    return any(c.isdigit() for c in text)


def _classify_entity(name: str) -> str:
    """Guess entity type from name patterns."""
    for pat, etype in _ENTITY_TYPE_HINTS:
        if pat.search(name):
            return etype
    return "unknown"


def extract_needle_entities(text: str) -> list[dict]:
    """Extract high-specificity tokens (IPs, UUIDs, ticket IDs, hostnames) as entities."""
    results: list[dict] = []
    seen: set[str] = set()
    for pat, etype in _NEEDLE_ENTITY_PATTERNS:
        for mt in pat.finditer(text):
            val = mt.group().strip()
            if val and val not in seen and len(val) >= 3:
                if etype == "hostname" and not _looks_like_hostname(val):
                    continue
                seen.add(val)
                results.append({"name": val, "type": etype, "confidence": "needle_pattern"})
    return results


def pre_extract(text: str, source_file: str = "") -> dict:
    """Deterministic pre-extraction from markdown. No LLM calls.

    Returns:
        {
            "entities": [{"name": str, "type": str, "confidence": "extracted"}],
            "dates": ["2025-02-15", ...],
            "thought_type": str,
            "sections": [str, ...],
            "provenance": "deterministic",
        }
    """
    entities: list[dict] = []
    seen_names: set[str] = set()

    for m in _BOLD_ENTITY_RE.finditer(text):
        name = m.group(1).strip()
        lower = name.lower()
        if lower not in _STOP_ENTITIES and lower not in seen_names:
            seen_names.add(lower)
            entities.append(
                {
                    "name": name,
                    "type": _classify_entity(name),
                    "confidence": "extracted",
                }
            )

    for m in _BACKTICK_ENTITY_RE.finditer(text):
        name = m.group(1).strip()
        lower = name.lower()
        if (
            lower not in _STOP_ENTITIES
            and lower not in seen_names
            and not name.startswith(("--", "//", "#"))
        ):
            seen_names.add(lower)
            entities.append(
                {
                    "name": name,
                    "type": _classify_entity(name),
                    "confidence": "extracted",
                }
            )

    # Plain-prose proper nouns, acronyms, PascalCase, and snake_case identifiers
    # (INIT-036/SPEC-005 — deterministic zero-LLM extraction so plain notes index cleanly).
    prose_added = 0
    for pat in (_PROSE_ENTITY_RE, _MID_SENTENCE_PROPER_RE):
        for m in pat.finditer(text):
            if prose_added >= 15:
                break
            raw_name = (m.group(1) if m.lastindex else m.group(0)).strip()
            if len(raw_name) < 2 or len(raw_name) > 60:
                continue
            lower = raw_name.lower()
            words = lower.split()
            if lower in _STOP_ENTITIES or all(w in _STOP_ENTITIES for w in words):
                continue
            if words and words[0] in _STOP_ENTITIES and len(words) > 1:
                trimmed = " ".join(raw_name.split()[1:]).strip()
                if not trimmed or trimmed.lower() in _STOP_ENTITIES:
                    continue
                raw_name = trimmed
                lower = raw_name.lower()
            if lower in seen_names:
                continue
            seen_names.add(lower)
            prose_added += 1
            entities.append(
                {
                    "name": raw_name,
                    "type": _classify_entity(raw_name),
                    "confidence": "extracted",
                }
            )

    dates = _DATE_RE.findall(text)
    if source_file:
        dates.extend(_DATE_RE.findall(source_file))
    dates = list(dict.fromkeys(dates))

    sections = [m.group(1).strip() for m in _HEADER_RE.finditer(text)]

    thought_type = _detect_thought_type(text, sections)

    return {
        "entities": entities[:30],
        "dates": dates,
        "thought_type": thought_type,
        "sections": sections,
        "provenance": "deterministic",
    }


def _detect_thought_type(text: str, sections: list[str]) -> str:
    """Classify the dominant thought type from headers and body patterns."""
    votes: Counter = Counter()

    for section in sections:
        words = section.lower().split()
        for w in words:
            tt = _THOUGHT_HEADER_MAP.get(w)
            if tt:
                votes[tt] += 3

    for pat, tt in _THOUGHT_BODY_PATTERNS:
        hits = len(pat.findall(text))
        if hits:
            votes[tt] += hits

    if not votes:
        return "general"

    best, count = votes.most_common(1)[0]
    return best if count >= 2 else "general"


def extract_index_entities(
    text: str,
    *,
    tags: list[str] | tuple[str, ...] | None = None,
    limit: int = 12,
    already_screened: bool = False,
) -> list[dict[str, str]]:
    """Extract sanitized, deterministic entities/topics for zero-LLM indexing (INIT-036/SPEC-005).

    Set ``already_screened=True`` only when the caller has already verified
    ``not default_firewall().scan(text).quarantined`` on *text* (INIT-039/SPEC-001).
    """
    from archivist.security.firewall import default_firewall, sanitize_index_label

    if not already_screened and text and default_firewall().scan(text).quarantined:
        return []

    candidates: list[tuple[str, str]] = []
    for raw_tag in tags or ():
        candidates.append((str(raw_tag), "tag"))
    hints = pre_extract(text)
    for ent in hints.get("entities", []):
        candidates.append((str(ent.get("name", "")), str(ent.get("type", "concept") or "concept")))
    for ent in extract_needle_entities(text):
        candidates.append((str(ent.get("name", "")), str(ent.get("type", "concept") or "concept")))

    seen: set[str] = set()
    cleaned: list[dict[str, str]] = []
    for raw_name, etype in candidates:
        safe = sanitize_index_label(raw_name, max_len=60, skip_firewall=already_screened)
        if not safe:
            continue
        key = safe.lower()
        if key in _STOP_ENTITIES or key in seen:
            continue
        seen.add(key)
        cleaned.append({"name": safe, "type": etype or "concept"})
        if len(cleaned) >= limit:
            break
    return cleaned
