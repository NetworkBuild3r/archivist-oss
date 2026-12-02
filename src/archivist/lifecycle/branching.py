"""3-tier CI-gated speculative branch diff/merge, taint gate & stale-read invalidation.

INIT-040/SPEC-002 (BRAIN-010):
- Tier 1 (Causal): ``supersedes_id`` + Lamport clock ordering auto-resolves linear updates.
- Tier 2 (CI / Verification Gate): ``failed_test`` branches are hard-blocked from merging
  into ``main``; ``require_verified=True`` requires ``verified_by_test``.
- Tier 3 (Explicit Conflict — NEVER blind LWW): Concurrent incomparable sibling
  contradictions emit typed ``MergeConflict`` records and leave ``main`` untouched until
  explicitly adjudicated.
- Firewall Taint Gate: ``T3_QUARANTINED`` chunks can NEVER merge; ``T2_EXTERNAL_UNTRUSTED``
  chunks are blocked unless explicitly approved via ``allow_untrusted=True``.
- Targeted Stale-Read Invalidation: ``StaleReadTracker`` records each active agent's
  ``retrieved_memory_ids`` and notifies ONLY agents whose read-set overlaps merged
  superseded/tombstoned IDs.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from archivist.security.trust_tiers import TrustTier
from archivist.storage.local_store import (
    MAIN_BRANCH,
    LocalMemoryStore,
    validate_branch_id,
)

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "uses",
        "use",
        "using",
        "should",
        "will",
        "must",
        "are",
        "was",
        "were",
        "have",
        "has",
        "all",
        "our",
        "not",
        "but",
        "only",
        "can",
        "may",
        "set",
        "via",
        "per",
        "now",
        "new",
        "old",
    }
)

_POLARITY_PAIRS: tuple[tuple[str, str], ...] = (
    ("enabled", "disabled"),
    ("enable", "disable"),
    ("active", "inactive"),
    ("allow", "deny"),
    ("allowed", "denied"),
    ("true", "false"),
    ("always", "never"),
    ("required", "optional"),
    ("mandatory", "forbidden"),
    ("sync", "async"),
    ("synchronous", "asynchronous"),
    ("strict", "permissive"),
)

_MUTUALLY_EXCLUSIVE_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"rs256", "hs256", "es256", "eddsa", "ps256"}),
    frozenset(
        {"redis", "memcached", "sqlite", "postgres", "postgresql", "mysql", "mongodb", "dynamodb"}
    ),
    frozenset({"rest", "graphql", "grpc"}),
    frozenset({"jwt", "session", "oauth2", "saml", "mtls"}),
    frozenset({"tcp", "udp", "quic", "http1", "http2", "http3"}),
    frozenset({"json", "protobuf", "msgpack", "avro", "yaml", "toml"}),
    frozenset({"pytest", "unittest", "jest", "vitest"}),
)

_WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{1,}")
_VALUE_RE = re.compile(r"\b\d+(?:\.\d+)?(?:ms|s|m|h|d|kb|mb|gb|%|x)?\b", re.IGNORECASE)
_NEGATION_RE = re.compile(
    r"\b(?:do not|don't|never|must not|cannot|can't|disable|forbid)\b", re.IGNORECASE
)


def _content_tokens(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _WORD_RE.findall(text or "")
        if len(tok) >= 3 and tok.lower() not in _STOPWORDS and not tok.isdigit()
    }


def _extract_values(text: str) -> set[str]:
    return {m.group(0).lower() for m in _VALUE_RE.finditer(text or "")}


def _conflict_id(kind: str, branch_id: str, a_id: str | None, b_id: str | None) -> str:
    raw = f"{kind}:{branch_id}:{a_id or ''}:{b_id or ''}"
    return f"cnf_{hashlib.sha256(raw.encode()).hexdigest()[:10]}"


def detect_incomparable_contradiction(
    branch_chunk: dict[str, Any],
    main_chunk: dict[str, Any],
) -> str | None:
    """Return a human-readable contradiction reason if two incomparable chunks conflict.

    Returns ``None`` when the chunks are identical, causally ordered, or discuss
    disjoint topics. Never relies on wall-clock timestamps (zero blind LWW).
    """
    b_text = (branch_chunk.get("text") or "").strip()
    m_text = (main_chunk.get("text") or "").strip()
    if not b_text or not m_text or b_text.lower() == m_text.lower():
        return None

    # Causal ordering via supersedes_id is NOT a conflict.
    if branch_chunk.get("supersedes_id") == main_chunk.get("id"):
        return None
    if main_chunk.get("supersedes_id") == branch_chunk.get("id"):
        return None

    b_tokens = _content_tokens(b_text)
    m_tokens = _content_tokens(m_text)
    shared_tokens = b_tokens & m_tokens

    b_tags = {str(t).lower() for t in (branch_chunk.get("tags") or [])}
    m_tags = {str(t).lower() for t in (main_chunk.get("tags") or [])}
    shared_tags = b_tags & m_tags

    union_len = len(b_tokens | m_tokens) or 1
    jaccard = len(shared_tokens) / union_len

    # Require meaningful topical overlap before testing incompatibility.
    has_subject_overlap = (
        len(shared_tokens) >= 3
        or (len(shared_tokens) >= 2 and bool(shared_tags))
        or jaccard >= 0.30
    )
    if not has_subject_overlap:
        return None

    b_low = b_text.lower()
    m_low = m_text.lower()
    b_words = set(re.findall(r"[a-z0-9]+", b_low))
    m_words = set(re.findall(r"[a-z0-9]+", m_low))

    # 1. Explicit opposing polarity pairs on shared subject.
    for pos, neg in _POLARITY_PAIRS:
        if (pos in b_words and neg in m_words) or (neg in b_words and pos in m_words):
            return f"opposing polarity ({pos} vs {neg}) on shared topic {sorted(shared_tokens)[:4]}"

    # 2. Negation mismatch on heavily overlapping statements.
    if (len(shared_tokens) >= 3 or jaccard >= 0.40) and (
        bool(_NEGATION_RE.search(b_low)) != bool(_NEGATION_RE.search(m_low))
    ):
        return f"negation contradiction on shared topic {sorted(shared_tokens)[:4]}"

    # 3. Mutually exclusive technology / algorithm / protocol choices on shared subject.
    for group in _MUTUALLY_EXCLUSIVE_GROUPS:
        b_choices = b_words & group
        m_choices = m_words & group
        if b_choices and m_choices and b_choices != m_choices and not (b_choices & m_choices):
            return (
                f"incompatible choice ({sorted(b_choices)} vs {sorted(m_choices)}) "
                f"on shared topic {sorted(shared_tokens)[:4]}"
            )

    # 4. Divergent concrete numbers / ports / TTLs on heavily overlapping statements.
    b_vals = _extract_values(b_text)
    m_vals = _extract_values(m_text)
    if b_vals and m_vals and b_vals != m_vals and (len(shared_tokens) >= 3 or jaccard >= 0.35):
        return (
            f"divergent parameter values ({sorted(b_vals)} vs {sorted(m_vals)}) "
            f"on shared topic {sorted(shared_tokens)[:4]}"
        )

    return None


@dataclass(frozen=True)
class MergeConflict:
    """Explicit unresolved conflict blocking blind Last-Write-Wins merge."""

    conflict_id: str
    kind: str
    branch_id: str
    branch_chunk_id: str | None
    main_chunk_id: str | None
    base_chunk_id: str | None
    reason: str
    branch_excerpt: str = ""
    main_excerpt: str = ""
    suggested_resolution: str = "manual_adjudication"

    def to_dict(self) -> dict[str, Any]:
        return {
            "conflict_id": self.conflict_id,
            "kind": self.kind,
            "branch_id": self.branch_id,
            "branch_chunk_id": self.branch_chunk_id,
            "main_chunk_id": self.main_chunk_id,
            "base_chunk_id": self.base_chunk_id,
            "reason": self.reason,
            "branch_excerpt": self.branch_excerpt,
            "main_excerpt": self.main_excerpt,
            "suggested_resolution": self.suggested_resolution,
        }


@dataclass(frozen=True)
class BranchDiff:
    """Structured 3-way diff between a speculative branch and its target branch."""

    branch_id: str
    target_branch: str
    scope: str
    base_epoch: int
    current_target_epoch: int
    verification_status: str
    added: tuple[dict[str, Any], ...]
    superseded: tuple[dict[str, Any], ...]
    tombstoned: tuple[dict[str, Any], ...]
    concurrent_target_writes: tuple[dict[str, Any], ...]
    tainted: tuple[dict[str, Any], ...]
    conflicts: tuple[MergeConflict, ...]

    @property
    def clean(self) -> bool:
        return len(self.conflicts) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "target_branch": self.target_branch,
            "scope": self.scope,
            "base_epoch": self.base_epoch,
            "current_target_epoch": self.current_target_epoch,
            "verification_status": self.verification_status,
            "clean": self.clean,
            "added_count": len(self.added),
            "superseded_count": len(self.superseded),
            "tombstoned_count": len(self.tombstoned),
            "concurrent_target_writes_count": len(self.concurrent_target_writes),
            "tainted_count": len(self.tainted),
            "conflict_count": len(self.conflicts),
            "added": [
                {"id": c["id"], "kind": c["kind"], "trust_tier": c["trust_tier"], "l0": c["l0"]}
                for c in self.added
            ],
            "superseded": [
                {
                    "id": c["id"],
                    "supersedes_id": c.get("supersedes_id"),
                    "trust_tier": c["trust_tier"],
                    "l0": c["l0"],
                }
                for c in self.superseded
            ],
            "tombstoned": [
                {"id": c["id"], "tombstone_for_id": c.get("tombstone_for_id")}
                for c in self.tombstoned
            ],
            "tainted": [
                {
                    "id": c["id"],
                    "trust_tier": c["trust_tier"],
                    "quarantine_reasons": c.get("quarantine_reasons", []),
                }
                for c in self.tainted
            ],
            "conflicts": [c.to_dict() for c in self.conflicts],
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Memory Branch Diff: `{self.branch_id}` -> `{self.target_branch}`",
            f"- **Scope:** `{self.scope}` | **Base epoch:** {self.base_epoch} -> {self.current_target_epoch}",
            f"- **Verification:** `{self.verification_status}` | **Clean:** `{self.clean}`",
            f"- **Delta:** +{len(self.added)} added, ~{len(self.superseded)} superseded, -{len(self.tombstoned)} tombstoned, !{len(self.conflicts)} conflicts",
        ]
        if self.added:
            lines.append("\n## Added")
            for c in self.added:
                lines.append(
                    f"- `+ [{c['id']}] ({c['kind']}, {c['trust_tier']}): {c['l0'] or c['text'][:120]}`"
                )
        if self.superseded:
            lines.append("\n## Superseded")
            for c in self.superseded:
                lines.append(
                    f"- `~ [{c['id']}] supersedes {c.get('supersedes_id')}: {c['l0'] or c['text'][:120]}`"
                )
        if self.tombstoned:
            lines.append("\n## Tombstoned")
            for c in self.tombstoned:
                lines.append(f"- `- tombstone {c.get('tombstone_for_id')}`")
        if self.conflicts:
            lines.append("\n## Conflicts (Blocking Merge)")
            for cf in self.conflicts:
                lines.append(f"- **`{cf.conflict_id}` [{cf.kind}]**: {cf.reason}")
        return "\n".join(lines)


@dataclass(frozen=True)
class StaleReadNotice:
    """Targeted invalidation alert for an active agent whose read-set became stale."""

    agent_id: str
    branch_id: str
    source_branch: str
    invalidated_memory_ids: tuple[str, ...]
    replacement_memory_ids: tuple[str, ...]
    target_epoch: int
    created_at: str
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "branch_id": self.branch_id,
            "source_branch": self.source_branch,
            "invalidated_memory_ids": list(self.invalidated_memory_ids),
            "replacement_memory_ids": list(self.replacement_memory_ids),
            "target_epoch": self.target_epoch,
            "created_at": self.created_at,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class MergeResult:
    """Outcome of a 3-tier CI-gated branch merge attempt."""

    status: str
    branch_id: str
    target_branch: str
    merged_chunk_ids: tuple[str, ...] = ()
    superseded_target_ids: tuple[str, ...] = ()
    tombstoned_target_ids: tuple[str, ...] = ()
    conflicts: tuple[MergeConflict, ...] = ()
    invalidated_notices: tuple[StaleReadNotice, ...] = ()
    new_target_epoch: int = 0
    resolution_tier: str = "tier1_causal"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "branch_id": self.branch_id,
            "target_branch": self.target_branch,
            "merged_chunk_ids": list(self.merged_chunk_ids),
            "superseded_target_ids": list(self.superseded_target_ids),
            "tombstoned_target_ids": list(self.tombstoned_target_ids),
            "conflicts": [c.to_dict() for c in self.conflicts],
            "invalidated_notices": [n.to_dict() for n in self.invalidated_notices],
            "new_target_epoch": self.new_target_epoch,
            "resolution_tier": self.resolution_tier,
        }


class StaleReadTracker:
    """Tracks per-agent retrieved memory IDs for O(|overlap|) targeted invalidation.

    Instead of broadcasting every merge to every running subagent (polluting prompts
    and busting KV caches), only agents that actually read a superseded or tombstoned
    memory ID receive a :class:`StaleReadNotice`.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # (agent_id, branch_id) -> set of memory IDs retrieved by that active reader
        self._read_sets: dict[tuple[str, str], set[str]] = {}
        # (agent_id, branch_id) -> queued StaleReadNotice entries
        self._notices: dict[tuple[str, str], list[StaleReadNotice]] = {}

    def record_read(
        self,
        agent_id: str,
        branch_id: str,
        memory_ids: Sequence[str],
    ) -> None:
        """Record *memory_ids* read by active *(agent_id, branch_id)*."""
        if not agent_id or not memory_ids:
            return
        key = (agent_id, branch_id or MAIN_BRANCH)
        with self._lock:
            bag = self._read_sets.setdefault(key, set())
            for mid in memory_ids:
                if mid:
                    bag.add(str(mid))

    def unregister(self, agent_id: str, branch_id: str | None = None) -> None:
        """Clear tracking state once an agent/branch finishes."""
        with self._lock:
            if branch_id is not None:
                self._read_sets.pop((agent_id, branch_id), None)
                self._notices.pop((agent_id, branch_id), None)
            else:
                for key in [k for k in self._read_sets if k[0] == agent_id]:
                    self._read_sets.pop(key, None)
                for key in [k for k in self._notices if k[0] == agent_id]:
                    self._notices.pop(key, None)

    def notify_on_merge(
        self,
        *,
        source_branch: str,
        invalidated_ids: Sequence[str],
        replacement_ids: Sequence[str] = (),
        target_epoch: int = 0,
    ) -> list[StaleReadNotice]:
        """Emit targeted invalidation notices strictly to affected active readers."""
        from archivist.storage.repository import now_utc_iso

        inv_set = {str(x) for x in invalidated_ids if x}
        if not inv_set:
            return []
        rep_tuple = tuple(str(x) for x in replacement_ids if x)
        now_iso = now_utc_iso()
        emitted: list[StaleReadNotice] = []

        with self._lock:
            for (agent_id, br), read_ids in self._read_sets.items():
                if br == source_branch:
                    continue
                overlap = tuple(sorted(read_ids & inv_set))
                if not overlap:
                    continue
                notice = StaleReadNotice(
                    agent_id=agent_id,
                    branch_id=br,
                    source_branch=source_branch,
                    invalidated_memory_ids=overlap,
                    replacement_memory_ids=rep_tuple,
                    target_epoch=target_epoch,
                    created_at=now_iso,
                    summary=(
                        f"Branch '{source_branch}' updated {len(overlap)} memory item(s) "
                        f"you previously read ({', '.join(overlap[:3])}); refresh context."
                    ),
                )
                self._notices.setdefault((agent_id, br), []).append(notice)
                emitted.append(notice)
        return emitted

    def pop_notices(self, agent_id: str, branch_id: str | None = None) -> list[StaleReadNotice]:
        """Consume and return pending stale-read notices for *agent_id*."""
        with self._lock:
            if branch_id is not None:
                return self._notices.pop((agent_id, branch_id), [])
            out: list[StaleReadNotice] = []
            for key in [k for k in self._notices if k[0] == agent_id]:
                out.extend(self._notices.pop(key, []))
            return out

    def peek_notices(self, agent_id: str, branch_id: str | None = None) -> list[StaleReadNotice]:
        """Inspect pending stale-read notices without consuming them."""
        with self._lock:
            if branch_id is not None:
                return list(self._notices.get((agent_id, branch_id), []))
            out: list[StaleReadNotice] = []
            for key, items in self._notices.items():
                if key[0] == agent_id:
                    out.extend(items)
            return out


def diff_branch(
    store: LocalMemoryStore,
    branch_id: str,
    *,
    target_branch: str | None = None,
    allow_untrusted: bool = False,
) -> BranchDiff:
    """Compute a 3-way diff, firewall taint check, and conflict report for *branch_id*."""
    norm_branch = validate_branch_id(branch_id, allow_main=False)
    branch = store.get_branch(norm_branch)
    if branch is None:
        raise KeyError(f"Unknown branch: {norm_branch!r}")

    eff_target = validate_branch_id(target_branch or branch.parent_branch, allow_main=True)
    branch_chunks = store.list_branch_chunks(norm_branch, include_tombstones=True)

    with store._read_lock:
        rconn = store._require_read_conn()
        current_target_epoch = store._current_branch_epoch(rconn, branch.scope, eff_target)
        target_rows = rconn.execute(
            "SELECT * FROM memory_chunks "
            "WHERE scope_id = ? AND branch_id = ? AND branch_epoch > ? "
            "AND suppressed = 0 AND expired_at IS NULL "
            "ORDER BY lamport_seq ASC",
            (branch.scope, eff_target, branch.base_epoch),
        ).fetchall()
    concurrent_target = [store._row_to_dict(r) for r in target_rows]

    added: list[dict[str, Any]] = []
    superseded: list[dict[str, Any]] = []
    tombstoned: list[dict[str, Any]] = []
    tainted: list[dict[str, Any]] = []
    conflicts: list[MergeConflict] = []

    # Map base_id -> concurrent target chunk that already superseded it.
    target_supersedes_map: dict[str, dict[str, Any]] = {}
    for tc in concurrent_target:
        sid = tc.get("supersedes_id")
        if sid:
            target_supersedes_map[str(sid)] = tc

    for bc in branch_chunks:
        if bc.get("kind") == "tombstone" and bc.get("tombstone_for_id"):
            tombstoned.append(bc)
            base_id = str(bc["tombstone_for_id"])
            if base_id in target_supersedes_map:
                tc = target_supersedes_map[base_id]
                conflicts.append(
                    MergeConflict(
                        conflict_id=_conflict_id(
                            "concurrent_supersession", norm_branch, bc["id"], tc["id"]
                        ),
                        kind="concurrent_supersession",
                        branch_id=norm_branch,
                        branch_chunk_id=bc["id"],
                        main_chunk_id=tc["id"],
                        base_chunk_id=base_id,
                        reason=(
                            f"Branch tombstoned '{base_id}' while '{eff_target}' concurrently "
                            f"superseded it with '{tc['id']}'."
                        ),
                        branch_excerpt=f"[tombstone:{base_id}]",
                        main_excerpt=str(tc.get("l0") or tc.get("text", ""))[:160],
                    )
                )
            continue

        # Firewall taint gate (defensive re-screen + trust tier verification).
        tier_str = str(bc.get("trust_tier") or TrustTier.T1_AGENT.value)
        rescreen = store.firewall.scan(
            str(bc.get("text") or ""),
            trust_tier=TrustTier(tier_str),
        )
        is_t3 = tier_str == TrustTier.T3_QUARANTINED.value or rescreen.quarantined
        is_t2_blocked = tier_str == TrustTier.T2_EXTERNAL.value and not allow_untrusted
        if is_t3 or is_t2_blocked:
            tainted.append(bc)
            reasons = list(bc.get("quarantine_reasons") or [])
            for r in rescreen.quarantine_reasons:
                if r not in reasons:
                    reasons.append(r)
            conflicts.append(
                MergeConflict(
                    conflict_id=_conflict_id("taint_blocked", norm_branch, bc["id"], None),
                    kind="taint_blocked",
                    branch_id=norm_branch,
                    branch_chunk_id=bc["id"],
                    main_chunk_id=None,
                    base_chunk_id=bc.get("supersedes_id"),
                    reason=(
                        f"MemoryFirewall taint gate blocked '{bc['id']}' ({tier_str}): "
                        + (", ".join(reasons) if reasons else "unapproved external trust tier")
                    ),
                    branch_excerpt=str(bc.get("l0") or bc.get("text", ""))[:160],
                    suggested_resolution="quarantine_or_discard"
                    if is_t3
                    else "human_approval_required",
                )
            )

        if bc.get("supersedes_id"):
            superseded.append(bc)
            base_id = str(bc["supersedes_id"])
            if base_id in target_supersedes_map:
                tc = target_supersedes_map[base_id]
                if (tc.get("text") or "").strip().lower() != (bc.get("text") or "").strip().lower():
                    conflicts.append(
                        MergeConflict(
                            conflict_id=_conflict_id(
                                "concurrent_supersession", norm_branch, bc["id"], tc["id"]
                            ),
                            kind="concurrent_supersession",
                            branch_id=norm_branch,
                            branch_chunk_id=bc["id"],
                            main_chunk_id=tc["id"],
                            base_chunk_id=base_id,
                            reason=(
                                f"Both '{norm_branch}' ({bc['id']}) and '{eff_target}' ({tc['id']}) "
                                f"concurrently superseded base memory '{base_id}' with divergent content."
                            ),
                            branch_excerpt=str(bc.get("l0") or bc.get("text", ""))[:160],
                            main_excerpt=str(tc.get("l0") or tc.get("text", ""))[:160],
                        )
                    )
        else:
            added.append(bc)

        # Tier 3: Detect incomparable concurrent contradictions vs post-fork target writes.
        for tc in concurrent_target:
            # Skip pairs already flagged as concurrent_supersession.
            if bc.get("supersedes_id") and bc.get("supersedes_id") == tc.get("supersedes_id"):
                continue
            reason = detect_incomparable_contradiction(bc, tc)
            if reason is not None:
                conflicts.append(
                    MergeConflict(
                        conflict_id=_conflict_id(
                            "semantic_contradiction", norm_branch, bc["id"], tc["id"]
                        ),
                        kind="semantic_contradiction",
                        branch_id=norm_branch,
                        branch_chunk_id=bc["id"],
                        main_chunk_id=tc["id"],
                        base_chunk_id=None,
                        reason=f"Concurrent sibling contradiction ({reason}); blind LWW refused.",
                        branch_excerpt=str(bc.get("l0") or bc.get("text", ""))[:160],
                        main_excerpt=str(tc.get("l0") or tc.get("text", ""))[:160],
                    )
                )

    return BranchDiff(
        branch_id=norm_branch,
        target_branch=eff_target,
        scope=branch.scope,
        base_epoch=branch.base_epoch,
        current_target_epoch=current_target_epoch,
        verification_status=branch.verification_status,
        added=tuple(added),
        superseded=tuple(superseded),
        tombstoned=tuple(tombstoned),
        concurrent_target_writes=tuple(concurrent_target),
        tainted=tuple(tainted),
        conflicts=tuple(conflicts),
    )


def merge_branch(
    store: LocalMemoryStore,
    branch_id: str,
    *,
    target_branch: str | None = None,
    require_verified: bool = False,
    allow_untrusted: bool = False,
    auto_discard_on_fail: bool = False,
    conflict_resolutions: dict[str, str] | None = None,
    stale_tracker: StaleReadTracker | None = None,
) -> MergeResult:
    """Merge *branch_id* into *target_branch* (default parent/``main``) via 3-tier gating.

    ``conflict_resolutions`` optionally maps ``conflict_id`` -> one of
    ``"keep_branch"``, ``"keep_main"``, or ``"keep_both"``. Note that ``T3_QUARANTINED``
    taint blocks CANNOT be overridden by ``conflict_resolutions``.
    """
    from archivist.storage.repository import now_utc_iso

    norm_branch = validate_branch_id(branch_id, allow_main=False)
    branch = store.get_branch(norm_branch)
    if branch is None:
        raise KeyError(f"Unknown branch: {norm_branch!r}")
    if branch.status == "discarded":
        raise ValueError(f"Cannot merge discarded branch {norm_branch!r}")
    if branch.status == "merged":
        return MergeResult(
            status="merged",
            branch_id=norm_branch,
            target_branch=target_branch or branch.parent_branch,
            new_target_epoch=branch.base_epoch,
            resolution_tier="tier1_causal",
        )

    eff_target = validate_branch_id(target_branch or branch.parent_branch, allow_main=True)

    # Tier 2 CI Gate: failed_test branches NEVER merge into main.
    if branch.verification_status == "failed_test":
        conflict = MergeConflict(
            conflict_id=_conflict_id("verification_failed", norm_branch, None, None),
            kind="verification_failed",
            branch_id=norm_branch,
            branch_chunk_id=None,
            main_chunk_id=None,
            base_chunk_id=None,
            reason=f"Branch '{norm_branch}' failed CI/test verification; merge hard-blocked.",
            suggested_resolution="discard_branch",
        )
        if auto_discard_on_fail:
            store.discard_branch(norm_branch)
        return MergeResult(
            status="rejected_failed_tests",
            branch_id=norm_branch,
            target_branch=eff_target,
            conflicts=(conflict,),
            resolution_tier="tier2_ci_verified",
        )

    if require_verified and branch.verification_status != "verified_by_test":
        conflict = MergeConflict(
            conflict_id=_conflict_id("verification_required", norm_branch, None, None),
            kind="verification_required",
            branch_id=norm_branch,
            branch_chunk_id=None,
            main_chunk_id=None,
            base_chunk_id=None,
            reason=(
                f"Branch '{norm_branch}' has verification_status='{branch.verification_status}', "
                "but require_verified=True demands 'verified_by_test'."
            ),
            suggested_resolution="run_tests_and_verify",
        )
        return MergeResult(
            status="rejected_unverified",
            branch_id=norm_branch,
            target_branch=eff_target,
            conflicts=(conflict,),
            resolution_tier="tier2_ci_verified",
        )

    diff = diff_branch(
        store,
        norm_branch,
        target_branch=eff_target,
        allow_untrusted=allow_untrusted,
    )

    resolutions = dict(conflict_resolutions or {})
    unresolved: list[MergeConflict] = []
    taint_blocking: list[MergeConflict] = []
    skip_branch_ids: set[str] = set()
    expire_main_ids: set[str] = set()

    for cf in diff.conflicts:
        if cf.kind == "taint_blocked":
            taint_blocking.append(cf)
            continue
        choice = (resolutions.get(cf.conflict_id) or "").strip().lower()
        if choice == "keep_branch":
            if cf.main_chunk_id:
                expire_main_ids.add(cf.main_chunk_id)
        elif choice == "keep_main":
            if cf.branch_chunk_id:
                skip_branch_ids.add(cf.branch_chunk_id)
        elif choice == "keep_both":
            pass
        else:
            unresolved.append(cf)

    if taint_blocking:
        now_iso = now_utc_iso()
        with store._write_lock:
            wconn = store._require_write_conn()
            with wconn:
                wconn.execute(
                    "UPDATE memory_branches SET status = 'conflicted', updated_at = ? "
                    "WHERE branch_id = ?",
                    (now_iso, norm_branch),
                )
        return MergeResult(
            status="rejected_tainted",
            branch_id=norm_branch,
            target_branch=eff_target,
            conflicts=tuple(taint_blocking + unresolved),
            new_target_epoch=diff.current_target_epoch,
            resolution_tier="tier3_conflict",
        )

    if unresolved:
        now_iso = now_utc_iso()
        with store._write_lock:
            wconn = store._require_write_conn()
            with wconn:
                wconn.execute(
                    "UPDATE memory_branches SET status = 'conflicted', updated_at = ? "
                    "WHERE branch_id = ?",
                    (now_iso, norm_branch),
                )
        return MergeResult(
            status="conflicted",
            branch_id=norm_branch,
            target_branch=eff_target,
            conflicts=tuple(unresolved),
            new_target_epoch=diff.current_target_epoch,
            resolution_tier="tier3_conflict",
        )

    # All gates passed! Atomically promote branch writes into target_branch.
    now_iso = now_utc_iso()
    merged_ids: list[str] = []
    superseded_target_ids: list[str] = []
    tombstoned_target_ids: list[str] = []
    new_target_epoch = diff.current_target_epoch

    to_promote = [c for c in (*diff.added, *diff.superseded) if c["id"] not in skip_branch_ids]
    to_tombstone = [c for c in diff.tombstoned if c["id"] not in skip_branch_ids]

    with store._write_lock:
        wconn = store._require_write_conn()
        try:
            with wconn:
                # 1. Remove skipped branch chunks cleanly.
                for skip_id in skip_branch_ids:
                    wconn.execute("DELETE FROM memory_chunks_fts WHERE chunk_id = ?", (skip_id,))
                    store.vector_index.delete(wconn, skip_id)
                    wconn.execute("DELETE FROM memory_chunks WHERE id = ?", (skip_id,))

                # 2. Expire main chunks explicitly overridden by keep_branch conflict resolution.
                for exp_id in expire_main_ids:
                    wconn.execute(
                        "UPDATE memory_chunks "
                        "SET expired_at = COALESCE(expired_at, ?), "
                        "    invalid_at = COALESCE(NULLIF(invalid_at, ''), ?), "
                        "    updated_at = ? "
                        "WHERE id = ? AND scope_id = ? AND branch_id = ? AND expired_at IS NULL",
                        (now_iso, now_iso, now_iso, exp_id, branch.scope, eff_target),
                    )
                    superseded_target_ids.append(exp_id)

                # 3. Promote active branch chunks into target_branch with monotonic epoch & Lamport.
                for bc in to_promote:
                    cid = str(bc["id"])
                    sup_id = bc.get("supersedes_id")
                    lamport = store._next_lamport_seq(wconn, branch.scope, now_iso)
                    new_target_epoch = store._bump_branch_epoch(
                        wconn, branch.scope, eff_target, now_iso
                    )
                    if sup_id:
                        wconn.execute(
                            "UPDATE memory_chunks "
                            "SET expired_at = COALESCE(expired_at, ?), "
                            "    invalid_at = COALESCE(NULLIF(invalid_at, ''), ?), "
                            "    updated_at = ? "
                            "WHERE id = ? AND scope_id = ? AND branch_id = ? AND expired_at IS NULL",
                            (now_iso, now_iso, now_iso, str(sup_id), branch.scope, eff_target),
                        )
                        if str(sup_id) not in superseded_target_ids:
                            superseded_target_ids.append(str(sup_id))

                    wconn.execute(
                        "UPDATE memory_chunks "
                        "SET branch_id = ?, branch_epoch = ?, lamport_seq = ?, "
                        "    tombstone_for_id = NULL, updated_at = ? "
                        "WHERE id = ?",
                        (eff_target, new_target_epoch, lamport, now_iso, cid),
                    )
                    merged_ids.append(cid)

                    # Populate shared entity index upon promotion to main.
                    if (
                        eff_target == MAIN_BRANCH
                        and bc.get("trust_tier") != TrustTier.T3_QUARANTINED.value
                    ):
                        from archivist.write.pre_extractor import extract_index_entities

                        ent_rows = [
                            (branch.scope, ent["name"], ent["type"], now_iso)
                            for ent in extract_index_entities(
                                str(bc.get("text") or ""),
                                tags=list(bc.get("tags") or []),
                                limit=12,
                                already_screened=True,
                            )
                        ]
                        if ent_rows:
                            wconn.executemany(
                                "INSERT INTO entities "
                                "(tenant_id, scope_id, name, entity_type, mention_count, created_at) "
                                "VALUES ('local', ?, ?, ?, 1, ?) "
                                "ON CONFLICT (tenant_id, scope_id, name) DO UPDATE SET "
                                "mention_count = entities.mention_count + 1",
                                ent_rows,
                            )

                # 4. Apply explicit branch tombstones to target_branch and clean up marker rows.
                for tb in to_tombstone:
                    target_mid = str(tb["tombstone_for_id"])
                    wconn.execute(
                        "DELETE FROM memory_chunks_fts WHERE chunk_id = ?",
                        (target_mid,),
                    )
                    store.vector_index.delete(wconn, target_mid)
                    wconn.execute(
                        "UPDATE memory_chunks "
                        "SET suppressed = 1, suppress_reason = 'branch_tombstone_merged', "
                        "    updated_at = ? "
                        "WHERE id = ? AND scope_id = ? AND branch_id = ?",
                        (now_iso, target_mid, branch.scope, eff_target),
                    )
                    wconn.execute("DELETE FROM memory_chunks WHERE id = ?", (str(tb["id"]),))
                    tombstoned_target_ids.append(target_mid)
                    new_target_epoch = store._bump_branch_epoch(
                        wconn, branch.scope, eff_target, now_iso
                    )

                # 5. Mark branch merged and drop its temporary epoch counter.
                wconn.execute(
                    "DELETE FROM memory_branch_epochs WHERE scope_id = ? AND branch_id = ?",
                    (branch.scope, norm_branch),
                )
                wconn.execute(
                    "UPDATE memory_branches SET status = 'merged', updated_at = ? "
                    "WHERE branch_id = ?",
                    (now_iso, norm_branch),
                )
            store.vector_index.on_commit()
        except Exception:
            store.vector_index.on_rollback()
            raise

    invalidated_all = [*superseded_target_ids, *tombstoned_target_ids]
    notices: list[StaleReadNotice] = []
    if stale_tracker is not None and invalidated_all:
        notices = stale_tracker.notify_on_merge(
            source_branch=norm_branch,
            invalidated_ids=invalidated_all,
            replacement_ids=merged_ids,
            target_epoch=new_target_epoch,
        )

    tier_label = (
        "tier2_ci_verified" if branch.verification_status == "verified_by_test" else "tier1_causal"
    )
    return MergeResult(
        status="merged",
        branch_id=norm_branch,
        target_branch=eff_target,
        merged_chunk_ids=tuple(merged_ids),
        superseded_target_ids=tuple(superseded_target_ids),
        tombstoned_target_ids=tuple(tombstoned_target_ids),
        conflicts=(),
        invalidated_notices=tuple(notices),
        new_target_epoch=new_target_epoch,
        resolution_tier=tier_label,
    )


__all__ = [
    "BranchDiff",
    "MergeConflict",
    "MergeResult",
    "StaleReadNotice",
    "StaleReadTracker",
    "detect_incomparable_contradiction",
    "diff_branch",
    "merge_branch",
]
