"""Golden-corpus black-box retrieval parity conformance test (`SPEC-017`).

Strictly zero ``archivist.*`` imports. Ingests ``fixtures/golden_corpus.jsonl``
exclusively through MCP ``memory_save`` and evaluates ``fixtures/golden_queries.jsonl``
exclusively through MCP ``memory_context`` & ``memory_search``.

Stage 2 Rust parity target: retrieval hit parity within ``<= 0.5%`` of Stage 1A.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.conformance.harness import StdioMcpClient

pytestmark = [pytest.mark.conformance]

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text:
            rows.append(json.loads(text))
    return rows


def test_golden_corpus_retrieval_parity(
    stdio_mcp_session: tuple[StdioMcpClient, Path, Path],
) -> None:
    client, _db, _sock = stdio_mcp_session
    corpus = _load_jsonl(FIXTURES_DIR / "golden_corpus.jsonl")
    queries = _load_jsonl(FIXTURES_DIR / "golden_queries.jsonl")

    assert len(corpus) >= 10
    assert len(queries) >= 8

    for row in corpus:
        saved = client.call_tool_json(
            "memory_save",
            {
                "content": row["content"],
                "kind": row.get("kind", "fact"),
                "scope": row["scope"],
                "tags": row.get("tags", []),
            },
        )
        assert saved.get("memory_id"), f"Failed to save golden item {row['id']}: {saved}"

    passed = 0
    failures: list[str] = []
    for q in queries:
        scope = q["scope"]
        ctx = client.call_tool_json(
            "memory_context",
            {"query": q["query"], "scope": scope, "max_tokens": 2500},
        )
        ctx_text = ctx.get("context", "")

        # Also exercise kind filter when specified
        search_args: dict = {"query": q["query"], "scope": scope, "limit": 10}
        if q.get("kind"):
            search_args["kind"] = q["kind"]
        srch = client.call_tool_json("memory_search", search_args)
        combined = ctx_text + "\n" + json.dumps(srch.get("results", []))

        ok = True
        for expected in q.get("expected_tokens", []):
            if expected.lower() not in combined.lower():
                ok = False
                failures.append(f"{q['id']}: missing expected token {expected!r}")
        for forbidden in q.get("forbidden_tokens", []):
            if forbidden.lower() in combined.lower():
                ok = False
                failures.append(f"{q['id']}: leaked forbidden token {forbidden!r}")
        if ok:
            passed += 1

    parity_rate = passed / len(queries)
    assert parity_rate >= 0.995, (
        f"Golden corpus parity {parity_rate:.4f} < 0.995 ({passed}/{len(queries)}): {failures}"
    )
