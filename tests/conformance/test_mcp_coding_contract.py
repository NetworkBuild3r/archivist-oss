"""Black-box MCP ``coding`` contract & CLI conformance tests (`SPEC-017`).

Strictly zero ``archivist.*`` imports. Exercises:
- Exact 5-tool ``coding`` MCP surface (`<900` schema tokens on cl100k_base & o200k_base)
- Fail-closed rejection of unknown/legacy tool names
- 5 MCP Resources + ResourceTemplates
- 3 MCP Prompts
- Strict JSON-RPC 2.0 stdout purity (zero stray log bytes)
- CLI black-box commands (`--version`, `doctor --json`, `inspect`, `import`)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import tiktoken
from tests.conformance.harness import StdioMcpClient, TargetConfig, run_cli

pytestmark = [pytest.mark.conformance]

EXPECTED_CODING_TOOLS = frozenset(
    {
        "memory_context",
        "memory_save",
        "memory_search",
        "memory_forget",
        "memory_inspect",
    }
)

EXPECTED_STATIC_RESOURCES = frozenset(
    {
        "archivist://health",
        "archivist://stats/savings",
        "archivist://docs/skill",
        "archivist://index/all",
    }
)

EXPECTED_PROMPTS = frozenset(
    {
        "bootstrap-session",
        "save-session-lessons",
        "audit-contradictions",
    }
)


def test_mcp_stdio_five_tool_contract_and_token_budget(
    stdio_mcp_session: tuple[StdioMcpClient, Path, Path],
) -> None:
    client, _db, _sock = stdio_mcp_session
    tools = client.list_tools()
    names = {t["name"] for t in tools}

    assert names == EXPECTED_CODING_TOOLS, f"Unexpected MCP coding tool surface: {sorted(names)}"

    serialized = json.dumps(tools, separators=(",", ":"), sort_keys=True)
    for encoding_name in ("cl100k_base", "o200k_base"):
        enc = tiktoken.get_encoding(encoding_name)
        n_tokens = len(enc.encode(serialized))
        assert n_tokens < 900, (
            f"MCP coding tool schema budget exceeded on {encoding_name}: {n_tokens} >= 900"
        )

    # Every stdout frame read so far was strictly valid JSON-RPC 2.0 (enforced in _recv).
    assert len(client.raw_stdout_lines) >= 2


def test_mcp_stdio_unknown_tool_rejected_fail_closed(
    stdio_mcp_session: tuple[StdioMcpClient, Path, Path],
) -> None:
    client, _db, _sock = stdio_mcp_session
    for legacy_name in ("store_memory", "search_memory", "archivist_get_reference_docs"):
        resp = client.call_tool(legacy_name, {})
        # Either JSON-RPC error or isError=True tool result — never silent success.
        if "error" in resp:
            assert resp["error"]
        else:
            res = resp.get("result", {})
            text = json.dumps(res).lower()
            assert res.get("isError") is True or "unknown" in text or "error" in text, (
                f"Legacy/unknown tool {legacy_name!r} was not rejected fail-closed: {resp}"
            )


def test_mcp_stdio_resources_and_prompts_contract(
    stdio_mcp_session: tuple[StdioMcpClient, Path, Path],
) -> None:
    client, _db, _sock = stdio_mcp_session

    resources = client.list_resources()
    resource_uris = {str(r["uri"]) for r in resources}
    assert EXPECTED_STATIC_RESOURCES.issubset(resource_uris), (
        f"Missing static MCP resources: {EXPECTED_STATIC_RESOURCES - resource_uris}"
    )

    templates = client.list_resource_templates()
    template_uris = {str(t["uriTemplate"]) for t in templates}
    assert any("{scope}" in u and "{id}" in u for u in template_uris), (
        f"Missing memory item URI template in {template_uris}"
    )

    # Read archivist://health over MCP stdio
    health_resp = client.read_resource("archivist://health")
    assert "result" in health_resp
    contents = health_resp["result"].get("contents") or []
    assert contents and "text" in contents[0]
    health_payload = json.loads(contents[0]["text"])
    assert health_payload.get("status") in ("ok", "healthy")

    # Verify all 3 MCP Prompts exist and render cleanly
    prompts = client.list_prompts()
    prompt_names = {p["name"] for p in prompts}
    assert EXPECTED_PROMPTS.issubset(prompt_names), (
        f"Missing MCP prompts: {EXPECTED_PROMPTS - prompt_names}"
    )
    rendered = client.get_prompt("bootstrap-session", {"scope": "user:global"})
    assert rendered.get("messages"), f"Prompt bootstrap-session returned empty messages: {rendered}"


def test_cli_blackbox_version_doctor_import_and_inspect(
    target_config: TargetConfig,
    tmp_path: Path,
) -> None:
    # 1. --version
    ver = run_cli(target_config, ["--version"])
    assert ver.returncode == 0, f"--version failed: {ver.stderr}"
    assert "archivist" in ver.stdout.lower()

    # 2. import markdown containing a secret -> Firewall must redact on import!
    db_path = tmp_path / "cli_conformance.db"
    md_file = tmp_path / "CLAUDE.md"
    fake_aws = "AKIAIOSFODNN7EXAMPLE"
    md_file.write_text(
        "# Project Notes\n\n"
        "- Service uses SQLite WAL mode for zero-config persistence.\n"
        f"- Accidental credential leak: aws_key={fake_aws} should be scrubbed.\n",
        encoding="utf-8",
    )

    imp = run_cli(
        target_config,
        [
            "import",
            str(md_file),
            "--scope",
            "repo:github.com/archivist/cli-test",
            "--db",
            str(db_path),
            "--offline-embed",
        ],
    )
    assert imp.returncode == 0, f"cli import failed: stdout={imp.stdout} stderr={imp.stderr}"

    # 3. inspect --format json -> raw secret MUST NOT appear
    ins = run_cli(
        target_config,
        [
            "inspect",
            "--scope",
            "repo:github.com/archivist/cli-test",
            "--format",
            "json",
            "--db",
            str(db_path),
            "--offline-embed",
        ],
    )
    assert ins.returncode == 0, f"cli inspect failed: {ins.stderr}"
    assert fake_aws not in ins.stdout, "Secret leaked through CLI import -> inspect!"
    parsed = json.loads(ins.stdout)
    assert parsed.get("total_shown", 0) >= 1

    # 4. doctor --json executes cleanly
    doc = run_cli(
        target_config,
        [
            "doctor",
            "--db",
            str(db_path),
            "--home",
            str(tmp_path),
            "--json",
        ],
    )
    doc_payload = json.loads(doc.stdout)
    assert "checks" in doc_payload and isinstance(doc_payload["checks"], list)
