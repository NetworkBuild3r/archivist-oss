"""AST black-box isolation guard for ``tests/conformance/`` (`SPEC-017`).

Verifies that NO file under ``tests/conformance/`` imports ``archivist`` or
``archivist.*`` (statically or dynamically via ``importlib`` / ``__import__``),
ensuring every conformance test exercises Archivist strictly through external
protocol/process boundaries so a Stage 2 Rust binary can pass the exact same suite.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

CONFORMANCE_DIR = Path(__file__).resolve().parent


def _scan_file_for_archivist_imports(path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "archivist" or alias.name.startswith("archivist."):
                    violations.append(f"{path.name}:{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "archivist" or mod.startswith("archivist."):
                violations.append(f"{path.name}:{node.lineno}: from {mod} import ...")
        elif isinstance(node, ast.Call):
            fn = node.func
            fn_name = ""
            if isinstance(fn, ast.Name):
                fn_name = fn.id
            elif isinstance(fn, ast.Attribute):
                fn_name = fn.attr
            if fn_name in ("import_module", "__import__") and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if arg0.value == "archivist" or arg0.value.startswith("archivist."):
                        violations.append(
                            f"{path.name}:{node.lineno}: dynamic {fn_name}({arg0.value!r})"
                        )
    return violations


@pytest.mark.conformance
def test_conformance_suite_has_zero_archivist_imports() -> None:
    """Every Python file in ``tests/conformance/`` must have zero ``archivist`` imports."""
    py_files = sorted(CONFORMANCE_DIR.rglob("*.py"))
    assert len(py_files) >= 5, f"Expected conformance test files under {CONFORMANCE_DIR}"

    all_violations: list[str] = []
    for py_file in py_files:
        all_violations.extend(_scan_file_for_archivist_imports(py_file))

    assert not all_violations, (
        "SPEC-017 black-box violation: tests/conformance/ must NEVER import archivist.*:\n"
        + "\n".join(all_violations)
    )
