"""Repo-specific AST hygiene checks not covered by pare-py."""

from __future__ import annotations

import ast
import re
from pathlib import Path

TESTS_ROOT = Path(__file__).resolve().parents[1]
_TRACKER_PREFIX_RE = re.compile(r"^test_(?:c\d+_|cluster_|phase_)")
_FORBIDDEN_OS_TARGETS = ("sys.platform", "os.name", "platform.system")


def _iter_test_files() -> list[Path]:
    return sorted(p for p in TESTS_ROOT.rglob("test_*.py") if p.is_file())


def _has_foreign_os_override(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        is_patch = (isinstance(func, ast.Name) and func.id == "patch") or (
            isinstance(func, ast.Attribute) and func.attr in {"patch", "setattr"}
        )
        is_patch_object = isinstance(func, ast.Attribute) and func.attr == "object"
        first = node.args[0]
        if is_patch:
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                target = first.value
                if any(target == t or target.endswith("." + t) for t in _FORBIDDEN_OS_TARGETS):
                    return True
            if (
                len(node.args) >= 2
                and isinstance(first, ast.Name)
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and f"{first.id}.{node.args[1].value}" in _FORBIDDEN_OS_TARGETS
            ):
                return True
        if (
            is_patch_object
            and len(node.args) >= 2
            and isinstance(first, ast.Name)
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and f"{first.id}.{node.args[1].value}" in _FORBIDDEN_OS_TARGETS
        ):
            return True
    return False


def test_suite_passes_ast_hygiene_rules() -> None:
    violations: list[str] = []
    for path in _iter_test_files():
        rel = path.relative_to(TESTS_ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        is_meta = rel.startswith("meta/")

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not node.name.startswith("test_"):
                continue

            if _TRACKER_PREFIX_RE.match(node.name):
                violations.append(f"{rel}:{node.lineno} {node.name}: tracker-prefixed test name")

            if not is_meta and "llama_mcp_bridge" not in source:
                violations.append(f"{rel}:{node.lineno} {node.name}: never references llama_mcp_bridge")

            if _has_foreign_os_override(node):
                violations.append(
                    f"{rel}:{node.lineno} {node.name}: synthetic foreign-OS override on sys.platform/os.name/platform.system; use @pytest.mark.skipif"
                )

    assert not violations, "Test hygiene violations:\n" + "\n".join(violations)
