"""Deterministic AST hygiene checks across the test suite."""

from __future__ import annotations

import ast
import re
from pathlib import Path

TESTS_ROOT = Path(__file__).resolve().parents[1]
_TRACKER_PREFIX_RE = re.compile(r"^test_(?:c\d+_|cluster_|phase_)")


def _iter_test_files() -> list[Path]:
    return sorted(p for p in TESTS_ROOT.rglob("test_*.py") if p.is_file())


def _is_assertion_node(node: ast.AST) -> bool:
    if isinstance(node, ast.Assert):
        return True
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute):
            if func.attr.startswith("assert_"):
                return True
            if (
                isinstance(func.value, ast.Name)
                and func.value.id == "pytest"
                and func.attr in {"raises", "warns", "fail", "approx"}
            ):
                return True
    return False


def _has_tautological_assert(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
            return True
    return False


def _has_global_os_name_mutation(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "setattr"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "monkeypatch"
            and node.args
        ):
                first = node.args[0]
                if isinstance(first, ast.Constant) and first.value == "os.name":
                    return True
                if (
                    len(node.args) >= 2
                    and isinstance(first, ast.Name)
                    and first.id == "os"
                    and isinstance(node.args[1], ast.Constant)
                    and node.args[1].value == "name"
                ):
                    return True
    return False


_FORBIDDEN_OS_TARGETS = ("sys.platform", "os.name", "platform.system")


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


def _has_unguarded_killpg_patch(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            func = node.func
            is_patch = (isinstance(func, ast.Name) and func.id == "patch") or (
                isinstance(func, ast.Attribute) and func.attr == "patch"
            )
            if not is_patch or not node.args:
                continue
            first = node.args[0]
            if isinstance(first, ast.Constant) and first.value == "os.killpg":
                has_create_true = any(
                    kw.arg == "create" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                    for kw in node.keywords
                )
                if not has_create_true:
                    return True
    return False


def _has_unstubbed_termios_or_tty(tree: ast.AST, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    src = ast.unparse(fn)
    if "termios" not in src and "tty." not in src:
        return False
    if "sys.modules" in src or "sys.platform" in src or "os.name" in src:
        return False
    # Allow if file-level has sys.platform guard
    tree_src = ast.unparse(tree)
    return "sys.platform" not in tree_src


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

            if not any(_is_assertion_node(n) for n in ast.walk(node)):
                violations.append(f"{rel}:{node.lineno} {node.name}: zero assertions")

            if _has_tautological_assert(node):
                violations.append(f"{rel}:{node.lineno} {node.name}: tautological assert True/False")

            if not is_meta and "llama_mcp_bridge" not in source:
                violations.append(f"{rel}:{node.lineno} {node.name}: never references llama_mcp_bridge")

            if _has_global_os_name_mutation(node):
                violations.append(
                    f"{rel}:{node.lineno} {node.name}: global monkeypatch.setattr on os.name; use scoped patch('os.name', ...)"
                )

            if _has_foreign_os_override(node):
                violations.append(
                    f"{rel}:{node.lineno} {node.name}: synthetic foreign-OS override on sys.platform/os.name/platform.system; use @pytest.mark.skipif"
                )

            if _has_unguarded_killpg_patch(node):
                violations.append(
                    f"{rel}:{node.lineno} {node.name}: patch('os.killpg', ...) requires create=True for Windows"
                )

            if _has_unstubbed_termios_or_tty(tree, node):
                violations.append(
                    f"{rel}:{node.lineno} {node.name}: unstubbed termios/tty usage without sys.modules or platform guard"
                )

    assert not violations, "Test hygiene violations:\n" + "\n".join(violations)
