"""Enforce minimum total and per-file OS-aware branch coverage from coverage.json."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path


def _eval_platform_guard(node: ast.expr, host_platform: str) -> bool | None:
    """Evaluate a static ``sys.platform`` AST guard against ``host_platform``; return None if not a platform guard."""
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        left, op, right = node.left, node.ops[0], node.comparators[0]
        if (
            isinstance(left, ast.Attribute)
            and isinstance(left.value, ast.Name)
            and left.value.id == "sys"
            and left.attr == "platform"
        ):
            if isinstance(right, ast.Constant) and isinstance(right.value, str):
                if isinstance(op, ast.Eq):
                    return host_platform == right.value
                if isinstance(op, ast.NotEq):
                    return host_platform != right.value
            if isinstance(right, (ast.Tuple, ast.List)) and all(
                isinstance(e, ast.Constant) and isinstance(e.value, str) for e in right.elts
            ):
                vals = {e.value for e in right.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
                if isinstance(op, ast.In):
                    return host_platform in vals
                if isinstance(op, ast.NotIn):
                    return host_platform not in vals
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "startswith"
        and isinstance(node.func.value, ast.Attribute)
        and isinstance(node.func.value.value, ast.Name)
        and node.func.value.value.id == "sys"
        and node.func.value.attr == "platform"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        return host_platform.startswith(node.args[0].value)
    return None


def _inactive_os_lines(source_path: Path, host_platform: str) -> set[int]:
    """Return line numbers inside ``sys.platform`` branches inactive on ``host_platform``."""
    if not source_path.is_file():
        return set()
    try:
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return set()

    inactive: set[int] = set()

    def _add_stmts(stmts: list[ast.stmt]) -> None:
        for st in stmts:
            start = getattr(st, "lineno", None)
            end = getattr(st, "end_lineno", start)
            if start is not None and end is not None:
                inactive.update(range(start, end + 1))

    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            res = _eval_platform_guard(node.test, host_platform)
            if res is False:
                _add_stmts(node.body)
            elif res is True:
                _add_stmts(node.orelse)
    return inactive


def check_coverage(
    coverage_path: Path,
    *,
    min_file: float = 85.0,
    min_total: float = 90.0,
    host_platform: str | None = None,
) -> list[str]:
    """Return a list of OS-aware coverage failure messages (empty if all thresholds pass)."""
    data = json.loads(coverage_path.read_text(encoding="utf-8"))
    plat = host_platform or sys.platform
    failures: list[str] = []
    total_covered = 0
    total_items = 0

    for filename, info in sorted(data.get("files", {}).items()):
        inactive = _inactive_os_lines(Path(filename), plat)
        exec_lines = [ln for ln in info.get("executed_lines", []) if ln not in inactive]
        miss_lines = [ln for ln in info.get("missing_lines", []) if ln not in inactive]
        exec_branches = [
            br for br in info.get("executed_branches", [])
            if br[0] not in inactive and br[1] not in inactive
        ]
        miss_branches = [
            br for br in info.get("missing_branches", [])
            if br[0] not in inactive and br[1] not in inactive
        ]
        covered = len(exec_lines) + len(exec_branches)
        total = covered + len(miss_lines) + len(miss_branches)
        total_covered += covered
        total_items += total
        pct = (100.0 * covered / total) if total > 0 else float(info.get("summary", {}).get("percent_covered", 100.0))
        if pct < min_file:
            failures.append(f"{filename}: {pct:.2f}% < {min_file:.2f}%")

    total_pct = (100.0 * total_covered / total_items) if total_items > 0 else float(data.get("totals", {}).get("percent_covered", 100.0))
    if total_pct < min_total:
        failures.insert(0, f"Total OS-aware coverage {total_pct:.2f}% < {min_total:.2f}%")
    return failures


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for per-file coverage enforcement."""
    parser = argparse.ArgumentParser(description="Check per-file and total OS-aware coverage thresholds.")
    parser.add_argument("--coverage-file", default="coverage.json", help="Path to coverage.json.")
    parser.add_argument("--min-file", type=float, default=85.0, help="Minimum per-file coverage percentage.")
    parser.add_argument("--min-total", type=float, default=90.0, help="Minimum total coverage percentage.")
    args = parser.parse_args(argv)

    failures = check_coverage(Path(args.coverage_file), min_file=args.min_file, min_total=args.min_total)
    if failures:
        for msg in failures:
            print(f"COVERAGE FAIL: {msg}", file=sys.stderr)
        return 1
    print(f"Coverage gate passed: all files >= {args.min_file:.1f}% and total >= {args.min_total:.1f}%.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
