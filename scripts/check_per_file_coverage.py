"""Enforce minimum total and grouped per-file OS-aware branch coverage from coverage.json."""

from __future__ import annotations

import argparse
import ast
import json
import os
import platform
import sys
from pathlib import Path


def _is_attr_chain(node: ast.expr, root: str, attr: str) -> bool:
    return isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == root and node.attr == attr


def _is_platform_system_call(node: ast.expr) -> tuple[bool, bool]:
    """Return ``(is_call, is_lowered)`` for ``platform.system()`` or ``platform.system().lower()``."""
    if isinstance(node, ast.Call) and _is_attr_chain(node.func, "platform", "system") and not node.args:
        return True, False
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "lower"
        and not node.args
        and isinstance(node.func.value, ast.Call)
        and _is_attr_chain(node.func.value.func, "platform", "system")
        and not node.func.value.args
    ):
        return True, True
    return False, False


def _eval_platform_guard(
    node: ast.expr,
    host_platform: str,
    host_os_name: str,
    host_system: str,
) -> bool | None:
    """Evaluate a static OS guard (``sys.platform``, ``os.name``, ``platform.system()``); return None if not an OS guard."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = _eval_platform_guard(node.operand, host_platform, host_os_name, host_system)
        return (not inner) if inner is not None else None
    if isinstance(node, ast.BoolOp):
        vals = [_eval_platform_guard(v, host_platform, host_os_name, host_system) for v in node.values]
        if isinstance(node.op, ast.And):
            if any(v is False for v in vals):
                return False
            if all(v is True for v in vals):
                return True
            return None
        if isinstance(node.op, ast.Or):
            if any(v is True for v in vals):
                return True
            if all(v is False for v in vals):
                return False
            return None
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        left, op, right = node.left, node.ops[0], node.comparators[0]
        target_val: str | None = None
        if _is_attr_chain(left, "sys", "platform"):
            target_val = host_platform
        elif _is_attr_chain(left, "os", "name"):
            target_val = host_os_name
        else:
            is_ps, is_lower = _is_platform_system_call(left)
            if is_ps:
                target_val = host_system.lower() if is_lower else host_system

        if target_val is not None:
            if isinstance(right, ast.Constant) and isinstance(right.value, str):
                if isinstance(op, ast.Eq):
                    return target_val == right.value
                if isinstance(op, ast.NotEq):
                    return target_val != right.value
            if isinstance(right, (ast.Tuple, ast.List)) and all(
                isinstance(e, ast.Constant) and isinstance(e.value, str) for e in right.elts
            ):
                vals = {e.value for e in right.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
                if isinstance(op, ast.In):
                    return target_val in vals
                if isinstance(op, ast.NotIn):
                    return target_val not in vals
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "startswith"
        and _is_attr_chain(node.func.value, "sys", "platform")
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        return host_platform.startswith(node.args[0].value)
    return None


def _inactive_os_lines(
    source_path: Path,
    host_platform: str,
    host_os_name: str,
    host_system: str,
) -> set[int]:
    """Return line numbers inside OS branches inactive on the current host."""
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
            res = _eval_platform_guard(node.test, host_platform, host_os_name, host_system)
            if res is False:
                _add_stmts(node.body)
            elif res is True:
                _add_stmts(node.orelse)
    return inactive


def parse_group_specs(groups: list[str] | None) -> dict[str, float]:
    """Parse ``--group <min_pct>:<file1>,<file2>,...`` into ``{name_or_stem: min_pct}``."""
    mapping: dict[str, float] = {}
    for spec in groups or []:
        pct_str, sep, files_str = spec.partition(":")
        if not sep or not files_str.strip():
            raise ValueError(f"Invalid --group format {spec!r}; expected '<min_pct>:<file1>,<file2>'")
        pct = float(pct_str)
        for item in files_str.split(","):
            key = item.strip()
            if key:
                mapping[key] = pct
    return mapping


def _format_line_ranges(lines: list[int]) -> str:
    """Format sorted line numbers into compact ranges (e.g. '10-12, 15, 20-22')."""
    if not lines:
        return "none"
    sorted_lines = sorted(set(lines))
    ranges: list[str] = []
    start = prev = sorted_lines[0]
    for ln in sorted_lines[1:]:
        if ln == prev + 1:
            prev = ln
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = ln
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ", ".join(ranges)


def check_coverage(
    coverage_path: Path,
    *,
    min_file: float = 75.0,
    min_total: float = 80.0,
    groups: list[str] | None = None,
    host_platform: str | None = None,
    host_os_name: str | None = None,
    host_system: str | None = None,
) -> list[str]:
    """Return a list of OS-aware coverage failure messages (empty if all thresholds pass)."""
    data = json.loads(coverage_path.read_text(encoding="utf-8"))
    plat = host_platform or sys.platform
    os_name = host_os_name or os.name
    sys_name = host_system or platform.system()
    group_map = parse_group_specs(groups)

    files_dict = {fn.replace("\\", "/"): info for fn, info in data.get("files", {}).items()}
    key_to_files: dict[str, list[str]] = {}
    for filename in sorted(files_dict.keys()):
        p = Path(filename)
        for key in {filename, p.name, p.stem}:
            key_to_files.setdefault(key, []).append(filename)

    failures: list[str] = []
    file_thresholds: dict[str, float] = {}
    dir_rules: list[tuple[str, float]] = []
    exact_rules: list[tuple[str, float]] = []
    for raw_key, pct in group_map.items():
        key = raw_key.replace("\\", "/").rstrip("/")
        prefix = key + "/"
        if key not in key_to_files and any(fn.startswith(prefix) for fn in files_dict):
            dir_rules.append((prefix, pct))
        else:
            exact_rules.append((key, pct))

    for prefix, pct in dir_rules:
        for fn in sorted(files_dict.keys()):
            if fn.startswith(prefix):
                file_thresholds[fn] = pct

    for key, pct in exact_rules:
        matches = key_to_files.get(key, [])
        if not matches:
            failures.append(f"Group target {key!r} not found in {coverage_path}")
        elif len(matches) > 1:
            failures.append(f"Ambiguous --group target {key!r} matches multiple files ({', '.join(matches)}); use a path to disambiguate")
        else:
            file_thresholds[matches[0]] = pct

    total_covered = 0
    total_items = 0
    file_records: list[tuple[float, float, str, list[int], list[list[int]]]] = []

    for filename, info in sorted(files_dict.items()):
        p = Path(filename)
        threshold = file_thresholds.get(filename, min_file)

        inactive = _inactive_os_lines(p, plat, os_name, sys_name)
        exec_lines = [ln for ln in info.get("executed_lines", []) if ln not in inactive]
        miss_lines = [ln for ln in info.get("missing_lines", []) if ln not in inactive]
        exec_branches = [
            br for br in info.get("executed_branches", [])
            if br[0] not in inactive and br[1] not in inactive
        ]
        miss_branches = [
            br for br in info.get("missing_branches", [])
            if br[0] not in inactive and (br[1] not in inactive and br[1] >= 0)
        ]
        covered = len(exec_lines) + len(exec_branches)
        total = covered + len(miss_lines) + len(miss_branches)
        total_covered += covered
        total_items += total
        pct = (100.0 * covered / total) if total > 0 else float(info.get("summary", {}).get("percent_covered", 100.0))
        file_records.append((pct, threshold, filename, miss_lines, miss_branches))
        if pct < threshold:
            arcs = ", ".join(f"{br[0]}->{br[1]}" for br in miss_branches[:15])
            if len(miss_branches) > 15:
                arcs += f" (+{len(miss_branches) - 15} more)"
            failures.append(
                f"{filename}: {pct:.2f}% < {threshold:.2f}%\n"
                f"  missing_lines: {_format_line_ranges(miss_lines)}\n"
                f"  missing_branches: {arcs or 'none'}"
            )

    total_pct = (100.0 * total_covered / total_items) if total_items > 0 else float(data.get("totals", {}).get("percent_covered", 100.0))
    if total_pct < min_total:
        only_total_failed = len(failures) == 0
        failures.insert(0, f"Total OS-aware coverage {total_pct:.2f}% < {min_total:.2f}%")
        if only_total_failed:
            for pct, _thr, filename, miss_lines, miss_branches in sorted(file_records, key=lambda r: r[0]):
                if miss_lines or miss_branches:
                    arcs = ", ".join(f"{br[0]}->{br[1]}" for br in miss_branches[:10])
                    failures.append(
                        f"  {filename} ({pct:.2f}%): lines=[{_format_line_ranges(miss_lines)}] branches=[{arcs or 'none'}]"
                    )
    return failures


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for per-file coverage enforcement."""
    parser = argparse.ArgumentParser(description="Check grouped per-file and total OS-aware coverage thresholds.")
    parser.add_argument("--coverage-file", default="coverage.json", help="Path to coverage.json.")
    parser.add_argument("--min-file", type=float, default=75.0, help="Default minimum per-file coverage percentage.")
    parser.add_argument("--min-total", type=float, default=80.0, help="Minimum total coverage percentage.")
    parser.add_argument("--group", action="append", default=[], help="Grouped threshold '<min_pct>:<file1>,<file2>,...'.")
    args = parser.parse_args(argv)

    failures = check_coverage(
        Path(args.coverage_file),
        min_file=args.min_file,
        min_total=args.min_total,
        groups=args.group,
    )
    if failures:
        for msg in failures:
            print(f"COVERAGE FAIL: {msg}", file=sys.stderr)
        return 1
    print(f"Coverage gate passed: all files >= {args.min_file:.1f}% (or group floor) and total >= {args.min_total:.1f}%.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
