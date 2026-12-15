"""Enforce minimum total and grouped per-file OS-aware branch coverage from coverage.json.

NOTE (Transitional Single-Runner Workaround):
    AST-based exclusion of inactive OS lines/branches allows each single-OS CI runner
    (Linux, macOS, Windows, FreeBSD) to enforce per-file and group coverage floors
    independently without synthetic foreign-OS mocks. However, implicit OS defaults
    (code paths that silently assume Linux without an explicit platform guard) can
    still mask coverage gaps. A proper cross-OS coverage aggregation pipeline (e.g.
    uploading ``.coverage`` artifacts from all 4 CI runners and running
    ``coverage combine`` before enforcing per-file/group thresholds) should replace
    this single-runner AST filter in the future.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import platform
import sys
from pathlib import Path


class _OsCoverageMask:
    """Host-OS static exclusions for lines and branch arcs."""

    __slots__ = ("always_true_if_bodies", "inactive_lines", "ternary_guard_lines")

    def __init__(
        self,
        inactive_lines: frozenset[int],
        always_true_if_bodies: dict[int, tuple[int, int]],
        ternary_guard_lines: frozenset[int],
    ) -> None:
        self.inactive_lines = inactive_lines
        self.always_true_if_bodies = always_true_if_bodies
        self.ternary_guard_lines = ternary_guard_lines

    def is_branch_inactive(self, src: int, dst: int) -> bool:
        """Return True if the coverage branch arc ``src -> dst`` belongs to an inactive OS path."""
        if src in self.inactive_lines or dst in self.inactive_lines:
            return True
        body_span = self.always_true_if_bodies.get(src)
        if body_span is not None and not (body_span[0] <= dst <= body_span[1]):
            return True
        return src in self.ternary_guard_lines and dst in self.ternary_guard_lines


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


def _eval_os_string_expr(
    node: ast.expr,
    host_platform: str,
    host_os_name: str,
    host_system: str,
    aliases: dict[str, str | bool] | None = None,
) -> str | None:
    """Resolve an expression that evaluates to a static host-OS string, or None."""
    if isinstance(node, ast.Name) and aliases and isinstance(aliases.get(node.id), str):
        val = aliases[node.id]
        return val if isinstance(val, str) else None
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or) and len(node.values) == 2:
        fallback = _eval_os_string_expr(node.values[1], host_platform, host_os_name, host_system, aliases)
        if fallback is not None:
            return fallback
    if _is_attr_chain(node, "sys", "platform"):
        return host_platform
    if _is_attr_chain(node, "os", "name"):
        return host_os_name
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "lower"
        and not node.args
    ):
        inner = _eval_os_string_expr(node.func.value, host_platform, host_os_name, host_system, aliases)
        if inner is not None:
            return inner.lower()
    is_ps, is_lower = _is_platform_system_call(node)
    if is_ps:
        return host_system.lower() if is_lower else host_system
    return None


def _eval_platform_guard(
    node: ast.expr,
    host_platform: str,
    host_os_name: str,
    host_system: str,
    aliases: dict[str, str | bool] | None = None,
) -> bool | None:
    """Evaluate a static OS guard (``sys.platform``, ``os.name``, ``platform.system()``, or local alias); return None if not an OS guard."""
    if isinstance(node, ast.Name) and aliases and isinstance(aliases.get(node.id), bool):
        val = aliases[node.id]
        return val if isinstance(val, bool) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = _eval_platform_guard(node.operand, host_platform, host_os_name, host_system, aliases)
        return (not inner) if inner is not None else None
    if isinstance(node, ast.BoolOp):
        vals = [_eval_platform_guard(v, host_platform, host_os_name, host_system, aliases) for v in node.values]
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
        target_val = _eval_os_string_expr(left, host_platform, host_os_name, host_system, aliases)
        if target_val is not None:
            if isinstance(right, ast.Constant) and isinstance(right.value, str):
                if isinstance(op, ast.Eq):
                    return target_val == right.value
                if isinstance(op, ast.NotEq):
                    return target_val != right.value
            if isinstance(right, (ast.Tuple, ast.List, ast.Set)) and all(
                isinstance(e, ast.Constant) and isinstance(e.value, str) for e in right.elts
            ):
                str_vals = {e.value for e in right.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
                if isinstance(op, ast.In):
                    return target_val in str_vals
                if isinstance(op, ast.NotIn):
                    return target_val not in str_vals
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "startswith"
        and len(node.args) == 1
    ):
        arg = node.args[0]
        target_val = _eval_os_string_expr(node.func.value, host_platform, host_os_name, host_system, aliases)
        if target_val is not None:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                return target_val.startswith(arg.value)
            if isinstance(arg, ast.Tuple) and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in arg.elts):
                prefixes = tuple(e.value for e in arg.elts if isinstance(e, ast.Constant) and isinstance(e.value, str))
                return target_val.startswith(prefixes)
    return None


def _expr_line_span(node: ast.AST) -> set[int]:
    start = getattr(node, "lineno", None)
    end = getattr(node, "end_lineno", start)
    if start is None or end is None:
        return set()
    return set(range(start, end + 1))


def _analyze_os_coverage_mask(
    source_path: Path,
    host_platform: str,
    host_os_name: str,
    host_system: str,
) -> _OsCoverageMask:
    """Return inactive lines and branch-arc guards for OS branches inactive on the current host."""
    empty = _OsCoverageMask(frozenset(), {}, frozenset())
    if not source_path.is_file():
        return empty
    try:
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return empty

    inactive: set[int] = set()
    always_true_if_bodies: dict[int, tuple[int, int]] = {}
    ternary_guard_lines: set[int] = set()

    def _add_stmts(stmts: list[ast.stmt]) -> None:
        for st in stmts:
            inactive.update(_expr_line_span(st))

    def _visit_exprs(node: ast.AST, aliases: dict[str, str | bool]) -> None:
        for sub in ast.walk(node):
            if isinstance(sub, ast.IfExp):
                res = _eval_platform_guard(sub.test, host_platform, host_os_name, host_system, aliases)
                if res is not None:
                    test_lines = _expr_line_span(sub.test)
                    body_lines = _expr_line_span(sub.body)
                    else_lines = _expr_line_span(sub.orelse)
                    if res is False:
                        inactive.update(body_lines - test_lines - else_lines)
                    else:
                        inactive.update(else_lines - test_lines - body_lines)
                    ternary_guard_lines.update(_expr_line_span(sub))

    def _visit_block(stmts: list[ast.stmt], parent_aliases: dict[str, str | bool]) -> None:
        aliases = dict(parent_aliases)
        for idx, stmt in enumerate(stmts):
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _visit_block(stmt.body, aliases)
                continue

            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                _visit_exprs(stmt.value, aliases)
                name = stmt.targets[0].id
                str_val = _eval_os_string_expr(stmt.value, host_platform, host_os_name, host_system, aliases)
                if str_val is not None:
                    aliases[name] = str_val
                else:
                    bool_val = _eval_platform_guard(stmt.value, host_platform, host_os_name, host_system, aliases)
                    if bool_val is not None:
                        aliases[name] = bool_val
                    else:
                        aliases.pop(name, None)
                continue

            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                _visit_exprs(stmt.value, aliases)
                name = stmt.target.id
                str_val = _eval_os_string_expr(stmt.value, host_platform, host_os_name, host_system, aliases)
                if str_val is not None:
                    aliases[name] = str_val
                else:
                    bool_val = _eval_platform_guard(stmt.value, host_platform, host_os_name, host_system, aliases)
                    if bool_val is not None:
                        aliases[name] = bool_val
                    else:
                        aliases.pop(name, None)
                continue

            if isinstance(stmt, ast.If):
                _visit_exprs(stmt.test, aliases)
                res = _eval_platform_guard(stmt.test, host_platform, host_os_name, host_system, aliases)
                if res is False:
                    _add_stmts(stmt.body)
                    _visit_block(stmt.orelse, aliases)
                elif res is True:
                    _add_stmts(stmt.orelse)
                    if stmt.body:
                        b_start = stmt.body[0].lineno
                        b_end = max(getattr(s, "end_lineno", s.lineno) or s.lineno for s in stmt.body)
                        for ln in _expr_line_span(stmt.test) | {stmt.lineno}:
                            always_true_if_bodies[ln] = (b_start, b_end)
                    _visit_block(stmt.body, aliases)
                    if stmt.body and isinstance(stmt.body[-1], (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                        _add_stmts(stmts[idx + 1 :])
                        break
                else:
                    _visit_block(stmt.body, aliases)
                    _visit_block(stmt.orelse, aliases)
                continue

            _visit_exprs(stmt, aliases)
            for child_body in ("body", "orelse", "finalbody"):
                sub_stmts = getattr(stmt, child_body, None)
                if isinstance(sub_stmts, list) and sub_stmts and isinstance(sub_stmts[0], ast.stmt):
                    _visit_block(sub_stmts, aliases)
            if isinstance(stmt, ast.Try):
                for handler in stmt.handlers:
                    _visit_block(handler.body, aliases)

    _visit_block(tree.body, {})

    # Exclude bodies of module-level private helpers whose only references lie in inactive OS blocks.
    private_fns: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {
        stmt.name: stmt
        for stmt in tree.body
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith("_")
    }
    if private_fns:
        fn_spans = {name: _expr_line_span(fn) for name, fn in private_fns.items()}
        refs: dict[str, set[int]] = {name: set() for name in private_fns}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in refs:
                ln = getattr(node, "lineno", None)
                if ln is not None and ln not in fn_spans[node.id]:
                    refs[node.id].add(ln)
        changed = True
        while changed:
            changed = False
            for name, fn in private_fns.items():
                ref_lines = refs[name]
                if ref_lines and ref_lines.issubset(inactive):
                    before = len(inactive)
                    _add_stmts(fn.body)
                    if len(inactive) > before:
                        changed = True

    return _OsCoverageMask(
        inactive_lines=frozenset(inactive),
        always_true_if_bodies=always_true_if_bodies,
        ternary_guard_lines=frozenset(ternary_guard_lines),
    )


def _inactive_os_lines(
    source_path: Path,
    host_platform: str,
    host_os_name: str,
    host_system: str,
) -> set[int]:
    """Return line numbers inside OS branches inactive on the current host."""
    return set(_analyze_os_coverage_mask(source_path, host_platform, host_os_name, host_system).inactive_lines)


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

        mask = _analyze_os_coverage_mask(p, plat, os_name, sys_name)
        inactive = mask.inactive_lines
        exec_lines = [ln for ln in info.get("executed_lines", []) if ln not in inactive]
        miss_lines = [ln for ln in info.get("missing_lines", []) if ln not in inactive]
        exec_branches = [
            br for br in info.get("executed_branches", [])
            if not mask.is_branch_inactive(br[0], br[1])
        ]
        miss_branches = [
            br for br in info.get("missing_branches", [])
            if not mask.is_branch_inactive(br[0], br[1])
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
