"""Unit tests for OS-aware coverage gating in llama_mcp_bridge's scripts/check_per_file_coverage.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _load_checker():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "check_per_file_coverage.py"
    spec = importlib.util.spec_from_file_location("check_per_file_coverage", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("plat", "os_name", "system", "expected_active_line", "expected_inactive_lines"),
    [
        ("linux", "posix", "Linux", 5, {3, 7, 9}),
        ("darwin", "posix", "Darwin", 3, {5, 7, 9}),
        ("win32", "nt", "Windows", 7, {3, 5, 9}),
        ("freebsd14", "posix", "FreeBSD", 9, {3, 5, 7}),
    ],
)
def test_if_elif_os_guards_across_four_os_targets(
    tmp_path: Path,
    plat: str,
    os_name: str,
    system: str,
    expected_active_line: int,
    expected_inactive_lines: set[int],
) -> None:
    checker = _load_checker()
    src = tmp_path / "sample_os.py"
    src.write_text(
        "import os, platform, sys\n"
        "if sys.platform == 'darwin':\n"
        "    tag = 'mac'\n"
        "elif sys.platform.startswith('linux'):\n"
        "    tag = 'linux'\n"
        "elif os.name == 'nt':\n"
        "    tag = 'win'\n"
        "elif platform.system() == 'FreeBSD':\n"
        "    tag = 'bsd'\n",
        encoding="utf-8",
    )

    mask = checker._analyze_os_coverage_mask(src, plat, os_name, system)
    assert expected_active_line not in mask.inactive_lines
    assert expected_inactive_lines.issubset(mask.inactive_lines)


def test_local_os_alias_and_reassignment_invalidation(tmp_path: Path) -> None:
    checker = _load_checker()
    src = tmp_path / "aliases.py"
    src.write_text(
        "import platform, sys\n"
        "def probe(override: str | None = None) -> str:\n"
        "    sys_name = platform.system().lower()\n"
        "    is_win = sys.platform == 'win32'\n"
        "    if sys_name == 'windows':\n"
        "        return 'win'\n"
        "    if is_win:\n"
        "        return 'win2'\n"
        "    if sys_name == 'linux':\n"
        "        res = 'linux'\n"
        "    sys_name = override or 'other'\n"
        "    if sys_name == 'windows':\n"
        "        return 'dynamic'\n"
        "    return res\n",
        encoding="utf-8",
    )

    mask = checker._analyze_os_coverage_mask(src, "linux", "posix", "Linux")
    # Static alias branches for Windows are inactive on Linux
    assert 6 in mask.inactive_lines
    assert 8 in mask.inactive_lines
    # Active Linux branch is NOT inactive, and its always-true exit arc (9 -> 11) is inactive
    assert 10 not in mask.inactive_lines
    assert mask.is_branch_inactive(9, 11)
    assert not mask.is_branch_inactive(9, 10)
    # After reassignment to a non-OS expression, line 13 must remain active
    assert 13 not in mask.inactive_lines


def test_inline_and_multiline_ternary_os_guards(tmp_path: Path) -> None:
    checker = _load_checker()
    src = tmp_path / "ternary.py"
    src.write_text(
        "import os, sys\n"
        "exe = 'a.exe' if sys.platform == 'win32' else 'a'\n"
        "val = (\n"
        "    'win_only'\n"
        "    if os.name == 'nt'\n"
        "    else 'posix_only'\n"
        ")\n",
        encoding="utf-8",
    )

    linux_mask = checker._analyze_os_coverage_mask(src, "linux", "posix", "Linux")
    assert 2 in linux_mask.ternary_guard_lines
    assert linux_mask.is_branch_inactive(2, 2)
    assert 4 in linux_mask.inactive_lines
    assert 6 not in linux_mask.inactive_lines

    win_mask = checker._analyze_os_coverage_mask(src, "win32", "nt", "Windows")
    assert 6 in win_mask.inactive_lines
    assert 4 not in win_mask.inactive_lines


def test_check_coverage_enforces_group_100_on_active_lines_only(tmp_path: Path) -> None:
    checker = _load_checker()
    src = tmp_path / "strict_mod.py"
    src.write_text(
        "import sys\n"
        "def run(flag: bool) -> int:\n"
        "    if sys.platform == 'win32':\n"
        "        return 1\n"
        "    if flag:\n"
        "        return 2\n"
        "    return 3\n",
        encoding="utf-8",
    )

    cov_json = tmp_path / "coverage.json"
    # Active Linux lines (1,2,3,5,6,7) and active branches (5->6, 5->7) all covered;
    # inactive Windows line (4) and branch (3->4) are missing -> should pass 100% gate!
    cov_json.write_text(
        json.dumps(
            {
                "files": {
                    str(src): {
                        "executed_lines": [1, 2, 3, 5, 6, 7],
                        "missing_lines": [4],
                        "executed_branches": [[3, 5], [5, 6], [5, 7]],
                        "missing_branches": [[3, 4]],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    failures = checker.check_coverage(
        cov_json,
        min_file=85.0,
        min_total=90.0,
        groups=[f"100:{src.name}"],
        host_platform="linux",
        host_os_name="posix",
        host_system="Linux",
    )
    assert failures == []

    # Missing an active branch (5->7) MUST fail the 100% group gate
    cov_json.write_text(
        json.dumps(
            {
                "files": {
                    str(src): {
                        "executed_lines": [1, 2, 3, 5, 6],
                        "missing_lines": [4, 7],
                        "executed_branches": [[3, 5], [5, 6]],
                        "missing_branches": [[3, 4], [5, 7]],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    failures_missing = checker.check_coverage(
        cov_json,
        min_file=85.0,
        min_total=90.0,
        groups=[f"100:{src.name}"],
        host_platform="linux",
        host_os_name="posix",
        host_system="Linux",
    )
    assert any("strict_mod.py" in f and "< 100.00%" in f for f in failures_missing)


@pytest.mark.parametrize(
    ("plat", "os_name", "system", "active_line", "inactive_lines"),
    [
        ("linux", "posix", "Linux", 9, {5, 7, 11}),
        ("darwin", "posix", "Darwin", 7, {5, 9, 11}),
        ("win32", "nt", "Windows", 5, {7, 9, 11}),
        ("freebsd14", "posix", "FreeBSD", 11, {5, 7, 9}),
    ],
)
def test_platform_override_or_sys_platform_di_alias(
    tmp_path: Path,
    plat: str,
    os_name: str,
    system: str,
    active_line: int,
    inactive_lines: set[int],
) -> None:
    checker = _load_checker()
    src = tmp_path / "di_platform.py"
    src.write_text(
        "import sys\n"
        "def uninstall(platform_override: str | None = None) -> str:\n"
        "    platform_name = platform_override or sys.platform\n"
        "    if platform_name == 'win32':\n"
        "        return 'win'\n"
        "    elif platform_name == 'darwin':\n"
        "        return 'mac'\n"
        "    elif platform_name.startswith('linux'):\n"
        "        return 'linux'\n"
        "    elif platform_name.startswith(('freebsd', 'openbsd', 'netbsd')):\n"
        "        return 'bsd'\n"
        "    return 'other'\n",
        encoding="utf-8",
    )

    mask = checker._analyze_os_coverage_mask(src, plat, os_name, system)
    assert active_line not in mask.inactive_lines
    assert inactive_lines.issubset(mask.inactive_lines)
