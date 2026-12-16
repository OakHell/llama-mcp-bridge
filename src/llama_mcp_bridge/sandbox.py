"""Two-tier sandbox_root containment and upward policy_root .gitignore engine."""

from __future__ import annotations

import fnmatch
import os
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import pathspec


class SandboxViolationError(ValueError):
    """Raised when a path or symlink resolves outside sandbox_root."""


def _is_within_root(target: Path, root: Path) -> bool:
    """Check containment with Windows drive-letter case normalisation."""
    norm_target = Path(os.path.normcase(os.path.abspath(os.path.normpath(str(target)))))
    norm_root = Path(os.path.normcase(os.path.abspath(os.path.normpath(str(root)))))
    return norm_target.is_relative_to(norm_root)


def resolve_sandbox_path(
    raw_path: str | Path,
    sandbox_root: Path,
    *,
    allow_nonexistent: bool = False,
) -> Path:
    """Resolve raw_path (and symlinks) and enforce containment within sandbox_root."""
    sb = sandbox_root.expanduser().resolve()
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = sb / candidate

    if candidate.is_symlink():
        resolved_link = candidate.resolve()
        if not _is_within_root(resolved_link, sb):
            raise SandboxViolationError(
                f"symlink escapes sandbox_root ({sb}): {raw_path}"
            )

    if allow_nonexistent and not candidate.exists():
        resolved_parent = candidate.parent.resolve()
        if not _is_within_root(resolved_parent, sb):
            raise SandboxViolationError(
                f"Path escapes sandbox_root ({sb}): {raw_path}"
            )
        resolved = resolved_parent / candidate.name
    else:
        resolved = candidate.resolve()

    if not _is_within_root(resolved, sb):
        raise SandboxViolationError(
            f"Path escapes sandbox_root ({sb}): {raw_path}"
        )
    return resolved


def _load_gitignore_lines(gitignore_file: Path) -> pathspec.GitIgnoreSpec | None:  # pare: ignore dedup/similar-signature -- sandbox loads single gitignore file while discovery merges root+patterns
    try:
        if gitignore_file.is_file():
            lines = gitignore_file.read_text(encoding="utf-8", errors="replace").splitlines()
            return pathspec.GitIgnoreSpec.from_lines(lines)
    except OSError:
        return None
    return None


_PROJECT_MARKERS = frozenset(
    {".git", "pyproject.toml", "package.json", "Cargo.toml", "go.mod", "CMakeLists.txt", ".hg", ".svn"}
)


def find_confirmed_project_root(start_path: Path) -> Path | None:
    """Walk upward from start_path for a project marker, stopping at Path.home(), root, or PermissionError."""
    try:
        home_norm = os.path.normcase(str(Path.home().resolve()))
        cur = (start_path if start_path.is_dir() else start_path.parent).resolve()
    except OSError:
        return None
    while True:
        try:
            if any((cur / marker).exists() for marker in _PROJECT_MARKERS):
                return cur
        except OSError:
            return None
        if os.path.normcase(str(cur)) == home_norm or cur.parent == cur:
            break
        cur = cur.parent
    return None


def collect_policy_gitignores(
    start_path: Path,
    sandbox_root: Path | None = None,
) -> list[tuple[Path, pathspec.GitIgnoreSpec]]:
    """Collect .gitignore specs top-down from sandbox_root (or confirmed project root when sandbox_root is None)."""
    if sandbox_root is None:
        proj_root = find_confirmed_project_root(start_path)
        if proj_root is None:
            return []
        sb = proj_root
    else:
        sb = sandbox_root.expanduser().resolve()

    try:
        cur = (start_path if start_path.is_dir() else start_path.parent).resolve()
    except OSError:
        return []
    if not _is_within_root(cur, sb):
        return []

    ancestors: list[Path] = []
    while True:
        ancestors.append(cur)
        try:
            if _is_within_root(cur, sb) and (cur / ".git").exists():
                break
        except OSError:
            break
        if os.path.normcase(str(cur)) == os.path.normcase(str(sb)) or cur.parent == cur:
            break
        cur = cur.parent

    specs: list[tuple[Path, pathspec.GitIgnoreSpec]] = []
    for folder in reversed(ancestors):
        spec = _load_gitignore_lines(folder / ".gitignore")
        if spec is not None:
            specs.append((folder, spec))
    return specs


def build_ignore_matcher(
    *,
    sandbox_root: Path,
    use_gitignore: bool = True,
    gitignore_paths: Sequence[str] | None = None,
    ignore: Sequence[str] | None = None,
    include: Sequence[str] | None = None,
) -> Callable[[Path, bool], bool]:
    """Build a layered matcher: include > ignore > gitignore_paths > policy_root .gitignore."""
    sb = sandbox_root.expanduser().resolve()
    external_specs: list[pathspec.GitIgnoreSpec] = []
    for gp in gitignore_paths or ():
        resolved_gp = resolve_sandbox_path(gp, sb)
        spec = _load_gitignore_lines(resolved_gp)
        if spec is not None:
            external_specs.append(spec)

    include_patterns = list(include or ())
    ignore_patterns = list(ignore or ())

    def _matches_any(patterns: Sequence[str], rel_posix: str, name: str) -> bool:
        return any(
            fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(name, pat)
            for pat in patterns
        )

    def _is_ignored(target_path: Path, is_dir: bool = False) -> bool:
        resolved = target_path.resolve()
        if not _is_within_root(resolved, sb):
            return True
        rel_posix = resolved.relative_to(sb).as_posix()
        name = resolved.name

        rel_parts = resolved.relative_to(sb).parts
        if ".git" in rel_parts:
            return True

        # 4. Inline include (highest priority — overrides all ignore layers)
        if include_patterns and _matches_any(include_patterns, rel_posix, name):
            return False

        # 3. Inline ignore
        if ignore_patterns and _matches_any(ignore_patterns, rel_posix, name):
            return True

        # 2. External gitignore_paths
        rel_match = f"{rel_posix}/" if is_dir else rel_posix
        for spec in external_specs:
            if spec.match_file(rel_match):
                return True

        # 1. Upward policy_root .gitignore rules (keep last matching decision for nested negations;
        # an excluded ancestor directory cannot be re-included by a child .gitignore)
        if use_gitignore:
            if not is_dir:
                anc = resolved.parent
                while anc != sb and _is_within_root(anc, sb):
                    if (anc / ".git").exists():
                        break
                    if _is_ignored(anc, is_dir=True):
                        return True
                    anc = anc.parent
            decision: bool | None = None
            for anchor, spec in collect_policy_gitignores(resolved, sb):
                try:
                    sub_rel = resolved.relative_to(anchor).as_posix()
                except ValueError:
                    continue
                sub_match = f"{sub_rel}/" if is_dir else sub_rel
                res = spec.check_file(sub_match)
                if res.include is not None:
                    decision = bool(res.include)
            if decision is not None:
                return decision

        return False

    return _is_ignored


_PATH_SLICE_RE = re.compile(r"^(?P<path>.+?):(?P<ranges>\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*)$")


def parse_file_path_spec(
    spec: str,
    context_lines: int = 8,
) -> tuple[str, list[tuple[int, int]] | None]:
    """Parse 'path', 'path:line', 'path:start-end', or 'path:10-20,45-60' preserving Windows drive letters."""
    raw = spec.strip()
    m = _PATH_SLICE_RE.match(raw)
    if not m:
        return raw, None
    path_part = m.group("path")
    ranges: list[tuple[int, int]] = []
    for token in m.group("ranges").split(","):
        if "-" in token:
            s_str, e_str = token.split("-", 1)
            start, end = int(s_str), int(e_str)
            if start < 1 or end < start:
                raise ValueError(f"Invalid line range {start}-{end} in path spec {spec!r}; require 1 <= start <= end.")
            ranges.append((start, end))
        else:
            line_no = int(token)
            if line_no < 1:
                raise ValueError(f"Invalid line number {line_no} in path spec {spec!r}; must be >= 1.")
            ranges.append((max(1, line_no - context_lines), line_no + context_lines))
    return path_part, ranges
