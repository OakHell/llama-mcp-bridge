"""S11 two-tier sandbox_root containment and upward policy_root .gitignore engine."""

from __future__ import annotations

import fnmatch
import os
from collections.abc import Callable, Sequence
from pathlib import Path

import pathspec


class SandboxViolationError(ValueError):
    """Raised when a path or symlink resolves outside sandbox_root."""


def _is_within_root(target: Path, root: Path) -> bool:
    """Check containment with Windows drive-letter case normalisation."""
    norm_target = Path(os.path.normcase(str(target)))
    norm_root = Path(os.path.normcase(str(root)))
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


def _load_gitignore_lines(gitignore_file: Path) -> pathspec.GitIgnoreSpec | None:
    try:
        if gitignore_file.is_file():
            lines = gitignore_file.read_text(encoding="utf-8", errors="replace").splitlines()
            return pathspec.GitIgnoreSpec.from_lines(lines)
    except OSError:
        return None
    return None


def collect_policy_gitignores(
    start_path: Path,
    sandbox_root: Path,
) -> list[tuple[Path, pathspec.GitIgnoreSpec]]:
    """Walk upward from start_path stopping at .git or sandbox_root, returning top-down specs."""
    sb = sandbox_root.expanduser().resolve()
    cur = (start_path if start_path.is_dir() else start_path.parent).resolve()
    if not _is_within_root(cur, sb):
        return []

    ancestors: list[Path] = []
    while True:
        ancestors.append(cur)
        if _is_within_root(cur, sb) and (cur / ".git").exists():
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

        # 1. Upward policy_root .gitignore rules
        if use_gitignore:
            for anchor, spec in collect_policy_gitignores(resolved, sb):
                try:
                    sub_rel = resolved.relative_to(anchor).as_posix()
                except ValueError:
                    continue
                sub_match = f"{sub_rel}/" if is_dir else sub_rel
                if spec.match_file(sub_match):
                    return True

        return False

    return _is_ignored
