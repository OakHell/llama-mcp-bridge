"""File discovery, .gitignore pruning, and context-budget prompt assembly."""

from __future__ import annotations

import base64
import glob as glob_mod
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Literal

import pathspec

__all__ = [
    "DEFAULT_IGNORES",
    "SectionChunk",
    "_build_prompt_with_files",
    "_discover_ancestor_gitignores",
    "_expand_target_files",
    "_is_gitignored",
    "_load_gitignore_spec",
    "_matches_any_pattern",
    "_standalone_rel_path",
    "_walk_dir_pruned",
    "build_file_slices_context",
    "chunk_files_for_budget",
    "detect_renderers",
    "detect_search_backend",
    "expand_adaptive_window",
    "fuse_rrf_rankings",
    "merge_line_ranges",
    "parse_file_slice_spec",
    "rank_sections_bm25",
    "rank_sections_hybrid",
    "render_ephemeral_images",
    "resolve_safe_output_path",
    "search_keyword_slices",
    "split_structural_sections",
]

DEFAULT_IGNORES: frozenset[str] = frozenset({
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
    ".next",
    "*.lock",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "uv.lock",
    "Cargo.lock",
    "poetry.lock",
    "composer.lock",
})


def _load_gitignore_spec(gitignore_file: Path) -> pathspec.GitIgnoreSpec | None:
    try:
        if gitignore_file.is_file():
            lines = gitignore_file.read_text(encoding="utf-8", errors="replace").splitlines()
            return pathspec.GitIgnoreSpec.from_lines(lines)
    except (OSError, ValueError):
        return None
    return None


def _discover_ancestor_gitignores(
    start_path: Path,
    sandbox_root: Path | None = None,
) -> list[tuple[Path, pathspec.GitIgnoreSpec]]:
    """Walks upward from start_path to .git or sandbox_root collecting (base_dir, spec) pairs."""
    if sandbox_root is not None:
        from llama_mcp_bridge.sandbox import collect_policy_gitignores

        return collect_policy_gitignores(start_path, sandbox_root)
    cur = start_path if start_path.is_dir() else start_path.parent
    cur = cur.resolve()
    ancestors: list[Path] = []
    while True:
        ancestors.append(cur)
        if (cur / ".git").exists() or cur.parent == cur:
            break
        cur = cur.parent

    specs: list[tuple[Path, pathspec.GitIgnoreSpec]] = []
    for folder in reversed(ancestors):
        spec = _load_gitignore_spec(folder / ".gitignore")
        if spec is not None:
            specs.append((folder, spec))
    return specs


def _is_gitignored(
    target_path: Path,
    rel_path: str,
    is_dir: bool,
    scoped_specs: list[tuple[Path, pathspec.GitIgnoreSpec]],
    global_specs: list[pathspec.GitIgnoreSpec],
) -> bool:
    """Evaluates scoped (anchor-relative) and global gitignore specs, honouring !negations."""
    resolved = target_path.resolve()
    ignored = False

    for base_dir, spec in scoped_specs:
        try:
            rel = resolved.relative_to(base_dir).as_posix()
        except ValueError:
            continue
        if not rel or rel == ".":
            continue
        check_path = f"{rel}/" if is_dir else rel
        result = spec.check_file(check_path)
        if result.include is not None:
            ignored = result.include

    rel_posix = Path(rel_path).as_posix()
    check_rel = f"{rel_posix}/" if is_dir else rel_posix
    for gspec in global_specs:
        result = gspec.check_file(check_rel)
        if result.include is not None:
            ignored = result.include

    return ignored


def _matches_any_pattern(rel_path: str, patterns: set[str]) -> bool:
    """Checks if a relative file path, filename, or any relative path segment matches a pattern set."""
    rel_posix = rel_path.replace("\\", "/")
    rel_obj = Path(rel_posix)
    name = rel_obj.name
    parts = rel_obj.parts
    for pat in patterns:
        if fnmatch(name, pat) or fnmatch(rel_posix, pat):
            return True
        if any(fnmatch(part, pat) for part in parts):
            return True
    return False


_MAX_SCAN_FILES = 2000
_MAX_SCAN_FILE_BYTES = 1_048_576
_BINARY_SKIP_EXTENSIONS = frozenset(
    {
        ".gguf", ".bin", ".safetensors", ".pt", ".pth", ".onnx", ".ggml",
        ".so", ".dll", ".dylib", ".o", ".a", ".exe", ".zip", ".tar",
        ".gz", ".xz", ".7z", ".pdf", ".png", ".jpg", ".jpeg", ".webp",
        ".mp3", ".wav", ".flac",
    }
)


def _is_binary_or_oversized(fpath: Path, max_file_bytes: int) -> bool:
    if fpath.suffix.lower() in _BINARY_SKIP_EXTENSIONS:
        return True
    try:
        if max_file_bytes > 0 and fpath.stat().st_size > max_file_bytes:
            return True
        with fpath.open("rb") as fh:
            if b"\x00" in fh.read(4096):
                return True
    except OSError:
        return True
    return False


def _walk_dir_pruned(
    root_dir: Path,
    effective_ignores: set[str],
    include_set: set[str],
    use_gitignore: bool,
    global_specs: list[pathspec.GitIgnoreSpec],
    seen: set[Path],
    candidates: list[tuple[Path, str, bool]],
    max_file_bytes: int = _MAX_SCAN_FILE_BYTES,
) -> None:
    """Walks root_dir without following symlinks, pruning DEFAULT_IGNORES and nested .gitignore rules."""
    base_specs = _discover_ancestor_gitignores(root_dir) if use_gitignore else []
    dir_specs_map: dict[Path, list[tuple[Path, pathspec.GitIgnoreSpec]]] = {
        root_dir.resolve(): base_specs
    }

    for dirpath, dirnames, filenames in os.walk(root_dir, topdown=True, followlinks=False):
        cur_dir = Path(dirpath)
        cur_resolved = cur_dir.resolve()
        rel_dir = cur_dir.relative_to(root_dir)

        active_specs = list(dir_specs_map.get(cur_resolved, base_specs))
        if use_gitignore and cur_resolved != root_dir.resolve():
            local_spec = _load_gitignore_spec(cur_dir / ".gitignore")
            if local_spec is not None:
                active_specs.append((cur_resolved, local_spec))

        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            sub_path = cur_dir / d
            sub_rel = (rel_dir / d).as_posix()
            dir_specs_map[sub_path.resolve()] = active_specs

            if not include_set:
                if _matches_any_pattern(sub_rel, effective_ignores):
                    continue
                if (use_gitignore or global_specs) and _is_gitignored(
                    sub_path,
                    rel_path=sub_rel,
                    is_dir=True,
                    scoped_specs=active_specs,
                    global_specs=global_specs,
                ):
                    continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            if len(candidates) >= _MAX_SCAN_FILES:
                return
            fpath = cur_dir / fname
            if not fpath.is_file() or _is_binary_or_oversized(fpath, max_file_bytes):
                continue
            resolved = fpath.resolve()
            if resolved not in seen:
                seen.add(resolved)
                rel_str = fpath.relative_to(root_dir).as_posix()
                git_ignored = (use_gitignore or bool(global_specs)) and _is_gitignored(
                    fpath,
                    rel_path=rel_str,
                    is_dir=False,
                    scoped_specs=active_specs,
                    global_specs=global_specs,
                )
                candidates.append((fpath, rel_str, git_ignored))


def _standalone_rel_path(file_path: Path) -> str:
    """Computes repo-relative (or cwd-relative) path for standalone files so path-anchored gitignore rules match."""
    resolved = file_path.resolve()
    cur = resolved.parent
    while True:
        if (cur / ".git").exists():
            return resolved.relative_to(cur).as_posix()
        if cur.parent == cur:
            break
        cur = cur.parent
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return file_path.name


def _expand_target_files(
    file_paths: list[str],
    ignore: list[str] | None = None,
    include: list[str] | None = None,
    use_gitignore: bool = True,
    gitignore_paths: list[str] | None = None,
    max_file_bytes: int = _MAX_SCAN_FILE_BYTES,
) -> tuple[list[Path], str | None]:
    """Expands files, directories, and globs with include > (gitignore + ignore + defaults) precedence."""
    effective_ignores = set(DEFAULT_IGNORES)
    if ignore:
        effective_ignores.update(ignore)
    include_set = set(include) if include else set()

    global_specs: list[pathspec.GitIgnoreSpec] = []
    if gitignore_paths:
        for gp_raw in gitignore_paths:
            gp = Path(gp_raw).expanduser()
            spec = _load_gitignore_spec(gp)
            if spec is None:
                return [], f"Error: Provided gitignore file not found or unreadable: {gp_raw}"
            global_specs.append(spec)

    candidates: list[tuple[Path, str, bool]] = []
    seen: set[Path] = set()

    for raw in file_paths:
        expanded_str = str(Path(raw).expanduser())
        has_magic = (not Path(expanded_str).exists()) and glob_mod.has_magic(expanded_str)

        if has_magic:
            first_magic = min(
                (i for i, ch in enumerate(expanded_str) if ch in "*?["),
                default=len(expanded_str),
            )
            prefix_dir = Path(os.path.dirname(expanded_str[:first_magic]) or ".") if first_magic > 0 else Path(".")
            matches = sorted(glob_mod.glob(expanded_str, recursive=True))
            if not matches:
                return [], f"Error: Glob pattern matched no files: {raw}"
            for m in matches:
                mp = Path(m)
                if mp.is_file():
                    resolved = mp.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        try:
                            rel = str(mp.relative_to(prefix_dir))
                        except ValueError:
                            rel = _standalone_rel_path(mp)
                        anc_specs = _discover_ancestor_gitignores(mp) if use_gitignore else []
                        git_ignored = (use_gitignore or bool(global_specs)) and _is_gitignored(
                            mp,
                            rel_path=rel,
                            is_dir=False,
                            scoped_specs=anc_specs,
                            global_specs=global_specs,
                        )
                        candidates.append((mp, rel, git_ignored))
                elif mp.is_dir():
                    _walk_dir_pruned(
                        mp, effective_ignores, include_set, use_gitignore, global_specs, seen, candidates, max_file_bytes=max_file_bytes
                    )
        else:
            p = Path(expanded_str)
            if not p.exists():
                return [], f"Error: Attached path not found: {raw}"
            if p.is_file():
                resolved = p.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    rel = _standalone_rel_path(p)
                    anc_specs = _discover_ancestor_gitignores(p) if use_gitignore else []
                    git_ignored = (use_gitignore or bool(global_specs)) and _is_gitignored(
                        p,
                        rel_path=rel,
                        is_dir=False,
                        scoped_specs=anc_specs,
                        global_specs=global_specs,
                    )
                    candidates.append((p, rel, git_ignored))
            elif p.is_dir():
                _walk_dir_pruned(
                    p, effective_ignores, include_set, use_gitignore, global_specs, seen, candidates, max_file_bytes=max_file_bytes
                )
            else:
                return [], f"Error: Attached path is neither a regular file nor directory: {raw}"

    filtered: list[Path] = []
    for file_path, rel_path, git_ignored in candidates:
        if _matches_any_pattern(rel_path, set(DEFAULT_IGNORES)):
            continue
        if include_set and _matches_any_pattern(rel_path, include_set):
            filtered.append(file_path)
            continue
        if git_ignored or _matches_any_pattern(rel_path, effective_ignores):
            continue
        filtered.append(file_path)

    filtered.sort(key=lambda fp: (fp.stat().st_size, str(fp)))
    return filtered, None


def rank_files_bm25(files: list[Path], prompt: str) -> list[Path]:
    """Rank candidate files by BM25 + path/symbol relevance to prompt, tie-breaking smallest-first."""
    if not files or not prompt.strip():
        return sorted(files, key=lambda fp: (fp.stat().st_size, str(fp)))

    q_terms = [t for t in re.findall(r"[a-zA-Z0-9_]+", prompt.lower()) if len(t) > 1]
    if not q_terms:
        return sorted(files, key=lambda fp: (fp.stat().st_size, str(fp)))

    docs: list[tuple[Path, Counter[str], int]] = []
    df: Counter[str] = Counter()
    total_len = 0
    for fp in files:
        try:
            with fp.open("rb") as fh:
                text = fh.read(65536).decode("utf-8", errors="ignore").lower()
        except OSError:
            text = ""
        tokens = re.findall(r"[a-zA-Z0-9_]+", f"{fp.as_posix().lower()} {text}")
        tf = Counter(tokens)
        docs.append((fp, tf, len(tokens)))
        total_len += len(tokens)
        for qt in set(q_terms):
            if tf[qt] > 0:
                df[qt] += 1

    n_docs = len(docs)
    avg_dl = max(1.0, total_len / n_docs)
    k1, b = 1.5, 0.75
    scored: list[tuple[float, int, str, Path]] = []
    for fp, tf, dl in docs:
        score = 0.0
        for qt in q_terms:
            freq = tf[qt]
            if freq <= 0:
                continue
            idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            score += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * (dl / avg_dl)))
        try:
            sz = fp.stat().st_size
        except OSError:
            sz = 0
        scored.append((-score, sz, str(fp), fp))

    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in scored]


def count_tokens_preflight(
    text: str,
    *,
    server_url: str | None = None,
    api_key: str = "",
) -> int:
    """Count tokens via llama-server POST /tokenize, falling back to len(text) // 4."""
    if server_url:
        req = urllib.request.Request(
            f"{server_url.rstrip('/')}/tokenize",
            data=json.dumps({"content": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if api_key:
            from llama_mcp_bridge.http_resilience import build_auth_headers

            for k, v in build_auth_headers(api_key).items():
                req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                tokens = payload.get("tokens")
                if isinstance(tokens, list):
                    return len(tokens)
        except (OSError, ValueError, urllib.error.URLError, TimeoutError):
            pass
    return max(1, len(text) // 4) if text else 0


def _build_prompt_with_files(
    prompt: str,
    file_paths: list[str] | None = None,
    max_total_chars: int = 100_000,
    ignore: list[str] | None = None,
    include: list[str] | None = None,
    use_gitignore: bool = True,
    gitignore_paths: list[str] | None = None,
    overflow_strategy: Literal["truncate", "chunk", "error"] = "truncate",
    token_budget: int | None = None,
    server_url: str | None = None,
    api_key: str = "",
) -> tuple[str, str | None]:
    """Expands files/dirs/globs, applies .gitignore + include/ignore precedence, and prepends <file> blocks."""
    if not file_paths:
        return prompt, None

    target_files, err = _expand_target_files(
        file_paths,
        ignore=ignore,
        include=include,
        use_gitignore=use_gitignore,
        gitignore_paths=gitignore_paths,
    )
    if err:
        return "", err

    if not target_files:
        return "", "Error: No files remained after applying ignore/include filters."

    target_files = rank_files_bm25(target_files, prompt)

    if overflow_strategy == "error":
        breakdown: list[str] = []
        total_toks = count_tokens_preflight(prompt, server_url=server_url, api_key=api_key)
        for p in target_files:
            try:
                txt = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                txt = ""
            toks = count_tokens_preflight(txt, server_url=server_url, api_key=api_key)
            total_toks += toks
            breakdown.append(f"{p.name}={toks}")
        limit = token_budget if token_budget is not None else max(1, max_total_chars // 4)
        if total_toks > limit:
            return "", (
                f"Error: Context budget exceeded ({total_toks} > {limit} tokens). "
                f"Per-file tokens: {', '.join(breakdown)}"
            )

    sections: list[str] = []
    remaining = max_total_chars

    for p in target_files:
        escaped_path = html.escape(str(p), quote=True)
        if remaining <= 0:
            sections.append(f'<file path="{escaped_path}" status="omitted_budget_exhausted" />')
            continue

        try:
            with p.open("rb") as f:
                raw_bytes = f.read(remaining * 4 + 4)
        except OSError as e:
            return "", f"Error reading attached file {p}: {e}"

        if b"\x00" in raw_bytes[:4096]:
            sections.append(f'<file path="{escaped_path}" status="skipped_binary" />')
            continue

        content = raw_bytes.decode("utf-8", errors="replace")
        if len(content) > remaining:
            content = (
                content[:remaining]
                + f"\n... [TRUNCATED after {remaining} chars to fit context budget]"
            )
            remaining = 0
        else:
            remaining -= len(content)

        safe_content = re.sub(r"</file\s*>", "&lt;/file&gt;", content, flags=re.IGNORECASE)
        sections.append(f'<file path="{escaped_path}">\n{safe_content}\n</file>')

    attached_block = "\n\n".join(sections)
    combined = f"Attached Files:\n\n{attached_block}\n\nTask:\n{prompt}"
    return combined, None


def chunk_files_for_budget(
    prompt: str,
    file_paths: list[str] | None = None,
    *,
    max_total_chars: int = 100_000,
    ignore: list[str] | None = None,
    include: list[str] | None = None,
    use_gitignore: bool = True,
    gitignore_paths: list[str] | None = None,
    token_budget: int | None = None,
    server_url: str | None = None,
    api_key: str = "",
    sandbox_root: Path | None = None,
) -> tuple[list[str], str | None]:
    """Split attached files into prompt chunks that each fit within token_budget."""
    if not file_paths:
        return [prompt], None

    eff_paths = list(file_paths)
    if sandbox_root is not None:
        sb = sandbox_root.expanduser().resolve()
        eff_paths = [
            str(sb / fp) if not Path(fp).expanduser().is_absolute() else fp
            for fp in eff_paths
        ]

    target_files, err = _expand_target_files(
        eff_paths,
        ignore=ignore,
        include=include,
        use_gitignore=use_gitignore,
        gitignore_paths=gitignore_paths,
    )
    if err:
        return [], err
    if sandbox_root is not None:
        from llama_mcp_bridge.sandbox import SandboxViolationError, resolve_sandbox_path

        sb = sandbox_root.expanduser().resolve()
        validated: list[Path] = []
        for tf in target_files:
            try:
                validated.append(resolve_sandbox_path(str(tf), sb))
            except SandboxViolationError as exc:
                return [], f"Error: {exc}"
        target_files = validated
    if not target_files:
        return [], "Error: No files remained after applying ignore/include filters."

    target_files = rank_files_bm25(target_files, prompt)
    limit = token_budget if token_budget is not None else max(1, max_total_chars // 4)
    prompt_toks = count_tokens_preflight(prompt, server_url=server_url, api_key=api_key)
    avail_toks = max(64, limit - prompt_toks - 64)

    chunks: list[list[str]] = []
    current_sections: list[str] = []
    current_toks = 0

    for p in target_files:
        escaped_path = html.escape(str(p), quote=True)
        try:
            with p.open("rb") as f:
                raw_bytes = f.read(max_total_chars * 4 + 4)
        except OSError as e:
            return [], f"Error reading attached file {p}: {e}"

        if b"\x00" in raw_bytes[:4096]:
            continue

        content = raw_bytes.decode("utf-8", errors="replace")
        safe_content = re.sub(r"</file\s*>", "&lt;/file&gt;", content, flags=re.IGNORECASE)
        section = f'<file path="{escaped_path}">\n{safe_content}\n</file>'
        sec_toks = count_tokens_preflight(section, server_url=server_url, api_key=api_key)

        if current_sections and current_toks + sec_toks > avail_toks:
            chunks.append(current_sections)
            current_sections = []
            current_toks = 0

        current_sections.append(section)
        current_toks += sec_toks

    if current_sections:
        chunks.append(current_sections)

    if not chunks:
        return [prompt], None

    prompts = [
        f"Attached Files (Chunk {idx}/{len(chunks)}):\n\n" + "\n\n".join(secs) + f"\n\nTask:\n{prompt}"
        for idx, secs in enumerate(chunks, start=1)
    ]
    return prompts, None


MAX_AUDIO_BYTES = 25 * 1024 * 1024
_SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".wave", ".mp3", ".flac", ".ogg", ".m4a", ".webm"}


def encode_audio_parts(
    audio_path: str | None = None,
    audio_paths: list[str] | None = None,
    *,
    max_bytes: int = MAX_AUDIO_BYTES,
) -> list[dict[str, object]]:
    """Validate and base64-encode local audio files as OpenAI input_audio content parts."""
    raw_list: list[str] = []
    if audio_path:
        raw_list.append(audio_path)
    if audio_paths:
        raw_list.extend(audio_paths)

    seen: set[Path] = set()
    parts: list[dict[str, object]] = []
    for raw in raw_list:
        p = Path(raw).expanduser()
        if not p.exists():
            raise ValueError(f"Audio file not found: {raw}")
        if not p.is_file():
            raise ValueError(f"Audio path is not a regular file: {raw}")
        resolved = p.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)

        ext = p.suffix.lower()
        if ext not in _SUPPORTED_AUDIO_EXTENSIONS:
            supported = ", ".join(sorted(_SUPPORTED_AUDIO_EXTENSIONS))
            raise ValueError(f"Unsupported audio extension {ext!r} for {raw}; supported: {supported}")

        size = p.stat().st_size
        if size > max_bytes:
            raise ValueError(
                f"Audio file {raw} ({size} bytes) exceeds maximum allowed size ({max_bytes} bytes)"
            )

        fmt = "wav" if ext == ".wave" else ext.lstrip(".")
        encoded = base64.b64encode(p.read_bytes()).decode("utf-8")
        parts.append({"type": "input_audio", "input_audio": {"data": encoded, "format": fmt}})
    return parts


def resolve_safe_output_path(
    output_path: str,
    workspace_root: Path,
    allowed_dirs: Sequence[Path] | None = None,
) -> Path:
    """Resolve output_path within workspace_root (or allowed_dirs), rejecting traversal and symlink escapes."""
    raw = output_path.strip()
    if not raw:
        raise ValueError("output_path must not be empty.")

    if not allowed_dirs:
        from llama_mcp_bridge.sandbox import SandboxViolationError, resolve_sandbox_path

        try:
            resolved = resolve_sandbox_path(raw, workspace_root, allow_nonexistent=True)
        except SandboxViolationError as exc:
            raise ValueError(str(exc)) from exc
        if resolved.is_dir():
            raise ValueError(f"output_path must be a file, not a directory: {output_path}")
        return resolved

    roots = [workspace_root.expanduser().resolve()]
    if allowed_dirs:
        roots.extend(d.expanduser().resolve() for d in allowed_dirs)

    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = workspace_root.expanduser() / candidate

    if candidate.is_dir():
        raise ValueError(f"output_path must be a file, not a directory: {output_path}")

    if candidate.is_symlink():
        resolved_target = candidate.resolve()
        if not any(resolved_target.is_relative_to(root) for root in roots):
            raise ValueError(f"output_path symlink escapes allowed workspace: {output_path}")

    resolved_parent = candidate.parent.resolve()
    if not any(resolved_parent.is_relative_to(root) for root in roots):
        raise ValueError(f"output_path escapes allowed workspace: {output_path}")

    resolved_candidate = resolved_parent / candidate.name
    if not any(resolved_candidate.is_relative_to(root) for root in roots):
        raise ValueError(f"output_path escapes allowed workspace: {output_path}")
    return resolved_candidate


_SUPPORTED_RENDER_EXTENSIONS = {".pdf", ".svg"}
_PDF_RENDERER_CHAIN = ("pdftoppm", "mutool", "gs", "gswin64c", "magick")
_SVG_RENDERER_CHAIN = ("rsvg-convert", "inkscape", "resvg", "magick")


def _safe_which(tool: str) -> str | None:
    try:
        return shutil.which(tool)
    except (AttributeError, OSError):
        return None


def detect_renderers() -> dict[str, str]:
    """Probe cross-OS PDF and SVG renderer binaries on PATH."""
    pdf = next((tool for tool in _PDF_RENDERER_CHAIN if _safe_which(tool)), "none")
    svg = next((tool for tool in _SVG_RENDERER_CHAIN if _safe_which(tool)), "none")
    return {"pdf_renderer": pdf, "svg_renderer": svg}


@contextmanager
def render_ephemeral_images(
    render_paths: Sequence[str],
    *,
    max_pages: int = 5,
    max_bytes: int = MAX_AUDIO_BYTES,
) -> Iterator[list[Path]]:
    """Render .pdf and .svg files into ephemeral PNGs inside a TemporaryDirectory."""
    validated: list[Path] = []
    for raw in render_paths:
        p = Path(raw).expanduser()
        if not p.exists():
            raise ValueError(f"Render file not found: {raw}")
        if not p.is_file():
            raise ValueError(f"Render path is not a regular file: {raw}")
        ext = p.suffix.lower()
        if ext in {".mmd", ".mermaid"}:
            raise ValueError(
                f"Mermaid file {raw} is plain text and should be passed via target_files rather than render_paths."
            )
        if ext not in _SUPPORTED_RENDER_EXTENSIONS:
            supported = ", ".join(sorted(_SUPPORTED_RENDER_EXTENSIONS))
            raise ValueError(f"Unsupported render extension {ext!r} for {raw}; supported: {supported}")
        size = p.stat().st_size
        if size > max_bytes:
            raise ValueError(f"Render file {raw} ({size} bytes) exceeds maximum allowed size ({max_bytes} bytes)")
        validated.append(p)

    renderers = detect_renderers()
    with tempfile.TemporaryDirectory(prefix="llama-mcp-render-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        out_pngs: list[Path] = []
        for idx, src in enumerate(validated):
            ext = src.suffix.lower()
            if ext == ".pdf":
                tool = renderers["pdf_renderer"]
                exe = shutil.which(tool) if tool != "none" else None
                if not exe:
                    raise RuntimeError(
                        f"Missing system PDF renderer on PATH (checked: {', '.join(_PDF_RENDERER_CHAIN)})."
                    )
                prefix = tmp_root / f"page_{idx}"
                if tool == "pdftoppm":
                    subprocess.run(
                        [exe, "-png", "-r", "150", "-f", "1", "-l", str(max_pages), str(src), str(prefix)],
                        check=True,
                        capture_output=True,
                    )
                elif tool == "mutool":
                    subprocess.run(
                        [exe, "draw", "-r", "150", "-o", str(tmp_root / f"page_{idx}-%d.png"), str(src), f"1-{max_pages}"],
                        check=True,
                        capture_output=True,
                    )
                elif tool in {"gs", "gswin64c"}:
                    subprocess.run(
                        [
                            exe,
                            "-dNOPAUSE",
                            "-dBATCH",
                            "-sDEVICE=png16m",
                            "-r150",
                            "-dFirstPage=1",
                            f"-dLastPage={max_pages}",
                            f"-sOutputFile={tmp_root / f'page_{idx}-%d.png'}",
                            str(src),
                        ],
                        check=True,
                        capture_output=True,
                    )
                else:
                    subprocess.run(
                        [exe, "-density", "150", f"{src}[0-{max_pages - 1}]", str(tmp_root / f"page_{idx}-%d.png")],
                        check=True,
                        capture_output=True,
                    )
                out_pngs.extend(sorted(tmp_root.glob(f"page_{idx}*.png")))
            else:
                tool = renderers["svg_renderer"]
                exe = shutil.which(tool) if tool != "none" else None
                if not exe:
                    raise RuntimeError(
                        f"Missing system SVG renderer on PATH (checked: {', '.join(_SVG_RENDERER_CHAIN)})."
                    )
                out_png = tmp_root / f"svg_{idx}.png"
                if tool == "rsvg-convert":
                    subprocess.run([exe, "-f", "png", "-o", str(out_png), str(src)], check=True, capture_output=True)
                elif tool == "inkscape":
                    subprocess.run(
                        [exe, str(src), "--export-type=png", f"--export-filename={out_png}"],
                        check=True,
                        capture_output=True,
                    )
                else:
                    subprocess.run([exe, str(src), str(out_png)], check=True, capture_output=True)
                if out_png.is_file():
                    out_pngs.append(out_png)
        yield out_pngs


_SLICE_SUFFIX_RE = re.compile(r"^(?P<path>.+):(?P<start>\d+)(?:-(?P<end>\d+))?$")


_IMPLICIT_QUERY_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "check",
        "code", "concise", "could", "describe", "do", "does", "explain", "file",
        "files", "find", "for", "from", "give", "how", "i", "in", "into", "is",
        "it", "its", "list", "look", "make", "me", "my", "of", "on", "or",
        "please", "review", "show", "summarize", "summarise", "tell", "that",
        "the", "their", "them", "these", "this", "to", "use", "using", "what",
        "when", "where", "which", "who", "why", "will", "with", "would", "write",
    }
)


def extract_implicit_search_query(prompt: str) -> str:
    """Extract high-signal code identifiers and domain terms from prompt when search_query is omitted."""
    if not prompt or not prompt.strip():
        return ""
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        cleaned = tok.strip("`.,:;!?()[]{}\"'")
        low = cleaned.lower()
        if len(cleaned) < 2 or low in _IMPLICIT_QUERY_STOPWORDS or low in seen:
            return
        seen.add(low)
        tokens.append(cleaned)

    # 1. Backticked symbols
    for m in re.finditer(r"`([^`]+)`", prompt):
        for part in re.split(r"\s+", m.group(1)):
            _add(part)

    # 2. Code identifiers (snake_case, camelCase/PascalCase, dotted/file stems)
    _ident_re = re.compile(r"\b[A-Za-z_][A-Za-z0-9_.]*\b")
    _camel_re = re.compile(r"[a-z][A-Z]")
    for m in _ident_re.finditer(prompt):
        tok = m.group(0)
        if "_" in tok or "." in tok or _camel_re.search(tok):
            _add(tok)

    # 3. Remaining non-stopword domain terms
    for m in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_-]{2,}\b", prompt):
        _add(m.group(0))

    return " ".join(tokens[:12])


def parse_file_slice_spec(spec: str, context_lines: int = 8) -> tuple[str, int, int]:
    """Parse 'path:line' or 'path:start-end' (handling Windows drive letters) into (path, start, end)."""
    m = _SLICE_SUFFIX_RE.match(spec.strip())
    if not m:
        raise ValueError(f"Invalid file slice spec {spec!r}; expected 'path:line' or 'path:start-end'.")
    file_path = m.group("path")
    start = int(m.group("start"))
    end_raw = m.group("end")
    if end_raw is None:
        if start < 1:
            raise ValueError(f"Invalid line number {start} in slice spec {spec!r}; must be >= 1.")
        return file_path, max(1, start - context_lines), start + context_lines
    end = int(end_raw)
    if start < 1 or end < start:
        raise ValueError(f"Invalid line range {start}-{end} in slice spec {spec!r}; require 1 <= start <= end.")
    return file_path, start, end


def merge_line_ranges(
    ranges: Sequence[tuple[int, int]],
    gap_tolerance: int = 2,
) -> list[tuple[int, int]]:
    """Sort and merge overlapping or nearly-adjacent (<= gap_tolerance) 1-based inclusive line ranges."""
    if not ranges:
        return []
    ordered = sorted(ranges, key=lambda r: (r[0], r[1]))
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        cur_start, cur_end = merged[-1]
        if start <= cur_end + 1 + gap_tolerance:
            merged[-1] = (cur_start, max(cur_end, end))
        else:
            merged.append((start, end))
    return merged


def build_file_slices_context(
    file_slices: Sequence[str],
    max_total_chars: int = 100_000,
    context_lines: int = 8,
    sandbox_root: Path | None = None,
) -> tuple[str, list[str]]:
    """Group, clamp, merge, and format line-numbered <file_slice> blocks within max_total_chars."""
    grouped: dict[Path, list[tuple[int, int]]] = {}
    display_paths: dict[Path, str] = {}
    for raw_spec in file_slices:
        raw_path, start, end = parse_file_slice_spec(raw_spec, context_lines=context_lines)
        if sandbox_root is not None:
            from llama_mcp_bridge.sandbox import SandboxViolationError, resolve_sandbox_path

            try:
                resolved = resolve_sandbox_path(raw_path, sandbox_root)
            except SandboxViolationError as exc:
                raise ValueError(str(exc)) from exc
            if not resolved.is_file():
                raise ValueError(f"Slice target file not found: {raw_path}")
        else:
            p = Path(raw_path).expanduser()
            if not p.is_file():
                raise ValueError(f"Slice target file not found: {raw_path}")
            resolved = p.resolve()
        grouped.setdefault(resolved, []).append((start, end))
        display_paths.setdefault(resolved, raw_path)

    blocks: list[str] = []
    accessed: list[str] = []
    total_chars = 0
    for resolved, raw_ranges in grouped.items():
        lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
        line_count = len(lines)
        if line_count == 0:
            continue
        clamped = [(max(1, s), min(line_count, e)) for s, e in raw_ranges if s <= line_count]
        if not clamped:
            continue
        merged = merge_line_ranges(clamped)
        disp = html.escape(display_paths[resolved], quote=True)
        accessed.append(str(resolved))
        for s, e in merged:
            numbered = "\n".join(f"{ln:4d} | {lines[ln - 1]}" for ln in range(s, e + 1))
            numbered = numbered.replace("</file_slice>", "&lt;/file_slice&gt;")
            block = f'<file_slice path="{disp}" lines="{s}-{e}">\n{numbered}\n</file_slice>'
            if total_chars + len(block) > max_total_chars:
                if blocks:
                    break
                if max_total_chars > 0:
                    block = block[:max_total_chars]
            blocks.append(block)
            total_chars += len(block) + 2
    return "\n\n".join(blocks), accessed


def detect_search_backend() -> str:
    """Probe cross-OS keyword search backends: rg -> (findstr on win32) -> grep -> python."""
    if _safe_which("rg"):
        return "rg"
    if sys.platform == "win32":
        if _safe_which("findstr"):
            return "findstr"
        if _safe_which("grep"):
            return "grep"
        return "python"
    if _safe_which("grep"):
        return "grep"
    return "python"


_PY_DEF_RE = re.compile(r"^(\s*)(?:async\s+def|def|class)\s+")


def expand_adaptive_window(
    lines: Sequence[str],
    target_line: int,
    min_context: int = 8,
    max_window: int = 60,
) -> tuple[int, int]:
    """Expand a 1-based target_line outward to structural boundaries, clamped to max_window."""
    total = len(lines)
    if total == 0:
        return (1, 1)
    t = max(1, min(target_line, total))
    half = max(1, max_window // 2)

    # 1. Markdown heading section
    if lines[t - 1].lstrip().startswith("#"):
        start = t
        end = t
        while end < total and not lines[end].lstrip().startswith("#") and (end - start + 1) < max_window:
            end += 1
        return (start, min(total, max(end, min(total, t + min_context))))

    # 2. Python def/class + @decorators
    py_start: int | None = None
    for idx in range(t, max(0, t - half), -1):
        m = _PY_DEF_RE.match(lines[idx - 1])
        if m:
            py_start = idx
            indent = len(m.group(1))
            while py_start > 1 and lines[py_start - 2].lstrip().startswith("@"):
                py_start -= 1
            py_end = t
            while py_end < total and (py_end - py_start + 1) < max_window:
                nxt = lines[py_end]
                if nxt.strip() and (len(nxt) - len(nxt.lstrip())) <= indent and not nxt.lstrip().startswith("#"):
                    break
                py_end += 1
            return (py_start, min(total, max(py_end, min(total, t + min_context))))

    # 3. Brace-delimited block
    if "{" in lines[t - 1] or "}" in lines[t - 1]:
        b_start = max(1, t - min_context)
        b_end = min(total, t + min_context)
        for idx in range(t, max(0, t - half), -1):
            if "{" in lines[idx - 1]:
                b_start = idx
                break
        depth = 0
        for idx in range(b_start, min(total, b_start + max_window) + 1):
            depth += lines[idx - 1].count("{") - lines[idx - 1].count("}")
            b_end = idx
            if depth <= 0 and idx >= t:
                break
        return (b_start, min(total, max(b_end, min(total, t + min_context))))

    # 4. Fallback min_context window
    start = max(1, t - min_context)
    end = min(total, t + min_context)
    if end - start + 1 > max_window:
        end = start + max_window - 1
    return (start, end)


def _parse_line_hits(stdout: str) -> list[tuple[Path, int]]:
    hits: list[tuple[Path, int]] = []
    for raw in stdout.splitlines():
        m = re.match(r"^(?P<path>.+?):(?P<line>\d+):", raw)
        if m:
            hits.append((Path(m.group("path")), int(m.group("line"))))
    return hits


def search_keyword_slices(
    pattern: str,
    roots: Sequence[Path],
    *,
    backend: str | None = None,
    regex: bool = False,
    max_matches: int = 25,
    max_window: int = 60,
    max_total_chars: int = 100_000,
    ignore_patterns: Sequence[str] | None = None,
    sandbox_root: Path | None = None,
) -> tuple[str, list[str]]:
    """Search roots for pattern via rg/findstr/grep/python and return <file_slice> blocks."""
    if not pattern.strip():
        return "", []

    eff_sandbox = sandbox_root.expanduser().resolve() if sandbox_root is not None else None
    chosen = backend or detect_search_backend()
    valid_roots = [r.expanduser() for r in roots if r.expanduser().exists()]
    if not valid_roots:
        return "", []

    hits: list[tuple[Path, int]] = []
    if chosen == "rg" and _safe_which("rg"):
        cmd = ["rg", "--line-number", "--no-heading", "--color=never", "--with-filename"]
        if not regex:
            cmd.append("--fixed-strings")
        cmd.extend(["-e", pattern, "--", *[str(r) for r in valid_roots]])
        res = subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")
        hits = _parse_line_hits(res.stdout)
    elif chosen == "findstr" and _safe_which("findstr"):
        cmd = ["findstr", "/S", "/N", "/R" if regex else "/L", f"/C:{pattern}"]
        cmd.extend(str(r / "*") if r.is_dir() else str(r) for r in valid_roots)
        res = subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode in (0, 1):
            hits = _parse_line_hits(res.stdout)
        else:
            chosen = "python"
    elif chosen == "grep" and _safe_which("grep"):
        cmd = ["grep", "-rnHE" if regex else "-rnHF"]
        for d in DEFAULT_IGNORES:
            cmd.extend(["--exclude-dir", d])
        cmd.extend(["-e", pattern, "--", *[str(r) for r in valid_roots]])
        res = subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")
        hits = _parse_line_hits(res.stdout)
    if chosen == "python" or chosen not in ("rg", "findstr", "grep"):
        compiled = re.compile(pattern) if regex else None
        for root in valid_roots:
            candidates = [root] if root.is_file() else sorted(root.rglob("*"))
            for cand in candidates:
                if not cand.is_file():
                    continue
                if any(part in DEFAULT_IGNORES for part in cand.parts):
                    continue
                if eff_sandbox is not None:
                    try:
                        if not cand.resolve().is_relative_to(eff_sandbox):
                            continue
                    except OSError:
                        continue
                try:
                    text = cand.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for idx, line in enumerate(text.splitlines(), start=1):
                    matched = bool(compiled.search(line)) if compiled else (pattern in line)
                    if matched:
                        hits.append((cand, idx))
                        if len(hits) >= max_matches:
                            break
                if len(hits) >= max_matches:
                    break

    if eff_sandbox is not None:
        safe_hits: list[tuple[Path, int]] = []
        for p, ln in hits:
            try:
                if p.expanduser().resolve().is_relative_to(eff_sandbox):
                    safe_hits.append((p, ln))
            except OSError:
                continue
        hits = safe_hits

    if ignore_patterns:
        hits = [
            (p, ln)
            for p, ln in hits
            if not any(fnmatch(p.as_posix(), pat) or fnmatch(p.name, pat) for pat in ignore_patterns)
        ]

    hits = hits[:max_matches]
    grouped: dict[Path, list[tuple[int, int]]] = {}
    file_lines_cache: dict[Path, list[str]] = {}
    for p, ln in hits:
        if not p.is_file():
            continue
        resolved = p.resolve()
        if resolved not in file_lines_cache:
            try:
                file_lines_cache[resolved] = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
        lines = file_lines_cache[resolved]
        win = expand_adaptive_window(lines, ln, max_window=max_window)
        grouped.setdefault(resolved, []).append(win)

    blocks: list[str] = []
    accessed: list[str] = []
    total_chars = 0
    for resolved, raw_ranges in grouped.items():
        lines = file_lines_cache[resolved]
        merged = merge_line_ranges(raw_ranges)
        disp = html.escape(str(resolved), quote=True)
        accessed.append(str(resolved))
        for s, e in merged:
            numbered = "\n".join(f"{ln:4d} | {lines[ln - 1]}" for ln in range(s, min(e, len(lines)) + 1))
            numbered = numbered.replace("</file_slice>", "&lt;/file_slice&gt;")
            block = f'<file_slice path="{disp}" lines="{s}-{e}">\n{numbered}\n</file_slice>'
            if total_chars + len(block) > max_total_chars:
                if blocks:
                    break
                if max_total_chars > 0:
                    block = block[:max_total_chars]
            blocks.append(block)
            total_chars += len(block) + 2
    return "\n\n".join(blocks), accessed


@dataclass(frozen=True)
class SectionChunk:
    """A structural section of a source or documentation file."""

    rel_path: str
    start_line: int
    end_line: int
    text: str


_STRUCTURAL_HEADER_RE = re.compile(r"^(?:(?:async\s+def|def|class)\s+|#{1,6}\s+)")


def split_structural_sections(
    rel_path: str,
    text: str,
    max_section_lines: int = 80,
) -> list[SectionChunk]:
    """Split text into structural SectionChunk blocks (top-level headers or max_section_lines windows)."""
    lines = text.splitlines()
    if not lines:
        return []

    boundaries: list[int] = [1]
    for idx, line in enumerate(lines, start=1):
        if idx == 1:
            continue
        if _STRUCTURAL_HEADER_RE.match(line) or (idx - boundaries[-1]) >= max_section_lines:
            boundaries.append(idx)

    chunks: list[SectionChunk] = []
    for i, start in enumerate(boundaries):
        end = (boundaries[i + 1] - 1) if (i + 1) < len(boundaries) else len(lines)
        chunks.append(
            SectionChunk(
                rel_path=rel_path,
                start_line=start,
                end_line=end,
                text="\n".join(lines[start - 1 : end]),
            )
        )
    return chunks


def _tokenise_identifiers(text: str) -> list[str]:
    """Tokenise text into lowercase words, splitting snake_case and camelCase identifiers."""
    raw_tokens = re.findall(r"[A-Za-z0-9_]+", text)
    out: list[str] = []
    for tok in raw_tokens:
        for part in tok.split("_"):
            if not part:
                continue
            camel_parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", part).split()
            for cp in camel_parts:
                low = cp.lower()
                if low:
                    out.append(low)
    return out


def rank_sections_bm25(
    query: str,
    sections: Sequence[SectionChunk],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[SectionChunk]:
    """Rank SectionChunk items using pure-Python Okapi BM25 with identifier-aware tokenisation."""
    if not sections:
        return []
    q_tokens = _tokenise_identifiers(query)
    if not q_tokens:
        return list(sections)

    doc_tokens = [_tokenise_identifiers(s.text) for s in sections]
    n_docs = len(doc_tokens)
    avgdl = sum(len(d) for d in doc_tokens) / max(1, n_docs)

    df: Counter[str] = Counter()
    for d in doc_tokens:
        for term in set(d):
            df[term] += 1

    scored: list[tuple[float, int, SectionChunk]] = []
    for idx, (sec, d) in enumerate(zip(sections, doc_tokens, strict=True)):
        tf = Counter(d)
        dl = len(d)
        score = 0.0
        for term in q_tokens:
            if term not in tf:
                continue
            n_q = df[term]
            idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            freq = tf[term]
            denom = freq + k1 * (1.0 - b + b * (dl / max(1e-9, avgdl)))
            score += idf * ((freq * (k1 + 1.0)) / max(1e-9, denom))
        scored.append((score, -idx, sec))

    scored.sort(reverse=True)
    return [item[2] for item in scored]


def fuse_rrf_rankings(
    bm25_ranked: Sequence[SectionChunk],
    semantic_ranked: Sequence[SectionChunk],
    *,
    k: int = 60,
) -> list[SectionChunk]:
    """Fuse two ranked SectionChunk lists via Reciprocal Rank Fusion: 1/(k+r_bm25) + 1/(k+r_sem)."""
    scores: dict[SectionChunk, float] = {}
    for rank, sec in enumerate(bm25_ranked, start=1):
        scores[sec] = scores.get(sec, 0.0) + 1.0 / (k + rank)
    for rank, sec in enumerate(semantic_ranked, start=1):
        scores[sec] = scores.get(sec, 0.0) + 1.0 / (k + rank)
    return sorted(scores.keys(), key=lambda s: scores[s], reverse=True)


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def rank_sections_hybrid(
    query: str,
    sections: Sequence[SectionChunk],
    *,
    embeddings_enabled: bool = False,
    server_url: str = "",
    embeddings_model: str = "",
    pooling: str = "",
    api_key: str = "",
    top_k_candidates: int = 24,
    rrf_k: int = 60,
    used_embeddings_out: list[bool] | None = None,
) -> list[SectionChunk]:
    """Rank sections with BM25, optionally fusing /v1/embeddings cosine ranks via RRF."""
    bm25_ranked = rank_sections_bm25(query, sections)
    if not embeddings_enabled or not server_url or not embeddings_model or not bm25_ranked:
        return bm25_ranked

    candidates = bm25_ranked[:top_k_candidates]
    eff_pooling = pooling.strip().lower()
    m_low = embeddings_model.strip().lower()
    if eff_pooling == "last" or "qwen3" in m_low or m_low == "embed":
        q_text = f"Instruct: Retrieve relevant code or documentation sections for the query\nQuery: {query}"
        doc_texts = [c.text for c in candidates]
    elif eff_pooling == "mean" or "nomic" in m_low or m_low == "embed-lite":
        q_text = f"search_query: {query}"
        doc_texts = [f"search_document: {c.text}" for c in candidates]
    else:
        q_text = query
        doc_texts = [c.text for c in candidates]
    inputs = [q_text, *doc_texts]
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        from llama_mcp_bridge.http_resilience import build_auth_headers

        headers.update(build_auth_headers(api_key))
    payload: dict[str, object] = {"input": inputs}
    if embeddings_model:
        payload["model"] = embeddings_model

    try:
        req = urllib.request.Request(
            f"{server_url.rstrip('/')}/v1/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        data = body.get("data", [])
        if len(data) != len(inputs):
            return bm25_ranked
        q_vec = data[0]["embedding"]
        sem_scored = [
            (_cosine_similarity(q_vec, data[i + 1]["embedding"]), -i, candidates[i])
            for i in range(len(candidates))
        ]
        sem_scored.sort(reverse=True)
        sem_ranked = [item[2] for item in sem_scored]
        if used_embeddings_out is not None:
            used_embeddings_out.append(True)
        return fuse_rrf_rankings(bm25_ranked, sem_ranked, k=rrf_k)
    except (OSError, ValueError, KeyError, IndexError, urllib.error.URLError):
        return bm25_ranked


@dataclass(frozen=True)
class SearchHit:
    """Structured ranked search hit returned by _search_ranked_chunks."""

    path: Path
    rel_path: str
    start_line: int
    end_line: int
    score: float
    text: str
    tokens: int


def _search_ranked_chunks(
    query: str,
    file_paths: Sequence[str],
    *,
    sandbox_root: Path,
    models_ini: Path | str | None = None,
    server_url: str = "",
    api_key: str = "",
    use_embeddings: bool = True,
    embeddings_preset: str | None = None,
    include: Sequence[str] | None = None,
    ignore: Sequence[str] | None = None,
    gitignore_paths: Sequence[str] | None = None,
    use_gitignore: bool = True,
    exclude_ranges: dict[Path, list[tuple[int, int]]] | None = None,
) -> tuple[list[SearchHit], str | None, int]:
    """Shared sandboxed discovery, chunking, exclude_ranges filtering, and hybrid BM25 + RRF ranking."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("query must not be empty.")
    if not file_paths:
        raise ValueError("file_paths must not be empty.")

    from llama_mcp_bridge.presets import resolve_preset_metadata
    from llama_mcp_bridge.sandbox import (
        build_ignore_matcher,
        parse_file_path_spec,
        resolve_sandbox_path,
    )

    sb = sandbox_root.expanduser().resolve()
    matcher = build_ignore_matcher(
        sandbox_root=sb,
        use_gitignore=use_gitignore,
        gitignore_paths=gitignore_paths,
        ignore=ignore,
        include=include,
    )

    file_ranges: dict[Path, list[tuple[int, int]] | None] = {}

    def _add_target(fpath: Path, ranges: list[tuple[int, int]] | None) -> None:
        res = resolve_sandbox_path(fpath, sb)
        if not res.is_file() or matcher(res, False):
            return
        if ranges is None:
            file_ranges[res] = None
        elif res not in file_ranges:
            file_ranges[res] = list(ranges)
        elif file_ranges[res] is not None:
            existing = file_ranges[res]
            assert existing is not None
            existing.extend(ranges)

    for raw_spec in file_paths:
        path_part, ranges = parse_file_path_spec(raw_spec)
        if any(ch in path_part for ch in ("*", "?", "[")):
            expanded, err = _expand_target_files(
                [path_part],
                ignore=list(ignore or ()),
                include=list(include or ()),
                use_gitignore=use_gitignore,
                gitignore_paths=list(gitignore_paths or ()),
            )
            if err:
                raise ValueError(err)
            for ep in expanded:
                _add_target(ep, None)
            continue

        resolved = resolve_sandbox_path(path_part, sb)
        if resolved.is_dir():
            expanded, err = _expand_target_files(
                [str(resolved)],
                ignore=list(ignore or ()),
                include=list(include or ()),
                use_gitignore=use_gitignore,
                gitignore_paths=list(gitignore_paths or ()),
            )
            if err:
                raise ValueError(err)
            for ep in expanded:
                _add_target(ep, None)
        elif resolved.is_file():
            _add_target(resolved, ranges)

    def _is_excluded(fpath: Path, s: int, e: int) -> bool:
        if not exclude_ranges:
            return False
        res = fpath.resolve() if fpath.exists() else fpath
        return any(not (e < rs or s > re_) for rs, re_ in exclude_ranges.get(res, []))

    sections: list[SectionChunk] = []
    for fpath, ranges in file_ranges.items():
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if ranges is not None:
            lines = text.splitlines()
            for s, e in merge_line_ranges(ranges):
                cs = max(1, s)
                ce = min(len(lines), e)
                if cs <= ce and not _is_excluded(fpath, cs, ce):
                    sections.append(
                        SectionChunk(
                            rel_path=str(fpath),
                            start_line=cs,
                            end_line=ce,
                            text="\n".join(lines[cs - 1 : ce]),
                        )
                    )
        else:
            for sec in split_structural_sections(str(fpath), text):
                if not _is_excluded(fpath, sec.start_line, sec.end_line):
                    sections.append(sec)

    resolved_emb: str | None = None
    if use_embeddings:
        if embeddings_preset and embeddings_preset.strip():
            resolved_emb = embeddings_preset.strip()
        else:
            meta = resolve_preset_metadata(models_ini, "*")
            resolved_emb = meta.get("embeddings_preset")

    used_emb_flags: list[bool] = []
    ranked = rank_sections_hybrid(
        clean_query,
        sections,
        embeddings_enabled=bool(use_embeddings and resolved_emb),
        server_url=server_url,
        embeddings_model=resolved_emb or "",
        api_key=api_key,
        used_embeddings_out=used_emb_flags,
    )

    hits = [
        SearchHit(
            path=Path(chunk.rel_path),
            rel_path=chunk.rel_path,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            score=round(1.0 / (60 + idx), 6),
            text=chunk.text,
            tokens=max(1, len(chunk.text) // 4),
        )
        for idx, chunk in enumerate(ranked, start=1)
    ]
    return hits, (resolved_emb if (used_emb_flags and resolved_emb) else None), len(sections)


def run_semantic_search(
    query: str,
    file_paths: Sequence[str],
    *,
    sandbox_root: Path,
    models_ini: Path | str | None = None,
    server_url: str = "",
    api_key: str = "",
    top_k: int = 8,
    use_embeddings: bool = True,
    embeddings_preset: str | None = None,
    include: Sequence[str] | None = None,
    ignore: Sequence[str] | None = None,
    gitignore_paths: Sequence[str] | None = None,
    use_gitignore: bool = True,
    max_chars: int = 12000,
) -> dict[str, object]:
    """Run standalone sandboxed hybrid BM25 + /v1/embeddings search over file_paths."""
    hits, resolved_emb, total_sections = _search_ranked_chunks(
        query,
        file_paths,
        sandbox_root=sandbox_root,
        models_ini=models_ini,
        server_url=server_url,
        api_key=api_key,
        use_embeddings=use_embeddings,
        embeddings_preset=embeddings_preset,
        include=include,
        ignore=ignore,
        gitignore_paths=gitignore_paths,
        use_gitignore=use_gitignore,
    )

    results: list[dict[str, object]] = []
    total_chars = 0
    for idx, hit in enumerate(hits[: max(1, top_k)], start=1):
        snippet = hit.text
        if total_chars + len(snippet) > max_chars:
            remaining = max(0, max_chars - total_chars)
            if remaining == 0:
                break
            snippet = snippet[:remaining]
        total_chars += len(snippet)
        results.append(
            {
                "rank": idx,
                "location": f"{hit.rel_path}:{hit.start_line}-{hit.end_line}",
                "path": hit.rel_path,
                "start_line": hit.start_line,
                "end_line": hit.end_line,
                "score": hit.score,
                "snippet": snippet,
            }
        )

    return {
        "query": query.strip(),
        "embeddings_preset": resolved_emb,
        "mode": "hybrid" if resolved_emb else "bm25",
        "total_sections": total_sections,
        "results": results,
    }
