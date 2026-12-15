"""Curated built-in grepper (ripgrep) and document/image renderer helpers.

Zero-internal-dependency leaf module shared by ``discovery.py``, ``bridge.py``,
and ``custom_tools.py`` (for shadow-blocking built-in tools and renderers).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

SHADOW_BLOCKED_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "get_bridge_status",
        "ask_preset",
        "search_files",
        "warmup_model",
        "unload_model",
    }
)

SHADOW_BLOCKED_BINARIES: frozenset[str] = frozenset(
    {
        "rg",
        "ripgrep",
        "pdftoppm",
        "mutool",
        "gs",
        "gswin64c",
        "gswin32c",
        "magick",
        "convert",
        "rsvg-convert",
        "inkscape",
        "resvg",
    }
)

_MAX_RENDER_PAGES = 20
_MAX_RENDER_DPI = 300
_DEFAULT_RENDER_TIMEOUT_S = 60.0
_DEFAULT_GREP_TIMEOUT_S = 30.0
_DEFAULT_GREP_MAX_BYTES = 512_000


def _which_safe(binary: str) -> str | None:
    try:
        return shutil.which(binary)
    except (AttributeError, OSError):
        return None


def normalise_executable_name(command: str) -> str:
    """Normalise a POSIX or Windows executable path to its lowercase stem without .exe/.cmd/.bat."""
    raw = command.strip()
    if not raw:
        return ""
    base = raw.replace("\\", "/").rsplit("/", 1)[-1].lower()
    for suffix in (".exe", ".cmd", ".bat"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base


def is_shadow_blocked(tool_name: str, command: str = "") -> tuple[bool, str]:
    """Return ``(True, reason)`` if *tool_name* or *command* shadows a built-in curated tool/renderer."""
    norm_name = normalise_executable_name(tool_name)
    if norm_name in SHADOW_BLOCKED_TOOL_NAMES:
        return True, f"Custom tool '{tool_name}' cannot shadow built-in MCP tool '{norm_name}'."
    if norm_name in SHADOW_BLOCKED_BINARIES:
        return True, f"Custom tool '{tool_name}' cannot shadow built-in curated binary '{norm_name}'."
    cmd_base = normalise_executable_name(command) if command.strip() else ""
    if cmd_base in SHADOW_BLOCKED_BINARIES:
        return (
            True,
            f"Custom tool '{tool_name}' cannot wrap built-in curated grepper/renderer '{cmd_base}'.",
        )
    return False, ""


@dataclass(frozen=True)
class GrepResult:
    """Structured result from a bounded ripgrep invocation."""

    ok: bool
    stdout: str
    error: str = ""
    truncated: bool = False


def resolve_rg_binary() -> str | None:
    """Locate the ``rg`` (ripgrep) executable on PATH."""
    return _which_safe("rg")


def _decode_bounded_stdout(raw_stdout: bytes | str | None, max_output_bytes: int) -> tuple[str, bool]:
    """Convert bytes or str stdout to UTF-8 text bounded to *max_output_bytes*."""
    if isinstance(raw_stdout, str):
        raw_bytes = raw_stdout.encode("utf-8", errors="replace")
    else:
        raw_bytes = raw_stdout or b""
    truncated = len(raw_bytes) > max_output_bytes
    if truncated:
        raw_bytes = raw_bytes[:max_output_bytes]
    return raw_bytes.decode("utf-8", errors="replace"), truncated


def _popen_bounded_capture(
    cmd: list[str],
    *,
    timeout_s: float,
    max_output_bytes: int,
) -> tuple[int, bytes, bytes, bool]:
    """Run *cmd* via Popen, capping captured stdout to *max_output_bytes* + 1 and enforcing *timeout_s*."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    deadline = time.monotonic() + max(1.0, float(timeout_s))
    chunks: list[bytes] = []
    total = 0
    truncated = False
    try:
        while total <= max_output_bytes:
            if time.monotonic() > deadline:
                proc.kill()
                proc.wait()
                raise subprocess.TimeoutExpired(cmd, timeout_s)
            chunk = proc.stdout.read(min(65536, max_output_bytes - total + 1))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > max_output_bytes:
            truncated = True
            proc.kill()
            proc.wait()
            rc = 0
            err = b""
        else:
            rem = max(0.1, deadline - time.monotonic())
            err = proc.stderr.read(4096) if proc.stderr is not None else b""
            rc = proc.wait(timeout=rem)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise
    return rc, b"".join(chunks)[:max_output_bytes], err, truncated


def run_rg_search(
    pattern: str,
    roots: Sequence[str | Path],
    *,
    regex: bool = False,
    timeout_s: float = _DEFAULT_GREP_TIMEOUT_S,
    max_output_bytes: int = _DEFAULT_GREP_MAX_BYTES,
    run_fn: object | None = None,
    rg_exe: str | None = None,
    ignore_patterns: Sequence[str] = (),
) -> GrepResult:
    """Run ripgrep with ``-e <pattern> -- <roots>`` option termination and bounded output/timeout."""
    exe = rg_exe or resolve_rg_binary()
    if not exe:
        return GrepResult(ok=False, stdout="", error="ripgrep (rg) binary not found on PATH.")
    cmd = [exe, "--line-number", "--no-heading", "--color=never", "--with-filename"]
    if not regex:
        cmd.append("--fixed-strings")
    for pat in ignore_patterns:
        cmd.extend(["--glob", f"!{pat}"])
    cmd.extend(["-e", pattern, "--", *(str(r) for r in roots)])
    try:
        if callable(run_fn):
            res = run_fn(
                cmd,
                check=False,
                capture_output=True,
                timeout=max(1.0, float(timeout_s)),
            )
            rc = int(getattr(res, "returncode", 0))
            err_raw = getattr(res, "stderr", b"")
            text, truncated = _decode_bounded_stdout(getattr(res, "stdout", b""), max_output_bytes)
        else:
            rc, out_raw, err_raw, truncated = _popen_bounded_capture(
                cmd, timeout_s=timeout_s, max_output_bytes=max_output_bytes
            )
            text = out_raw.decode("utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return GrepResult(ok=False, stdout="", error=f"ripgrep timed out after {timeout_s}s.")
    except OSError as exc:
        return GrepResult(ok=False, stdout="", error=f"ripgrep execution failed: {exc}")

    if rc not in (0, 1):
        err_txt, _ = _decode_bounded_stdout(err_raw, 512)
        return GrepResult(ok=False, stdout="", error=err_txt.strip() or f"ripgrep exited with status {rc}.")
    return GrepResult(ok=True, stdout=text, truncated=truncated)


def parse_grep_line_hits(stdout: str) -> list[tuple[Path, int]]:
    """Parse ``path:line:`` matches from ripgrep, grep, or findstr output."""
    hits: list[tuple[Path, int]] = []
    for raw in stdout.splitlines():
        m = re.match(r"^(?P<path>.+?):(?P<line>\d+):", raw)
        if m:
            hits.append((Path(m.group("path")), int(m.group("line"))))
    return hits


def detect_builtin_search_backend() -> str:
    """Detect the best available built-in keyword search backend on PATH."""
    if _which_safe("rg"):
        return "rg"
    if sys.platform == "win32" and _which_safe("findstr"):
        return "findstr"
    if _which_safe("grep"):
        return "grep"
    return "python"


def _run_bounded_text_cmd(
    cmd: list[str],
    *,
    timeout_s: float = _DEFAULT_GREP_TIMEOUT_S,
    max_output_bytes: int = _DEFAULT_GREP_MAX_BYTES,
    run_fn: object | None = None,
) -> tuple[int, str]:
    """Run a search subprocess with bounded timeout and output bytes."""
    try:
        if callable(run_fn):
            res = run_fn(
                cmd,
                check=False,
                capture_output=True,
                timeout=max(1.0, float(timeout_s)),
            )
            text, _ = _decode_bounded_stdout(getattr(res, "stdout", b""), max_output_bytes)
            return int(getattr(res, "returncode", 1)), text
        rc, out_raw, _, _ = _popen_bounded_capture(
            cmd, timeout_s=timeout_s, max_output_bytes=max_output_bytes
        )
        return rc, out_raw.decode("utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return 2, ""


def _is_ignored_path(path: Path, ignore_patterns: Sequence[str] | None) -> bool:
    if not ignore_patterns:
        return False
    return any(fnmatch(path.as_posix(), pat) or fnmatch(path.name, pat) for pat in ignore_patterns)


def search_builtin_line_hits(
    pattern: str,
    roots: Sequence[Path],
    *,
    backend: str | None = None,
    regex: bool = False,
    max_matches: int = 25,
    default_ignores: Sequence[str] = (),
    ignore_patterns: Sequence[str] | None = None,
    sandbox_root: Path | None = None,
    timeout_s: float = _DEFAULT_GREP_TIMEOUT_S,
    max_output_bytes: int = _DEFAULT_GREP_MAX_BYTES,
    run_fn: object | None = None,
    which_fn: object | None = None,
) -> list[tuple[Path, int]]:
    """Execute built-in keyword search (rg/findstr/grep/python) with option termination and sandbox filtering."""
    if not pattern.strip():
        return []
    which = which_fn if callable(which_fn) else _which_safe
    eff_sandbox = sandbox_root.expanduser().resolve() if sandbox_root is not None else None
    chosen = backend or detect_builtin_search_backend()
    valid_roots = [r.expanduser() for r in roots if r.expanduser().exists()]
    if not valid_roots:
        return []

    hits: list[tuple[Path, int]] = []
    if chosen == "rg" and which("rg"):
        rg_res = run_rg_search(
            pattern,
            valid_roots,
            regex=regex,
            timeout_s=timeout_s,
            max_output_bytes=max_output_bytes,
            run_fn=run_fn,
            rg_exe=str(which("rg")),
            ignore_patterns=(*default_ignores, *(ignore_patterns or ())),
        )
        hits = parse_grep_line_hits(rg_res.stdout) if rg_res.ok else []
    elif chosen == "findstr" and which("findstr"):
        cmd = ["findstr", "/S", "/N", "/R" if regex else "/L", f"/C:{pattern}"]
        cmd.extend(str(r / "*") if r.is_dir() else str(r) for r in valid_roots)
        rc, out_txt = _run_bounded_text_cmd(
            cmd, timeout_s=timeout_s, max_output_bytes=max_output_bytes, run_fn=run_fn
        )
        if rc in (0, 1):
            hits = parse_grep_line_hits(out_txt)
        else:
            chosen = "python"
    elif chosen == "grep" and which("grep"):
        cmd = ["grep", "-rnHE" if regex else "-rnHF"]
        for d in default_ignores:
            cmd.extend(["--exclude-dir", d])
        for pat in ignore_patterns or ():
            cmd.extend(["--exclude", pat])
        cmd.extend(["-e", pattern, "--", *(str(r) for r in valid_roots)])
        _, out_txt = _run_bounded_text_cmd(
            cmd, timeout_s=timeout_s, max_output_bytes=max_output_bytes, run_fn=run_fn
        )
        hits = parse_grep_line_hits(out_txt)

    if chosen == "python" or chosen not in ("rg", "findstr", "grep"):
        compiled = re.compile(pattern) if regex else None
        ignore_set = set(default_ignores)
        deadline = time.monotonic() + max(1.0, float(timeout_s))
        for root in valid_roots:
            candidates = [root] if root.is_file() else sorted(root.rglob("*"))
            for cand in candidates:
                if time.monotonic() > deadline:
                    break
                if not cand.is_file():
                    continue
                if ignore_set and any(part in ignore_set for part in cand.parts):
                    continue
                if _is_ignored_path(cand, ignore_patterns):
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
                    if time.monotonic() > deadline:
                        break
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

    return hits[:max_matches]


def resolve_ghostscript_binary() -> tuple[str, str] | None:
    """Resolve Ghostscript binary across Windows (gswin64c/gswin32c) and POSIX (gs)."""
    candidates = ("gswin64c", "gswin32c", "gs") if sys.platform == "win32" else ("gs", "gswin64c", "gswin32c")
    for name in candidates:
        exe = _which_safe(name)
        if exe:
            return name, exe
    return None


def resolve_imagemagick_binary() -> tuple[str, str] | None:
    """Resolve ImageMagick (preferring ``magick``; guarding against Windows ``System32\\convert.exe``)."""
    magick = _which_safe("magick")
    if magick:
        return "magick", magick
    conv = _which_safe("convert")
    if conv:
        norm = conv.replace("/", "\\").lower()
        if sys.platform == "win32" and ("\\system32\\convert.exe" in norm or "\\syswow64\\convert.exe" in norm):
            return None
        return "convert", conv
    return None


def detect_builtin_renderers() -> dict[str, str]:
    """Probe cross-OS PDF and SVG renderer binaries on PATH."""
    pdf = "none"
    for tool in ("pdftoppm", "mutool"):
        if _which_safe(tool):
            pdf = tool
            break
    if pdf == "none":
        gs = resolve_ghostscript_binary()
        if gs is not None:
            pdf = gs[0]
        else:
            im = resolve_imagemagick_binary()
            if im is not None:
                pdf = im[0]

    svg = "none"
    for tool in ("rsvg-convert", "inkscape", "resvg"):
        if _which_safe(tool):
            svg = tool
            break
    if svg == "none":
        im = resolve_imagemagick_binary()
        if im is not None:
            svg = im[0]
    return {"pdf_renderer": pdf, "svg_renderer": svg}


def _safe_render_src(src: Path) -> str:
    """Resolve *src* to a safe absolute path (preventing leading-dash flag injection and NUL bytes)."""
    raw = str(src)
    if "\x00" in raw:
        raise ValueError("Render source path contains NUL byte.")
    return str(Path(src).expanduser().resolve())


def build_pdf_render_cmd(
    tool: str,
    exe: str,
    src: Path,
    tmp_root: Path,
    idx: int,
    *,
    max_pages: int = 5,
    dpi: int = 150,
) -> list[str]:
    """Build a hardened, bounded PDF-to-PNG renderer command (enforcing ``-dSAFER`` for Ghostscript)."""
    clamped_pages = max(1, min(_MAX_RENDER_PAGES, int(max_pages)))
    clamped_dpi = max(72, min(_MAX_RENDER_DPI, int(dpi)))
    safe_src = _safe_render_src(src)
    prefix = tmp_root / f"page_{idx}"
    if tool == "pdftoppm":
        return [exe, "-png", "-r", str(clamped_dpi), "-f", "1", "-l", str(clamped_pages), "--", safe_src, str(prefix)]
    if tool == "mutool":
        return [
            exe,
            "draw",
            "-r",
            str(clamped_dpi),
            "-o",
            str(tmp_root / f"page_{idx}-%d.png"),
            safe_src,
            f"1-{clamped_pages}",
        ]
    if tool in {"gs", "gswin64c", "gswin32c"}:
        return [
            exe,
            "-dSAFER",
            "-dNOPAUSE",
            "-dBATCH",
            "-sDEVICE=png16m",
            f"-r{clamped_dpi}",
            "-dFirstPage=1",
            f"-dLastPage={clamped_pages}",
            f"-sOutputFile={tmp_root / f'page_{idx}-%d.png'}",
            "--",
            safe_src,
        ]
    return [exe, "-density", str(clamped_dpi), f"{safe_src}[0-{clamped_pages - 1}]", str(tmp_root / f"page_{idx}-%d.png")]


def build_svg_render_cmd(tool: str, exe: str, src: Path, out_png: Path) -> list[str]:
    """Build a hardened SVG-to-PNG renderer command."""
    safe_src = _safe_render_src(src)
    if tool == "rsvg-convert":
        return [exe, "-f", "png", "-o", str(out_png), "--", safe_src]
    if tool == "inkscape":
        return [exe, safe_src, "--export-type=png", f"--export-filename={out_png}"]
    return [exe, safe_src, str(out_png)]


def run_renderer_cmd(
    cmd: list[str],
    *,
    timeout_s: float = _DEFAULT_RENDER_TIMEOUT_S,
    run_fn: object | None = None,
) -> None:
    """Execute a renderer subprocess with a strict timeout."""
    runner = run_fn if callable(run_fn) else subprocess.run
    runner(cmd, check=True, capture_output=True, timeout=max(1.0, float(timeout_s)))
