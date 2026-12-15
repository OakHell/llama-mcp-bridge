"""Curated built-in grepper (ripgrep) and document/image renderer helpers.

Zero-internal-dependency leaf module shared by ``discovery.py``, ``bridge.py``,
and ``custom_tools.py`` (for shadow-blocking built-in tools and renderers).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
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


def run_rg_search(
    pattern: str,
    roots: Sequence[str | Path],
    *,
    regex: bool = False,
    timeout_s: float = _DEFAULT_GREP_TIMEOUT_S,
    max_output_bytes: int = _DEFAULT_GREP_MAX_BYTES,
) -> GrepResult:
    """Run ripgrep with ``-e <pattern> -- <roots>`` option termination and bounded output/timeout."""
    exe = resolve_rg_binary()
    if not exe:
        return GrepResult(ok=False, stdout="", error="ripgrep (rg) binary not found on PATH.")
    cmd = [exe, "--line-number", "--no-heading", "--color=never", "--with-filename"]
    if not regex:
        cmd.append("--fixed-strings")
    cmd.extend(["-e", pattern, "--", *(str(r) for r in roots)])
    try:
        res = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            timeout=max(1.0, float(timeout_s)),
        )
    except subprocess.TimeoutExpired:
        return GrepResult(ok=False, stdout="", error=f"ripgrep timed out after {timeout_s}s.")
    except OSError as exc:
        return GrepResult(ok=False, stdout="", error=f"ripgrep execution failed: {exc}")

    raw_out = res.stdout or b""
    truncated = len(raw_out) > max_output_bytes
    if truncated:
        raw_out = raw_out[:max_output_bytes]
    text = raw_out.decode("utf-8", errors="replace")
    return GrepResult(ok=True, stdout=text, truncated=truncated)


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


def run_renderer_cmd(cmd: list[str], *, timeout_s: float = _DEFAULT_RENDER_TIMEOUT_S) -> None:
    """Execute a renderer subprocess with a strict timeout."""
    subprocess.run(cmd, check=True, capture_output=True, timeout=max(1.0, float(timeout_s)))
