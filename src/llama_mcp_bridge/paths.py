"""Centralised workspace resolution and global registration helpers."""

import os
import re
import shutil
import sys
import tempfile
import threading
from pathlib import Path

__all__ = [
    "atomic_write_bytes",
    "atomic_write_text",
    "get_default_workspace",
    "get_named_workspaces_dir",
    "get_pointer_file",
    "link_or_copy_file",
    "list_named_workspaces",
    "read_named_workspace",
    "read_registered_workspace",
    "register_global_workspace",
    "register_named_workspace",
    "resolve_workspace",
    "unregister_global_workspace",
]


def get_pointer_file(platform_name: str | None = None) -> Path:
    """Return the user-level global workspace pointer file path."""
    plat = platform_name or sys.platform
    if plat == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(os.path.expandvars(base)).expanduser() / "llama-mcp-bridge" / "home"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base_dir = Path(os.path.expandvars(xdg)).expanduser() if xdg else (Path.home() / ".config")
    return base_dir / "llama-mcp-bridge" / "home"


def get_default_workspace(platform_name: str | None = None) -> Path:
    """Return the default OS-specific workspace directory."""
    plat = platform_name or sys.platform
    if plat == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(os.path.expandvars(local_app_data)).expanduser() / "llama-mcp-bridge"
    return Path.home() / ".llama-mcp-bridge"


def read_registered_workspace(platform_name: str | None = None) -> Path | None:
    """Read the globally registered workspace path if the pointer file exists and is non-empty."""
    pointer = get_pointer_file(platform_name)
    if not pointer.is_file():
        return None
    try:
        raw = pointer.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None
    return Path(os.path.expandvars(raw)).expanduser()


def register_global_workspace(workspace: Path | str, platform_name: str | None = None) -> Path:
    """Persist a user-level workspace pointer and return the pointer file path."""
    ws = Path(os.path.expandvars(str(workspace))).expanduser().resolve()
    pointer = get_pointer_file(platform_name)
    try:
        pointer.parent.mkdir(parents=True, exist_ok=True)
        pointer.write_text(f"{ws}\n", encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Failed to write workspace pointer {pointer}: {exc}") from exc
    return pointer


def unregister_global_workspace(
    only_if_matches: Path | str | None = None,
    platform_name: str | None = None,
) -> bool:
    """Remove the user-level workspace pointer if present (optionally only when matching a path)."""
    pointer = get_pointer_file(platform_name)
    if not pointer.is_file():
        return False
    if only_if_matches is not None:
        current = read_registered_workspace(platform_name)
        target = Path(os.path.expandvars(str(only_if_matches))).expanduser().resolve()
        if current is None or current.resolve() != target:
            return False
    pointer.unlink(missing_ok=True)
    return True


def get_named_workspaces_dir(platform_name: str | None = None) -> Path:
    """Return directory storing named workspace pointer files (<name>.path)."""
    return get_default_workspace(platform_name) / "workspaces"


_WORKSPACE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def register_named_workspace(
    name: str, workspace: Path | str, platform_name: str | None = None
) -> Path:
    """Persist a named workspace pointer under workspaces/<name>.path."""
    clean = name.strip()
    if not clean or clean in (".", "..") or not _WORKSPACE_NAME_RE.match(clean):
        raise ValueError(f"Invalid workspace name: {name!r}")
    ws = Path(os.path.expandvars(str(workspace))).expanduser().resolve()
    ptr = get_named_workspaces_dir(platform_name) / f"{clean}.path"
    try:
        ptr.parent.mkdir(parents=True, exist_ok=True)
        ptr.write_text(f"{ws}\n", encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Failed to write named workspace pointer {ptr}: {exc}") from exc
    return ptr


def read_named_workspace(name: str, platform_name: str | None = None) -> Path | None:
    """Read a named workspace pointer if it exists and is non-empty."""
    clean = name.strip()
    if not clean or clean in (".", "..") or not _WORKSPACE_NAME_RE.match(clean):
        return None
    ptr = get_named_workspaces_dir(platform_name) / f"{clean}.path"
    if not ptr.is_file():
        return None
    try:
        raw = ptr.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return Path(os.path.expandvars(raw)).expanduser() if raw else None


def list_named_workspaces(platform_name: str | None = None) -> dict[str, Path]:
    """Return a mapping of registered workspace names to their target Paths."""
    ws_dir = get_named_workspaces_dir(platform_name)
    if not ws_dir.is_dir():
        return {}
    result: dict[str, Path] = {}
    for ptr in sorted(ws_dir.glob("*.path")):
        try:
            raw = ptr.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if raw:
            result[ptr.stem] = Path(os.path.expandvars(raw)).expanduser()
    return result


def resolve_workspace(
    explicit_dir: Path | str | None = None,
    platform_name: str | None = None,
    workspace_name: str | None = None,
) -> Path:
    """Resolve the active workspace using strict precedence.

    1. Explicit CLI flag (``--dir`` / ``--home``)
    2. ``LLAMA_MCP_HOME`` environment variable (when non-empty)
    3. Named workspace (``--workspace-name`` / ``LLAMA_MCP_WORKSPACE``)
    4. Registered global pointer file
    5. Default OS workspace directory
    """
    if explicit_dir is not None and str(explicit_dir).strip():
        return Path(os.path.expandvars(str(explicit_dir).strip())).expanduser()

    env_home = os.environ.get("LLAMA_MCP_HOME", "").strip()
    if env_home:
        return Path(os.path.expandvars(env_home)).expanduser()

    ws_name = (workspace_name or os.environ.get("LLAMA_MCP_WORKSPACE", "")).strip()
    if ws_name:
        named = read_named_workspace(ws_name, platform_name=platform_name)
        if named is not None:
            return named

    registered = read_registered_workspace(platform_name)
    if registered is not None:
        return registered

    return get_default_workspace(platform_name)


def atomic_write_bytes(
    target: Path | str,
    data: bytes,
    *,
    skip_if_unchanged: bool = False,
) -> bool:
    """Atomically write bytes to target via a unique sibling temp file and os.replace."""
    dest = Path(target)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if skip_if_unchanged and dest.is_file():
        try:
            if dest.read_bytes() == data:
                return False
        except OSError:
            pass

    prefix = f".{dest.name}.{os.getpid()}.{threading.get_ident()}."
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
        return True
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_write_text(
    target: Path | str,
    text: str,
    *,
    encoding: str = "utf-8",
    skip_if_unchanged: bool = False,
) -> bool:
    """Atomically write text to target via atomic_write_bytes."""
    return atomic_write_bytes(target, text.encode(encoding), skip_if_unchanged=skip_if_unchanged)


def link_or_copy_file(
    source: Path | str,
    link_path: Path | str,
    *,
    force: bool = True,
) -> str:
    """Create a symlink at link_path pointing to source, falling back to shutil.copy2 on OSError."""
    src = Path(source)
    src = Path(source).expanduser().resolve()
    dst = Path(link_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if force and (dst.exists() or dst.is_symlink()):
        dst.unlink(missing_ok=True)
    try:
        os.symlink(src, dst)
        return "symlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def prune_dangling_model_links(models_dir: Path) -> list[Path]:
    """Remove broken symlinks in models_dir/canonical/* and models_dir/<preset>/*, plus empty canonical dirs."""
    removed: list[Path] = []
    if not models_dir.is_dir():
        return removed
    for sub in sorted(models_dir.iterdir()):
        if sub.is_symlink() or not sub.is_dir():
            continue
        if sub.name == "canonical":
            for slug_dir in sorted(sub.iterdir()):
                if slug_dir.is_symlink() or not slug_dir.is_dir():
                    continue
                for item in sorted(slug_dir.iterdir()):
                    if item.is_symlink() and not item.exists():
                        item.unlink()
                        removed.append(item)
                if not any(slug_dir.iterdir()):
                    slug_dir.rmdir()
        else:
            for item in sorted(sub.iterdir()):
                if item.is_symlink() and not item.exists():
                    item.unlink()
                    removed.append(item)
    return removed
