"""Shared INI read, atomic write, and schema_version helpers (Staging Pass 1)."""

from __future__ import annotations

import configparser
import io
from pathlib import Path

from llama_mcp_bridge.config import invalidate_models_ini_snapshot, read_ini_safely
from llama_mcp_bridge.paths import atomic_write_text

__all__ = [
    "load_ini",
    "parse_schema_version",
    "write_ini_atomic",
]


def load_ini(path: Path | str) -> configparser.ConfigParser:
    """Read an INI file with interpolation disabled."""
    return read_ini_safely(path)


def write_ini_atomic(
    path: Path | str,
    cp: configparser.ConfigParser,
    *,
    invalidate_snapshot: bool = True,
) -> None:
    """Serialise ConfigParser to a string and write atomically, invalidating models.ini cache."""
    buf = io.StringIO()
    cp.write(buf)
    target = Path(path)
    atomic_write_text(target, buf.getvalue())
    if invalidate_snapshot and target.name == "models.ini":
        invalidate_models_ini_snapshot(target)


def parse_schema_version(
    cp: configparser.ConfigParser,
    *,
    section: str = "bridge",
    default: int = 0,
) -> int:
    """Parse integer schema_version from an INI section, returning default on missing/invalid values."""
    raw = cp.get(section, "schema_version", fallback="").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default
