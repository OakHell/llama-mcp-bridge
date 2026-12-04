"""Staged CLI preset-enumeration and diagnostic inspection helpers (Staging Pass 5)."""

from __future__ import annotations

from pathlib import Path

from llama_mcp_bridge.config import get_models_ini_snapshot
from llama_mcp_bridge.presets import _VALID_PRESETS, get_tier_model_specs

__all__ = [
    "get_configured_presets",
    "get_selftest_preset",
    "preset_total_size_gb",
]


def get_configured_presets(models_ini: Path, include_custom: bool = False) -> set[str]:
    """Return configured preset names from models.ini via IniSnapshot."""
    if not models_ini.is_file():
        return set()
    names = set(get_models_ini_snapshot(models_ini).presets.keys())
    if include_custom:
        return names
    return {name for name in names if name in _VALID_PRESETS}


def preset_total_size_gb(tier: str, preset: str) -> float:
    """Return total download size in GB for a preset in the given hardware tier."""
    return sum(float(s["size_gb"]) for s in get_tier_model_specs(tier, presets=[preset]))


def get_selftest_preset(models_ini: Path) -> str | None:
    """Select an on-disk text-output preset from models.ini for --selftest."""
    if not models_ini.is_file():
        return None
    snap = get_models_ini_snapshot(models_ini)

    candidates: list[tuple[str, int]] = []
    for section, spec in snap.presets.items():
        if spec.is_embedding_only or "text" not in spec.modalities_out:
            continue
        if not spec.model_path:
            continue
        model_path = Path(spec.model_path).expanduser()
        if not model_path.is_file():
            continue
        candidates.append((section, model_path.stat().st_size))

    if not candidates:
        return None
    for name, _size in candidates:
        if name == "digest":
            return "digest"
    return min(candidates, key=lambda item: item[1])[0]
