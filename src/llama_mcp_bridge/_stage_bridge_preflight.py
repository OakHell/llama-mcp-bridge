"""Staged preflight validation and context-size helpers for bridge.py (Staging Pass 2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from llama_mcp_bridge.config import get_models_ini_snapshot

__all__ = [
    "_check_not_embedding_only",
    "_resolve_preset_ctx_size",
    "_validate_audio_preset_preflight",
    "_validate_vision_preset_preflight",
]


def _validate_vision_preset_preflight(
    models_ini: str,
    preset: str,
    meta: dict[str, Any],
) -> str | None:
    """Ensure preset has a configured mmproj and supports 'image'."""
    has_mmproj = False
    explicit_modalities = ""
    if models_ini and Path(models_ini).is_file():
        spec = get_models_ini_snapshot(models_ini).presets.get(preset)
        if spec is not None:
            has_mmproj = bool(spec.raw_options.get("mmproj", "").strip())
            explicit_modalities = spec.raw_options.get("modalities_in", "").strip()

    if not has_mmproj:
        return (
            f"Error: Preset '{preset}' is not configured for image/vision input. "
            f"Configure a valid 'mmproj = ...' path under [{preset}] in models.ini."
        )

    if explicit_modalities:
        modalities_in = [str(m).strip().lower() for m in meta.get("modalities_in", [])]
        if "image" not in modalities_in:
            return (
                f"Error: Preset '{preset}' has modalities_in={explicit_modalities!r} without 'image'. "
                f"Configure 'modalities_in = text,image' under [{preset}] in models.ini."
            )
    return None


def _validate_audio_preset_preflight(
    models_ini: str,
    preset: str,
    meta: dict[str, Any],
) -> str | None:
    """Ensure preset declares 'audio' in modalities_in and has a configured mmproj."""
    modalities_in = [str(m).strip().lower() for m in meta.get("modalities_in", [])]
    has_audio_modality = "audio" in modalities_in
    has_mmproj = False
    if models_ini and Path(models_ini).is_file():
        spec = get_models_ini_snapshot(models_ini).presets.get(preset)
        if spec is not None:
            has_mmproj = bool(spec.raw_options.get("mmproj", "").strip())
    if not has_audio_modality or not has_mmproj:
        return (
            f"Error: Preset '{preset}' is not configured for audio input. "
            f"Configure 'modalities_in = text,audio' and a valid 'mmproj = ...' path under [{preset}] in models.ini."
        )
    return None


def _resolve_preset_ctx_size(models_ini: str, preset: str, default: int = 8192) -> int:
    """Read ctx-size for [preset] (or [*]) from models.ini, falling back to default."""
    if not models_ini or not Path(models_ini).is_file():
        return default
    snap = get_models_ini_snapshot(models_ini)
    spec = snap.presets.get(preset)
    if spec is not None and spec.ctx_size > 0:
        return max(1024, spec.ctx_size)
    raw = snap.global_options.get("ctx-size", "") or snap.global_options.get("ctx_size", "")
    val = int(raw.strip()) if raw.strip().isdigit() else default
    return max(1024, val)


def _check_not_embedding_only(models_ini: str, preset: str) -> str | None:
    """Reject embedding-only presets from direct ask_preset / ask_batch calls."""
    if not models_ini or not Path(models_ini).is_file():
        return None
    spec = get_models_ini_snapshot(models_ini).presets.get(preset)
    if spec is not None and spec.is_embedding_only:
        return (
            f"Error: Preset '{preset}' is an embedding-only preset and cannot be called directly. "
            "Pass use_embeddings=True on a text/coder preset instead."
        )
    return None
