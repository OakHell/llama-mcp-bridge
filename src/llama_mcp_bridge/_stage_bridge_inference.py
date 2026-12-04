"""Staged OOM fallback and inference error-classification helpers for bridge.py (Staging Pass 3)."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llama_mcp_bridge.config import BridgeConfig, get_models_ini_snapshot
from llama_mcp_bridge.metrics import METRICS
from llama_mcp_bridge.presets import resolve_preset_metadata
from llama_mcp_bridge.supervisor import classify_inference_error

__all__ = [
    "_handle_inference_error",
    "_try_oom_fallback",
]


def _try_oom_fallback(
    *,
    config: BridgeConfig,
    model: str,
    fallback_preset: str | None,
    attempted_presets: set[str],
    system_prompt: str,
    prompt: str,
    max_tokens: int,
    timeout: int,
    image_data_uris: list[str] | None,
    audio_parts: list[dict[str, Any]] | None,
    json_schema: dict[str, Any] | None,
    stream: bool,
    timeout_s: float | None,
    ctx: Any,
    show_thinking: bool,
    query_fn: Callable[..., str],
) -> str | None:
    """Attempt OOM fallback to fallback_preset if configured, unvisited, and modality-compatible."""
    if not fallback_preset or fallback_preset.lower() in attempted_presets:
        return None
    if not config.models_ini:
        return None
    ini_path = Path(config.models_ini)
    if not ini_path.is_file():
        return None
    if fallback_preset not in get_models_ini_snapshot(ini_path).presets:
        return None

    fb_meta = resolve_preset_metadata(config.models_ini, fallback_preset)
    fb_mods_in = [str(m).strip().lower() for m in fb_meta.get("modalities_in", ["text"])]
    if image_data_uris and "image" not in fb_mods_in:
        return None
    if audio_parts and "audio" not in fb_mods_in:
        return None
    fallback_out = query_fn(
        model=fallback_preset,
        system_prompt=system_prompt,
        prompt=prompt,
        max_tokens=max_tokens,
        timeout=timeout,
        image_data_uris=image_data_uris,
        audio_parts=audio_parts,
        json_schema=json_schema,
        stream=stream,
        timeout_s=timeout_s,
        ctx=ctx,
        show_thinking=show_thinking,
        fallback_preset=fb_meta.get("fallback_preset"),
        attempted_presets=attempted_presets,
    )
    return (
        f"[Notice: Preset '{model}' hit VRAM/RAM OOM; automatically fell back to '{fallback_preset}'.]\n\n"
        f"{fallback_out}"
    )


def _handle_inference_error(
    *,
    exc: Exception,
    stderr_tail: str,
    model: str,
    hardware: Any,
    config: BridgeConfig,
    t0: float,
    fallback_preset: str | None,
    attempted_presets: set[str],
    system_prompt: str,
    prompt: str,
    max_tokens: int,
    timeout: int,
    image_data_uris: list[str] | None,
    audio_parts: list[dict[str, Any]] | None,
    json_schema: dict[str, Any] | None,
    stream: bool,
    timeout_s: float | None,
    ctx: Any,
    show_thinking: bool,
    query_fn: Callable[..., str],
) -> str:
    """Classify an inference error, record metrics, and attempt OOM fallback if applicable."""
    is_oom, diag = classify_inference_error(exc, stderr_tail, model, hardware, config.residency)
    if is_oom:
        METRICS.record_oom(model)
    METRICS.record_request(model, "oom" if is_oom else "error", time.perf_counter() - t0)
    if is_oom:
        fb_result = _try_oom_fallback(
            config=config,
            model=model,
            fallback_preset=fallback_preset,
            attempted_presets=attempted_presets,
            system_prompt=system_prompt,
            prompt=prompt,
            max_tokens=max_tokens,
            timeout=timeout,
            image_data_uris=image_data_uris,
            audio_parts=audio_parts,
            json_schema=json_schema,
            stream=stream,
            timeout_s=timeout_s,
            ctx=ctx,
            show_thinking=show_thinking,
            query_fn=query_fn,
        )
        if fb_result is not None:
            return fb_result
    return diag
