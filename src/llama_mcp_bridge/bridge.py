# /// script
# dependencies = [
#     "fastmcp",
#     "pathspec",
#     "requests",
# ]
# ///

import argparse
import asyncio
import base64
import configparser
import importlib.metadata
import json
import logging
import mimetypes
import os
import re
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import requests
from fastmcp import Context, FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from llama_mcp_bridge.config import BridgeConfig, load_config
from llama_mcp_bridge.discovery import (
    DEFAULT_IGNORES,
    _build_prompt_with_files,
    _discover_ancestor_gitignores,
    _expand_target_files,
    _is_gitignored,
    _load_gitignore_spec,
    _matches_any_pattern,
    _standalone_rel_path,
    _walk_dir_pruned,
)
from llama_mcp_bridge.hardware import SystemProfile, detect_hardware
from llama_mcp_bridge.hygiene import clean_mcp_output
from llama_mcp_bridge.logging_utils import configure_logging
from llama_mcp_bridge.metrics import METRICS, start_metrics_server
from llama_mcp_bridge.paths import resolve_workspace
from llama_mcp_bridge.supervisor import (
    LlamaSupervisor,
    classify_inference_error,
    materialize_server_models_ini,
)

mcp = FastMCP("Local Model Specialist")
_LOGGER = logging.getLogger(__name__)
_TOOL_REG_LOCK = threading.RLock()
_CACHED_HARDWARE: SystemProfile | None = None
_MODELS_INI_STATE: tuple[str, int | None, bytes | None] | None = None
_PROGRESS_THRESHOLD_S = 30.0
_PROGRESS_INTERVAL_S = 10.0


def _get_cached_hardware() -> SystemProfile:
    """Return a process-cached SystemProfile to avoid re-probing hardware on every error."""
    global _CACHED_HARDWARE
    if _CACHED_HARDWARE is None:
        _CACHED_HARDWARE = detect_hardware()
    return _CACHED_HARDWARE


def _is_preset_allowed(preset: str, config: BridgeConfig) -> bool:
    """Return True if preset is permitted by BridgeConfig.allowed_presets."""
    return not config.allowed_presets or preset in config.allowed_presets


def _snapshot_models_ini(models_ini: Path) -> tuple[str, int | None, bytes | None]:
    try:
        if models_ini.is_file():
            return str(models_ini), models_ini.stat().st_mtime_ns, models_ini.read_bytes()
    except OSError:
        pass
    return str(models_ini), None, None


_MODELS_INI_STAT_CACHE: tuple[str, int, int, tuple[str, int | None, bytes | None]] | None = None


def check_and_reload_models_ini(ctx: Any = None, target_mcp: FastMCP | None = None) -> bool:
    """Hot-reload models.ini when changed on disk and emit notifications/tools/list_changed."""
    global _MODELS_INI_STATE, _MODELS_INI_STAT_CACHE
    cfg = load_config()
    if not cfg.models_ini:
        return False
    ini_path = Path(cfg.models_ini)
    with _TOOL_REG_LOCK:
        try:
            st = ini_path.stat()
            if (
                _MODELS_INI_STAT_CACHE is not None
                and _MODELS_INI_STAT_CACHE[0] == str(ini_path)
                and _MODELS_INI_STAT_CACHE[1] == st.st_mtime_ns
                and _MODELS_INI_STAT_CACHE[2] == st.st_size
            ):
                snap = _MODELS_INI_STAT_CACHE[3]
            else:
                snap = _snapshot_models_ini(ini_path)
                _MODELS_INI_STAT_CACHE = (str(ini_path), st.st_mtime_ns, st.st_size, snap)
        except OSError:
            snap = _snapshot_models_ini(ini_path)
        if _MODELS_INI_STATE is None:
            _MODELS_INI_STATE = snap
            if ini_path.is_file():
                materialize_server_models_ini(ini_path)
            return False
        if snap == _MODELS_INI_STATE:
            return False
        _MODELS_INI_STATE = snap
        if ini_path.is_file():
            materialize_server_models_ini(ini_path)
    _register_configured_tools(target_mcp)
    session = getattr(ctx, "session", None)
    sender = getattr(session, "send_tool_list_changed", None) or getattr(ctx, "send_tool_list_changed", None)
    if callable(sender):
        try:
            res = sender()
            if asyncio.iscoroutine(res):
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(res)
                except RuntimeError:
                    asyncio.run(res)
        except (RuntimeError, OSError, ValueError) as exc:
            _LOGGER.debug("Failed to emit tool list changed notification: %s", exc)
    return True


def _parse_sse_stream(response: requests.Response, show_thinking: bool = False) -> str:
    """Accumulate tokens from an OpenAI-compatible Server-Sent Events stream."""
    chunks: list[str] = []
    reasoning_chunks: list[str] = []
    for raw_line in response.iter_lines(decode_unicode=True):
        if not raw_line:
            continue
        line = raw_line if isinstance(raw_line, str) else raw_line.decode("utf-8", errors="replace")
        if not line.startswith("data:"):
            continue
        payload_str = line[5:].strip()
        if payload_str == "[DONE]":
            break
        try:
            obj = json.loads(payload_str)
        except json.JSONDecodeError:
            continue
        choices = obj.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or choices[0].get("message") or {}
        if show_thinking:
            r_tok = delta.get("reasoning_content")
            if r_tok:
                reasoning_chunks.append(str(r_tok))
        token = delta.get("content")
        if token:
            chunks.append(str(token))
    content = "".join(chunks)
    if show_thinking and reasoning_chunks and content:
        return f"<think>\n{''.join(reasoning_chunks)}\n</think>\n{content}"
    return content


def _start_progress_heartbeat(ctx: Any, stop_event: threading.Event, threshold_s: float = _PROGRESS_THRESHOLD_S) -> threading.Thread | None:
    """Emit periodic MCP notifications/progress when inference exceeds threshold_s."""
    report_fn = getattr(ctx, "report_progress", None)
    if not callable(report_fn):
        return None
    try:
        loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    def _worker() -> None:
        if stop_event.wait(threshold_s):
            return
        step = 1
        while not stop_event.is_set():
            try:
                res = report_fn(progress=step * 10, total=None, message=f"Local inference running ({step * 10 + int(threshold_s)}s)...")
                if asyncio.iscoroutine(res):
                    if loop is not None and loop.is_running():
                        asyncio.run_coroutine_threadsafe(res, loop)
                    else:
                        asyncio.run(res)
            except (RuntimeError, OSError, ValueError) as exc:
                _LOGGER.debug("Progress heartbeat failed: %s", exc)
            step += 1
            if stop_event.wait(_PROGRESS_INTERVAL_S):
                break

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    return thread


def run_warmup(cfg: BridgeConfig, presets: Sequence[str] | None = None) -> list[str]:
    """Preload configured warmup presets via lightweight max_tokens=1 requests."""
    targets = list(presets) if presets is not None else list(cfg.warmup_presets)
    targets = [p.strip() for p in targets if p.strip() and _is_preset_allowed(p.strip(), cfg)]
    if not targets:
        return []
    supervisor = LlamaSupervisor(cfg)
    if not supervisor.ensure_running():
        return []
    headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else None
    warmed: list[str] = []
    for preset in targets:
        try:
            resp = requests.post(
                f"http://{cfg.host}:{cfg.port}/v1/chat/completions",
                json={
                    "model": preset,
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 1,
                    "stream": False,
                },
                headers=headers,
                timeout=float(cfg.request_timeout_s),
            )
            if resp.status_code == 200:
                METRICS.record_model_load(preset)
                warmed.append(preset)
        except requests.RequestException:
            pass
    return warmed

__all__ = [
    "DEFAULT_IGNORES",
    "_build_prompt_with_files",
    "_collect_image_uris",
    "_discover_ancestor_gitignores",
    "_encode_image_data_uri",
    "_expand_target_files",
    "_is_gitignored",
    "_load_gitignore_spec",
    "_matches_any_pattern",
    "_register_configured_tools",
    "_register_custom_preset_tools",
    "_standalone_rel_path",
    "_walk_dir_pruned",
    "ask_batch",
    "ask_preset",
    "check_and_reload_models_ini",
    "get_bridge_status",
    "main",
    "mcp",
    "query_llama",
    "run_warmup",
]

def _encode_image_data_uri(image_path: str) -> str:
    p = Path(image_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    mime_type, _ = mimetypes.guess_type(str(p))
    if not mime_type or not mime_type.startswith("image/"):
        mime_type = "image/png"
    with p.open("rb") as img_file:
        encoded = base64.b64encode(img_file.read()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def _collect_image_uris(
    image_path: str | None = None,
    image_paths: list[str] | None = None,
    max_images: int = 8,
) -> tuple[list[str], str | None]:
    raw_list: list[str] = []
    if image_path:
        raw_list.append(image_path)
    if image_paths:
        raw_list.extend(image_paths)

    if not raw_list:
        return [], "Error: At least one image path must be provided."
    if len(raw_list) > max_images:
        return [], f"Error: Too many images attached ({len(raw_list)} > max {max_images} for this model's context window)."

    uris: list[str] = []
    for path_str in raw_list:
        try:
            uris.append(_encode_image_data_uri(path_str))
        except OSError as e:
            return [], f"Error reading image file at {path_str}: {e}"
    return uris, None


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
) -> str | None:
    """Attempt OOM fallback to fallback_preset if configured, unvisited, and modality-compatible."""
    if not fallback_preset or fallback_preset.lower() in attempted_presets:
        return None
    if not config.models_ini:
        return None
    ini_path = Path(config.models_ini)
    if not ini_path.is_file():
        return None
    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read(ini_path, encoding="utf-8")
    except configparser.Error:
        return None
    if not cp.has_section(fallback_preset):
        return None
    from llama_mcp_bridge.presets import resolve_preset_metadata

    fb_meta = resolve_preset_metadata(config.models_ini, fallback_preset)
    fb_mods_in = [str(m).strip().lower() for m in fb_meta.get("modalities_in", ["text"])]
    if image_data_uris and "image" not in fb_mods_in:
        return None
    if audio_parts and "audio" not in fb_mods_in:
        return None
    fallback_out = query_llama(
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


def query_llama(
    model: str,
    system_prompt: str,
    prompt: str,
    max_tokens: int = 4096,
    timeout: int = 180,
    image_data_uris: list[str] | None = None,
    json_schema: dict[str, Any] | None = None,
    stream: bool = False,
    timeout_s: float | None = None,
    ctx: Any = None,
    show_thinking: bool = False,
    audio_parts: list[dict[str, Any]] | None = None,
    fallback_preset: str | None = None,
    attempted_presets: set[str] | None = None,
) -> str:
    attempted = set(attempted_presets or set())
    attempted.add(model.lower())
    check_and_reload_models_ini(ctx=ctx)
    config = load_config()
    if not _is_preset_allowed(model, config):
        return f"Error: Access denied for preset '{model}' (not in allowed_presets)."
    if config.models_ini:
        ini_path = Path(config.models_ini)
        if ini_path.is_file():
            cp = configparser.ConfigParser(interpolation=None)
            try:
                cp.read(ini_path, encoding="utf-8")
                if model not in cp.sections():
                    return f"Preset '{model}' is not configured in models.ini. Run: llama-mcp-models add {model}"
            except configparser.Error:
                pass
    supervisor = LlamaSupervisor(config)
    supervisor.ensure_running()

    effective_timeout: float = timeout_s if (timeout_s is not None and timeout_s > 0) else float(timeout)
    t0 = time.perf_counter()
    stop_event = threading.Event()
    _start_progress_heartbeat(ctx, stop_event)

    try:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if image_data_uris or audio_parts:
            user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for uri in image_data_uris or []:
                user_content.append({"type": "image_url", "image_url": {"url": uri}})
            if audio_parts:
                user_content.extend(audio_parts)
            messages.append({"role": "user", "content": user_content})
        else:
            messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": stream,
        }

        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "digest_output",
                    "schema": json_schema,
                },
            }

        post_kwargs: dict[str, Any] = {
            "json": payload,
            "timeout": effective_timeout,
        }
        if stream:
            post_kwargs["stream"] = True
        if config.api_key:
            post_kwargs["headers"] = {"Authorization": f"Bearer {config.api_key}"}

        response = requests.post(
            f"http://{config.host}:{config.port}/v1/chat/completions",
            **post_kwargs,
        )

        if response.status_code in (500, 503):
            exc = RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
            is_oom, diag = classify_inference_error(
                exc,
                supervisor.get_stderr_tail(),
                model,
                _get_cached_hardware(),
                config.residency,
            )
            if is_oom:
                METRICS.record_oom(model)
            METRICS.record_request(model, "oom" if is_oom else "error", time.perf_counter() - t0)
            if is_oom:
                fb_result = _try_oom_fallback(
                    config=config,
                    model=model,
                    fallback_preset=fallback_preset,
                    attempted_presets=attempted,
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
                )
                if fb_result is not None:
                    return fb_result
            return diag
        if response.status_code != 200:
            METRICS.record_request(model, "error", time.perf_counter() - t0)
            return f"Error: Local model server returned status {response.status_code} ({response.text[:200]})"

        if stream:
            content = _parse_sse_stream(response, show_thinking=show_thinking)
            if not content:
                METRICS.record_request(model, "error", time.perf_counter() - t0)
                return "Error: Empty streamed response content from local model."
            METRICS.record_request(model, "ok", time.perf_counter() - t0)
            return content

        data = response.json()
        choices = data.get("choices", [])
        if not choices:
            METRICS.record_request(model, "error", time.perf_counter() - t0)
            return "Error: Empty choices array from local model."

        message = choices[0].get("message", {})
        content = message.get("content", "")
        if not content:
            METRICS.record_request(model, "error", time.perf_counter() - t0)
            if message.get("reasoning_content"):
                return "Error: Model exhausted max_tokens inside reasoning block before emitting a final answer. Increase max_tokens or simplify prompt."
            return "Error: Empty response content from local model."
        METRICS.record_request(model, "ok", time.perf_counter() - t0)
        reasoning_content = message.get("reasoning_content", "")
        if show_thinking and reasoning_content:
            return f"<think>\n{reasoning_content}\n</think>\n{content}"
        return content

    except (TimeoutError, requests.exceptions.Timeout, requests.exceptions.RequestException, ValueError, KeyError) as e:
        is_oom, diag = classify_inference_error(
            e,
            supervisor.get_stderr_tail(),
            model,
            _get_cached_hardware(),
            config.residency,
        )
        if is_oom:
            METRICS.record_oom(model)
        METRICS.record_request(model, "oom" if is_oom else "error", time.perf_counter() - t0)
        if is_oom:
            fb_result = _try_oom_fallback(
                config=config,
                model=model,
                fallback_preset=fallback_preset,
                attempted_presets=attempted,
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
            )
            if fb_result is not None:
                return fb_result
        return diag
    finally:
        stop_event.set()


_READONLY_ANNOTATIONS = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)


@mcp.tool(annotations=_READONLY_ANNOTATIONS)
def get_bridge_status() -> str:
    """Return live JSON server health, hardware profile, and active preset catalogue.

    When to use: Discover available presets before calling ask_preset/ask_batch, check warm models, or diagnose OOM/timeout issues.
    When NOT to use: Not needed as a pre-flight check before routine queries (inference tools start the server automatically when offline).
    Behavior: Performs an uncached HTTP probe of llama-server (falling back to standby/offline) without spawning or loading models.
    """
    cfg = load_config()
    supervisor = LlamaSupervisor(cfg)
    status = supervisor.get_status()
    status["renderers"] = {
        "pdf_renderer": cfg.pdf_renderer,
        "svg_renderer": cfg.svg_renderer,
    }
    status["search_backend"] = cfg.search_backend
    if cfg.models_ini and Path(cfg.models_ini).is_file():
        from llama_mcp_bridge.presets import is_embedding_only_preset

        cp_st = configparser.ConfigParser(interpolation=None)
        try:
            cp_st.read(cfg.models_ini, encoding="utf-8")
            emb_secs = {s for s in cp_st.sections() if s != "*" and is_embedding_only_preset(cp_st[s])}
            if emb_secs and isinstance(status.get("configured_presets"), list):
                status["configured_presets"] = [p for p in status["configured_presets"] if p not in emb_secs]
                status["embedding_presets"] = sorted(emb_secs)
        except configparser.Error:
            pass
    return json.dumps(status, indent=2)



_INFERENCE_ANNOTATIONS = ToolAnnotations(read_only_hint=False, idempotent_hint=False, open_world_hint=False)


def _query_llama_tts(
    preset: str,
    prompt: str,
    output_file: Path,
    *,
    timeout_s: float | None = None,
) -> str:
    """Route a TTS request to /v1/audio/speech (with /tts fallback on 404/405) and write audio bytes."""
    config = load_config()
    if not _is_preset_allowed(preset, config):
        return f"Error: Access denied for preset '{preset}' (not in allowed_presets)."
    supervisor = LlamaSupervisor(config)
    supervisor.ensure_running()

    effective_timeout: float = timeout_s if (timeout_s is not None and timeout_s > 0) else float(config.request_timeout_s)
    ext = output_file.suffix.lstrip(".").lower() or "wav"
    headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
    speech_url = f"http://{config.host}:{config.port}/v1/audio/speech"
    tts_url = f"http://{config.host}:{config.port}/tts"

    try:
        resp = requests.post(
            speech_url,
            json={"model": preset, "input": prompt, "response_format": ext},
            headers=headers,
            timeout=effective_timeout,
        )
        if resp.status_code in (404, 405):
            resp = requests.post(
                tts_url,
                json={"prompt": prompt, "model": preset},
                headers=headers,
                timeout=effective_timeout,
            )
        if resp.status_code != 200:
            return f"Error: Local TTS endpoint returned status {resp.status_code} ({resp.text[:200]})"
        audio_bytes = resp.content
        output_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = output_file.with_name(f"{output_file.name}.tmp")
        tmp_file.write_bytes(audio_bytes)
        tmp_file.replace(output_file)
        return (
            f"Saved TTS audio ({ext}, {len(audio_bytes)} bytes) to {output_file}"
        )
    except (TimeoutError, requests.exceptions.Timeout, requests.exceptions.RequestException, OSError) as exc:
        return f"Error: TTS request failed: {exc}"


def _validate_vision_preset_preflight(
    models_ini: str,
    preset: str,
    meta: dict[str, Any],
) -> str | None:
    """Ensure preset has a configured mmproj and supports 'image' (inferred from mmproj when modalities_in is omitted)."""
    has_mmproj = False
    explicit_modalities = ""
    if models_ini and Path(models_ini).is_file():
        cp = configparser.ConfigParser(interpolation=None)
        try:
            cp.read(models_ini, encoding="utf-8")
            if cp.has_section(preset):
                has_mmproj = bool(cp.get(preset, "mmproj", fallback="").strip())
                explicit_modalities = cp.get(preset, "modalities_in", fallback="").strip()
        except configparser.Error:
            has_mmproj = False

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
        cp = configparser.ConfigParser(interpolation=None)
        try:
            cp.read(models_ini, encoding="utf-8")
            has_mmproj = cp.has_section(preset) and bool(cp.get(preset, "mmproj", fallback="").strip())
        except configparser.Error:
            has_mmproj = False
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
    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read(models_ini, encoding="utf-8")
        raw = cp.get(preset, "ctx-size", fallback="") or cp.get("*", "ctx-size", fallback="")
        val = int(raw.strip()) if raw.strip().isdigit() else default
        return max(1024, val)
    except (configparser.Error, ValueError):
        return default


def _count_tokens_or_chars(
    text: str,
    server_url: str,
    api_key: str = "",
    *,
    _probe_state: list[bool] | None = None,
) -> int:
    """Measure token count via POST /tokenize with a fast char//4 fallback."""
    if not text:
        return 0
    should_probe = bool(server_url) and (_probe_state is None or _probe_state[0])
    if should_probe:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        try:
            resp = requests.post(
                f"{server_url.rstrip('/')}/tokenize",
                json={"content": text},
                headers=headers,
                timeout=(1.0, 2.0),
            )
            if resp.status_code == 200:
                toks = resp.json().get("tokens")
                if isinstance(toks, list):
                    return len(toks)
        except (requests.RequestException, ValueError):
            pass
        if _probe_state is not None:
            _probe_state[0] = False
    return max(1, len(text) // 4)


def _assemble_tiered_context(
    *,
    prompt: str,
    file_slices: list[str] | None,
    search_query: str | None,
    file_paths: list[str] | None,
    search_backend: str,
    ignore: list[str] | None,
    max_total_chars: int,
    token_budget: int,
    server_url: str,
    api_key: str,
    use_embeddings: bool = False,
    embeddings_model: str = "",
    system_prompt: str = "",
    max_tokens: int = 4096,
    preset_ctx_size: int = 0,
    sandbox_root: Path | None = None,
    include: list[str] | None = None,
    gitignore_paths: list[str] | None = None,
    use_gitignore: bool = True,
) -> tuple[str, str | None]:
    """Pack Tier 1 (file_slices), Tier 2 (search_query), and Tier 3 (hybrid-ranked file_paths) within token_budget."""
    from llama_mcp_bridge.discovery import (
        _search_ranked_chunks,
        build_file_slices_context,
        extract_implicit_search_query,
        search_keyword_slices,
    )
    from llama_mcp_bridge.sandbox import parse_file_path_spec

    probe_state = [bool(server_url)]
    sys_toks = _count_tokens_or_chars(system_prompt, server_url, api_key, _probe_state=probe_state) if system_prompt else 0
    prompt_toks = _count_tokens_or_chars(prompt, server_url, api_key, _probe_state=probe_state)
    if preset_ctx_size > 0:
        eff_budget = max(256, preset_ctx_size - max_tokens - sys_toks - prompt_toks - 256)
        eff_budget = min(eff_budget, max(256, max_total_chars // 4))
    else:
        eff_budget = max(1, token_budget - prompt_toks)

    t1_parts: list[str] = []
    t2_parts: list[str] = []
    t3_parts: list[str] = []
    used_ctx_tokens = 0
    seen_ranges: dict[Path, list[tuple[int, int]]] = {}

    def _overlaps_seen(p: Path, s: int, e: int) -> bool:
        res = p.resolve() if p.exists() else p
        return any(not (e < rs or s > re_) for rs, re_ in seen_ranges.get(res, []))

    def _record_ranges_from_ctx(ctx_str: str) -> None:
        for m in re.finditer(r'<file_slice path="([^"]+)" lines="(\d+)-(\d+)">', ctx_str):
            rp = Path(m.group(1))
            res = rp.resolve() if rp.exists() else rp
            seen_ranges.setdefault(res, []).append((int(m.group(2)), int(m.group(3))))

    # Partition file_paths into inline pinned slices (Tier 1) and unsliced targets (Tier 2/3)
    pinned_slices: list[str] = list(file_slices or ())
    unsliced_paths: list[str] = []
    for raw_spec in file_paths or ():
        try:
            path_part, ranges = parse_file_path_spec(raw_spec)
        except ValueError as exc:
            return "", f"Error: {exc}"
        if ranges is not None:
            for s, e in ranges:
                pinned_slices.append(f"{path_part}:{s}-{e}")
        else:
            unsliced_paths.append(raw_spec)

    # Tier 1: file_slices (including inline slices from file_paths)
    if pinned_slices:
        try:
            t1_ctx, _ = build_file_slices_context(pinned_slices, max_total_chars=max_total_chars)
        except ValueError as exc:
            return "", f"Error: {exc}"
        if t1_ctx:
            t1_toks = _count_tokens_or_chars(t1_ctx, server_url, api_key, _probe_state=probe_state)
            if used_ctx_tokens + t1_toks <= eff_budget or not t1_parts:
                t1_parts.append(t1_ctx)
                used_ctx_tokens += t1_toks
                _record_ranges_from_ctx(t1_ctx)

    eff_search_query = (search_query or "").strip()
    if not eff_search_query and use_embeddings:
        eff_search_query = extract_implicit_search_query(prompt)

    # Tier 2: search_keyword_slices only when eff_search_query is set and unsliced_paths is empty
    if eff_search_query and not unsliced_paths and used_ctx_tokens < eff_budget:
        t2_ctx, _ = search_keyword_slices(
            eff_search_query,
            [Path(".")],
            backend=search_backend,
            max_total_chars=max_total_chars,
            ignore_patterns=ignore,
        )
        if t2_ctx:
            t2_toks = _count_tokens_or_chars(t2_ctx, server_url, api_key, _probe_state=probe_state)
            if used_ctx_tokens + t2_toks <= eff_budget:
                t2_parts.append(t2_ctx)
                used_ctx_tokens += t2_toks
                _record_ranges_from_ctx(t2_ctx)

    # Tier 3: single shared _search_ranked_chunks pass over unsliced_paths
    if unsliced_paths and used_ctx_tokens < eff_budget:
        if sandbox_root is not None:
            eff_sb = sandbox_root
        else:
            parents = [str(Path(p).expanduser().resolve().parent) for p in unsliced_paths]
            try:
                eff_sb = Path(os.path.commonpath(parents)) if parents else Path.cwd().resolve()
            except ValueError:
                eff_sb = Path.cwd().resolve()
        try:
            hits, _, _ = _search_ranked_chunks(
                eff_search_query or prompt,
                unsliced_paths,
                sandbox_root=eff_sb,
                server_url=server_url,
                api_key=api_key,
                use_embeddings=use_embeddings,
                embeddings_preset=embeddings_model,
                include=include,
                ignore=ignore,
                gitignore_paths=gitignore_paths,
                use_gitignore=use_gitignore,
                exclude_ranges=seen_ranges,
            )
        except ValueError as exc:
            return "", f"Error: {exc}"
        for hit in hits:
            if _overlaps_seen(hit.path, hit.start_line, hit.end_line):
                continue
            numbered = "\n".join(
                f"{ln:4d} | {line}"
                for ln, line in enumerate(hit.text.splitlines(), start=hit.start_line)
            ).replace("</file_slice>", "&lt;/file_slice&gt;")
            block = f'<file_slice path="{hit.rel_path}" lines="{hit.start_line}-{hit.end_line}">\n{numbered}\n</file_slice>'
            b_toks = _count_tokens_or_chars(block, server_url, api_key, _probe_state=probe_state)
            if used_ctx_tokens + b_toks <= eff_budget:
                t3_parts.append(block)
                used_ctx_tokens += b_toks
                res_p = hit.path.resolve() if hit.path.exists() else hit.path
                seen_ranges.setdefault(res_p, []).append((hit.start_line, hit.end_line))

    def _join(p1: list[str], p2: list[str], p3: list[str]) -> str:
        all_p = [*p1, *p2, *p3]
        return f"{chr(10).join(all_p)}\n\n{prompt}" if all_p else prompt

    assembled = _join(t1_parts, t2_parts, t3_parts)
    if preset_ctx_size > 0:
        ceiling = max(256, preset_ctx_size - max_tokens - 128)
        while (sys_toks + _count_tokens_or_chars(assembled, server_url, api_key, _probe_state=probe_state)) > ceiling:
            if t3_parts:
                t3_parts.pop()
            elif t2_parts:
                t2_parts.pop()
            else:
                break
            assembled = _join(t1_parts, t2_parts, t3_parts)

    return assembled, None


def _check_not_embedding_only(models_ini: str, preset: str) -> str | None:
    """Reject embedding-only presets from direct ask_preset / ask_batch calls."""
    if not models_ini or not Path(models_ini).is_file():
        return None
    from llama_mcp_bridge.presets import is_embedding_only_preset

    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read(models_ini, encoding="utf-8")
        if cp.has_section(preset) and is_embedding_only_preset(cp[preset]):
            return (
                f"Error: Preset '{preset}' is an embedding-only preset and cannot be called directly. "
                "Pass use_embeddings=True on a text/coder preset instead."
            )
    except configparser.Error:
        pass
    return None


@mcp.tool(annotations=_INFERENCE_ANNOTATIONS)
def ask_preset(
    preset: Annotated[str, Field(description="Target [preset] section name from models.ini.")],
    prompt: Annotated[str | list[str], Field(description="User prompt string or list of prompts for slot-bounded parallel execution.")],
    system_prompt: Annotated[str | None, Field(description="Optional system prompt override (defaults to models.ini or built-in persona).")] = None,
    show_thinking: Annotated[bool | None, Field(description="Optional override to preserve <think> reasoning in output (forced False when json_schema is set).")] = None,
    file_paths: Annotated[
        list[str] | None,
        Field(
            description=(
                "Optional text/code/doc files, directories, globs, or inline 'path:line' / 'path:start-end' slices. "
                "Relative paths resolve against cwd when sandbox_root is omitted, or inside sandbox_root when set."
            )
        ),
    ] = None,
    sandbox_root: Annotated[
        str | None,
        Field(
            description=(
                "Optional absolute workspace root directory for resolving relative paths and enforcing S11 containment. "
                "Recommended when querying a directory outside cwd, running a shared daemon, or using inspect_mode=True."
            )
        ),
    ] = None,
    search_query: Annotated[str | None, Field(description="Optional keyword query to locate matching code/doc slices via adaptive_window expansion.")] = None,
    use_embeddings: Annotated[bool, Field(description="Optional flag to fuse /v1/embeddings semantic ranks with BM25 via RRF.")] = False,
    image_paths: Annotated[list[str] | None, Field(description="Optional list of image paths for vision presets.")] = None,
    render_paths: Annotated[list[str] | None, Field(description="Optional .pdf/.svg/.mmd paths rendered ephemerally to PNGs for vision presets.")] = None,
    audio_paths: Annotated[list[str] | None, Field(description="Optional list of audio file paths for audio-capable presets.")] = None,
    output_path: Annotated[str | None, Field(description="Optional workspace-bounded output file path (used for TTS audio or saving text output).")] = None,
    ignore: Annotated[list[str] | None, Field(description="Additional glob patterns to ignore.")] = None,
    include: Annotated[list[str] | None, Field(description="Glob patterns overriding .gitignore and ignore.")] = None,
    use_gitignore: Annotated[bool, Field(description="Respect .gitignore rules when expanding directories.")] = True,
    gitignore_paths: Annotated[list[str] | None, Field(description="Extra .gitignore file paths.")] = None,
    max_tokens: Annotated[int, Field(description="Maximum tokens to generate.")] = 4096,
    json_schema: Annotated[dict[str, Any] | None, Field(description="Optional JSON Schema dict for structured output.")] = None,
    stream: Annotated[bool, Field(description="Accumulate SSE stream chunks if true.")] = False,
    timeout_s: Annotated[float | None, Field(description="Per-call HTTP timeout override in seconds.")] = None,
    parallel: Annotated[int | None, Field(description="Optional concurrency override for multi-prompt execution (capped by preset slot count).")] = None,
    inspect_mode: Annotated[
        bool,
        Field(
            description=(
                "Enable bounded read-only workspace inspection loop so the preset can iteratively request "
                "read_slice, list_dir, and search_code actions within sandbox_root."
            )
        ),
    ] = False,
    max_inspect_steps: Annotated[
        int,
        Field(description="Maximum inspection turns when inspect_mode=True (clamped to 1-6, default 4)."),
    ] = 4,
    overflow_strategy: Annotated[
        Literal["truncate", "chunk", "error"],
        Field(description="Context overflow handling: truncate (default), chunk, or error."),
    ] = "truncate",
    ctx: Context | None = None,
) -> str:
    """Run one or more prompts (with optional workspace files, images, JSON schema, or SSE streaming) against any configured [preset].

    When to use: Any single-prompt or multi-prompt inference task—file-grounded analysis (file_paths + overflow_strategy), vision queries (image_paths), structured JSON (json_schema), parallel batches (prompt=[...]), or bounded multi-step exploration (inspect_mode=True).
    When NOT to use: Preloading/unloading without inference (use warmup_model / unload_model), or pure file/symbol search without LLM synthesis (use search_files).
    Behavior: Ranks file_paths by BM25/RRF relevance, budgets context via POST /tokenize, starts llama-server when offline if configured, and resolves relative paths against cwd (or strictly inside sandbox_root when set).
    """
    from llama_mcp_bridge.presets import resolve_preset_metadata

    cfg = load_config()
    if not _is_preset_allowed(preset, cfg):
        access_err = f"Error: Access denied for preset '{preset}' (not in allowed_presets)."
        return json.dumps({"error": access_err}) if isinstance(prompt, list) else access_err
    emb_err = _check_not_embedding_only(cfg.models_ini, preset)
    if emb_err:
        return json.dumps({"error": emb_err}) if isinstance(prompt, list) else emb_err
    meta = resolve_preset_metadata(
        cfg.models_ini, preset, system_prompt=system_prompt, show_thinking=show_thinking
    )
    effective_system_prompt = str(meta["system_prompt"])
    effective_show_thinking = False if json_schema is not None else bool(meta["show_thinking"])
    server_url = f"http://{cfg.host}:{cfg.port}"
    is_audio_out = "audio" in [str(m).strip().lower() for m in meta.get("modalities_out", [])]

    def _fmt_err(msg: str) -> str:
        return json.dumps({"error": msg}) if isinstance(prompt, list) else msg

    eff_sandbox_str = (sandbox_root or "").strip() or getattr(cfg, "sandbox_root", "")
    eff_sandbox_root = Path(eff_sandbox_str).expanduser().resolve() if eff_sandbox_str else Path.cwd().resolve()

    from llama_mcp_bridge.sandbox import (
        SandboxViolationError,
        parse_file_path_spec,
        resolve_sandbox_path,
    )

    all_input_paths = (
        *(parse_file_path_spec(p)[0] for p in (file_paths or ())),
        *(image_paths or ()),
        *(render_paths or ()),
        *(audio_paths or ()),
        *(gitignore_paths or ()),
    )
    if eff_sandbox_str:
        for raw_p in all_input_paths:
            if any(ch in raw_p for ch in ("*", "?", "[")):
                continue
            try:
                resolved_p = resolve_sandbox_path(raw_p, eff_sandbox_root)
            except SandboxViolationError as exc:
                return _fmt_err(f"Error: {exc}")
            if resolved_p.is_file() and not os.access(resolved_p, os.R_OK):
                return _fmt_err(f"Error: Permission denied reading path: {raw_p}")
    else:
        for raw_p in (parse_file_path_spec(p)[0] for p in (file_paths or ())):
            if any(ch in raw_p for ch in ("*", "?", "[")):
                continue
            p_obj = Path(raw_p).expanduser()
            if not p_obj.is_absolute():
                p_obj = eff_sandbox_root / p_obj
            if not p_obj.exists():
                return _fmt_err(f"Error: Path not found: {raw_p}")
            if p_obj.is_file() and not os.access(p_obj, os.R_OK):
                return _fmt_err(f"Error: Permission denied reading path: {raw_p}")

    sandbox_root_path = eff_sandbox_root

    safe_out_path: Path | None = None
    if output_path is not None or is_audio_out:
        from llama_mcp_bridge.discovery import resolve_safe_output_path

        out_root = (
            sandbox_root_path
            if eff_sandbox_str
            else (
                Path(cfg.workspace).expanduser().resolve()
                if cfg.workspace
                else (Path(cfg.models_dir).parent if cfg.models_dir else Path.cwd().resolve())
            )
        )
        raw_out = output_path if output_path is not None else f".llama-mcp/outputs/{preset}-{int(time.time())}.wav"
        try:
            safe_out_path = resolve_safe_output_path(raw_out, out_root)
        except ValueError as exc:
            return _fmt_err(f"Error: {exc}")

    if is_audio_out and safe_out_path is not None:
        if isinstance(prompt, list):
            return json.dumps({"error": "TTS audio output is only supported for a single string prompt."})
        return _query_llama_tts(preset, prompt, safe_out_path, timeout_s=timeout_s)

    image_uris: list[str] | None = None
    if image_paths:
        vis_err = _validate_vision_preset_preflight(cfg.models_ini, preset, meta)
        if vis_err:
            return _fmt_err(vis_err)
        image_uris, img_err = _collect_image_uris(image_paths=image_paths)
        if img_err:
            return _fmt_err(img_err)

    if render_paths:
        vis_err = _validate_vision_preset_preflight(cfg.models_ini, preset, meta)
        if vis_err:
            return _fmt_err(vis_err)
        from llama_mcp_bridge.discovery import render_ephemeral_images

        try:
            with render_ephemeral_images(render_paths) as rendered_pngs:
                rendered_uris = [_encode_image_data_uri(str(png)) for png in rendered_pngs]
                image_uris = [*(image_uris or []), *rendered_uris]
        except (ValueError, RuntimeError, OSError) as exc:
            return _fmt_err(f"Error: {exc}")

    audio_parts: list[dict[str, Any]] | None = None
    if audio_paths:
        audio_err = _validate_audio_preset_preflight(cfg.models_ini, preset, meta)
        if audio_err:
            return _fmt_err(audio_err)
        from llama_mcp_bridge.discovery import encode_audio_parts

        try:
            audio_parts = encode_audio_parts(audio_paths=audio_paths)
        except ValueError as exc:
            return _fmt_err(f"Error: {exc}")

    if inspect_mode:
        if isinstance(prompt, list):
            return json.dumps({"error": "inspect_mode=True is only supported for a single string prompt."})
        from llama_mcp_bridge.inspector import run_bounded_inspection

        seeded_prompt = prompt
        if file_paths or search_query:
            preset_ctx_size = _resolve_preset_ctx_size(cfg.models_ini, preset)
            token_budget = max(512, min(cfg.max_total_chars // 4, preset_ctx_size - max_tokens - 256))
            seeded_prompt, tier_err = _assemble_tiered_context(
                prompt=prompt,
                file_slices=None,
                search_query=search_query,
                file_paths=file_paths,
                search_backend=cfg.search_backend,
                ignore=ignore,
                max_total_chars=cfg.max_total_chars,
                token_budget=token_budget,
                server_url=server_url,
                api_key=cfg.api_key,
                use_embeddings=use_embeddings,
                embeddings_model=meta.get("embeddings_preset") or cfg.embeddings_preset,
                system_prompt=effective_system_prompt,
                max_tokens=max_tokens,
                preset_ctx_size=preset_ctx_size,
                sandbox_root=sandbox_root_path if eff_sandbox_str else None,
                include=include,
                gitignore_paths=gitignore_paths,
                use_gitignore=use_gitignore,
            )
            if tier_err:
                return tier_err

        def _inspect_query(step_prompt: str, *, use_schema: bool = False) -> str:
            return query_llama(
                model=preset,
                system_prompt=effective_system_prompt,
                prompt=step_prompt,
                max_tokens=max_tokens,
                timeout=int(cfg.request_timeout_s),
                image_data_uris=image_uris,
                json_schema=json_schema if use_schema else None,
                stream=stream,
                fallback_preset=meta.get("fallback_preset"),
                timeout_s=timeout_s,
                ctx=ctx,
                show_thinking=effective_show_thinking,
                audio_parts=audio_parts,
            )

        raw_insp = run_bounded_inspection(
            seeded_prompt,
            query_fn=lambda sp: _inspect_query(sp, use_schema=False),
            final_query_fn=(lambda sp: _inspect_query(sp, use_schema=True)) if json_schema is not None else None,
            sandbox_root=sandbox_root_path,
            models_ini=cfg.models_ini,
            server_url=server_url,
            api_key=cfg.api_key,
            max_steps=max_inspect_steps,
            max_file_bytes=cfg.max_file_bytes,
            use_embeddings=use_embeddings,
            include=include,
            ignore=ignore,
            gitignore_paths=gitignore_paths,
            use_gitignore=use_gitignore,
        )
        cleaned_insp = clean_mcp_output(
            raw_insp,
            include_audit_notice=(json_schema is None and getattr(cfg, "include_audit_notice", True)),
            show_thinking=effective_show_thinking,
        )
        if safe_out_path is not None and not cleaned_insp.startswith("Error:"):
            safe_out_path.parent.mkdir(parents=True, exist_ok=True)
            encoded_bytes = cleaned_insp.encode("utf-8")
            safe_out_path.write_bytes(encoded_bytes)
            return f"Saved output ({len(encoded_bytes)} bytes) to {safe_out_path}"
        return cleaned_insp

    if inspect_mode:
        if isinstance(prompt, list):
            return json.dumps({"error": "inspect_mode=True is only supported for a single string prompt."})
        from llama_mcp_bridge.inspector import run_bounded_inspection

        seeded_prompt = prompt
        if file_paths or search_query:
            preset_ctx_size = _resolve_preset_ctx_size(cfg.models_ini, preset)
            token_budget = max(512, min(cfg.max_total_chars // 4, preset_ctx_size - max_tokens - 256))
            seeded_prompt, tier_err = _assemble_tiered_context(
                prompt=prompt,
                file_slices=None,
                search_query=search_query,
                file_paths=file_paths,
                search_backend=cfg.search_backend,
                ignore=ignore,
                max_total_chars=cfg.max_total_chars,
                token_budget=token_budget,
                server_url=server_url,
                api_key=cfg.api_key,
                use_embeddings=use_embeddings,
                embeddings_model=meta.get("embeddings_preset") or cfg.embeddings_preset,
                system_prompt=effective_system_prompt,
                max_tokens=max_tokens,
                preset_ctx_size=preset_ctx_size,
                sandbox_root=sandbox_root_path if eff_sandbox_str else None,
                include=include,
                gitignore_paths=gitignore_paths,
                use_gitignore=use_gitignore,
            )
            if tier_err:
                return tier_err

        def _inspect_query(step_prompt: str, *, use_schema: bool = False) -> str:
            return query_llama(
                model=preset,
                system_prompt=effective_system_prompt,
                prompt=step_prompt,
                max_tokens=max_tokens,
                timeout=int(cfg.request_timeout_s),
                image_data_uris=image_uris,
                json_schema=json_schema if use_schema else None,
                stream=stream,
                fallback_preset=meta.get("fallback_preset"),
                timeout_s=timeout_s,
                ctx=ctx,
                show_thinking=effective_show_thinking,
                audio_parts=audio_parts,
            )

        raw_insp = run_bounded_inspection(
            seeded_prompt,
            query_fn=lambda sp: _inspect_query(sp, use_schema=False),
            final_query_fn=(lambda sp: _inspect_query(sp, use_schema=True)) if json_schema is not None else None,
            sandbox_root=sandbox_root_path,
            models_ini=cfg.models_ini,
            server_url=server_url,
            api_key=cfg.api_key,
            max_steps=max_inspect_steps,
            max_file_bytes=cfg.max_file_bytes,
            use_embeddings=use_embeddings,
            include=include,
            ignore=ignore,
            gitignore_paths=gitignore_paths,
            use_gitignore=use_gitignore,
        )
        cleaned_insp = clean_mcp_output(
            raw_insp,
            include_audit_notice=(json_schema is None and getattr(cfg, "include_audit_notice", True)),
            show_thinking=effective_show_thinking,
        )
        if safe_out_path is not None and not cleaned_insp.startswith("Error:"):
            safe_out_path.parent.mkdir(parents=True, exist_ok=True)
            encoded_bytes = cleaned_insp.encode("utf-8")
            safe_out_path.write_bytes(encoded_bytes)
            return f"Saved output ({len(encoded_bytes)} bytes) to {safe_out_path}"
        return cleaned_insp

    if isinstance(prompt, list):
        if not prompt or any(not isinstance(p, str) or not p.strip() for p in prompt):
            return json.dumps({"error": "prompt list must be non-empty and contain only non-empty strings."})

        slot_parallel = 1
        if cfg.models_ini and Path(cfg.models_ini).is_file():
            cp = configparser.ConfigParser(interpolation=None)
            try:
                cp.read(cfg.models_ini, encoding="utf-8")
                raw_p = cp.get(preset, "parallel", fallback="") or cp.get("*", "parallel", fallback="1")
                slot_parallel = max(1, int(raw_p))
            except (configparser.Error, ValueError):
                slot_parallel = 1
        eff_parallel = max(1, min(parallel, slot_parallel) if parallel is not None else slot_parallel)

        shared_prefix = ""
        if (file_paths or search_query) and (search_query or not use_embeddings):
            preset_ctx_size = _resolve_preset_ctx_size(cfg.models_ini, preset)
            token_budget = max(512, min(cfg.max_total_chars // 4, preset_ctx_size - max_tokens - 256))
            shared_prefix, tier_err = _assemble_tiered_context(
                prompt="",
                file_slices=None,
                search_query=search_query,
                file_paths=file_paths,
                search_backend=cfg.search_backend,
                ignore=ignore,
                max_total_chars=cfg.max_total_chars,
                token_budget=token_budget,
                server_url=server_url,
                api_key=cfg.api_key,
                use_embeddings=use_embeddings,
                embeddings_model=meta.get("embeddings_preset") or cfg.embeddings_preset,
                system_prompt=effective_system_prompt,
                max_tokens=max_tokens,
                preset_ctx_size=preset_ctx_size,
                sandbox_root=sandbox_root_path if eff_sandbox_str else None,
                include=include,
                gitignore_paths=gitignore_paths,
                use_gitignore=use_gitignore,
            )
            if tier_err:
                return json.dumps({"error": tier_err})

        def _run_one(item: tuple[int, str]) -> dict[str, Any]:
            idx, item_prompt = item
            if (file_paths or search_query) and use_embeddings and not search_query:
                preset_ctx_size = _resolve_preset_ctx_size(cfg.models_ini, preset)
                token_budget = max(512, min(cfg.max_total_chars // 4, preset_ctx_size - max_tokens - 256))
                full_p, t_err = _assemble_tiered_context(
                    prompt=item_prompt,
                    file_slices=None,
                    search_query=None,
                    file_paths=file_paths,
                    search_backend=cfg.search_backend,
                    ignore=ignore,
                    max_total_chars=cfg.max_total_chars,
                    token_budget=token_budget,
                    server_url=server_url,
                    api_key=cfg.api_key,
                    use_embeddings=True,
                    embeddings_model=meta.get("embeddings_preset") or cfg.embeddings_preset,
                    system_prompt=effective_system_prompt,
                    max_tokens=max_tokens,
                    preset_ctx_size=preset_ctx_size,
                    sandbox_root=sandbox_root_path if eff_sandbox_str else None,
                    include=include,
                    gitignore_paths=gitignore_paths,
                    use_gitignore=use_gitignore,
                )
                if t_err:
                    return {"index": idx, "prompt": item_prompt, "ok": False, "output": t_err}
            else:
                full_p = f"{shared_prefix.rstrip()}\n\n{item_prompt}" if shared_prefix.strip() else item_prompt

            raw_out = query_llama(
                model=preset,
                system_prompt=effective_system_prompt,
                prompt=full_p,
                max_tokens=max_tokens,
                timeout=int(cfg.request_timeout_s),
                image_data_uris=image_uris,
                json_schema=json_schema,
                stream=stream,
                fallback_preset=meta.get("fallback_preset"),
                timeout_s=timeout_s,
                ctx=ctx,
                show_thinking=effective_show_thinking,
                audio_parts=audio_parts,
            )
            cleaned_out = clean_mcp_output(
                raw_out,
                include_audit_notice=(json_schema is None and getattr(cfg, "include_audit_notice", True)),
                show_thinking=effective_show_thinking,
            )
            return {
                "index": idx,
                "prompt": item_prompt,
                "ok": not cleaned_out.startswith("Error:"),
                "output": cleaned_out,
            }

        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=eff_parallel) as pool:
            results = list(pool.map(_run_one, enumerate(prompt)))
        payload_json = json.dumps({"preset": preset, "parallel": eff_parallel, "results": results}, indent=2)
        if safe_out_path is not None:
            safe_out_path.parent.mkdir(parents=True, exist_ok=True)
            encoded_bytes = payload_json.encode("utf-8")
            safe_out_path.write_bytes(encoded_bytes)
            return f"Saved output ({len(encoded_bytes)} bytes) to {safe_out_path}"
        return payload_json

    if (search_query or file_paths) and overflow_strategy != "chunk":
        preset_ctx_size = _resolve_preset_ctx_size(cfg.models_ini, preset)
        token_budget = max(512, min(cfg.max_total_chars // 4, preset_ctx_size - max_tokens - 256))
        full_prompt, tier_err = _assemble_tiered_context(
            prompt=prompt,
            file_slices=None,
            search_query=search_query,
            file_paths=file_paths,
            search_backend=cfg.search_backend,
            ignore=ignore,
            max_total_chars=cfg.max_total_chars,
            token_budget=token_budget,
            server_url=server_url,
            api_key=cfg.api_key,
            use_embeddings=use_embeddings,
            embeddings_model=meta.get("embeddings_preset") or cfg.embeddings_preset,
            system_prompt=effective_system_prompt,
            max_tokens=max_tokens,
            preset_ctx_size=preset_ctx_size,
            sandbox_root=sandbox_root_path if eff_sandbox_str else None,
            include=include,
            gitignore_paths=gitignore_paths,
            use_gitignore=use_gitignore,
        )
        if tier_err:
            return tier_err
        raw = query_llama(
            model=preset,
            system_prompt=effective_system_prompt,
            prompt=full_prompt,
            max_tokens=max_tokens,
            timeout=int(cfg.request_timeout_s),
            image_data_uris=image_uris,
            json_schema=json_schema,
            stream=stream,
            fallback_preset=meta.get("fallback_preset"),
            timeout_s=timeout_s,
            ctx=ctx,
            show_thinking=effective_show_thinking,
            audio_parts=audio_parts,
        )
        cleaned = clean_mcp_output(
            raw,
            include_audit_notice=(json_schema is None and getattr(cfg, "include_audit_notice", True)),
            show_thinking=effective_show_thinking,
        )
        if safe_out_path is not None and not cleaned.startswith("Error:"):
            safe_out_path.parent.mkdir(parents=True, exist_ok=True)
            encoded_bytes = cleaned.encode("utf-8")
            safe_out_path.write_bytes(encoded_bytes)
            return f"Saved output ({len(encoded_bytes)} bytes) to {safe_out_path}"
        return cleaned

    slice_prefix = ""

    if search_query:
        from llama_mcp_bridge.discovery import search_keyword_slices

        search_roots = [Path(p).expanduser() for p in file_paths] if file_paths else [Path(cfg.workspace or ".")]
        search_ctx, _ = search_keyword_slices(
            search_query,
            search_roots,
            backend=cfg.search_backend,
            max_total_chars=cfg.max_total_chars,
            ignore_patterns=ignore,
        )
        if search_ctx:
            slice_prefix = f"{slice_prefix}\n\n{search_ctx}" if slice_prefix else search_ctx

    effective_prompt = f"{slice_prefix}\n\n{prompt}" if slice_prefix else prompt

    if overflow_strategy == "chunk" and file_paths:
        from llama_mcp_bridge.discovery import chunk_files_for_budget

        chunk_prompts, err = chunk_files_for_budget(
            prompt,
            file_paths,
            ignore=ignore,
            include=include,
            use_gitignore=use_gitignore,
            gitignore_paths=gitignore_paths,
            server_url=server_url,
            api_key=cfg.api_key,
        )
        if err:
            return err
        if len(chunk_prompts) > 1:
            chunk_outputs: list[str] = []
            for idx, cp_prompt in enumerate(chunk_prompts, start=1):
                raw_chunk = query_llama(
                    model=preset,
                    system_prompt=effective_system_prompt,
                    prompt=cp_prompt,
                    max_tokens=max_tokens,
                    timeout=int(cfg.request_timeout_s),
                    image_data_uris=image_uris,
                    json_schema=json_schema,
                    stream=stream,
                    timeout_s=timeout_s,
                    ctx=ctx,
                    show_thinking=False,
                )
                if raw_chunk.startswith("Error:"):
                    return raw_chunk
                chunk_outputs.append(
                    f"[Chunk {idx}/{len(chunk_prompts)}]\n"
                    f"{clean_mcp_output(raw_chunk, include_audit_notice=False)}"
                )
            combined_prompt = (
                f"Synthesise the following {len(chunk_outputs)} partial analyses into a single "
                f"coherent answer for the original task.\n\nOriginal Task:\n{prompt}\n\n"
                + "\n\n".join(chunk_outputs)
            )
            raw = query_llama(
                model=preset,
                system_prompt=effective_system_prompt,
                prompt=combined_prompt,
                max_tokens=max_tokens,
                timeout=int(cfg.request_timeout_s),
                json_schema=json_schema,
                stream=stream,
                timeout_s=timeout_s,
                ctx=ctx,
                show_thinking=effective_show_thinking,
            )
            return clean_mcp_output(
                raw,
                include_audit_notice=(json_schema is None and getattr(cfg, "include_audit_notice", True)),
                show_thinking=effective_show_thinking,
            )
        full_prompt = chunk_prompts[0]
    else:
        full_prompt, err = _build_prompt_with_files(
            effective_prompt,
            file_paths,
            ignore=ignore,
            include=include,
            use_gitignore=use_gitignore,
            gitignore_paths=gitignore_paths,
            overflow_strategy=overflow_strategy,
            server_url=server_url,
            api_key=cfg.api_key,
        )
        if err:
            return err

    raw = query_llama(
        model=preset,
        system_prompt=effective_system_prompt,
        prompt=full_prompt,
        max_tokens=max_tokens,
        timeout=int(cfg.request_timeout_s),
        image_data_uris=image_uris,
        json_schema=json_schema,
        stream=stream,
        timeout_s=timeout_s,
        ctx=ctx,
        show_thinking=effective_show_thinking,
        audio_parts=audio_parts,
        fallback_preset=meta.get("fallback_preset"),
    )
    cleaned = clean_mcp_output(
        raw,
        include_audit_notice=(json_schema is None and getattr(cfg, "include_audit_notice", True)),
        show_thinking=effective_show_thinking,
    )
    if safe_out_path is not None and not cleaned.startswith("Error:"):
        safe_out_path.parent.mkdir(parents=True, exist_ok=True)
        encoded_bytes = cleaned.encode("utf-8")
        safe_out_path.write_bytes(encoded_bytes)
        return f"Saved output ({len(encoded_bytes)} bytes) to {safe_out_path}"
    return cleaned


@mcp.tool(annotations=_INFERENCE_ANNOTATIONS)
async def ask_batch(
    preset: Annotated[str, Field(description="Target [preset] section name from models.ini.")],
    prompts: Annotated[list[str], Field(description="List of prompts to execute in parallel.")],
    system_prompt: Annotated[str | None, Field(description="Optional shared system prompt override.")] = None,
    show_thinking: Annotated[bool | None, Field(description="Optional override to preserve <think> reasoning in output (forced False when json_schema is set).")] = None,
    json_schema: Annotated[str, Field(description="Optional JSON Schema string for structured output.")] = "",
    audio_paths: Annotated[list[str | list[str] | None] | None, Field(description="Optional per-item audio file path(s) matching prompts.")] = None,
    output_paths: Annotated[list[str | None] | None, Field(description="Optional per-item workspace-bounded output file paths matching prompts.")] = None,
    file_slices: Annotated[list[list[str] | None] | None, Field(description="Optional per-item 'path:line' / 'path:start-end' slice lists matching prompts.")] = None,
    timeout_s: Annotated[float | None, Field(description="Per-call HTTP timeout override in seconds.")] = None,
    ctx: Context | None = None,
) -> str:
    """Execute N independent prompts concurrently against a single models.ini preset, bounded by its parallel slot count.

    When to use: Fanning out 2+ independent prompts (classifications, per-item extractions, parallel checks) to the same preset in one round-trip.
    When NOT to use: Single prompts or queries requiring file_paths or images (use ask_preset).
    Behavior: Preserves the exact input order of prompts (results[i] maps to prompts[i]) and returns individual item failures inline as Error: entries without aborting sibling prompts. Optional audio_paths and output_paths align positionally 1-to-1 by index with prompts (failing validation on length mismatch), and output_paths writes workspace-bounded files to disk.
    """
    _LOGGER.warning("ask_batch is deprecated and will be removed in v1.6.0; pass prompt=[...] to ask_preset instead.")
    from llama_mcp_bridge.presets import resolve_preset_metadata

    config = load_config()
    if not prompts:
        return json.dumps({"deprecated": True, "preset": preset, "parallel": 1, "results": []})

    parsed_schema: dict[str, Any] | None = None
    if json_schema and json_schema.strip():
        try:
            loaded = json.loads(json_schema)
            if isinstance(loaded, dict):
                parsed_schema = loaded
        except json.JSONDecodeError as exc:
            return json.dumps({"deprecated": True, "error": f"Invalid json_schema: {exc}"})

    if audio_paths is None and output_paths is None and file_slices is None:
        raw_json = ask_preset(
            preset=preset,
            prompt=prompts,
            system_prompt=system_prompt,
            show_thinking=show_thinking,
            json_schema=parsed_schema,
            timeout_s=timeout_s,
            ctx=ctx,
        )
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                parsed["deprecated"] = True
                if isinstance(parsed.get("results"), list):
                    for item in parsed["results"]:
                        if isinstance(item, dict):
                            item.pop("prompt", None)
                return json.dumps(parsed, indent=2)
        except json.JSONDecodeError:
            pass
        return raw_json

    meta = resolve_preset_metadata(
        config.models_ini, preset, system_prompt=system_prompt, show_thinking=show_thinking
    )
    effective_system_prompt = str(meta["system_prompt"])
    effective_show_thinking = False if json_schema.strip() else bool(meta["show_thinking"])
    if not _is_preset_allowed(preset, config):
        return json.dumps({"deprecated": True, "error": f"Access denied for preset '{preset}' (not in allowed_presets)."})
    emb_err = _check_not_embedding_only(config.models_ini, preset)
    if emb_err:
        return json.dumps({"deprecated": True, "error": emb_err})

    parallel = 1
    if config.models_ini and Path(config.models_ini).is_file():
        cp = configparser.ConfigParser(interpolation=None)
        try:
            cp.read(config.models_ini, encoding="utf-8")
            raw_p = cp.get(preset, "parallel", fallback="") or cp.get("*", "parallel", fallback="1")
            parallel = max(1, int(raw_p))
        except (configparser.Error, ValueError):
            parallel = 1

    if audio_paths is not None:
        if len(audio_paths) != len(prompts):
            return json.dumps({"error": "audio_paths length must match prompts length."})
        if any(audio_paths):
            audio_err = _validate_audio_preset_preflight(config.models_ini, preset, meta)
            if audio_err:
                return json.dumps({"error": audio_err})

    is_audio_out = "audio" in [str(m).strip().lower() for m in meta.get("modalities_out", [])]

    workspace_root = (
        Path(config.sandbox_root).expanduser().resolve()
        if config.sandbox_root
        else Path.cwd().resolve()
    )
    safe_out_paths: list[Path | None] = [None] * len(prompts)
    if output_paths is not None:
        if len(output_paths) != len(prompts):
            return json.dumps({"error": "output_paths length must match prompts length."})
        from llama_mcp_bridge.discovery import resolve_safe_output_path

        for idx, raw_out in enumerate(output_paths):
            if raw_out is not None:
                try:
                    safe_out_paths[idx] = resolve_safe_output_path(raw_out, workspace_root)
                except ValueError as exc:
                    return json.dumps({"error": f"Item {idx} output_path invalid: {exc}"})
    elif is_audio_out:
        from llama_mcp_bridge.discovery import resolve_safe_output_path

        ts = int(time.time())
        for idx in range(len(prompts)):
            safe_out_paths[idx] = resolve_safe_output_path(
                f".llama-mcp/outputs/{preset}-{ts}-{idx}.wav", workspace_root
            )

    if file_slices is not None and len(file_slices) != len(prompts):
        return json.dumps({"error": "file_slices length must match prompts length."})

    sem = asyncio.Semaphore(parallel)

    async def _run_one(idx: int, item_prompt: str) -> dict[str, Any]:
        async with sem:
            try:
                item_out = safe_out_paths[idx]
                if is_audio_out and item_out is not None:
                    tts_out = await asyncio.to_thread(
                        _query_llama_tts,
                        preset,
                        item_prompt,
                        item_out,
                        timeout_s=timeout_s,
                    )
                    return {"index": idx, "ok": not tts_out.startswith("Error:"), "output": tts_out}
                item_audio_parts: list[dict[str, Any]] | None = None
                if audio_paths is not None and audio_paths[idx]:
                    from llama_mcp_bridge.discovery import encode_audio_parts

                    item_spec = audio_paths[idx]
                    if isinstance(item_spec, str):
                        item_audio_parts = encode_audio_parts(audio_path=item_spec)
                    else:
                        item_audio_parts = encode_audio_parts(audio_paths=item_spec)
                item_prompt_eff = item_prompt
                if file_slices is not None and file_slices[idx]:
                    from llama_mcp_bridge.discovery import build_file_slices_context

                    slice_ctx, _ = build_file_slices_context(
                        file_slices[idx] or [], max_total_chars=config.max_total_chars
                    )
                    if slice_ctx:
                        item_prompt_eff = f"{slice_ctx}\n\n{item_prompt}"
                raw = await asyncio.to_thread(
                    query_llama,
                    preset,
                    effective_system_prompt,
                    item_prompt_eff,
                    4096,
                    int(config.request_timeout_s),
                    None,
                    parsed_schema,
                    False,
                    timeout_s,
                    ctx,
                    effective_show_thinking,
                    item_audio_parts,
                )
                cleaned = clean_mcp_output(
                    raw,
                    include_audit_notice=not bool(parsed_schema),
                    show_thinking=effective_show_thinking,
                )
                ok = not cleaned.startswith("Error:")
                if ok and item_out is not None:
                    item_out.parent.mkdir(parents=True, exist_ok=True)
                    encoded_bytes = cleaned.encode("utf-8")
                    item_out.write_bytes(encoded_bytes)
                    cleaned = f"Saved output ({len(encoded_bytes)} bytes) to {item_out}"
                return {"index": idx, "ok": ok, "output": cleaned}
            except (RuntimeError, OSError, ValueError) as exc:
                return {"index": idx, "ok": False, "output": f"Error: {exc}"}

    results = await asyncio.gather(*[_run_one(i, p) for i, p in enumerate(prompts)])
    return json.dumps({"preset": preset, "parallel": parallel, "results": list(results)}, indent=2)


@mcp.tool(annotations=_READONLY_ANNOTATIONS)
def search_files(
    query: Annotated[str, Field(description="Search query string (keywords, identifiers, or natural-language question).")],
    file_paths: Annotated[
        list[str],
        Field(
            description=(
                "Target files, directories, globs, or inline 'path:line' / 'path:start-end' slices. "
                "Relative paths resolve against cwd when sandbox_root is omitted, or inside sandbox_root when set."
            )
        ),
    ],
    sandbox_root: Annotated[
        str | None,
        Field(
            description=(
                "Optional absolute workspace root directory for resolving relative paths and enforcing S11 containment. "
                "Recommended when querying a directory outside cwd or running a shared daemon."
            )
        ),
    ] = None,
    top_k: Annotated[int, Field(description="Maximum number of ranked chunks to return.")] = 8,
    use_embeddings: Annotated[bool, Field(description="Fuse /v1/embeddings semantic ranks with BM25 via RRF when an embedding preset is configured.")] = True,
    embeddings_preset: Annotated[str | None, Field(description="Optional embedding preset override (defaults to models.ini cascade).")] = None,
    include: Annotated[list[str] | None, Field(description="Glob patterns overriding .gitignore and ignore.")] = None,
    ignore: Annotated[list[str] | None, Field(description="Additional glob patterns to ignore.")] = None,
    gitignore_paths: Annotated[list[str] | None, Field(description="Extra .gitignore file paths.")] = None,
    use_gitignore: Annotated[bool, Field(description="Respect .gitignore rules when expanding directories.")] = True,
    max_chars: Annotated[int, Field(description="Maximum total snippet characters across returned results.")] = 12000,
    ctx: Context | None = None,
) -> str:
    """Search sandboxed workspace files using hybrid BM25 + /v1/embeddings RRF ranking without invoking a generative LLM.

    When to use: Fast, zero-LLM-generation code/doc retrieval returning exact path:start-end slices, RRF scores, and snippets.
    When NOT to use: When you need LLM synthesis, reasoning, or multi-step exploration (use ask_preset with inspect_mode=True).
    Behavior: Resolves relative paths against cwd when sandbox_root is omitted, or enforces S11 containment inside sandbox_root when set, with layered .gitignore rules.
    """
    from llama_mcp_bridge.config import _resolve_effective_sandbox_root
    from llama_mcp_bridge.discovery import run_semantic_search

    cfg = load_config()
    eff_sb_str = (sandbox_root or "").strip() or getattr(cfg, "sandbox_root", "")
    sb_path = Path(eff_sb_str).expanduser().resolve() if eff_sb_str else _resolve_effective_sandbox_root(cfg)
    server_url = f"http://{cfg.host}:{cfg.port}"
    try:
        payload = run_semantic_search(
            query=query,
            file_paths=file_paths,
            sandbox_root=sb_path,
            models_ini=cfg.models_ini,
            server_url=server_url,
            api_key=cfg.api_key,
            top_k=top_k,
            use_embeddings=use_embeddings,
            embeddings_preset=embeddings_preset,
            include=include,
            ignore=ignore,
            gitignore_paths=gitignore_paths,
            use_gitignore=use_gitignore,
            max_chars=max_chars,
        )
    except ValueError as exc:
        return json.dumps({"ok": False, "error": str(exc)})
    return json.dumps({"ok": True, **payload}, indent=2)


def _register_configured_tools(target_mcp: FastMCP | None = None) -> list[str]:
    """Register only configured built-in and custom [preset] MCP tools from models.ini."""
    with _TOOL_REG_LOCK:
        return _register_configured_tools_unlocked(target_mcp)


def _register_configured_tools_unlocked(target_mcp: FastMCP | None = None) -> list[str]:
    srv = target_mcp or mcp
    # Guard FastMCP internal local_provider._components clearing so API changes fail loudly.
    local_provider = getattr(srv, "local_provider", None)
    components = getattr(local_provider, "_components", None)
    if not isinstance(components, dict):
        raise TypeError("FastMCP local_provider._components is unavailable; cannot refresh registered tools.")
    for key in [
        k
        for k in list(components.keys())
        if k.startswith("tool:")
        and not k.startswith(
            (
                "tool:get_bridge_status",
                "tool:ask_preset",
                "tool:ask_batch",
                "tool:search_files",
                "tool:warmup_model",
                "tool:unload_model",
            )
        )
    ]:
        components.pop(key, None)

    cfg = load_config()
    ini_path = Path(cfg.models_ini)
    global _MODELS_INI_STATE
    _MODELS_INI_STATE = _snapshot_models_ini(ini_path)
    if not ini_path.is_file():
        _LOGGER.warning("models.ini not found at %s; exposing only get_bridge_status and ask_preset.", ini_path)
        return []

    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read(ini_path, encoding="utf-8")
    except configparser.Error:
        return []

    return [
        section
        for section in cp.sections()
        if section != "*" and _is_preset_allowed(section, cfg)
    ]


def _register_custom_preset_tools() -> list[str]:
    """Backward-compatible wrapper returning configured tools registered from models.ini."""
    return _register_configured_tools()


def main() -> None:
    """Entry point for the llama-mcp-bridge MCP server."""
    parser = argparse.ArgumentParser(description="Run the llama-mcp-bridge MCP server.")
    parser.add_argument(
        "--version",
        action="version",
        version=f"llama-mcp-bridge {importlib.metadata.version('llama-mcp-bridge')}",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="WARNING",
        help="Logging verbosity level.",
    )
    parser.add_argument(
        "--log-format",
        choices=["text", "json"],
        default=None,
        help="Logging output format (text or json).",
    )
    parser.add_argument("--dir", "--home", dest="workspace_dir", type=str, help="Explicit workspace directory.")
    parser.add_argument("--workspace-name", type=str, help="Target a registered named workspace.")
    parser.add_argument("--metrics", action="store_true", help="Enable Prometheus /metrics sidecar HTTP server (default port 9090).")
    parser.add_argument("--metrics-port", type=int, default=0, help="Port for Prometheus /metrics sidecar HTTP server.")
    parser.add_argument("--enterprise", action="store_true", help="Enable opt-in [enterprise] features (audit log, probes, multi-tenant).")
    parser.add_argument("--audit-log", type=str, default=None, help="Path to rotating JSONL audit log (requires --enterprise).")
    parser.add_argument("--watchdog", action="store_true", help="Enable systemd sd_notify watchdog heartbeat (requires --enterprise).")
    parser.add_argument("--shared-models-dir", type=str, default=None, help="Shared read-only GGUF directory (requires --enterprise).")
    parser.add_argument("--tenant", type=str, default=None, help="Tenant identifier for isolated workspace (requires --enterprise).")
    parser.add_argument(
        "--warmup",
        nargs="?",
        const="",
        default=None,
        metavar="PRESETS",
        help="Comma-separated presets to preload asynchronously on startup.",
    )
    parser.add_argument("--stop", action="store_true", help="Stop the managed llama-server instance and exit.")
    parser.add_argument("--status", action="store_true", help="Print current llama-server status and exit.")
    args = parser.parse_args()
    if args.enterprise:
        os.environ["LLAMA_MCP_ENTERPRISE"] = "1"
    if args.tenant:
        os.environ["LLAMA_MCP_TENANT"] = args.tenant
    if args.workspace_dir or args.workspace_name:
        os.environ["LLAMA_MCP_HOME"] = str(
            resolve_workspace(args.workspace_dir, workspace_name=args.workspace_name)
        )
    cfg = load_config()
    if (args.audit_log or args.watchdog or args.shared_models_dir or args.tenant) and not (
        args.enterprise or cfg.enterprise_mode
    ):
        parser.error("Enterprise flags (--audit-log, --watchdog, --shared-models-dir, --tenant) require --enterprise or enterprise_mode = true.")
    configure_logging(args.log_level, args.log_format or cfg.log_format)
    if args.stop:
        sup = LlamaSupervisor(cfg)
        sup.stop()
        print(f"Stopped managed llama-server ({cfg.host}:{cfg.port}).")
        return
    if args.status:
        st = LlamaSupervisor(cfg).get_status()
        state = "ONLINE" if st.get("healthy") else ("STANDBY" if cfg.auto_spawn else "OFFLINE")
        print(
            f"State: {state} | Server: {cfg.host}:{cfg.port} | "
            f"Residency: {st.get('residency', cfg.residency)} | Tier: {st.get('tier', 'unknown')}"
        )
        return
    _register_configured_tools()
    metrics_port = args.metrics_port or cfg.metrics_port or (9090 if args.metrics else 0)
    if metrics_port > 0:
        start_metrics_server(metrics_port, METRICS, host=cfg.host, enterprise_mode=cfg.enterprise_mode)
    if cfg.enterprise_mode and args.watchdog:
        from llama_mcp_bridge.enterprise.probes import sd_notify, start_watchdog_loop

        sd_notify("READY=1")
        start_watchdog_loop()
    warmup_list: list[str] | None = None
    if args.warmup is not None:
        warmup_list = [p.strip() for p in args.warmup.split(",") if p.strip()] or list(cfg.warmup_presets)
    elif cfg.warmup_presets:
        warmup_list = list(cfg.warmup_presets)
    if warmup_list:
        threading.Thread(target=run_warmup, args=(cfg, warmup_list), daemon=True).start()
    mcp.run()


_LIFECYCLE_ANNOTATIONS = ToolAnnotations(
    read_only_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)
_LEASE_TRACKER = None


def _get_lease_tracker() -> Any:
    global _LEASE_TRACKER
    if _LEASE_TRACKER is None:
        from llama_mcp_bridge.supervisor import ModelLeaseTracker

        _LEASE_TRACKER = ModelLeaseTracker()
    return _LEASE_TRACKER


@mcp.tool(annotations=_LIFECYCLE_ANNOTATIONS)
def warmup_model(
    preset: Annotated[str, Field(description="Preset name from models.ini to warm up.")],
    idle_timeout_seconds: Annotated[
        int | None,
        Field(description="Optional in-memory idle lease override in seconds for this session."),
    ] = None,
) -> str:
    """Preload a preset into VRAM/RAM via POST /models/load and acquire or extend an in-memory idle lease (idle_timeout_seconds).

    When to use: Before latency-sensitive interactive turns or multi-step loops where cold-load latency should be paid upfront.
    When NOT to use: One-off queries or stingy residency setups where models unload immediately.
    Behavior: Enforces models_max; skips reload and extends the active lease if already warm, evicts the oldest unleased idle model when full, or returns {"ok": false, "error": ...} if all slots hold unexpired leases.
    """
    from llama_mcp_bridge.presets import resolve_residency_settings

    cfg = load_config()
    if not _is_preset_allowed(preset, cfg):
        return json.dumps({"ok": False, "error": f"Access denied for preset '{preset}'."})

    sup = LlamaSupervisor(cfg)
    if not sup.ensure_running():
        return json.dumps({"ok": False, "error": "llama-server failed to start."})

    tier = _get_cached_hardware().tier
    default_idle, default_max = resolve_residency_settings(tier, cfg.residency)
    models_max = cfg.models_max if cfg.models_max > 0 else default_max
    idle_s = (
        idle_timeout_seconds
        if idle_timeout_seconds is not None
        else (cfg.sleep_idle_seconds if cfg.sleep_idle_seconds >= 0 else default_idle)
    )
    status = sup.get_status()
    loaded = set(status.get("loaded_models", []))
    headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
    base = f"http://{cfg.host}:{cfg.port}"

    def _unload(name: str) -> bool:
        try:
            r = requests.post(f"{base}/models/unload", json={"model": name}, headers=headers, timeout=10)
            return r.status_code < 400
        except requests.RequestException:
            return False

    ok, msg = _get_lease_tracker().acquire_or_extend(
        preset,
        models_max=models_max,
        idle_timeout_s=idle_s,
        loaded_models=loaded,
        unload_fn=_unload,
    )
    if not ok:
        return json.dumps({"ok": False, "error": msg})
    if preset not in loaded:
        try:
            r = requests.post(f"{base}/models/load", json={"model": preset}, headers=headers, timeout=30)
            if r.status_code >= 400:
                _get_lease_tracker().release(preset)
                return json.dumps({"ok": False, "error": f"HTTP {r.status_code}: {r.text}"})
        except requests.RequestException as exc:
            _get_lease_tracker().release(preset)
            return json.dumps({"ok": False, "error": str(exc)})
    return json.dumps({"ok": True, "preset": preset, "message": msg, "idle_timeout_seconds": idle_s})


@mcp.tool(annotations=_LIFECYCLE_ANNOTATIONS)
def unload_model(
    preset: Annotated[str, Field(description="Target [preset] section name from models.ini to evict from VRAM/RAM (e.g. 'digest', 'coder', 'vision').")],
) -> str:
    """Cancel any active idle lease on a preset and evict it from VRAM/RAM via POST /models/unload.

    When to use: Reclaiming GPU memory immediately for external workloads or before loading a larger model under tight models_max.
    When NOT to use: Routine post-query cleanup (idle models unload automatically after sleep_idle_seconds).
    Behavior: Idempotent; cancels the lease immediately and evicts the model slot via POST /models/unload once active generation completes or aborts (succeeding cleanly in standby/stopped states).
    """
    cfg = load_config()
    if not _is_preset_allowed(preset, cfg):
        return json.dumps({"ok": False, "preset": preset, "error": f"Access denied for preset '{preset}'."})
    _get_lease_tracker().release(preset)
    headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
    base = f"http://{cfg.host}:{cfg.port}"
    try:
        r = requests.post(f"{base}/models/unload", json={"model": preset}, headers=headers, timeout=10)
        return json.dumps({"ok": r.status_code < 400, "preset": preset, "status_code": r.status_code})
    except requests.ConnectionError:
        return json.dumps({"ok": True, "preset": preset, "status": "standby"})
    except requests.RequestException as exc:
        return json.dumps({"ok": False, "preset": preset, "error": str(exc)})


if __name__ == "__main__":
    main()
