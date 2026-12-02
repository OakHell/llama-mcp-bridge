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
from llama_mcp_bridge.supervisor import LlamaSupervisor, classify_inference_error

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
            return False
        if snap == _MODELS_INI_STATE:
            return False
        _MODELS_INI_STATE = snap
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
    "ask_analyst",
    "ask_batch",
    "ask_coder",
    "ask_coder_fast",
    "ask_coder_long",
    "ask_digest",
    "ask_generalist",
    "ask_preset",
    "ask_reasoner",
    "ask_vision",
    "ask_vision_deep",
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
) -> str:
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
            if is_oom and config.fallback_on_oom and model != "digest" and not image_data_uris and not audio_parts:
                fallback_out = query_llama(
                    model="digest",
                    system_prompt=system_prompt,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    image_data_uris=None,
                    json_schema=json_schema,
                    stream=stream,
                    timeout_s=timeout_s,
                )
                return (
                    f"[Notice: Preset '{model}' hit VRAM/RAM OOM; automatically fell back to 'digest'.]\n\n"
                    f"{fallback_out}"
                )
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
        if is_oom and config.fallback_on_oom and model != "digest":
            fallback_out = query_llama(
                model="digest",
                system_prompt=system_prompt,
                prompt=prompt,
                max_tokens=max_tokens,
                timeout=timeout,
                image_data_uris=None,
                json_schema=json_schema,
                stream=stream,
                timeout_s=timeout_s,
            )
            if image_data_uris and audio_parts:
                dropped_note = " (text-only; images and audio dropped)"
            elif image_data_uris:
                dropped_note = " (text-only; images dropped)"
            elif audio_parts:
                dropped_note = " (text-only; audio dropped)"
            else:
                dropped_note = ""
            return (
                f"[Notice: Preset '{model}' hit VRAM/RAM OOM; automatically fell back to 'digest'{dropped_note}.]\n\n"
                f"{fallback_out}"
            )
        return diag
    finally:
        stop_event.set()


def ask_digest(
    prompt: str,
    file_paths: list[str] | None = None,
    ignore: list[str] | None = None,
    include: list[str] | None = None,
    use_gitignore: bool = True,
    gitignore_paths: list[str] | None = None,
    json_schema: dict[str, Any] | None = None,
    stream: bool = False,
    timeout_s: float | None = None,
    ctx: Context | None = None,
) -> str:
    """Use Liquid LFM3 1.7B (non-thinking, 64K context) for bulk log summarisation, doc digestion, and strict JSON extraction.

    Supports files, directories, and globs in `file_paths` with automatic `.gitignore` discovery (`use_gitignore=True`), custom `gitignore_paths`, and `include > ignore` precedence.
    Pass `json_schema` (a JSON Schema dict) to enforce grammar-constrained valid JSON output.
    Limits: 65536 context (~200K chars), 4096 max_tokens. Timeout: 90s.
    """
    full_prompt, err = _build_prompt_with_files(
        prompt,
        file_paths,
        max_total_chars=200_000,
        ignore=ignore,
        include=include,
        use_gitignore=use_gitignore,
        gitignore_paths=gitignore_paths,
    )
    if err:
        return err

    system_prompt = (
        "You are a high-speed closed-context extraction and summarisation engine. "
        "Extract exact facts, errors, or structured JSON strictly from the provided text and attached files without hallucinating."
    )
    raw = query_llama(
        model="digest",
        system_prompt=system_prompt,
        prompt=full_prompt,
        max_tokens=4096,
        timeout=90,
        json_schema=json_schema,
        stream=stream,
        timeout_s=timeout_s,
        ctx=ctx,
    )
    return clean_mcp_output(raw)


def ask_coder_fast(
    prompt: str,
    file_paths: list[str] | None = None,
    ignore: list[str] | None = None,
    include: list[str] | None = None,
    use_gitignore: bool = True,
    gitignore_paths: list[str] | None = None,
    stream: bool = False,
    timeout_s: float | None = None,
    ctx: Context | None = None,
) -> str:
    """Use Qwen 2.5 Coder 7B (non-thinking) for rapid single-file code generation, boilerplate, regexes, and quick syntax edits.

    Supports files, directories, and globs in `file_paths` with `.gitignore` discovery (`use_gitignore=True`), custom `gitignore_paths`, and `include > ignore` precedence.
    Limits: 16384 context (~50K chars), 2048 max_tokens. Timeout: 90s.
    """
    full_prompt, err = _build_prompt_with_files(
        prompt,
        file_paths,
        max_total_chars=50_000,
        ignore=ignore,
        include=include,
        use_gitignore=use_gitignore,
        gitignore_paths=gitignore_paths,
    )
    if err:
        return err

    system_prompt = "You are an expert software engineer. Provide clean, concise, production-ready code without unnecessary preamble."
    raw = query_llama(
        model="coder-fast",
        system_prompt=system_prompt,
        prompt=full_prompt,
        max_tokens=2048,
        timeout=90,
        stream=stream,
        timeout_s=timeout_s,
        ctx=ctx,
    )
    return clean_mcp_output(raw)


def ask_coder(
    prompt: str,
    file_paths: list[str] | None = None,
    ignore: list[str] | None = None,
    include: list[str] | None = None,
    use_gitignore: bool = True,
    gitignore_paths: list[str] | None = None,
    stream: bool = False,
    timeout_s: float | None = None,
    ctx: Context | None = None,
) -> str:
    """Use Qwen 3.5 9B for standard code generation, refactoring, and routine syntax tasks.

    Supports files, directories, and globs in `file_paths` with `.gitignore` discovery (`use_gitignore=True`), custom `gitignore_paths`, and `include > ignore` precedence.
    Limits: 16384 context (~50K chars), 6144 max_tokens (2048 thinking budget + 4096 answer headroom). Timeout: 150s.
    """
    full_prompt, err = _build_prompt_with_files(
        prompt,
        file_paths,
        max_total_chars=50_000,
        ignore=ignore,
        include=include,
        use_gitignore=use_gitignore,
        gitignore_paths=gitignore_paths,
    )
    if err:
        return err

    system_prompt = "You are an expert software engineer. Provide clean, efficient, production-grade code."
    raw = query_llama(
        model="coder",
        system_prompt=system_prompt,
        prompt=full_prompt,
        max_tokens=6144,
        timeout=150,
        stream=stream,
        timeout_s=timeout_s,
        ctx=ctx,
    )
    return clean_mcp_output(raw)


_READONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    idempotent_hint=True,
    open_world_hint=False,
)
_INFERENCE_ANNOTATIONS = ToolAnnotations(
    read_only_hint=False,
    idempotent_hint=False,
    open_world_hint=False,
)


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


def ask_coder_long(
    prompt: str,
    file_paths: list[str] | None = None,
    ignore: list[str] | None = None,
    include: list[str] | None = None,
    use_gitignore: bool = True,
    gitignore_paths: list[str] | None = None,
    stream: bool = False,
    timeout_s: float | None = None,
    ctx: Context | None = None,
) -> str:
    """Use Qwen 3.5 9B with a 32K context window for multi-file codebase analysis and architectural debugging."""
    full_prompt, err = _build_prompt_with_files(
        prompt,
        file_paths,
        max_total_chars=100_000,
        ignore=ignore,
        include=include,
        use_gitignore=use_gitignore,
        gitignore_paths=gitignore_paths,
    )
    if err:
        return err
    raw = query_llama(
        model="coder-long",
        system_prompt="You are a senior software engineer analysing a multi-file codebase. Be thorough, precise, and cite exact file paths and symbols.",
        prompt=full_prompt,
        max_tokens=6144,
        timeout=300,
        stream=stream,
        timeout_s=timeout_s,
        ctx=ctx,
    )
    cleaned = clean_mcp_output(raw)
    if file_paths:
        files, _ = _expand_target_files(
            file_paths,
            ignore=ignore,
            include=include,
            use_gitignore=use_gitignore,
            gitignore_paths=gitignore_paths,
        )
        total_files = len(files)
        included_count = full_prompt.count("<file path=")
        omitted = [str(f) for f in files[included_count:]] if included_count < total_files else []
        footer = f"\n\n[Context Budget: {included_count}/{total_files} files included, {len(full_prompt)} chars]"
        if omitted:
            footer += f" Omitted: {', '.join(omitted[:5])}"
        return cleaned + footer
    return cleaned


def ask_vision(
    prompt: str,
    image_paths: list[str] | str,
    stream: bool = False,
    timeout_s: float | None = None,
    ctx: Context | None = None,
) -> str:
    """Use Qwen 3.5 4B Vision for rapid UI inspection, screenshot reading, and OCR."""
    paths = [image_paths] if isinstance(image_paths, str) else list(image_paths)
    uris = [_encode_image_data_uri(p) for p in paths]
    raw = query_llama(
        model="vision",
        system_prompt="You are a fast, accurate vision assistant. Describe what you see clearly and concisely.",
        prompt=prompt,
        max_tokens=2048,
        timeout=120,
        image_data_uris=uris,
        stream=stream,
        timeout_s=timeout_s,
        ctx=ctx,
    )
    return clean_mcp_output(raw)


def ask_vision_deep(
    prompt: str,
    image_paths: list[str] | str,
    stream: bool = False,
    timeout_s: float | None = None,
    ctx: Context | None = None,
) -> str:
    """Use Qwen 3.5 9B Vision for complex visual reasoning, diagrams, and dense UI analysis."""
    paths = [image_paths] if isinstance(image_paths, str) else list(image_paths)
    uris = [_encode_image_data_uri(p) for p in paths]
    raw = query_llama(
        model="vision-deep",
        system_prompt="You are a thorough visual reasoning assistant. Analyse diagrams, layouts, and text in detail.",
        prompt=prompt,
        max_tokens=4096,
        timeout=240,
        image_data_uris=uris,
        stream=stream,
        timeout_s=timeout_s,
        ctx=ctx,
    )
    return clean_mcp_output(raw)


def ask_reasoner(
    prompt: str,
    file_paths: list[str] | None = None,
    ignore: list[str] | None = None,
    include: list[str] | None = None,
    use_gitignore: bool = True,
    gitignore_paths: list[str] | None = None,
    stream: bool = False,
    timeout_s: float | None = None,
    ctx: Context | None = None,
) -> str:
    """Use DeepSeek-R1-Distill-Qwen-7B for deep mathematical, algorithmic, and logical reasoning."""
    full_prompt, err = _build_prompt_with_files(
        prompt,
        file_paths,
        ignore=ignore,
        include=include,
        use_gitignore=use_gitignore,
        gitignore_paths=gitignore_paths,
    )
    if err:
        return err
    raw = query_llama(
        model="reasoner",
        system_prompt="You are a rigorous mathematical and algorithmic reasoner. Verify every step carefully.",
        prompt=full_prompt,
        max_tokens=4096,
        timeout=240,
        stream=stream,
        timeout_s=timeout_s,
        ctx=ctx,
    )
    return clean_mcp_output(raw)


def ask_analyst(
    prompt: str,
    file_paths: list[str] | None = None,
    ignore: list[str] | None = None,
    include: list[str] | None = None,
    use_gitignore: bool = True,
    gitignore_paths: list[str] | None = None,
    stream: bool = False,
    timeout_s: float | None = None,
    ctx: Context | None = None,
) -> str:
    """Use Gemma-3-12B-IT for deep technical analysis, auditing, and nuanced prose."""
    full_prompt, err = _build_prompt_with_files(
        prompt,
        file_paths,
        ignore=ignore,
        include=include,
        use_gitignore=use_gitignore,
        gitignore_paths=gitignore_paths,
    )
    if err:
        return err
    raw = query_llama(
        model="analyst",
        system_prompt="You are a senior technical analyst. Provide structured, thorough, and objective analysis.",
        prompt=full_prompt,
        max_tokens=4096,
        timeout=240,
        stream=stream,
        timeout_s=timeout_s,
        ctx=ctx,
    )
    return clean_mcp_output(raw)


def ask_generalist(
    prompt: str,
    file_paths: list[str] | None = None,
    ignore: list[str] | None = None,
    include: list[str] | None = None,
    use_gitignore: bool = True,
    gitignore_paths: list[str] | None = None,
    stream: bool = False,
    timeout_s: float | None = None,
    ctx: Context | None = None,
) -> str:
    """Use Qwen 3.5 9B for general-purpose writing, documentation, and synthesis."""
    full_prompt, err = _build_prompt_with_files(
        prompt,
        file_paths,
        ignore=ignore,
        include=include,
        use_gitignore=use_gitignore,
        gitignore_paths=gitignore_paths,
    )
    if err:
        return err
    raw = query_llama(
        model="generalist",
        system_prompt="You are a helpful, concise technical writer and generalist assistant.",
        prompt=full_prompt,
        max_tokens=4096,
        timeout=180,
        stream=stream,
        timeout_s=timeout_s,
        ctx=ctx,
    )
    return clean_mcp_output(raw)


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
) -> tuple[str, str | None]:
    """Pack Tier 1 (file_slices), Tier 2 (search_query), and Tier 3 (hybrid-ranked file_paths) within token_budget."""
    from llama_mcp_bridge.discovery import (
        build_file_slices_context,
        rank_sections_hybrid,
        search_keyword_slices,
        split_structural_sections,
    )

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

    # Tier 1: file_slices
    if file_slices:
        try:
            t1_ctx, _ = build_file_slices_context(file_slices, max_total_chars=max_total_chars)
        except ValueError as exc:
            return "", f"Error: {exc}"
        if t1_ctx:
            t1_toks = _count_tokens_or_chars(t1_ctx, server_url, api_key, _probe_state=probe_state)
            if used_ctx_tokens + t1_toks <= eff_budget or not t1_parts:
                t1_parts.append(t1_ctx)
                used_ctx_tokens += t1_toks
                _record_ranges_from_ctx(t1_ctx)

    # Tier 2: search_query
    if search_query and used_ctx_tokens < eff_budget:
        roots = [Path(p).expanduser() for p in file_paths] if file_paths else [Path(".")]
        t2_ctx, _ = search_keyword_slices(
            search_query,
            roots,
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

    # Tier 3: hybrid BM25 + optional /v1/embeddings RRF sections from file_paths
    if file_paths and used_ctx_tokens < eff_budget:
        sections = []
        for raw_p in file_paths:
            p = Path(raw_p).expanduser()
            if p.is_file():
                try:
                    txt = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                sections.extend(split_structural_sections(str(p), txt))
        ranked = rank_sections_hybrid(
            prompt,
            sections,
            embeddings_enabled=use_embeddings,
            server_url=server_url,
            embeddings_model=embeddings_model,
            api_key=api_key,
        )
        for sec in ranked:
            if _overlaps_seen(Path(sec.rel_path), sec.start_line, sec.end_line):
                continue
            numbered = "\n".join(
                f"{ln:4d} | {line}"
                for ln, line in enumerate(sec.text.splitlines(), start=sec.start_line)
            ).replace("</file_slice>", "&lt;/file_slice&gt;")
            block = f'<file_slice path="{sec.rel_path}" lines="{sec.start_line}-{sec.end_line}">\n{numbered}\n</file_slice>'
            b_toks = _count_tokens_or_chars(block, server_url, api_key, _probe_state=probe_state)
            if used_ctx_tokens + b_toks > eff_budget:
                break
            t3_parts.append(block)
            used_ctx_tokens += b_toks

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
    prompt: Annotated[str, Field(description="User prompt to send to the preset.")],
    system_prompt: Annotated[str | None, Field(description="Optional system prompt override (defaults to models.ini or built-in persona).")] = None,
    show_thinking: Annotated[bool | None, Field(description="Optional override to preserve <think> reasoning in output (forced False when json_schema is set).")] = None,
    file_paths: Annotated[list[str] | None, Field(description="Optional files, directories, or globs to attach.")] = None,
    file_slices: Annotated[list[str] | None, Field(description="Optional 'path:line' or 'path:start-end' slices prepended ahead of file_paths.")] = None,
    search_query: Annotated[str | None, Field(description="Optional keyword query to locate matching code/doc slices via adaptive_window expansion.")] = None,
    use_embeddings: Annotated[bool, Field(description="Optional flag to fuse /v1/embeddings semantic ranks with BM25 via RRF.")] = False,
    image_path: Annotated[str | None, Field(description="Optional single image path for vision presets.")] = None,
    image_paths: Annotated[list[str] | None, Field(description="Optional list of image paths for vision presets.")] = None,
    render_paths: Annotated[list[str] | None, Field(description="Optional .pdf/.svg/.mmd paths rendered ephemerally to PNGs for vision presets.")] = None,
    audio_path: Annotated[str | None, Field(description="Optional single audio file path for audio-capable presets.")] = None,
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
    overflow_strategy: Annotated[
        Literal["truncate", "chunk", "error"],
        Field(description="Context overflow handling: truncate (default), chunk, or error."),
    ] = "truncate",
    ctx: Context | None = None,
) -> str:
    """Run a single prompt (with optional workspace files, images, JSON schema, or SSE streaming) against any configured [preset].

    When to use: Any single-prompt inference task—file-grounded analysis (file_paths + overflow_strategy), vision queries (image_path/image_paths), structured JSON (json_schema), or custom [preset] calls.
    When NOT to use: Running 2+ independent prompts against the same preset in parallel (use ask_batch), or preloading/unloading without inference (use warmup_model / unload_model).
    Behavior: Ranks file_paths by BM25 relevance against prompt, budgets context via POST /tokenize, starts llama-server automatically when offline if configured, and returns an Error:-prefixed string (or falls back to digest on OOM if enabled) on failure. Input files are read-only, while output_path writes workspace-bounded artifacts.
    """
    from llama_mcp_bridge.presets import resolve_preset_metadata

    cfg = load_config()
    if not _is_preset_allowed(preset, cfg):
        return f"Error: Access denied for preset '{preset}' (not in allowed_presets)."
    emb_err = _check_not_embedding_only(cfg.models_ini, preset)
    if emb_err:
        return emb_err
    meta = resolve_preset_metadata(
        cfg.models_ini, preset, system_prompt=system_prompt, show_thinking=show_thinking
    )
    effective_system_prompt = str(meta["system_prompt"])
    effective_show_thinking = False if json_schema is not None else bool(meta["show_thinking"])
    server_url = f"http://{cfg.host}:{cfg.port}"
    is_audio_out = "audio" in [str(m).strip().lower() for m in meta.get("modalities_out", [])]
    workspace_root = Path(getattr(cfg, "workspace_dir", "") or (Path(cfg.models_dir).parent if cfg.models_dir else Path.cwd()))

    safe_out_path: Path | None = None
    if output_path is not None or is_audio_out:
        from llama_mcp_bridge.discovery import resolve_safe_output_path

        raw_out = output_path if output_path is not None else f".llama-mcp/outputs/{preset}-{int(time.time())}.wav"
        try:
            safe_out_path = resolve_safe_output_path(raw_out, workspace_root)
        except ValueError as exc:
            return f"Error: {exc}"

    if is_audio_out and safe_out_path is not None:
        return _query_llama_tts(preset, prompt, safe_out_path, timeout_s=timeout_s)

    image_uris: list[str] | None = None
    if image_path or image_paths:
        vis_err = _validate_vision_preset_preflight(cfg.models_ini, preset, meta)
        if vis_err:
            return vis_err
        image_uris, img_err = _collect_image_uris(image_path=image_path, image_paths=image_paths)
        if img_err:
            return img_err

    if render_paths:
        vis_err = _validate_vision_preset_preflight(cfg.models_ini, preset, meta)
        if vis_err:
            return vis_err
        from llama_mcp_bridge.discovery import render_ephemeral_images

        try:
            with render_ephemeral_images(render_paths) as rendered_pngs:
                rendered_uris = [_encode_image_data_uri(str(png)) for png in rendered_pngs]
                image_uris = [*(image_uris or []), *rendered_uris]
        except (ValueError, RuntimeError, OSError) as exc:
            return f"Error: {exc}"

    audio_parts: list[dict[str, Any]] | None = None
    if audio_path or audio_paths:
        audio_err = _validate_audio_preset_preflight(cfg.models_ini, preset, meta)
        if audio_err:
            return audio_err
        from llama_mcp_bridge.discovery import encode_audio_parts

        try:
            audio_parts = encode_audio_parts(audio_path=audio_path, audio_paths=audio_paths)
        except ValueError as exc:
            return f"Error: {exc}"

    if (file_slices or search_query or file_paths) and overflow_strategy != "chunk":
        preset_ctx_size = _resolve_preset_ctx_size(cfg.models_ini, preset)
        token_budget = max(512, min(cfg.max_total_chars // 4, preset_ctx_size - max_tokens - 256))
        full_prompt, tier_err = _assemble_tiered_context(
            prompt=prompt,
            file_slices=file_slices,
            search_query=search_query,
            file_paths=file_paths,
            search_backend=cfg.search_backend,
            ignore=ignore,
            max_total_chars=cfg.max_total_chars,
            token_budget=token_budget,
            server_url=server_url,
            api_key=cfg.api_key,
            use_embeddings=use_embeddings,
            embeddings_model=cfg.embeddings_preset,
            system_prompt=effective_system_prompt,
            max_tokens=max_tokens,
            preset_ctx_size=preset_ctx_size,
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
    if file_slices:
        from llama_mcp_bridge.discovery import build_file_slices_context

        try:
            slice_prefix, _ = build_file_slices_context(file_slices, max_total_chars=cfg.max_total_chars)
        except ValueError as exc:
            return f"Error: {exc}"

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
    from llama_mcp_bridge.presets import resolve_preset_metadata

    config = load_config()
    meta = resolve_preset_metadata(
        config.models_ini, preset, system_prompt=system_prompt, show_thinking=show_thinking
    )
    effective_system_prompt = str(meta["system_prompt"])
    effective_show_thinking = False if json_schema.strip() else bool(meta["show_thinking"])
    if not _is_preset_allowed(preset, config):
        return json.dumps({"error": f"Access denied for preset '{preset}' (not in allowed_presets)."})
    emb_err = _check_not_embedding_only(config.models_ini, preset)
    if emb_err:
        return json.dumps({"error": emb_err})
    if not prompts:
        return json.dumps({"preset": preset, "parallel": 1, "results": []})

    parsed_schema: dict[str, Any] | None = None
    if json_schema and json_schema.strip():
        try:
            loaded = json.loads(json_schema)
            if isinstance(loaded, dict):
                parsed_schema = loaded
        except json.JSONDecodeError as exc:
            return json.dumps({"error": f"Invalid json_schema: {exc}"})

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
    workspace_root = Path(getattr(config, "workspace_dir", "") or (Path(config.models_dir).parent if config.models_dir else Path.cwd()))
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


_BUILTIN_TOOL_MAP = {
    "digest": ask_digest,
    "coder-fast": ask_coder_fast,
    "coder": ask_coder,
    "coder-long": ask_coder_long,
    "vision": ask_vision,
    "vision-deep": ask_vision_deep,
    "reasoner": ask_reasoner,
    "analyst": ask_analyst,
    "generalist": ask_generalist,
}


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
            ("tool:get_bridge_status", "tool:ask_preset", "tool:ask_batch", "tool:warmup_model", "tool:unload_model")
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
