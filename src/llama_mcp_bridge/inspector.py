"""Bounded read-only workspace inspection loop for ask_preset(inspect_mode=True)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from llama_mcp_bridge.discovery import run_semantic_search
from llama_mcp_bridge.sandbox import (
    SandboxViolationError,
    build_ignore_matcher,
    resolve_sandbox_path,
)

_INSPECT_SYSTEM_ADDENDUM = (
    "You have bounded read-only workspace inspection tools. "
    "To request an action, respond with ONLY a single JSON object:\n"
    '- {"action": "read_slice", "path": "relative/path.py", "start_line": 1, "end_line": 80}\n'
    '- {"action": "list_dir", "path": "."}\n'
    '- {"action": "search_code", "query": "symbol_or_topic", "paths": ["."], "top_k": 5}\n'
    'When you have enough evidence, respond with {"action": "final", "answer": "..."} or plain final text.'
)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_XML_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([a-zA-Z0-9_]+)>(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_XML_PARAM_RE = re.compile(
    r"<parameter=([a-zA-Z0-9_]+)>(.*?)</parameter>",
    re.DOTALL,
)
_ALLOWED_ACTIONS = {"final", "read_slice", "list_dir", "search_code"}


def _parse_xml_tool_call(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse an XML <tool_call><function=...>...</function></tool_call> block."""
    xml_m = _XML_TOOL_CALL_RE.search(text)
    if not xml_m:
        return None, "Malformed <tool_call> XML block; emit a single JSON action object or plain final text."
    func_name = xml_m.group(1).strip()
    if func_name not in _ALLOWED_ACTIONS:
        return None, f"Unknown action {func_name!r}; allowed: read_slice, list_dir, search_code, final."
    obj: dict[str, Any] = {"action": func_name}
    for pm in _XML_PARAM_RE.finditer(xml_m.group(2)):
        key = pm.group(1).strip()
        val = pm.group(2).strip()
        if key in {"start_line", "end_line", "top_k"} and val.isdigit():
            obj[key] = int(val)
        elif key == "paths" and val.startswith("["):
            try:
                parsed = json.loads(val)
                obj[key] = parsed if isinstance(parsed, list) else [val]
            except json.JSONDecodeError:
                obj[key] = [val]
        elif key == "path" and func_name == "search_code" and "paths" not in obj:
            obj["paths"] = [val]
        else:
            obj[key] = val
    return obj, None


def _parse_action(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a JSON or XML tool_call action; returns (action_obj, error_msg) or (None, None) for prose."""
    text = raw.strip()
    if "<tool_call>" in text:
        return _parse_xml_tool_call(text)
    m = _JSON_FENCE_RE.search(text)
    candidate = m.group(1) if m else text
    if not candidate.startswith("{"):
        return None, None
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError as exc:
        if '"action"' in candidate:
            return None, f"Malformed JSON action ({exc}); emit valid JSON or plain final text."
        return None, None
    if not isinstance(obj, dict) or "action" not in obj:
        return None, None
    action_val = obj.get("action")
    if not isinstance(action_val, str) or action_val not in _ALLOWED_ACTIONS:
        return None, f"Unknown action {obj.get('action')!r}; allowed: read_slice, list_dir, search_code, final."
    return obj, None


def run_bounded_inspection(
    prompt: str,
    *,
    query_fn: Callable[[str], str],
    final_query_fn: Callable[[str], str] | None = None,
    sandbox_root: Path,
    models_ini: Path | str | None = None,
    server_url: str = "",
    api_key: str = "",
    max_steps: int = 4,
    max_inspection_chars: int = 24000,
    max_file_bytes: int = 1_048_576,
    use_embeddings: bool = False,
    include: Sequence[str] | None = None,
    ignore: Sequence[str] | None = None,
    gitignore_paths: Sequence[str] | None = None,
    use_gitignore: bool = True,
) -> str:
    """Execute a bounded read-only inspection loop within sandbox_root."""
    eff_steps = max(1, min(6, max_steps))
    sb = sandbox_root.expanduser().resolve()
    matcher = build_ignore_matcher(
        sandbox_root=sb,
        use_gitignore=use_gitignore,
        gitignore_paths=gitignore_paths,
        ignore=ignore,
        include=include,
    )

    seen_slices: set[tuple[Path, int, int]] = set()
    observations: list[str] = []
    total_chars = 0

    for step in range(1, eff_steps + 1):
        obs_block = "\n\n".join(observations)
        step_prompt = (
            f"{_INSPECT_SYSTEM_ADDENDUM}\n\n"
            f"Task: {prompt}\n"
            f"Step: {step}/{eff_steps}\n"
        )
        if obs_block:
            step_prompt += f"\nGathered Observations:\n{obs_block}\n"

        reply = query_fn(step_prompt)
        action_obj, parse_err = _parse_action(reply)
        if parse_err:
            err_obs = f"Observation (protocol error): {parse_err}"
            remaining = max_inspection_chars - total_chars
            if remaining <= 0:
                break
            err_obs = err_obs[:remaining]
            observations.append(err_obs)
            total_chars += len(err_obs)
            continue
        if action_obj is None:
            return reply

        action = action_obj["action"]
        if action == "final":
            ans = str(action_obj.get("answer", "")).strip()
            if ans:
                return ans
            break

        obs_text = ""
        if action == "read_slice":
            raw_path = str(action_obj.get("path", "")).strip()
            try:
                resolved = resolve_sandbox_path(raw_path, sb)
                if matcher(resolved, False):
                    obs_text = f"Observation (read_slice {raw_path}): Error — path is ignored by policy."
                elif not resolved.is_file():
                    obs_text = f"Observation (read_slice {raw_path}): Error — file not found."
                elif resolved.suffix.lower() in {
                    ".gguf", ".bin", ".safetensors", ".pt", ".pth", ".onnx", ".ggml",
                    ".so", ".dll", ".dylib", ".o", ".a", ".exe", ".zip", ".tar",
                    ".gz", ".xz", ".7z", ".pdf", ".png", ".jpg", ".jpeg", ".webp",
                    ".mp3", ".wav", ".flac",
                }:
                    obs_text = f"Observation (read_slice {raw_path}): Error: Binary/model file skipped ({resolved.suffix})."
                elif max_file_bytes > 0 and resolved.stat().st_size > max_file_bytes:
                    obs_text = f"Observation (read_slice {raw_path}): Error — file exceeds {max_file_bytes} byte limit."
                else:
                    with resolved.open("rb") as fh:
                        head = fh.read(4096)
                    if b"\x00" in head:
                        obs_text = f"Observation (read_slice {raw_path}): Error: Binary file skipped (contains NUL bytes)."
                    else:
                        s_line = max(1, int(action_obj.get("start_line", 1)))
                        e_line = max(s_line, min(s_line + 199, int(action_obj.get("end_line", s_line + 79))))
                        lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
                        if s_line > len(lines):
                            obs_text = (
                                f"Observation (read_slice {raw_path}): Error: start_line {s_line} "
                                f"exceeds file length ({len(lines)} lines)."
                            )
                        else:
                            key = (resolved, s_line, e_line)
                            if key in seen_slices:
                                obs_text = (
                                    f"Observation (read_slice {raw_path}:{s_line}-{e_line}): "
                                    "Duplicate slice already read; choose another range or emit final answer."
                                )
                            else:
                                seen_slices.add(key)
                                ce = min(len(lines), e_line)
                                numbered = "\n".join(
                                    f"{ln:4d} | {lines[ln - 1]}" for ln in range(s_line, ce + 1)
                                ).replace("</file_slice>", "&lt;/file_slice&gt;")
                                obs_text = f'<file_slice path="{resolved}" lines="{s_line}-{ce}">\n{numbered}\n</file_slice>'
            except (SandboxViolationError, ValueError, OSError) as exc:
                obs_text = f"Observation (read_slice {raw_path}): Error — {exc}"

        elif action == "list_dir":
            raw_path = str(action_obj.get("path", ".")).strip() or "."
            try:
                resolved = resolve_sandbox_path(raw_path, sb)
                if not resolved.is_dir():
                    obs_text = f"Observation (list_dir {raw_path}): Error — not a directory."
                else:
                    entries: list[str] = []
                    for child in sorted(resolved.iterdir(), key=lambda p: p.name):
                        if child.is_symlink():
                            try:
                                resolve_sandbox_path(child, sb)
                            except SandboxViolationError:
                                continue
                        if matcher(child, child.is_dir()):
                            continue
                        entries.append(f"{child.name}/" if child.is_dir() else child.name)
                        if len(entries) >= 100:
                            break
                    obs_text = f"Observation (list_dir {raw_path}):\n" + "\n".join(entries)
            except (SandboxViolationError, ValueError, OSError) as exc:
                obs_text = f"Observation (list_dir {raw_path}): Error — {exc}"

        elif action == "search_code":
            q = str(action_obj.get("query", "")).strip()
            raw_paths = action_obj.get("paths") or ["."]
            top_k = max(1, min(10, int(action_obj.get("top_k", 5))))
            try:
                res = run_semantic_search(
                    q,
                    [str(p) for p in raw_paths],
                    sandbox_root=sb,
                    models_ini=models_ini,
                    server_url=server_url,
                    api_key=api_key,
                    top_k=top_k,
                    use_embeddings=use_embeddings,
                    include=include,
                    ignore=ignore,
                    gitignore_paths=gitignore_paths,
                    use_gitignore=use_gitignore,
                    max_chars=4000,
                )
                obs_text = f"Observation (search_code {q!r}):\n{json.dumps(res['results'], indent=2)}"
            except (SandboxViolationError, ValueError, OSError) as exc:
                obs_text = f"Observation (search_code {q!r}): Error — {exc}"

        remaining = max(0, max_inspection_chars - total_chars)
        per_obs_cap = min(remaining, max(1200, max_inspection_chars // 2))
        if len(obs_text) > per_obs_cap:
            obs_text = obs_text[:per_obs_cap]
        if obs_text:
            observations.append(obs_text)
            total_chars += len(obs_text)
        if total_chars >= max_inspection_chars:
            break

    # Final synthesis call after hitting max_steps or observation budget
    final_prompt = (
        f"Task: {prompt}\n\n"
        f"Gathered Observations:\n{chr(10).join(observations)}\n\n"
        "Inspection budget reached. Provide your final answer now based on the gathered evidence."
    )
    synth_fn = final_query_fn or query_fn
    final_reply = synth_fn(final_prompt)
    final_obj, _ = _parse_action(final_reply)
    if final_obj and final_obj.get("action") == "final":
        return str(final_obj.get("answer", "")).strip() or final_reply
    return final_reply
