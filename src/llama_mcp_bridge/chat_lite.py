"""Pure-Python stateful chat-lite session engine and 4-stage context shrinking."""

from __future__ import annotations

import builtins
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from llama_mcp_bridge.config import load_config
from llama_mcp_bridge.http_resilience import build_auth_headers, post_json_with_error_classification
from llama_mcp_bridge.hygiene import clean_mcp_output
from llama_mcp_bridge.paths import atomic_write_text
from llama_mcp_bridge.supervisor import LlamaSupervisor

__all__ = [
    "ChatMessage",
    "ChatSession",
    "delete_session",
    "drop_oldest_turns",
    "estimate_message_tokens",
    "hard_truncate_latest",
    "list_sessions",
    "main",
    "prune_old_tool_outputs",
    "reset_session",
    "resolve_session_path",
    "shrink_messages_to_budget",
    "summarize_middle_turns",
    "validate_session_id",
]

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def validate_session_id(session_id: str) -> str:
    """Validate a session_id against path-traversal, separators, and null bytes."""
    if not isinstance(session_id, str) or "\x00" in session_id:
        raise ValueError("Invalid session_id: must be a non-empty string without null bytes.")
    cleaned = session_id.strip()
    if not cleaned or cleaned in {".", ".."} or not _SESSION_ID_RE.match(cleaned):
        raise ValueError(f"Invalid session_id {session_id!r}: must match ^[A-Za-z0-9._-]+$.")
    return cleaned


def resolve_session_path(workspace: Path, session_id: str) -> Path:
    """Resolve <workspace>/sessions/<session_id>.json with symlink and escape guards."""
    safe_id = validate_session_id(session_id)
    sessions_dir = workspace / "sessions"
    if sessions_dir.is_symlink():
        raise ValueError(f"Refusing symlinked sessions directory: {sessions_dir}")
    sessions_dir.mkdir(parents=True, exist_ok=True)
    session_file = sessions_dir / f"{safe_id}.json"
    if session_file.is_symlink():
        raise ValueError(f"Refusing symlinked session file: {session_file}")
    if session_file.resolve().parent != sessions_dir.resolve():
        raise ValueError(f"Session path escapes sessions directory: {session_file}")
    return session_file


@dataclass
class ChatMessage:
    """Single turn in a stateful chat-lite session."""

    role: str
    content: str
    pinned: bool = False
    tool_call_id: str | None = None


def estimate_message_tokens(msg: ChatMessage) -> int:
    """Estimate token count for a ChatMessage (~4 chars/token + framing)."""
    return max(4, (len(msg.content) + 3) // 4 + 4)


def _total_tokens(messages: list[ChatMessage]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


def prune_old_tool_outputs(messages: list[ChatMessage], *, keep_recent: int = 4) -> list[ChatMessage]:
    """Stage 1: Collapse tool outputs older than the recent turn window."""
    cutoff = max(0, len(messages) - keep_recent)
    out: list[ChatMessage] = []
    for idx, msg in enumerate(messages):
        if idx < cutoff and msg.role == "tool" and not msg.pinned:
            out.append(ChatMessage(role="tool", content="[pruned tool output]", tool_call_id=msg.tool_call_id))
        else:
            out.append(msg)
    return out


def summarize_middle_turns(messages: list[ChatMessage], *, keep_recent: int = 4) -> list[ChatMessage]:
    """Stage 2: Deterministically compress non-pinned middle turns into a compact summary."""
    if len(messages) <= keep_recent + 2:
        return list(messages)
    cutoff = max(0, len(messages) - keep_recent)
    head_pinned: list[ChatMessage] = []
    middle: list[ChatMessage] = []
    for idx, msg in enumerate(messages[:cutoff]):
        if msg.pinned or (idx == 0 and msg.role == "system"):
            head_pinned.append(msg)
        else:
            middle.append(msg)
    if len(middle) <= 1:
        return list(messages)
    snippets = [f"{m.role}: {m.content[:60].replace(chr(10), ' ')}" for m in middle[:6]]
    summary = ChatMessage(
        role="system",
        content=f"[Summary of {len(middle)} earlier turns: " + " | ".join(snippets) + "]",
    )
    return head_pinned + [summary] + messages[cutoff:]


def drop_oldest_turns(messages: list[ChatMessage], *, max_tokens: int) -> list[ChatMessage]:
    """Stage 3: Evict oldest non-pinned turns FIFO until within max_tokens."""
    out = list(messages)
    while _total_tokens(out) > max_tokens and len(out) > 1:
        drop_idx = next(
            (i for i, m in enumerate(out[:-1]) if not m.pinned and m.role != "system"),
            None,
        )
        if drop_idx is None:
            drop_idx = next((i for i in range(len(out) - 1) if not out[i].pinned), None)
        if drop_idx is None:
            break
        out.pop(drop_idx)
    return out


def hard_truncate_latest(messages: list[ChatMessage], *, max_tokens: int) -> list[ChatMessage]:
    """Stage 4: Safety clamp on an oversized latest message."""
    if not messages or _total_tokens(messages) <= max_tokens:
        return list(messages)
    out = list(messages)
    other_tokens = _total_tokens(out[:-1])
    remaining_tokens = max(8, max_tokens - other_tokens)
    max_chars = max(16, (remaining_tokens - 4) * 4)
    latest = out[-1]
    marker = "... [truncated]"
    if len(latest.content) > max_chars:
        keep = max(0, max_chars - len(marker))
        out[-1] = ChatMessage(
            role=latest.role,
            content=latest.content[:keep] + marker,
            pinned=latest.pinned,
            tool_call_id=latest.tool_call_id,
        )
    return out


def shrink_messages_to_budget(
    messages: list[ChatMessage],
    *,
    max_tokens: int,
    keep_recent: int = 4,
) -> list[ChatMessage]:
    """Run the 4-stage context shrinking pipeline until within max_tokens."""
    cur = list(messages)
    if _total_tokens(cur) <= max_tokens:
        return cur
    cur = prune_old_tool_outputs(cur, keep_recent=keep_recent)
    if _total_tokens(cur) <= max_tokens:
        return cur
    cur = summarize_middle_turns(cur, keep_recent=keep_recent)
    if _total_tokens(cur) <= max_tokens:
        return cur
    cur = drop_oldest_turns(cur, max_tokens=max_tokens)
    if _total_tokens(cur) <= max_tokens:
        return cur
    return hard_truncate_latest(cur, max_tokens=max_tokens)


def expand_folder_slices(
    raw_spec: str,
    sandbox_root: Path,
    max_total_chars: int = 24000,
) -> list[tuple[str, int, int, str]]:
    """Expand ``<folder[:start-end]>`` using sandboxed ``.gitignore``-filtered discovery, smallest-first."""
    from llama_mcp_bridge.dict_interner import compute_snippet_minihash
    from llama_mcp_bridge.discovery import _expand_target_files
    from llama_mcp_bridge.sandbox import resolve_sandbox_path

    folder_part, _, range_part = raw_spec.strip().partition(":")
    if not folder_part:
        raise ValueError("Folder path must not be empty.")
    resolved_dir = resolve_sandbox_path(folder_part, sandbox_root)
    if not resolved_dir.is_dir():
        raise FileNotFoundError(f"Not a directory: {resolved_dir}")

    start_line: int | None = None
    end_line: int | None = None
    if range_part:
        s_str, _, e_str = range_part.partition("-")
        start_line = max(1, int(s_str))
        end_line = max(start_line, int(e_str)) if e_str else start_line

    files, err = _expand_target_files([str(resolved_dir)], use_gitignore=True)
    if err or not files:
        return []
    files_sorted = sorted(files, key=lambda p: p.stat().st_size if p.is_file() else 0)
    results: list[tuple[str, int, int, str]] = []
    used_chars = 0
    for fp in files_sorted:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        lo = start_line if start_line is not None else 1
        hi = min(len(lines), end_line) if end_line is not None else max(1, len(lines))
        if lo > max(1, len(lines)):
            continue
        snippet_chars = sum(len(lines[i]) + 1 for i in range(lo - 1, min(hi, len(lines))))
        if used_chars > 0 and used_chars + snippet_chars > max_total_chars:
            break
        used_chars += snippet_chars
        rel = str(fp.relative_to(sandbox_root.resolve())) if fp.resolve().is_relative_to(sandbox_root.resolve()) else str(fp)
        mhash = compute_snippet_minihash(fp, lo, hi)
        results.append((rel, lo, hi, mhash))
    return results


@dataclass
class ChatSession:
    """Stateful chat-lite session persisted atomically under <workspace>/sessions/."""

    workspace: Path
    session_id: str
    preset: str = "digest"
    ctx_size: int = 8192
    reserve_tokens: int = 1024
    autocompact_target: int | None = None
    ctx_override: int | None = None
    dict_table: dict[str, str] = field(default_factory=dict)
    sandbox_root: str = ""
    last_dict_saved_tokens: int = 0
    total_compacted_tokens: int = 0
    messages: list[ChatMessage] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.session_id = validate_session_id(self.session_id)

    @property
    def session_path(self) -> Path:
        return resolve_session_path(self.workspace, self.session_id)

    @classmethod
    def load(
        cls,
        workspace: Path,
        session_id: str,
        *,
        preset: str = "digest",
        system_prompt: str = "",
        ctx_size: int = 8192,
        reserve_tokens: int = 1024,
        models_ini: Path | None = None,
    ) -> ChatSession:
        """Load an existing session from disk or initialise a new one."""
        path = resolve_session_path(workspace, session_id)
        if path.is_file():
            data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            msgs = [ChatMessage(**m) for m in data.get("messages", [])]
            loaded_preset = str(data.get("preset", preset))
            loaded_ctx = int(data.get("ctx_size", ctx_size))
            if models_ini is not None:
                loaded_ctx = _resolve_preset_ctx_size(models_ini, loaded_preset, fallback=loaded_ctx)
            raw_ac = data.get("autocompact_target")
            loaded_ac = int(raw_ac) if isinstance(raw_ac, int) and raw_ac > 0 else None
            raw_ctx_ov = data.get("ctx_override")
            loaded_ctx_ov = int(raw_ctx_ov) if isinstance(raw_ctx_ov, int) and raw_ctx_ov >= 512 else None
            if loaded_ctx_ov is not None:
                loaded_ctx = min(loaded_ctx_ov, loaded_ctx)
            raw_dict = data.get("dict_table")
            loaded_dict = {str(k): str(v) for k, v in raw_dict.items()} if isinstance(raw_dict, dict) else {}
            raw_compacted = data.get("total_compacted_tokens", 0)
            loaded_compacted = int(raw_compacted) if isinstance(raw_compacted, int) and raw_compacted >= 0 else 0
            loaded_sandbox = str(data.get("sandbox_root", "") or "")
            return cls(
                workspace=workspace,
                session_id=session_id,
                preset=loaded_preset,
                ctx_size=loaded_ctx,
                reserve_tokens=int(data.get("reserve_tokens", reserve_tokens)),
                autocompact_target=loaded_ac,
                ctx_override=loaded_ctx_ov,
                dict_table=loaded_dict,
                sandbox_root=loaded_sandbox,
                total_compacted_tokens=loaded_compacted,
                messages=msgs,
            )
        resolved_ctx = _resolve_preset_ctx_size(models_ini, preset, fallback=ctx_size) if models_ini is not None else ctx_size
        msgs = [ChatMessage(role="system", content=system_prompt, pinned=True)] if system_prompt else []
        return cls(
            workspace=workspace,
            session_id=session_id,
            preset=preset,
            ctx_size=resolved_ctx,
            reserve_tokens=reserve_tokens,
            messages=msgs,
        )

    def save(self) -> Path:
        """Redact secrets/PII via hygiene.py and atomically persist session JSON."""
        path = self.session_path
        _vault = getattr(self, "_secret_vault", None)
        sanitised_msgs = [
            ChatMessage(
                role=m.role,
                content=clean_mcp_output(m.content, include_audit_notice=False, secret_vault=_vault),
                pinned=m.pinned,
                tool_call_id=m.tool_call_id,
            )
            for m in self.messages
        ]
        payload = {
            "session_id": self.session_id,
            "preset": self.preset,
            "ctx_size": self.ctx_size,
            "reserve_tokens": self.reserve_tokens,
            "autocompact_target": self.autocompact_target,
            "ctx_override": self.ctx_override,
            "dict_table": self.dict_table,
            "sandbox_root": self.sandbox_root,
            "total_compacted_tokens": self.total_compacted_tokens,
            "messages": [asdict(m) for m in sanitised_msgs],
        }
        atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))
        return path

    def _complete(
        self,
        messages: list[ChatMessage],
        *,
        active_preset: str,
        server_url: str,
        api_key: str,
        timeout_s: float,
        on_token: Any = None,
    ) -> str:
        from llama_mcp_bridge.dict_interner import SessionDictInterner

        interner = SessionDictInterner(self.dict_table)
        dict_res = interner.intern_messages([{"role": m.role, "content": m.content} for m in messages])
        self.dict_table = dict_res.dict_table
        self.last_dict_saved_tokens = dict_res.saved_tokens
        if on_token is not None:
            import requests

            payload_stream = {
                "model": active_preset,
                "messages": dict_res.messages,
                "stream": True,
            }
            try:
                resp_stream = requests.post(
                    f"{server_url.rstrip('/')}/v1/chat/completions",
                    json=payload_stream,
                    headers=build_auth_headers(api_key),
                    timeout=timeout_s,
                    stream=True,
                )
            except requests.RequestException as exc:
                return f"Error: {exc}"
            if getattr(resp_stream, "status_code", 500) >= 400:
                return f"Error: HTTP {getattr(resp_stream, 'status_code', 'unknown')}: {getattr(resp_stream, 'text', '')}"
            chunks: list[str] = []
            for raw_line in resp_stream.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                    delta = ((ev.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                except (ValueError, KeyError, IndexError, TypeError):
                    continue
                if delta:
                    chunks.append(str(delta))
                    on_token(str(delta))
            return clean_mcp_output(
                "".join(chunks),
                include_audit_notice=False,
                secret_vault=getattr(self, "_secret_vault", None),
            )

        payload = {
            "model": active_preset,
            "messages": dict_res.messages,
            "stream": False,
        }
        resp, err = post_json_with_error_classification(
            f"{server_url.rstrip('/')}/v1/chat/completions",
            payload,
            headers=build_auth_headers(api_key),
            timeout=timeout_s,
        )
        if err is not None:
            return f"Error: {err[1]}"
        if resp is None or getattr(resp, "status_code", 500) >= 400:
            code = getattr(resp, "status_code", "unknown")
            text = getattr(resp, "text", "")
            return f"Error: HTTP {code}: {text}"
        try:
            body = resp.json()
            raw_reply = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            return f"Error: malformed upstream JSON: {exc}"
        return clean_mcp_output(
            str(raw_reply),
            include_audit_notice=False,
            secret_vault=getattr(self, "_secret_vault", None),
        )

    def _complete_with_tools(
        self,
        messages: list[ChatMessage],
        *,
        active_preset: str,
        server_url: str,
        api_key: str,
        timeout_s: float,
        registry: Any,
        max_tool_rounds: int = 4,
    ) -> str:
        from llama_mcp_bridge.custom_tools import CustomToolError

        working: list[dict[str, Any]] = [{"role": m.role, "content": m.content} for m in messages]
        openai_tools = _build_openai_tools(registry)
        for _ in range(max(1, max_tool_rounds)):
            payload: dict[str, Any] = {
                "model": active_preset,
                "messages": working,
                "tools": openai_tools,
                "stream": False,
            }
            resp, err = post_json_with_error_classification(
                f"{server_url.rstrip('/')}/v1/chat/completions",
                payload,
                headers=build_auth_headers(api_key),
                timeout=timeout_s,
            )
            if err is not None:
                return f"Error: {err[1]}"
            if resp is None or getattr(resp, "status_code", 500) >= 400:
                code = getattr(resp, "status_code", "unknown")
                text = getattr(resp, "text", "")
                return f"Error: HTTP {code}: {text}"
            try:
                body = resp.json()
                msg = body["choices"][0]["message"]
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                return f"Error: malformed upstream JSON: {exc}"

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return clean_mcp_output(
                    str(msg.get("content") or ""),
                    include_audit_notice=False,
                    secret_vault=getattr(self, "_secret_vault", None),
                )

            working.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tool_calls})
            for tc in tool_calls:
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    if not isinstance(parsed_args, dict):
                        raise TypeError("Tool arguments must be a JSON object.")
                    tool_res = registry.execute(
                        fn_name,
                        parsed_args,
                        workspace_root=self.workspace,
                        global_enabled=bool(getattr(registry, "global_enabled", False)),
                        runtime_opt_in=True,
                        model_initiated=True,
                        consent_fn=getattr(self, "consent_fn", None),
                    )
                except (CustomToolError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
                    tool_res = {"tool": fn_name, "error": str(exc)}
                working.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or ""),
                        "name": fn_name,
                        "content": json.dumps(tool_res),
                    }
                )
        return "Error: exceeded maximum tool-call rounds."

    def send(
        self,
        user_prompt: str,
        *,
        preset: str | None = None,
        server_url: str | None = None,
        api_key: str = "",
        timeout_s: float = 120.0,
        inspect_mode: bool = False,
        sandbox_root: Path | str | None = None,
        max_inspect_steps: int = 4,
        use_embeddings: bool = False,
        models_ini: Path | str | None = None,
        enable_tools: bool = False,
        allowed_tools: list[str] | None = None,
        tools_ini: Path | str | None = None,
        max_tool_rounds: int = 4,
        outbound_prompt: str | None = None,
    ) -> str:
        """Append user turn, shrink context to budget, optionally run bounded inspection, query llama-server, and persist."""
        active_preset = preset or self.preset
        if sandbox_root is not None:
            self.sandbox_root = str(Path(sandbox_root).expanduser().resolve())
        pre_turn_messages = list(self.messages)
        if not any(m.role == "user" for m in self.messages) and user_prompt:
            self.messages.append(ChatMessage(role="user", content=user_prompt, pinned=True))
        else:
            self.messages.append(ChatMessage(role="user", content=user_prompt))

        budget = max(64, self.ctx_size - self.reserve_tokens)
        self.messages = shrink_messages_to_budget(self.messages, max_tokens=budget)
        effective_prompt = outbound_prompt if outbound_prompt is not None else user_prompt
        outbound_messages = (
            self.messages[:-1] + [ChatMessage(role="user", content=effective_prompt)]
            if outbound_prompt is not None and self.messages
            else self.messages
        )

        if server_url is None:
            cfg = load_config()
            sup = LlamaSupervisor(cfg)
            if not sup.ensure_running():
                self.messages = pre_turn_messages
                return "Error: llama-server failed to start."
            server_url = f"http://{cfg.host}:{cfg.port}"
            api_key = api_key or cfg.api_key

        try:
            if inspect_mode:
                from llama_mcp_bridge.inspector import run_bounded_inspection

                sb = Path(sandbox_root).expanduser().resolve() if sandbox_root else self.workspace.resolve()

                def _step_query(step_prompt: str) -> str:
                    step_msgs = self.messages[:-1] + [ChatMessage(role="user", content=step_prompt)]
                    return self._complete(
                        step_msgs,
                        active_preset=active_preset,
                        server_url=server_url or "",
                        api_key=api_key,
                        timeout_s=timeout_s,
                    )

                dirs, files = _list_single_level(sb)
                root_hint = "Root directory entries: " + ", ".join([*(f"{d}/" for d in dirs[:20]), *files[:30]])
                inspect_prompt = f"{root_hint}\n\n{effective_prompt}" if (dirs or files) else effective_prompt

                clean_reply = run_bounded_inspection(
                    inspect_prompt,
                    query_fn=_step_query,
                    final_query_fn=_step_query,
                    sandbox_root=sb,
                    models_ini=models_ini,
                    server_url=server_url or "",
                    api_key=api_key,
                    max_steps=max_inspect_steps,
                    use_embeddings=use_embeddings,
                )
            else:
                if enable_tools:
                    t_ini = Path(tools_ini) if tools_ini is not None else (
                        (Path(models_ini).parent if models_ini is not None else self.workspace) / "tools.ini"
                    )
                    registry = _load_scoped_tools(
                        self.workspace,
                        tools_ini=t_ini,
                        allowed_tools=allowed_tools,
                        preset=active_preset,
                        models_ini=Path(models_ini) if models_ini is not None else None,
                    )
                    if registry.tools:
                        clean_reply = self._complete_with_tools(
                            outbound_messages,
                            active_preset=active_preset,
                            server_url=server_url,
                            api_key=api_key,
                            timeout_s=timeout_s,
                            registry=registry,
                            max_tool_rounds=max_tool_rounds,
                        )
                    else:
                        clean_reply = self._complete(
                            outbound_messages,
                            active_preset=active_preset,
                            server_url=server_url,
                            api_key=api_key,
                            timeout_s=timeout_s,
                        )
                else:
                    clean_reply = self._complete(
                        outbound_messages,
                        active_preset=active_preset,
                        server_url=server_url,
                        api_key=api_key,
                        timeout_s=timeout_s,
                    )
        except Exception:
            self.messages = list(pre_turn_messages)
            raise

        if clean_reply.startswith("Error:"):
            self.messages = list(pre_turn_messages)
            return clean_reply

        if self.dict_table:
            from llama_mcp_bridge.dict_interner import deintern_text

            clean_reply = deintern_text(clean_reply, self.dict_table)

        self.messages.append(ChatMessage(role="assistant", content=clean_reply))
        if self.autocompact_target is not None:
            cur_toks = sum(estimate_message_tokens(m) for m in self.messages)
            if cur_toks > self.autocompact_target:
                self.messages = shrink_messages_to_budget(self.messages, max_tokens=self.autocompact_target)
                after_toks = sum(estimate_message_tokens(m) for m in self.messages)
                if cur_toks > after_toks:
                    self.total_compacted_tokens += cur_toks - after_toks
                if self.dict_table:
                    from llama_mcp_bridge.dict_interner import SessionDictInterner

                    interner = SessionDictInterner(self.dict_table)
                    interner.prune_orphaned_symbols([{"role": m.role, "content": m.content} for m in self.messages])
                    self.dict_table = interner.dict_table
        self.save()
        return clean_reply


def list_sessions(workspace: Path) -> list[str]:
    """Return sorted session_ids stored under <workspace>/sessions/."""
    sessions_dir = workspace / "sessions"
    if not sessions_dir.is_dir() or sessions_dir.is_symlink():
        return []
    return sorted(p.stem for p in sessions_dir.glob("*.json") if p.is_file() and not p.is_symlink())


def reset_session(workspace: Path, session_id: str) -> bool:
    """Clear messages in an existing session while keeping its file."""
    path = resolve_session_path(workspace, session_id)
    if not path.is_file():
        return False
    sess = ChatSession.load(workspace, session_id)
    sess.messages = [m for m in sess.messages if m.pinned and m.role == "system"]
    sess.save()
    return True


def delete_session(workspace: Path, session_id: str) -> bool:  # pare: ignore dedup/similar-signature -- delete_session unlinks file whereas reset_session preserves pinned system messages
    """Delete a persisted session file if it exists."""
    path = resolve_session_path(workspace, session_id)
    if not path.is_file():
        return False
    path.unlink()
    return True


_ORIG_INPUT = builtins.input

_COMMAND_HINTS: dict[str, tuple[str, str]] = {
    "/sessions": ("List/select saved sessions", "[number|id]"),
    "/list": ("Alias for /sessions", "[number|id]"),
    "/switch": ("Switch to session", "<session_id>"),
    "/new": ("Create/switch to new session", "<session_id>"),
    "/preset": ("Show or switch preset", "[name]"),
    "/workspace": ("Switch session workspace", "<path>"),
    "/inspect": ("Toggle workspace inspection", "[on|off]"),
    "/embeddings": ("Toggle hybrid embeddings", "[on|off]"),
    "/ls": ("List one directory level", "[subpath]"),
    "/find": ("Search workspace file paths", "<query>"),
    "/file": ("Fuzzy-match file picker", "[query]"),
    "/unfile": ("Remove queued @file attachments", "[index|path]"),
    "/compress": ("Shrink session history", "[tokens|%]"),
    "/compact": ("Alias for /compress", "[tokens|%]"),
    "/autocompact": ("Auto-compact after turns", "[tokens|%|off]"),
    "/autocompress": ("Alias for /autocompact", "[tokens|%|off]"),
    "/ctx": ("Override or reset session ctx_size", "[tokens|reset]"),
    "/tools": ("List configured custom tools", ""),
    "/tool": ("Manage or run tools.ini tools", "[list|on|off|<name> [json]]"),
    "/sh": ("Run a shell command in cwd", "<command>"),
    "/secrets": ("Manage in-memory session secrets", "<add|list|clear> [path]"),
    "/clear": ("Clear terminal screen (keeps history)", ""),
    "/history": ("Show current session messages", ""),
    "/reset": ("Clear current session messages", ""),
    "/delete": ("Delete a saved session", "<session_id>"),
    "/help": ("Show command help", ""),
    "/quit": ("Exit the TUI", ""),
    "/exit": ("Exit the TUI", ""),
}


def load_tui_folder_state(default_workspace: Path, cwd: Path | None = None) -> dict[str, str]:
    """Load saved {workspace, session_id, preset} for cwd from <default_workspace>/.tui_state.json."""
    state_path = default_workspace / ".tui_state.json"
    if not state_path.is_file():
        return {}
    try:
        data: dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8"))
        entry = data.get(str((cwd or Path.cwd()).resolve()), {})
        return {k: str(v) for k, v in entry.items() if isinstance(v, str)} if isinstance(entry, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_tui_folder_state(
    default_workspace: Path,
    *,
    workspace: Path,
    session_id: str,
    preset: str,
    cwd: Path | None = None,
) -> None:
    """Persist {workspace, session_id, preset} for cwd atomically in <default_workspace>/.tui_state.json."""
    state_path = default_workspace / ".tui_state.json"
    data: dict[str, Any] = {}
    if state_path.is_file():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, json.JSONDecodeError):
            data = {}
    data[str((cwd or Path.cwd()).resolve())] = {
        "workspace": str(workspace),
        "session_id": session_id,
        "preset": preset,
    }
    atomic_write_text(state_path, json.dumps(data, indent=2, ensure_ascii=False))


try:
    from prompt_toolkit.auto_suggest import AutoSuggest as _PTAutoSuggest
    from prompt_toolkit.completion import Completer as _PTCompleter
except ImportError:  # pragma: no cover
    _PTAutoSuggest = object  # type: ignore[assignment,misc]  # -- optional prompt_toolkit fallback stub assignment
    _PTCompleter = object  # type: ignore[assignment,misc]  # -- optional prompt_toolkit fallback stub assignment


def _parse_compact_target(raw: str, ctx_size: int) -> tuple[int, bool]:
    """Parse '2000', '2k', or '25%' into (target_tokens, was_clamped_to_75pct)."""
    s = raw.strip()
    if not s:
        raise ValueError("Empty compaction target.")
    if s.isdigit():
        value = int(s)
    elif s[-1] in ("k", "K") and s[:-1].isdigit():
        value = int(s[:-1]) * 1024
    elif s.endswith("%"):
        try:
            pct = float(s[:-1])
        except ValueError as exc:
            raise ValueError(f"Invalid percentage target: {raw!r}") from exc
        value = int(ctx_size * pct / 100.0)
    else:
        raise ValueError(f"Invalid compaction target {raw!r}; expected tokens (2000, 2k) or percent (25%).")
    if value <= 0:
        raise ValueError(f"Compaction target must be positive: {raw!r}")
    max_target = max(1, int(ctx_size * 0.75))
    if value > max_target:
        return max_target, True
    return value, False


class ChatCompleter(_PTCompleter):
    """Live /command and @path /file completer (works standalone or via prompt_toolkit)."""

    def __init__(self, sandbox_root: Path, *, ctx_size_getter: Any | None = None) -> None:
        self.sandbox_root = sandbox_root
        self._ctx_size_getter = ctx_size_getter

    def _single_level_completions(
        self,
        prefix: str,
        *,
        at_prefix: bool = False,
        dirs_only: bool = False,
    ) -> list[tuple[str, str, int]]:
        if "/" in prefix:
            parent_dir, name_prefix = prefix.rsplit("/", 1)
            rel_base = f"{parent_dir}/"
        else:
            parent_dir, name_prefix = "", prefix
            rel_base = ""
        try:
            dirs, files = _list_single_level(self.sandbox_root, parent_dir)
        except ValueError:
            return []
        np_low = name_prefix.lower()
        start_pos = -(len(prefix) + (1 if at_prefix else 0))
        lead = "@" if at_prefix else ""
        out: list[tuple[str, str, int]] = []
        for d in dirs:
            if d.lower().startswith(np_low):
                out.append((f"{lead}{rel_base}{d}/", "dir", start_pos))
        if not dirs_only:
            for f in files:
                if f.lower().startswith(np_low):
                    out.append((f"{lead}{rel_base}{f}", "file", start_pos))
        return out[:15]

    def get_completion_candidates(self, text: str) -> list[tuple[str, str, int]]:
        """Return (completion_text, description, start_position) tuples for text before cursor."""
        # Check /ls <subpath>
        ls_match = re.search(r"(?:^|\s)/ls\s+([^\s]*)$", text)
        if ls_match:
            return self._single_level_completions(ls_match.group(1), at_prefix=False, dirs_only=True)

        # Check @path anywhere
        at_match = re.search(r"(?:^|\s)@([^\s]*)$", text)
        if at_match:
            raw = at_match.group(1)
            if raw == "" or raw.endswith("/"):
                return self._single_level_completions(raw, at_prefix=True)
            q = raw.lower()
            start_pos = -(len(raw) + 1)
            matches = [f for f in _list_workspace_files(self.sandbox_root) if q in f.lower()][:15]
            return [(f"@{m}", "workspace file", start_pos) for m in matches]

        # Check /file <query>
        file_match = re.search(r"(?:^|\s)/file\s+([^\s]*)$", text)
        if file_match:
            raw = file_match.group(1)
            if raw == "" or raw.endswith("/"):
                return self._single_level_completions(raw, at_prefix=False)
            q = raw.lower()
            start_pos = -len(raw)
            matches = [f for f in _list_workspace_files(self.sandbox_root) if q in f.lower()][:15]
            return [(m, "workspace file", start_pos) for m in matches]

        # Check /compress, /compact, /autocompact, or /autocompress <target>
        compact_match = re.search(r"(?:^|\s)(/compress|/compact|/autocompact|/autocompress)\s+([^\s]*)$", text)
        if compact_match:
            cmd_name = compact_match.group(1).lower()
            prefix = compact_match.group(2).lower()
            start_pos = -len(compact_match.group(2))
            ctx_sz = self._ctx_size_getter() if self._ctx_size_getter is not None else 8192
            max_target = int(ctx_sz * 0.75)
            cands: list[tuple[str, str]] = [
                (label, f"~{val} tok")
                for label, val in (("1k", 1024), ("2k", 2048), ("4k", 4096), ("8k", 8192))
                if val <= max_target
            ]
            cands.extend([(pct, f"{int(ctx_sz * int(pct[:-1]) / 100)} tok") for pct in ("25%", "50%", "75%")])
            if cmd_name in ("/autocompact", "/autocompress"):
                cands.append(("off", "disable auto-compaction"))
            return [(tok, desc, start_pos) for tok, desc in cands if tok.startswith(prefix)]

        ctx_match = re.search(r"(?:^|\s)(/ctx)\s+([^\s]*)$", text)
        if ctx_match:
            prefix = ctx_match.group(2).lower()
            start_pos = -len(ctx_match.group(2))
            ctx_sz = self._ctx_size_getter() if self._ctx_size_getter is not None else 8192
            cands = [
                (label, f"{val} tokens")
                for label, val in (("2k", 2048), ("4k", 4096), ("8k", 8192), ("16k", 16384))
                if val <= ctx_sz
            ]
            cands.append(("reset", "restore preset ctx_size"))
            return [(tok, desc, start_pos) for tok, desc in cands if tok.startswith(prefix)]

        # Check /command at start or after space
        cmd_match = re.search(r"(?:^|\s)(/[^\s]*)$", text)
        if cmd_match:
            prefix = cmd_match.group(1).lower()
            start_pos = -len(cmd_match.group(1))
            return [
                (cmd, desc, start_pos)
                for cmd, (desc, _hint) in _COMMAND_HINTS.items()
                if cmd.startswith(prefix)
            ]
        return []

    def get_completions(self, document: Any, _complete_event: Any) -> Any:
        from prompt_toolkit.completion import Completion

        for text, meta, start_pos in self.get_completion_candidates(document.text_before_cursor):
            yield Completion(text, start_position=start_pos, display_meta=meta)


class ChatAutoSuggest(_PTAutoSuggest):
    """Dim ghost-text argument hints for /commands (Right Arrow to accept)."""

    def get_hint(self, text: str) -> str:
        stripped = text.lstrip()
        if not stripped.startswith("/"):
            return ""
        cmd = stripped.split()[0].lower()
        info = _COMMAND_HINTS.get(cmd)
        if not info or not info[1]:
            return ""
        if stripped == cmd:
            return f" {info[1]}"
        return ""

    def get_suggestion(self, _buffer: Any, document: Any) -> Any:
        from prompt_toolkit.auto_suggest import Suggestion

        hint = self.get_hint(document.text)
        return Suggestion(hint) if hint else None


def _build_tui_key_bindings() -> Any:
    """Build prompt_toolkit KeyBindings so Enter applies highlighted completions."""
    try:
        from prompt_toolkit.filters import has_completions
        from prompt_toolkit.key_binding import KeyBindings
    except ImportError:  # pragma: no cover
        return None

    kb = KeyBindings()

    @kb.add("enter", filter=has_completions)
    def _accept_completion_on_enter(event: Any) -> None:
        buf = event.current_buffer
        state = buf.complete_state
        comp = state.current_completion if state else None
        if comp is not None and (comp.text.endswith("/") or not buf.document.text_before_cursor.endswith(comp.text)):
            buf.apply_completion(comp)
            if comp.text.endswith("/"):
                buf.start_completion()
            return
        buf.validate_and_handle()

    return kb


def _make_prompt_reader(
    workspace: Path,
    sandbox_root: Path,
    *,
    bottom_toolbar: Any | None = None,
    ctx_size_getter: Any | None = None,
) -> Any:
    """Return a line-reading callable using prompt_toolkit PromptSession when available."""
    if builtins.input is not _ORIG_INPUT or not sys.stdin.isatty():
        return builtins.input
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import FileHistory

        hist_path = workspace / ".chat_history"
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        pt_session: Any = PromptSession(
            history=FileHistory(str(hist_path)),
            completer=cast(Any, ChatCompleter(sandbox_root, ctx_size_getter=ctx_size_getter)),
            auto_suggest=cast(Any, ChatAutoSuggest()),
            complete_while_typing=True,
            key_bindings=_build_tui_key_bindings(),
            bottom_toolbar=bottom_toolbar,
        )
        return pt_session.prompt
    except ImportError:
        return builtins.input


def _get_console() -> Any:
    """Return a rich.console.Console respecting NO_COLOR, TERM=dumb, and TTY."""
    from rich.console import Console

    return Console()


def _resolve_preset_ctx_size(models_ini: Path | None, preset_name: str, fallback: int = 8192) -> int:
    """Return configured ctx_size for preset_name from models.ini, or fallback."""
    if not models_ini or not models_ini.is_file():
        return fallback
    from llama_mcp_bridge.config import get_models_ini_snapshot

    spec = get_models_ini_snapshot(models_ini).presets.get(preset_name)
    if spec and getattr(spec, "ctx_size", 0) > 0:
        return int(spec.ctx_size)
    return fallback


def list_runnable_presets(models_ini: Path) -> list[str]:
    """Return text-chat preset names configured in models.ini (excluding embed/tts/missing)."""
    if not models_ini.is_file():
        return []
    from llama_mcp_bridge.config import get_models_ini_snapshot

    snapshot = get_models_ini_snapshot(models_ini)
    return [
        name
        for name, spec in snapshot.presets.items()
        if not spec.is_embedding_only
        and "text" in spec.modalities_in
        and "text" in spec.modalities_out
        and bool(spec.model_path)
    ]


def resolve_active_preset(
    cfg: Any,
    *,
    explicit_preset: str | None,
    session_preset: str | None,
    models_ini: Path,
) -> tuple[str | None, list[str]]:
    """Resolve active preset from explicit flag, saved session, cfg.default_preset, or first runnable."""
    runnable = list_runnable_presets(models_ini)
    if not runnable:
        return None, []
    if explicit_preset:
        return explicit_preset, runnable
    if session_preset and session_preset in runnable:
        return session_preset, runnable
    default_preset = getattr(cfg, "default_preset", "") or ""
    if default_preset and default_preset in runnable:
        return default_preset, runnable
    return runnable[0], runnable


def _list_single_level(sandbox_root: Path, subpath: str = "") -> tuple[list[str], list[str]]:
    """List one directory level under sandbox_root (subdirs, files), normalizing trailing slashes."""
    from llama_mcp_bridge.discovery import DEFAULT_IGNORES

    base = sandbox_root.resolve()
    norm = subpath.strip().strip("/")
    target = (base / norm).resolve() if norm else base
    if target != base and base not in target.parents:
        raise ValueError(f"Path '{subpath}' escapes sandbox_root.")
    if not target.is_dir():
        return [], []
    dirs: list[str] = []
    files: list[str] = []
    for entry in sorted(target.iterdir(), key=lambda p: p.name.lower()):
        if entry.name in DEFAULT_IGNORES or entry.name in ("coverage.json", ".coverage"):
            continue
        if entry.is_dir():
            dirs.append(entry.name)
        elif entry.is_file():
            files.append(entry.name)
    return dirs, files


def _expand_inline_at_refs(text: str, sandbox_root: Path) -> str:
    """Expand inline @path[:start-end] tokens into <file_slice> blocks for this turn only."""
    pattern = re.compile(r"(?<!\S)@([A-Za-z0-9_./\\-]+(?::\d+(?:-\d+)?)?)")
    base = sandbox_root.resolve()
    attachments: list[str] = []
    for match in pattern.finditer(text):
        spec = match.group(1)
        raw_path = spec.split(":", 1)[0]
        candidate = (base / raw_path).resolve() if not Path(raw_path).is_absolute() else Path(raw_path).resolve()
        if candidate != base and base not in candidate.parents:
            continue
        if candidate.is_file():
            norm_spec = f"{candidate}:{spec.split(':', 1)[1]}" if ":" in spec else str(candidate)
            try:
                attachments.append(_format_file_attachment(norm_spec))
            except ValueError:
                continue
    if not attachments:
        return text
    return "\n\n".join(attachments) + f"\n\n{text}"


def _has_embeddings_configured(cfg: Any, models_ini: Path, preset_name: str) -> bool:
    """Return True if [search] embeddings_preset or preset-level embeddings_preset is configured."""
    if getattr(cfg, "embeddings_preset", ""):
        return True
    if models_ini.is_file():
        from llama_mcp_bridge.config import get_models_ini_snapshot

        spec = get_models_ini_snapshot(models_ini).presets.get(preset_name)
        if spec and spec.embeddings_preset:
            return True
    return False


def _list_workspace_files(sandbox_root: Path, subpath: str = "") -> list[str]:
    """List workspace files under sandbox_root (respecting .gitignore and DEFAULT_IGNORES)."""
    from llama_mcp_bridge.discovery import DEFAULT_IGNORES, _walk_dir_pruned

    base = sandbox_root.resolve()
    target = (base / subpath).resolve() if subpath else base
    if target != base and base not in target.parents:
        raise ValueError(f"Path '{subpath}' escapes sandbox_root.")
    if not target.exists():
        return []
    candidates: list[tuple[Path, str, bool]] = []
    _walk_dir_pruned(target, set(DEFAULT_IGNORES), set(), True, [], set(), candidates)
    rels: list[str] = []
    for fpath, _rel, _is_bin in candidates:
        try:
            rels.append(str(fpath.resolve().relative_to(base)))
        except ValueError:
            continue
    return sorted(rels)


def list_session_summaries(workspace: Path) -> list[dict[str, Any]]:
    """Return metadata summaries (id, preset, message_count, updated_at) for saved sessions."""
    summaries: list[dict[str, Any]] = []
    for sid in list_sessions(workspace):
        sess = ChatSession.load(workspace, sid)
        path = resolve_session_path(workspace, sid)
        updated_at = ""
        if path.is_file():
            updated_at = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        summaries.append(
            {
                "session_id": sess.session_id,
                "preset": sess.preset,
                "message_count": len(sess.messages),
                "updated_at": updated_at,
            }
        )
    return summaries


def _format_file_attachment(spec: str) -> str:
    """Format a workspace file or 'path:start-end' slice via discovery.build_file_slices_context."""
    from llama_mcp_bridge.discovery import build_file_slices_context

    norm = spec.strip()
    if ":" not in norm or (len(norm) > 2 and norm[1] == ":" and norm.count(":") == 1):
        norm = f"{norm}:1-200"
    ctx, _ = build_file_slices_context([norm])
    return ctx


_BARE_COMMANDS = frozenset(
    {
        "sessions",
        "list",
        "switch",
        "new",
        "preset",
        "workspace",
        "inspect",
        "embeddings",
        "ls",
        "find",
        "file",
        "unfile",
        "history",
        "reset",
        "delete",
        "compress",
        "autocompact",
        "clear",
        "help",
        "quit",
        "exit",
    }
)


def parse_slash_chain(line: str, known_commands: frozenset[str] = _BARE_COMMANDS) -> list[str]:
    """Normalize leading repeated slashes (//ls -> /ls) and split chained /<known_command>."""
    norm = "/" + line.lstrip("/")
    alts = "|".join(sorted(known_commands, key=len, reverse=True))
    parts = re.split(rf"(?<=\s)(?=/(?:{alts})(?:\s|$))", norm)
    return [p.strip() for p in parts if p.strip()]


def _print_tui_help(console: Any | None = None) -> None:
    from rich.table import Table

    c = console or _get_console()
    tbl = Table(title="llama-mcp-chat Commands")
    tbl.add_column("Command", style="bold cyan")
    tbl.add_column("Description")
    rows = [
        ("/sessions, /list [id]", "List saved sessions (or select by number/ID)"),
        ("/switch <session_id>", "Switch to an existing or new session"),
        ("/new <session_id>", "Create/switch to a new session"),
        ("/preset [name]", "Show/select or switch active preset"),
        ("/workspace <path>", "Switch session storage workspace directory"),
        ("/inspect [on|off]", "Toggle bounded read-only workspace inspection"),
        ("/embeddings [on|off]", "Toggle hybrid embeddings search in inspect mode"),
        ("/ls [subpath]", "List one directory level under sandbox_root"),
        ("/find <query>", "Search workspace file paths"),
        ("/file [query]", "Fuzzy-match grid to pick @path[:start-end] for next prompt"),
        ("/unfile [idx|path]", "Remove queued @path attachment(s) (or /file clear)"),
        ("/compress [tok|%]", "Shrink session history to fit target/budget"),
        ("/autocompact [tok|%|off]", "Set post-turn auto-compaction ceiling"),
        ("/clear", "Clear terminal screen (keeps session history)"),
        ("/history", "Show current session messages"),
        ("/reset", "Clear messages in current session"),
        ("/delete <session_id>", "Delete a saved session"),
        ("/help", "Show this help"),
        ("/quit, /exit", "Exit the TUI"),
    ]
    for cmd_name, desc in rows:
        tbl.add_row(cmd_name, desc)
    c.print(tbl)
    c.print("[dim]Tip: Type @path or @path:start-end inline in any prompt for one-turn attachment.[/dim]")


def _resolve_tool_integrity_mode() -> tuple[str | None, bool]:
    """Return ``(effective_mode, quarantined)`` from loaded BridgeConfig + env."""
    from llama_mcp_bridge.enterprise.policy import evaluate_integrity_policy

    cfg = load_config()
    cfg_mode = getattr(cfg, "integrity_mode", "none")
    resolved_mode = os.environ.get("LLAMA_MCP_INTEGRITY_MODE") or cfg_mode
    if getattr(cfg, "enterprise_mode", False) or os.environ.get("LLAMA_MCP_ENTERPRISE") == "1":
        decision = evaluate_integrity_policy(
            resolved_mode,
            external_floor=os.environ.get("LLAMA_MCP_MIN_INTEGRITY_MODE") or getattr(cfg, "min_integrity_mode", "") or None,
        )
        if decision.quarantined:
            return None, True
        resolved_mode = decision.effective_mode
    return resolved_mode, False


def _resolve_chat_tool_governance(workspace: Path, ini_path: Path) -> tuple[bool, Any | None]:
    """Return ``(custom_tools_enabled, enterprise_tool_policy)`` from bridge.ini and config."""
    from llama_mcp_bridge.config import read_ini_safely
    from llama_mcp_bridge.custom_tools import is_custom_tools_enabled
    from llama_mcp_bridge.enterprise.policy import parse_enterprise_tool_policy

    cfg = load_config()
    bridge_ini = ini_path.parent / "bridge.ini"
    if not bridge_ini.is_file():
        bridge_ini = workspace / "bridge.ini"
    global_enabled = is_custom_tools_enabled(bridge_ini)
    ent_policy = None
    if (
        getattr(cfg, "enterprise_mode", False) or os.environ.get("LLAMA_MCP_ENTERPRISE") == "1"
    ) and bridge_ini.is_file():
        cp = read_ini_safely(bridge_ini)
        ent_policy = parse_enterprise_tool_policy(
            cp.get("enterprise", "tool_policy", fallback="inherit"),
            allowed_tool_binaries=cp.get("enterprise", "allowed_tool_binaries", fallback=""),
            blocked_tool_binaries=cp.get("enterprise", "blocked_tool_binaries", fallback=""),
        )
    return global_enabled, ent_policy


def _load_scoped_tools(
    workspace: Path,
    *,
    tools_ini: Path | None = None,
    allowed_tools: list[str] | None = None,
    preset: str | None = None,
    models_ini: Path | None = None,
) -> Any:
    """Load enabled tools from *tools_ini*, enforcing registration, global switch, enterprise policy, and preset access."""
    from llama_mcp_bridge.custom_tools import (
        CustomToolError,
        CustomToolRegistry,
        load_custom_tools,
        parse_tools_policy,
        resolve_tools_for_preset,
    )

    resolved_mode, quarantined = _resolve_tool_integrity_mode()
    if quarantined:
        return CustomToolRegistry({})

    ini_path = tools_ini if tools_ini is not None else (workspace / "tools.ini")
    cfg = load_config()
    global_enabled, ent_policy = _resolve_chat_tool_governance(workspace, ini_path)
    if not global_enabled:
        return CustomToolRegistry({})

    try:
        all_tools = load_custom_tools(
            ini_path,
            integrity_mode=resolved_mode,
            require_registration=True,
            state_dir=ini_path.parent,
            enterprise_mode=bool(getattr(cfg, "enterprise_mode", False)),
            enterprise_tool_policy=ent_policy,
        )
        if preset:
            preset_access = parse_tools_policy(ini_path, require_explicit=False)
            scoped_by_preset = resolve_tools_for_preset(
                preset,
                all_tools,
                preset_access=preset_access,
                models_ini=models_ini,
                enterprise_tool_policy=ent_policy,
            )
        else:
            scoped_by_preset = {k: v for k, v in all_tools.items() if v.enabled}
    except CustomToolError:
        return CustomToolRegistry({})
    allow_set = set(allowed_tools) if allowed_tools else None
    scoped = {
        name: spec
        for name, spec in scoped_by_preset.items()
        if spec.enabled and (allow_set is None or name in allow_set)
    }
    reg = CustomToolRegistry(
        scoped,
        tools_ini=ini_path,
        state_dir=ini_path.parent,
        enterprise_mode=bool(getattr(cfg, "enterprise_mode", False)),
    )
    reg.global_enabled = global_enabled  # type: ignore[attr-defined]  # -- dynamic runtime/platform-specific attribute
    return reg


def _build_openai_tools(registry: Any) -> list[dict[str, Any]]:
    """Convert a CustomToolRegistry into OpenAI function-calling tool schemas."""
    out: list[dict[str, Any]] = []
    for name, spec in sorted(registry.tools.items()):
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": spec.description or spec.command,
                    "parameters": spec.schema or {"type": "object", "properties": {}},
                },
            }
        )
    return out


def _run_tui_shell_command(
    command: str,
    console: Any,
    *,
    timeout_s: float = 30.0,
    platform_override: str | None = None,
    env_override: dict[str, str] | None = None,
) -> int:
    """Execute a shell command in Path.cwd() for the live TUI without touching LLM history."""
    if not command.strip():
        console.print("[yellow]Usage: !<command> or /sh <command>[/yellow]")
        return 2

    platform_name = platform_override or sys.platform
    child_env = dict(os.environ if env_override is None else env_override)
    child_env["PAGER"] = "cat"
    child_env["GIT_PAGER"] = "cat"
    child_env.setdefault("PYTHONIOENCODING", "utf-8")

    if platform_name == "win32":
        ps_exe = (
            (shutil.which("pwsh") or shutil.which("powershell"))
            if child_env.get("PSModulePath") and not command.lstrip().lower().startswith("cmd")
            else None
        )
        if ps_exe:
            run_target: str | list[str] = [ps_exe, "-NoProfile", "-Command", command]
            use_shell = False
        else:
            run_target = f"chcp 65001 >nul & {command}"
            use_shell = True
    else:
        shell_exe = child_env.get("SHELL") or "/bin/sh"
        run_target = [shell_exe, "-c", command]
        use_shell = False

    try:
        proc = subprocess.run(
            run_target,
            shell=use_shell,
            cwd=str(Path.cwd()),
            env=child_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        console.print(f"[red]Error: Shell command timed out after {timeout_s:g}s.[/red]")
        return 124

    if proc.stdout:
        console.print(proc.stdout.rstrip("\n"))
    if proc.stderr:
        console.print(f"[red]{proc.stderr.rstrip(chr(10))}[/red]")
    console.print(f"[dim]exit code: {proc.returncode}[/dim]")
    return proc.returncode


def run_interactive_tui(
    session: ChatSession,
    *,
    inspect_mode: bool = False,
    sandbox_root: Path | None = None,
    max_inspect_steps: int = 4,
    available_presets: list[str] | None = None,
    workspace_nudge: str = "",
    use_embeddings: bool = False,
    models_ini: Path | None = None,
    default_workspace: Path | None = None,
    enable_tools: bool = False,
    allowed_tools: list[str] | None = None,
) -> int:
    """Run an interactive REPL/TUI loop for llama-mcp-chat."""
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.table import Table

    console = _get_console()
    active_inspect = inspect_mode
    active_embeddings = use_embeddings
    active_tools = enable_tools
    active_allowed_tools = list(allowed_tools or [])
    active_sandbox = sandbox_root if sandbox_root is not None else Path.cwd()
    state_ws = default_workspace or session.workspace
    last_delta_tokens = 0

    def _bottom_toolbar() -> str:
        used = sum(estimate_message_tokens(m) for m in session.messages)
        pct = min(100, int((used / max(1, session.ctx_size)) * 100))
        bar = f"ctx: {used} / {session.ctx_size} ({pct}%) • +{last_delta_tokens} tok last turn"
        if session.autocompact_target is not None:
            bar += f" • auto-cap: {session.autocompact_target}"
        if session.last_dict_saved_tokens > 0:
            bar += f" • dict: -{session.last_dict_saved_tokens} tok"
        if session.total_compacted_tokens > 0:
            bar += f" • compact: -{session.total_compacted_tokens} tok"
        return bar

    read_line = _make_prompt_reader(
        session.workspace,
        active_sandbox,
        bottom_toolbar=_bottom_toolbar,
        ctx_size_getter=lambda: session.ctx_size,
    )
    pending_inline_refs: list[str] = []
    presets_list = available_presets or []

    header = (
        f"[bold]session[/bold]={session.session_id} | [bold]preset[/bold]={session.preset} | [bold]ctx[/bold]={session.ctx_size} | "
        f"[bold]inspect[/bold]={'on' if active_inspect else 'off'} | [bold]embed[/bold]={'on' if active_embeddings else 'off'}\n"
        f"[bold]workspace[/bold]={session.workspace} | [bold]sandbox_root[/bold]={active_sandbox}"
    )
    console.print(Panel.fit(header, title="[bold cyan]llama-mcp-chat TUI[/bold cyan]", border_style="cyan"))
    if workspace_nudge:
        console.print(f"[yellow]{workspace_nudge}[/yellow]")
    console.print("[dim]Type /help for commands (supports chained commands like /preset coder /inspect on).[/dim]")

    while True:
        inspect_tag = "inspect:on" if active_inspect else "inspect:off"
        embed_tag = "embed:on" if active_embeddings else "embed:off"
        pill = f" [{' '.join(pending_inline_refs)}]" if pending_inline_refs else ""
        prompt_str = f"[{session.session_id} | {session.preset} | {inspect_tag} | {embed_tag}]{pill}> "
        try:
            line = read_line(prompt_str).strip()
        except (EOFError, KeyboardInterrupt):
            save_tui_folder_state(state_ws, workspace=session.workspace, session_id=session.session_id, preset=session.preset)
            print()
            return 0

        if not line:
            continue

        if line.startswith("!"):
            _run_tui_shell_command(line[1:].strip(), console)
            continue

        if not line.startswith("/") and line.split()[0].lower() in _BARE_COMMANDS:
            try:
                ans = input(f"Did you mean /{line}? [y/N] ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if ans in ("y", "yes"):
                line = f"/{line}"

        if line.startswith("/"):
            for subcmd in parse_slash_chain(line):
                parts = subcmd.split(maxsplit=1)
                cmd = parts[0].lower()
                arg = parts[1].strip() if len(parts) > 1 else ""

                if cmd in ("/quit", "/exit"):
                    save_tui_folder_state(state_ws, workspace=session.workspace, session_id=session.session_id, preset=session.preset)
                    return 0
                if cmd == "/help":
                    _print_tui_help(console)
                elif cmd in ("/sessions", "/list"):
                    summaries = list_session_summaries(session.workspace)
                    if not summaries:
                        console.print("No saved sessions.")
                        continue
                    if arg:
                        choice = arg
                    else:
                        tbl = Table(title="Saved Sessions")
                        tbl.add_column("#", justify="right", style="cyan")
                        tbl.add_column("Session ID", style="bold")
                        tbl.add_column("Preset")
                        tbl.add_column("Turns", justify="right")
                        tbl.add_column("Updated")
                        for idx, item in enumerate(summaries, start=1):
                            marker = "* " if item["session_id"] == session.session_id else ""
                            tbl.add_row(str(idx), f"{marker}{item['session_id']}", item["preset"], str(item["message_count"]), item["updated_at"])
                        console.print(tbl)
                        try:
                            choice = input("Select session number or ID (Enter to cancel): ").strip()
                        except (EOFError, KeyboardInterrupt):
                            print()
                            return 0
                    if choice:
                        target_id = summaries[int(choice) - 1]["session_id"] if choice.isdigit() and 1 <= int(choice) <= len(summaries) else choice
                        try:
                            session = ChatSession.load(session.workspace, target_id, preset=session.preset, models_ini=models_ini)
                            save_tui_folder_state(state_ws, workspace=session.workspace, session_id=session.session_id, preset=session.preset)
                            console.print(f"[green]Switched to session '{session.session_id}' (preset={session.preset}, ctx={session.ctx_size}).[/green]")
                        except ValueError as exc:
                            console.print(f"[red]Error: {exc}[/red]")
                            break
                elif cmd in ("/switch", "/new"):
                    if not arg:
                        console.print(f"[yellow]Usage: {cmd} <session_id>[/yellow]")
                        break
                    try:
                        session = ChatSession.load(session.workspace, arg, preset=session.preset, models_ini=models_ini)
                        save_tui_folder_state(state_ws, workspace=session.workspace, session_id=session.session_id, preset=session.preset)
                        console.print(f"[green]Switched to session '{session.session_id}' (preset={session.preset}, ctx={session.ctx_size}).[/green]")
                    except ValueError as exc:
                        console.print(f"[red]Error: {exc}[/red]")
                        break
                elif cmd == "/preset":
                    if not arg:
                        if len(presets_list) > 1:
                            tbl = Table(title="Available Presets")
                            tbl.add_column("#", justify="right", style="cyan")
                            tbl.add_column("Preset", style="bold")
                            for idx, p in enumerate(presets_list, start=1):
                                marker = "* " if p == session.preset else ""
                                tbl.add_row(str(idx), f"{marker}{p}")
                            console.print(tbl)
                            try:
                                choice = input("Select preset number or name (Enter to keep current): ").strip()
                            except (EOFError, KeyboardInterrupt):
                                print()
                                return 0
                            if choice:
                                session.preset = presets_list[int(choice) - 1] if choice.isdigit() and 1 <= int(choice) <= len(presets_list) else choice
                                session.ctx_size = _resolve_preset_ctx_size(models_ini, session.preset, fallback=session.ctx_size)
                                save_tui_folder_state(state_ws, workspace=session.workspace, session_id=session.session_id, preset=session.preset)
                                console.print(f"[green]Switched preset to '{session.preset}'.[/green]")
                        else:
                            console.print(f"Active preset: [bold]{session.preset}[/bold]")
                    else:
                        session.preset = arg
                        session.ctx_size = _resolve_preset_ctx_size(models_ini, session.preset, fallback=session.ctx_size)
                        max_ac = max(1, int(session.ctx_size * 0.75))
                        if session.autocompact_target is not None and session.autocompact_target > max_ac:
                            session.autocompact_target = max_ac
                            session.save()
                            console.print(f"[yellow]Re-clamped auto-cap to {max_ac} tokens (75% of {session.ctx_size}).[/yellow]")
                        save_tui_folder_state(state_ws, workspace=session.workspace, session_id=session.session_id, preset=session.preset)
                        console.print(f"[green]Switched preset to '{session.preset}'.[/green]")
                elif cmd == "/workspace":
                    if not arg:
                        console.print(f"Active workspace: [bold]{session.workspace}[/bold]")
                    else:
                        new_ws = Path(arg).expanduser()
                        session = ChatSession.load(new_ws, session.session_id, preset=session.preset, models_ini=models_ini)
                        save_tui_folder_state(state_ws, workspace=session.workspace, session_id=session.session_id, preset=session.preset)
                        console.print(f"[green]Switched workspace to '{session.workspace}'.[/green]")
                elif cmd == "/inspect":
                    if not arg:
                        active_inspect = not active_inspect
                    elif arg.lower() == "on":
                        active_inspect = True
                    elif arg.lower() == "off":
                        active_inspect = False
                    else:
                        console.print("[yellow]Usage: /inspect [on|off][/yellow]")
                        break
                    console.print(f"inspect_mode={'on' if active_inspect else 'off'} (sandbox_root={active_sandbox})")
                elif cmd == "/embeddings":
                    if not arg:
                        active_embeddings = not active_embeddings
                    elif arg.lower() == "on":
                        active_embeddings = True
                    elif arg.lower() == "off":
                        active_embeddings = False
                    else:
                        console.print("[yellow]Usage: /embeddings [on|off][/yellow]")
                        break
                    console.print(f"embeddings={'on' if active_embeddings else 'off'}")
                elif cmd == "/ls":
                    try:
                        dirs, files = _list_single_level(active_sandbox, arg)
                        if not dirs and not files:
                            console.print("(empty directory)")
                        else:
                            tbl = Table(title=f"Directory: {arg or '.'}")
                            tbl.add_column("Type", style="cyan")
                            tbl.add_column("Name")
                            for d in dirs:
                                tbl.add_row("dir", f"{d}/")
                            for f in files:
                                tbl.add_row("file", f)
                            console.print(tbl)
                    except ValueError as exc:
                        console.print(f"[red]Error: {exc}[/red]")
                        break
                elif cmd == "/find":
                    if not arg:
                        console.print("[yellow]Usage: /find <pattern_or_query>[/yellow]")
                        break
                    q = arg.lower()
                    matches = [f for f in _list_workspace_files(active_sandbox) if q in f.lower()]
                    if not matches:
                        console.print(f"No workspace files matching '{arg}'.")
                    else:
                        for f in matches[:25]:
                            console.print(f"  {f}")
                elif cmd == "/folder":
                    from llama_mcp_bridge.sandbox import SandboxViolationError

                    try:
                        expanded = expand_folder_slices(arg, active_sandbox)
                    except (ValueError, FileNotFoundError, SandboxViolationError) as exc:
                        console.print(f"[red]Error: {exc}[/red]")
                        continue
                    if not expanded:
                        console.print(f"[yellow]No readable files found in '{arg}'.[/yellow]")
                        continue
                    for rel, lo, hi, _mhash in expanded:
                        pending_inline_refs.append(f"@{rel}:{lo}-{hi}")
                    console.print(f"[magenta]Queued {len(expanded)} file slice(s) from '{arg}'.[/magenta]")
                    continue
                elif cmd == "/file":
                    if arg.lower() in ("clear", "-"):
                        pending_inline_refs.clear()
                        console.print("[green]Cleared queued file attachments.[/green]")
                        continue
                    raw_path, _, range_part = arg.partition(":")
                    exact_candidate = (active_sandbox / raw_path) if raw_path else None
                    if exact_candidate and exact_candidate.is_file():
                        ref = f"@{raw_path}:{range_part}" if range_part else f"@{raw_path}"
                        pending_inline_refs.append(ref)
                        console.print(f"[magenta]Queued {ref} for next message.[/magenta]")
                        continue
                    all_files = _list_workspace_files(active_sandbox)
                    q = raw_path.lower()
                    matches = [f for f in all_files if q in f.lower()][:12] if q else all_files[:12]
                    if not matches:
                        console.print(f"[red]No workspace files matching '{arg}'.[/red]")
                        break
                    tbl = Table(title="Workspace Files")
                    tbl.add_column("#", justify="right", style="cyan")
                    tbl.add_column("Path", style="bold")
                    tbl.add_column("Lines", justify="right")
                    for idx, rel in enumerate(matches, start=1):
                        try:
                            line_cnt = len((active_sandbox / rel).read_text(encoding="utf-8", errors="replace").splitlines())
                        except OSError:
                            line_cnt = 0
                        tbl.add_row(str(idx), rel, str(line_cnt))
                    console.print(tbl)
                    try:
                        pick = input("Select number (e.g. 1 or 1:1-60, Enter to cancel): ").strip()
                    except (EOFError, KeyboardInterrupt):
                        print()
                        return 0
                    if pick:
                        num_part, _, pick_range = pick.partition(":")
                        if num_part.isdigit() and 1 <= int(num_part) <= len(matches):
                            chosen = matches[int(num_part) - 1]
                            ref = f"@{chosen}:{pick_range}" if pick_range else f"@{chosen}"
                            pending_inline_refs.append(ref)
                            console.print(f"[magenta]Queued {ref} for next message.[/magenta]")
                        else:
                            console.print("[red]Invalid selection.[/red]")
                            break
                elif cmd == "/unfile":
                    if not pending_inline_refs:
                        console.print("No queued file attachments.")
                    elif not arg:
                        pending_inline_refs.clear()
                        console.print("[green]Cleared all queued file attachments.[/green]")
                    elif arg.isdigit() and 1 <= int(arg) <= len(pending_inline_refs):
                        removed = pending_inline_refs.pop(int(arg) - 1)
                        console.print(f"[green]Removed {removed}.[/green]")
                    else:
                        before_len = len(pending_inline_refs)
                        pending_inline_refs = [r for r in pending_inline_refs if arg.lower() not in r.lower()]
                        if len(pending_inline_refs) < before_len:
                            console.print(f"[green]Removed matching attachment(s) for '{arg}'.[/green]")
                        else:
                            console.print(f"[yellow]No queued attachment matching '{arg}'.[/yellow]")
                elif cmd == "/secrets":
                    from llama_mcp_bridge.secrets import (
                        SecretVault,
                        load_secret_slice,
                        parse_secret_slice_spec,
                    )

                    if not hasattr(session, "_secret_vault"):
                        session._secret_vault = SecretVault()  # type: ignore[attr-defined]  # -- dynamic runtime/platform-specific attribute
                    vault: SecretVault = session._secret_vault  # type: ignore[attr-defined]  # -- dynamic runtime/platform-specific attribute
                    sub_parts = arg.split(maxsplit=1) if arg else ["list"]
                    sub = sub_parts[0].lower()
                    if sub == "list":
                        toks = vault.tokens()
                        console.print(f"Session secrets: {', '.join(toks) if toks else 'none'}")
                    elif sub == "clear":
                        vault.clear()
                        console.print("[green]Cleared in-memory session secrets.[/green]")
                    elif sub == "add" and len(sub_parts) > 1:
                        spec = parse_secret_slice_spec(sub_parts[1])
                        content = load_secret_slice(spec.path, spec.start_line, spec.end_line)
                        added = vault.register_text(content)
                        console.print(f"[green]Registered {len(added)} secret(s) in memory.[/green]")
                    else:
                        console.print("[yellow]Usage: /secrets <add <path>|list|clear>[/yellow]")
                elif cmd in ("/tools", "/tool"):
                    from llama_mcp_bridge.custom_tools import (
                        CustomToolError,
                        CustomToolRegistry,
                        load_custom_tools,
                    )

                    tools_ini_path = (models_ini.parent if models_ini is not None else session.workspace) / "tools.ini"
                    resolved_mode, quarantined = _resolve_tool_integrity_mode()
                    global_enabled, ent_policy = _resolve_chat_tool_governance(session.workspace, tools_ini_path)
                    if quarantined or not global_enabled:
                        if not global_enabled:
                            console.print("[yellow]Custom tools are disabled ([tools] custom_tools_enabled != true).[/yellow]")
                        tools_map = {}
                    else:
                        try:
                            from llama_mcp_bridge.custom_tools import (
                                parse_tools_policy,
                                resolve_tools_for_preset,
                            )

                            all_t = load_custom_tools(
                                tools_ini_path,
                                integrity_mode=resolved_mode,
                                require_registration=True,
                                state_dir=tools_ini_path.parent,
                                enterprise_mode=bool(getattr(load_config(), "enterprise_mode", False)),
                                enterprise_tool_policy=ent_policy,
                            )
                            p_acc = parse_tools_policy(tools_ini_path, require_explicit=False)
                            tools_map = resolve_tools_for_preset(
                                session.preset,
                                all_t,
                                preset_access=p_acc,
                                models_ini=models_ini,
                                enterprise_tool_policy=ent_policy,
                            )
                        except CustomToolError as exc:
                            console.print(f"[yellow]{exc}[/yellow]")
                            tools_map = {}
                    sub_parts = arg.strip().split(None, 1) if arg.strip() else []
                    sub_cmd = sub_parts[0].lower() if sub_parts else "list"
                    if cmd == "/tools" or sub_cmd == "list":
                        mode_tag = "[green]ON[/green]" if active_tools else "[dim]OFF[/dim]"
                        console.print(f"Model tool-calling: {mode_tag}")
                        if not tools_map:
                            console.print("[dim]No custom tools configured in tools.ini.[/dim]")
                        else:
                            for t_name, t_spec in sorted(tools_map.items()):
                                state = "[green]enabled[/green]" if t_spec.enabled else "[yellow]disabled[/yellow]"
                                wr = "rw" if t_spec.allow_write else "ro"
                                console.print(f"• [bold]{t_name}[/bold] ({state}, {wr}): {t_spec.description or t_spec.command}")
                    elif sub_cmd in ("on", "enable"):
                        active_tools = True
                        console.print("[green]Scoped tools.ini model tool-calling enabled for this session.[/green]")
                    elif sub_cmd in ("off", "disable"):
                        active_tools = False
                        console.print("[yellow]Scoped tools.ini model tool-calling disabled for this session.[/yellow]")
                    else:
                        t_name = sub_parts[0]
                        raw_t_args = sub_parts[1].strip() if len(sub_parts) > 1 else "{}"
                        try:
                            parsed_t_args = json.loads(raw_t_args) if raw_t_args else {}
                            if not isinstance(parsed_t_args, dict):
                                raise TypeError("Tool arguments must be a JSON object.")
                            res = CustomToolRegistry(
                                tools_map,
                                tools_ini=tools_ini_path,
                                state_dir=tools_ini_path.parent,
                                enterprise_mode=bool(getattr(load_config(), "enterprise_mode", False)),
                            ).execute(
                                t_name,
                                parsed_t_args,
                                workspace_root=session.workspace,
                                global_enabled=global_enabled,
                                runtime_opt_in=True,
                            )
                            console.print(f"[bold]{t_name}[/bold] (exit={res['exit_code']}):\n{res['output']}")
                        except (CustomToolError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
                            console.print(f"[red]Error: {exc}[/red]")
                elif cmd == "/sh":
                    _run_tui_shell_command(arg.strip(), console)
                elif cmd == "/ctx":
                    preset_ctx = _resolve_preset_ctx_size(models_ini, session.preset, fallback=8192)
                    if not arg:
                        ov_str = str(session.ctx_override) if session.ctx_override is not None else "none"
                        compact_str = (
                            f", compacted=-{session.total_compacted_tokens} tok"
                            if session.total_compacted_tokens > 0
                            else ""
                        )
                        console.print(
                            f"Active ctx_size: [bold]{session.ctx_size}[/bold] "
                            f"(preset={preset_ctx}, override={ov_str}{compact_str})"
                        )
                    elif arg.lower() == "reset":
                        session.ctx_override = None
                        session.ctx_size = preset_ctx
                        session.save()
                        console.print(f"[green]Restored ctx_size to preset default ({preset_ctx}).[/green]")
                    else:
                        raw_ctx = arg.strip().lower()
                        try:
                            new_ctx = int(float(raw_ctx[:-1]) * 1024) if raw_ctx.endswith("k") else int(raw_ctx)
                        except ValueError:
                            console.print(f"[red]Error: Invalid /ctx value '{arg}'. Use an integer, '8k', or 'reset'.[/red]")
                            break
                        if new_ctx < 512 or new_ctx > preset_ctx:
                            console.print(f"[red]Error: /ctx must be between 512 and {preset_ctx} (preset max).[/red]")
                            break
                        session.ctx_override = new_ctx
                        session.ctx_size = new_ctx
                        max_ac = max(256, int(new_ctx * 0.75))
                        if session.autocompact_target is not None and session.autocompact_target > max_ac:
                            session.autocompact_target = max_ac
                            console.print(f"[yellow]Re-clamped auto-cap to {max_ac} tokens (75% of {new_ctx}).[/yellow]")
                        session.save()
                        console.print(f"[green]Session ctx_size overridden to {new_ctx} (preset max {preset_ctx}).[/green]")
                elif cmd in ("/compress", "/compact"):
                    if arg:
                        try:
                            target_toks, clamped = _parse_compact_target(arg, session.ctx_size)
                        except ValueError as exc:
                            console.print(f"[red]Error: {exc}[/red]")
                            break
                        if clamped:
                            console.print(f"[yellow]Clamped target to 75% ceiling ({target_toks} tokens).[/yellow]")
                    else:
                        target_toks = max(256, session.ctx_size - session.reserve_tokens)
                    before_toks = sum(estimate_message_tokens(m) for m in session.messages)
                    session.messages = shrink_messages_to_budget(
                        session.messages,
                        max_tokens=target_toks,
                    )
                    if session.dict_table:
                        from llama_mcp_bridge.dict_interner import SessionDictInterner

                        interner = SessionDictInterner(session.dict_table)
                        interner.prune_orphaned_symbols([{"role": m.role, "content": m.content} for m in session.messages])
                        session.dict_table = interner.dict_table
                    after_toks = sum(estimate_message_tokens(m) for m in session.messages)
                    if before_toks > after_toks:
                        session.total_compacted_tokens += before_toks - after_toks
                    session.save()
                    cum_str = f" (total compacted: -{session.total_compacted_tokens} tok)" if session.total_compacted_tokens > 0 else ""
                    console.print(f"[green]Compressed {before_toks} → {after_toks} tokens (target ≤ {target_toks}){cum_str}.[/green]")
                elif cmd in ("/autocompact", "/autocompress"):
                    if not arg:
                        status_str = f"{session.autocompact_target} tokens" if session.autocompact_target is not None else "off"
                        console.print(f"Auto-compact: [bold]{status_str}[/bold]")
                    elif arg.lower() == "off":
                        session.autocompact_target = None
                        session.save()
                        console.print("[green]Auto-compact disabled.[/green]")
                    else:
                        try:
                            target_toks, clamped = _parse_compact_target(arg, session.ctx_size)
                        except ValueError as exc:
                            console.print(f"[red]Error: {exc}[/red]")
                            break
                        if clamped:
                            console.print(f"[yellow]Clamped auto-cap to 75% ceiling ({target_toks} tokens).[/yellow]")
                        session.autocompact_target = target_toks
                        cur_toks = sum(estimate_message_tokens(m) for m in session.messages)
                        if cur_toks > target_toks:
                            session.messages = shrink_messages_to_budget(session.messages, max_tokens=target_toks)
                            after_toks = sum(estimate_message_tokens(m) for m in session.messages)
                            if cur_toks > after_toks:
                                session.total_compacted_tokens += cur_toks - after_toks
                            if session.dict_table:
                                from llama_mcp_bridge.dict_interner import SessionDictInterner

                                interner = SessionDictInterner(session.dict_table)
                                interner.prune_orphaned_symbols([{"role": m.role, "content": m.content} for m in session.messages])
                                session.dict_table = interner.dict_table
                        session.save()
                        console.print(f"[green]Auto-compact set to ≤ {target_toks} tokens.[/green]")
                elif cmd == "/clear":
                    console.clear()
                    clear_header = (
                        f"[bold]session[/bold]={session.session_id} | [bold]preset[/bold]={session.preset} | [bold]ctx[/bold]={session.ctx_size} | "
                        f"[bold]inspect[/bold]={'on' if active_inspect else 'off'} | [bold]embed[/bold]={'on' if active_embeddings else 'off'}\n"
                        f"[bold]workspace[/bold]={session.workspace} | [bold]sandbox_root[/bold]={active_sandbox}"
                    )
                    console.print(Panel.fit(clear_header, title="[bold cyan]llama-mcp-chat TUI[/bold cyan]", border_style="cyan"))
                elif cmd == "/history":
                    if not session.messages:
                        console.print("(empty session)")
                    else:
                        tbl = Table(title=f"History: {session.session_id}")
                        tbl.add_column("Role", style="cyan")
                        tbl.add_column("Content")
                        for msg in session.messages:
                            tbl.add_row(msg.role, msg.content)
                        console.print(tbl)
                elif cmd == "/reset":
                    reset_session(session.workspace, session.session_id)
                    session.messages = [m for m in session.messages if m.pinned and m.role == "system"]
                    console.print(f"[green]Reset session '{session.session_id}'.[/green]")
                elif cmd == "/delete":
                    if not arg:
                        console.print("[yellow]Usage: /delete <session_id>[/yellow]")
                        break
                    try:
                        target_id = validate_session_id(arg)
                        if target_id == session.session_id:
                            try:
                                confirm = input(
                                    f"Warning: '{target_id}' is the currently active session. "
                                    "Delete it and clear in-memory state? [y/N]: "
                                ).strip().lower()
                            except (EOFError, KeyboardInterrupt):
                                confirm = ""
                            if confirm not in {"y", "yes"}:
                                console.print(f"[yellow]Aborted deletion of active session '{target_id}'.[/yellow]")
                                break
                            ok = delete_session(session.workspace, target_id)
                            session.messages = []
                            session.dict_table = {}
                            session.last_dict_saved_tokens = 0
                            session.total_compacted_tokens = 0
                            session.autocompact_target = None
                            session.ctx_override = None
                            session.sandbox_root = ""
                            pending_inline_refs.clear()
                            if ok:
                                console.print(
                                    f"[green]Deleted active session '{target_id}' and reset in-memory state.[/green]"
                                )
                            else:
                                console.print(
                                    f"[green]Active session '{target_id}' was not saved on disk; cleared in-memory state.[/green]"
                                )
                        else:
                            ok = delete_session(session.workspace, target_id)
                            console.print(f"Deleted '{target_id}': {ok}")
                    except ValueError as exc:
                        console.print(f"[red]Error: {exc}[/red]")
                        break
                else:
                    console.print(f"[yellow]Unknown command '{cmd}'. Type /help for commands.[/yellow]")
                    break
            continue

        raw_prompt = line
        if pending_inline_refs:
            raw_prompt = " ".join(pending_inline_refs) + f"\n\n{line}"
            pending_inline_refs.clear()
        prompt_to_send = _expand_inline_at_refs(raw_prompt, active_sandbox)

        before_turn_toks = sum(estimate_message_tokens(m) for m in session.messages)
        if sys.stdout.isatty():
            with console.status(f"Thinking ({session.preset})..."):
                reply = session.send(
                    raw_prompt,
                    preset=session.preset,
                    inspect_mode=active_inspect,
                    sandbox_root=active_sandbox,
                    max_inspect_steps=max_inspect_steps,
                    use_embeddings=active_embeddings,
                    models_ini=models_ini,
                    enable_tools=active_tools,
                    allowed_tools=active_allowed_tools,
                    outbound_prompt=prompt_to_send if prompt_to_send != raw_prompt else None,
                )
        else:
            reply = session.send(
                raw_prompt,
                preset=session.preset,
                inspect_mode=active_inspect,
                sandbox_root=active_sandbox,
                max_inspect_steps=max_inspect_steps,
                use_embeddings=active_embeddings,
                models_ini=models_ini,
                enable_tools=active_tools,
                allowed_tools=active_allowed_tools,
                outbound_prompt=prompt_to_send if prompt_to_send != raw_prompt else None,
            )
        last_delta_tokens = max(0, sum(estimate_message_tokens(m) for m in session.messages) - before_turn_toks)
        console.print(Markdown(reply))


def run_ipc_loop(session: ChatSession, stdin: Any = None, stdout: Any = None) -> int:
    """Run headless JSON-lines stdin/stdout IPC loop for ``llama-mcp-gui``."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    def _emit(ev: dict[str, Any]) -> None:
        out_stream.write(json.dumps(ev) + "\n")
        out_stream.flush()

    _emit({"type": "status", "session_id": session.session_id, "preset": session.preset, "ctx_size": session.ctx_size})
    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            cmd_obj = json.loads(line)
        except ValueError as exc:
            _emit({"type": "error", "error": f"Invalid JSON: {exc}"})
            continue
        op = str(cmd_obj.get("cmd") or "").strip().lower()
        if op == "quit":
            _emit({"type": "done", "quit": True})
            return 0
        if op == "status":
            _emit({"type": "status", "session_id": session.session_id, "preset": session.preset, "ctx_size": session.ctx_size})
        elif op == "preset":
            session.preset = str(cmd_obj.get("preset") or session.preset)
            _emit({"type": "status", "preset": session.preset})
        elif op == "ctx":
            val = cmd_obj.get("ctx_size")
            session.ctx_size = int(val) if val is not None else session.ctx_size
            _emit({"type": "status", "ctx_size": session.ctx_size})
        elif op == "prompt":
            text = str(cmd_obj.get("text") or "")
            reply = session.send(text)
            _emit({"type": "token", "text": reply})
            _emit({"type": "done", "reply": reply})
        else:
            _emit({"type": "error", "error": f"Unknown IPC command: {op}"})
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for llama-mcp-chat."""
    import argparse

    parser = argparse.ArgumentParser(prog="llama-mcp-chat", description="Stateful local chat-lite CLI & TUI.")
    parser.add_argument("prompt", nargs="?", default="", help="Prompt text (or read from stdin).")
    parser.add_argument("--session", default=None, help="Session ID (default: restored per-folder or 'default').")
    parser.add_argument("--preset", default=None, help="Preset name from models.ini.")
    parser.add_argument("--workspace", default="", help="Workspace directory override.")
    parser.add_argument("--sandbox-root", default="", help="Sandbox root for --inspect.")
    parser.add_argument("--inspect", action="store_true", help="Enable bounded read-only workspace inspection.")
    parser.add_argument("--max-inspect-steps", type=int, default=4, help="Max inspection steps.")
    parser.add_argument("--file", dest="files", action="append", default=[], help="Attach file or path:start-end slice.")
    parser.add_argument("--list", action="store_true", help="List saved sessions.")
    parser.add_argument("--reset", action="store_true", help="Reset the target session.")
    parser.add_argument(
        "--delete",
        metavar="SESSION_ID",
        default=None,
        help="Delete the named session ID (required; never deletes an implicit session).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument("--ipc", action="store_true", help="Run headless JSON-lines stdin/stdout IPC loop for llama-mcp-gui.")
    parser.add_argument("--tools", "--enable-tools", dest="tools", action="store_true", help="Enable scoped tools.ini tool calling for the local model.")
    parser.add_argument("--tool", dest="allowed_tools", action="append", default=[], help="Repeatable tool name from tools.ini to expose (implies --tools).")
    args = parser.parse_args(argv)

    cfg = load_config()
    default_ws = Path(cfg.workspace or ".")
    folder_state = load_tui_folder_state(default_ws) if (not args.workspace and args.session is None and args.preset is None) else {}
    ws = Path(args.workspace).expanduser() if args.workspace else Path(folder_state.get("workspace") or default_ws)
    target_session = args.session or folder_state.get("session_id") or "default"
    if args.list:
        sessions = list_sessions(ws)
        print(json.dumps({"sessions": sessions}) if args.json else "\n".join(sessions))
        return 0
    if args.reset:
        ok = reset_session(ws, target_session)
        print(json.dumps({"reset": ok, "session": target_session}) if args.json else f"Reset {target_session}: {ok}")
        return 0 if ok else 1
    if args.delete is not None:
        if args.prompt:
            _get_console().print("[red]Error: --delete <session_id> cannot be combined with a positional prompt.[/red]")
            return 2
        try:
            delete_target = validate_session_id(args.delete)
        except ValueError as exc:
            _get_console().print(f"[red]Error: {exc}[/red]")
            return 2
        ok = delete_session(ws, delete_target)
        print(json.dumps({"deleted": ok, "session": delete_target}) if args.json else f"Deleted {delete_target}: {ok}")
        return 0 if ok else 1

    prompt_text = args.prompt or (sys.stdin.read().strip() if not sys.stdin.isatty() else "")
    existing_path = resolve_session_path(ws, target_session)
    existing_preset = None
    if existing_path.is_file():
        existing_preset = ChatSession.load(ws, target_session).preset

    models_ini = Path(cfg.models_ini) if getattr(cfg, "models_ini", "") else Path(os.environ.get("LLAMA_MCP_HOME", ".")) / "models.ini"
    active_preset, runnable_presets = resolve_active_preset(
        cfg,
        explicit_preset=args.preset or folder_state.get("preset"),
        session_preset=existing_preset,
        models_ini=models_ini,
    )
    if active_preset is None:
        _get_console().print("[red]Error: No runnable presets found in models.ini — run llama-mcp-install or llama-mcp-models list[/red]")
        return 1

    sess = ChatSession.load(
        ws,
        target_session,
        preset=active_preset,
        ctx_size=_resolve_preset_ctx_size(models_ini, active_preset),
    )
    if args.preset:
        sess.preset = args.preset
        sess.ctx_size = _resolve_preset_ctx_size(models_ini, args.preset)

    if not prompt_text:
        if sys.stdin.isatty():
            resuming_existing = existing_path.is_file() and bool(sess.messages)
            has_valid_existing_preset = resuming_existing and existing_preset in runnable_presets
            if (
                args.preset is None
                and not folder_state.get("preset")
                and not has_valid_existing_preset
                and len(runnable_presets) > 1
                and not getattr(cfg, "default_preset", "")
            ):
                from rich.table import Table

                tbl = Table(title="Select a preset")
                tbl.add_column("#", justify="right", style="cyan")
                tbl.add_column("Preset", style="bold")
                for idx, p in enumerate(runnable_presets, start=1):
                    tbl.add_row(str(idx), p)
                _get_console().print(tbl)
                try:
                    choice = input(f"Preset [1-{len(runnable_presets)}] (default 1: {runnable_presets[0]}): ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    return 0
                if choice:
                    sess.preset = runnable_presets[int(choice) - 1] if choice.isdigit() and 1 <= int(choice) <= len(runnable_presets) else choice
                    sess.ctx_size = _resolve_preset_ctx_size(models_ini, sess.preset, fallback=sess.ctx_size)

            sandbox = Path(args.sandbox_root).expanduser() if args.sandbox_root else Path.cwd()
            nudge = ""
            if resuming_existing:
                last_sb = sess.sandbox_root or str(ws)
                nudge = (
                    f"Resuming existing session '{sess.session_id}' ({len(sess.messages)} messages, "
                    f"last sandbox: {last_sb}; current dir: {sandbox}). "
                    "Use /new <name> or --session <name> to start fresh."
                )
            elif not args.workspace and Path.cwd().resolve() != ws.resolve():
                nudge = f"Note: Sessions are stored in {ws / 'sessions'}. Use '--workspace .' or '/workspace .' to isolate this directory."
            return run_interactive_tui(
                sess,
                inspect_mode=args.inspect,
                sandbox_root=sandbox,
                max_inspect_steps=args.max_inspect_steps,
                available_presets=runnable_presets,
                workspace_nudge=nudge,
                use_embeddings=_has_embeddings_configured(cfg, models_ini, sess.preset),
                models_ini=models_ini,
                default_workspace=default_ws,
                enable_tools=bool(args.tools or args.allowed_tools),
                allowed_tools=list(args.allowed_tools),
            )
        parser.error("No prompt provided.")

    if args.files:
        attachments = [_format_file_attachment(spec) for spec in args.files]
        prompt_text = "\n\n".join(attachments) + f"\n\n{prompt_text}"

    reply = sess.send(
        prompt_text,
        preset=sess.preset,
        inspect_mode=args.inspect,
        sandbox_root=args.sandbox_root or None,
        max_inspect_steps=args.max_inspect_steps,
        enable_tools=bool(args.tools or args.allowed_tools),
        allowed_tools=list(args.allowed_tools),
    )
    if args.json:
        print(json.dumps({"session": target_session, "preset": sess.preset, "reply": reply}))
    else:
        print(reply)
    return 1 if reply.startswith("Error:") else 0
