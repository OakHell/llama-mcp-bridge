"""Pure-Python stateful chat-lite session engine and 4-stage context shrinking."""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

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
    if len(latest.content) > max_chars:
        out[-1] = ChatMessage(
            role=latest.role,
            content=latest.content[:max_chars] + "... [truncated]",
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


@dataclass
class ChatSession:
    """Stateful chat-lite session persisted atomically under <workspace>/sessions/."""

    workspace: Path
    session_id: str
    preset: str = "digest"
    ctx_size: int = 8192
    reserve_tokens: int = 1024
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
    ) -> ChatSession:
        """Load an existing session from disk or initialise a new one."""
        path = resolve_session_path(workspace, session_id)
        if path.is_file():
            data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            msgs = [ChatMessage(**m) for m in data.get("messages", [])]
            return cls(
                workspace=workspace,
                session_id=session_id,
                preset=str(data.get("preset", preset)),
                ctx_size=int(data.get("ctx_size", ctx_size)),
                reserve_tokens=int(data.get("reserve_tokens", reserve_tokens)),
                messages=msgs,
            )
        msgs = [ChatMessage(role="system", content=system_prompt, pinned=True)] if system_prompt else []
        return cls(
            workspace=workspace,
            session_id=session_id,
            preset=preset,
            ctx_size=ctx_size,
            reserve_tokens=reserve_tokens,
            messages=msgs,
        )

    def save(self) -> Path:
        """Redact secrets/PII via hygiene.py and atomically persist session JSON."""
        path = self.session_path
        sanitised_msgs = [
            ChatMessage(
                role=m.role,
                content=clean_mcp_output(m.content, include_audit_notice=False),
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
    ) -> str:
        payload = {
            "model": active_preset,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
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
        return clean_mcp_output(str(raw_reply), include_audit_notice=False)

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
    ) -> str:
        """Append user turn, shrink context to budget, optionally run bounded inspection, query llama-server, and persist."""
        active_preset = preset or self.preset
        if not self.messages and user_prompt:
            self.messages.append(ChatMessage(role="user", content=user_prompt, pinned=True))
        else:
            self.messages.append(ChatMessage(role="user", content=user_prompt))

        budget = max(64, self.ctx_size - self.reserve_tokens)
        self.messages = shrink_messages_to_budget(self.messages, max_tokens=budget)

        if server_url is None:
            cfg = load_config()
            sup = LlamaSupervisor(cfg)
            if not sup.ensure_running():
                return "Error: llama-server failed to start."
            server_url = f"http://{cfg.host}:{cfg.port}"
            api_key = api_key or cfg.api_key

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
            inspect_prompt = f"{root_hint}\n\n{user_prompt}" if (dirs or files) else user_prompt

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
            self.messages.append(ChatMessage(role="tool", content=f"[inspect_mode] {clean_reply[:240]}"))
        else:
            clean_reply = self._complete(
                self.messages,
                active_preset=active_preset,
                server_url=server_url,
                api_key=api_key,
                timeout_s=timeout_s,
            )

        if clean_reply.startswith("Error:"):
            return clean_reply

        self.messages.append(ChatMessage(role="assistant", content=clean_reply))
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


def delete_session(workspace: Path, session_id: str) -> bool:
    """Delete a persisted session file if it exists."""
    path = resolve_session_path(workspace, session_id)
    if not path.is_file():
        return False
    path.unlink()
    return True


def _ansi_enabled() -> bool:
    """Return True when ANSI colour output is appropriate (TTY, not NO_COLOR, not TERM=dumb)."""
    return not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb" and sys.stdout.isatty()


def _style(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _ansi_enabled() else text


def _style_banner(text: str) -> str:
    return _style(text, "1;36")


def _style_prompt(text: str) -> str:
    return _style(text, "1;34")


def _style_pill(text: str) -> str:
    return _style(text, "35")


def _style_warn(text: str) -> str:
    return _style(text, "33")


def _style_error(text: str) -> str:
    return _style(text, "1;31")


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
        if entry.name in DEFAULT_IGNORES or entry.name == "coverage.json":
            continue
        if entry.is_dir():
            dirs.append(entry.name)
        elif entry.is_file():
            files.append(entry.name)
    return dirs, files


def _expand_inline_at_refs(text: str, sandbox_root: Path) -> str:
    """Expand inline @path[:start-end] tokens into <file_slice> blocks for this turn only."""
    pattern = re.compile(r"(?<!\S)@([A-Za-z0-9_./\\-]+(?::\d+(?:-\d+)?)?)")
    attachments: list[str] = []
    for match in pattern.finditer(text):
        spec = match.group(1)
        raw_path = spec.split(":", 1)[0]
        candidate = (sandbox_root / raw_path) if not Path(raw_path).is_absolute() else Path(raw_path)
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
        "history",
        "reset",
        "delete",
        "compress",
        "help",
        "quit",
        "exit",
    }
)


def _print_tui_help() -> None:
    print(
        "Commands:\n"
        "  /sessions, /list [id]  List saved sessions (or select by number/ID)\n"
        "  /switch <session_id>   Switch to an existing or new session\n"
        "  /new <session_id>      Create/switch to a new session\n"
        "  /preset [name]         Show/select or switch active preset\n"
        "  /workspace <path>      Switch session storage workspace directory\n"
        "  /inspect [on|off]      Toggle bounded read-only workspace inspection\n"
        "  /embeddings [on|off]   Toggle hybrid embeddings search in inspect mode\n"
        "  /ls [subpath]          List one directory level under sandbox_root\n"
        "  /find <query>          Search workspace file paths\n"
        "  /file [query]          Fuzzy-match grid to pick @path[:start-end] for next prompt\n"
        "  /compress              Shrink session history to fit context budget\n"
        "  /history               Show current session messages\n"
        "  /reset                 Clear messages in current session\n"
        "  /delete <session_id>   Delete a saved session\n"
        "  /help                  Show this help\n"
        "  /quit, /exit           Exit the TUI\n"
        "Tip: Type @path or @path:start-end inline in any prompt for one-turn attachment."
    )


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
) -> int:
    """Run an interactive REPL/TUI loop for llama-mcp-chat."""
    active_inspect = inspect_mode
    active_embeddings = use_embeddings
    active_sandbox = sandbox_root if sandbox_root is not None else Path.cwd()
    pending_inline_refs: list[str] = []
    presets_list = available_presets or []

    print(_style_banner(f"llama-mcp-chat TUI | session={session.session_id} | preset={session.preset} | inspect={'on' if active_inspect else 'off'} | embed={'on' if active_embeddings else 'off'}"))
    print(_style_banner(f"workspace={session.workspace} | sandbox_root={active_sandbox}"))
    if workspace_nudge:
        print(_style_warn(workspace_nudge))
    print("Type /help for commands.")

    while True:
        inspect_tag = "inspect:on" if active_inspect else "inspect:off"
        embed_tag = "embed:on" if active_embeddings else "embed:off"
        pill = f" {_style_pill(' '.join(pending_inline_refs))}" if pending_inline_refs else ""
        prompt_str = _style_prompt(f"[{session.session_id} | {session.preset} | {inspect_tag} | {embed_tag}]") + pill + "> "
        try:
            line = input(prompt_str).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not line:
            continue

        if not line.startswith("/") and line.split()[0].lower() in _BARE_COMMANDS:
            try:
                ans = input(_style_warn(f"Did you mean /{line}? [y/N] ")).strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if ans in ("y", "yes"):
                line = f"/{line}"

        if line.startswith("/"):
            parts = line.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd in ("/quit", "/exit"):
                return 0
            if cmd == "/help":
                _print_tui_help()
            elif cmd in ("/sessions", "/list"):
                summaries = list_session_summaries(session.workspace)
                if not summaries:
                    print("No saved sessions.")
                    continue
                if arg:
                    choice = arg
                else:
                    for idx, item in enumerate(summaries, start=1):
                        marker = "*" if item["session_id"] == session.session_id else " "
                        ts = f" ({item['updated_at']})" if item["updated_at"] else ""
                        print(f"  {marker} [{idx}] {item['session_id']} | preset={item['preset']} | turns={item['message_count']}{ts}")
                    try:
                        choice = input("Select session number or ID (Enter to cancel): ").strip()
                    except (EOFError, KeyboardInterrupt):
                        print()
                        return 0
                if choice:
                    target_id = summaries[int(choice) - 1]["session_id"] if choice.isdigit() and 1 <= int(choice) <= len(summaries) else choice
                    try:
                        session = ChatSession.load(session.workspace, target_id, preset=session.preset)
                        print(f"Switched to session '{session.session_id}' (preset={session.preset}).")
                    except ValueError as exc:
                        print(_style_error(f"Error: {exc}"))
            elif cmd in ("/switch", "/new"):
                if not arg:
                    print(f"Usage: {cmd} <session_id>")
                    continue
                try:
                    session = ChatSession.load(session.workspace, arg, preset=session.preset)
                    print(f"Switched to session '{session.session_id}' (preset={session.preset}).")
                except ValueError as exc:
                    print(_style_error(f"Error: {exc}"))
            elif cmd == "/preset":
                if not arg:
                    if len(presets_list) > 1:
                        for idx, p in enumerate(presets_list, start=1):
                            marker = "*" if p == session.preset else " "
                            print(f"  {marker} [{idx}] {p}")
                        try:
                            choice = input("Select preset number or name (Enter to keep current): ").strip()
                        except (EOFError, KeyboardInterrupt):
                            print()
                            return 0
                        if choice:
                            session.preset = presets_list[int(choice) - 1] if choice.isdigit() and 1 <= int(choice) <= len(presets_list) else choice
                            print(f"Switched preset to '{session.preset}'.")
                    else:
                        print(f"Active preset: {session.preset}")
                else:
                    session.preset = arg
                    print(f"Switched preset to '{session.preset}'.")
            elif cmd == "/workspace":
                if not arg:
                    print(f"Active workspace: {session.workspace}")
                else:
                    new_ws = Path(arg).expanduser()
                    session = ChatSession.load(new_ws, session.session_id, preset=session.preset)
                    print(f"Switched workspace to '{session.workspace}'.")
            elif cmd == "/inspect":
                if not arg:
                    active_inspect = not active_inspect
                elif arg.lower() == "on":
                    active_inspect = True
                elif arg.lower() == "off":
                    active_inspect = False
                else:
                    print("Usage: /inspect [on|off]")
                    continue
                print(f"inspect_mode={'on' if active_inspect else 'off'} (sandbox_root={active_sandbox})")
            elif cmd == "/embeddings":
                if not arg:
                    active_embeddings = not active_embeddings
                elif arg.lower() == "on":
                    active_embeddings = True
                elif arg.lower() == "off":
                    active_embeddings = False
                else:
                    print("Usage: /embeddings [on|off]")
                    continue
                print(f"embeddings={'on' if active_embeddings else 'off'}")
            elif cmd == "/ls":
                try:
                    dirs, files = _list_single_level(active_sandbox, arg)
                    if not dirs and not files:
                        print("(empty directory)")
                    else:
                        for d in dirs:
                            print(f"  {d}/")
                        for f in files:
                            print(f"  {f}")
                except ValueError as exc:
                    print(_style_error(f"Error: {exc}"))
            elif cmd == "/find":
                if not arg:
                    print("Usage: /find <pattern_or_query>")
                    continue
                q = arg.lower()
                matches = [f for f in _list_workspace_files(active_sandbox) if q in f.lower()]
                if not matches:
                    print(f"No workspace files matching '{arg}'.")
                else:
                    for f in matches[:25]:
                        print(f"  {f}")
            elif cmd == "/file":
                all_files = _list_workspace_files(active_sandbox)
                q = arg.split(":")[0].lower() if arg else ""
                matches = [f for f in all_files if q in f.lower()][:12] if q else all_files[:12]
                if not matches:
                    print(_style_error(f"No workspace files matching '{arg}'."))
                    continue
                for idx, rel in enumerate(matches, start=1):
                    try:
                        line_cnt = len((active_sandbox / rel).read_text(encoding="utf-8", errors="replace").splitlines())
                    except OSError:
                        line_cnt = 0
                    print(f"  [{idx:2d}] {rel:<40} ({line_cnt} lines)")
                try:
                    pick = input("Select number (e.g. 1 or 1:1-60, Enter to cancel): ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    return 0
                if pick:
                    num_part, _, range_part = pick.partition(":")
                    if num_part.isdigit() and 1 <= int(num_part) <= len(matches):
                        chosen = matches[int(num_part) - 1]
                        ref = f"@{chosen}:{range_part}" if range_part else f"@{chosen}"
                        pending_inline_refs.append(ref)
                        print(_style_pill(f"Queued {ref} for next message."))
                    else:
                        print(_style_error("Invalid selection."))
            elif cmd == "/compress":
                before_msgs = len(session.messages)
                before_toks = sum(estimate_message_tokens(m) for m in session.messages)
                session.messages = shrink_messages_to_budget(
                    session.messages,
                    max_tokens=max(256, session.ctx_size - session.reserve_tokens),
                )
                after_msgs = len(session.messages)
                after_toks = sum(estimate_message_tokens(m) for m in session.messages)
                session.save()
                print(f"Compressed: {before_msgs} -> {after_msgs} messages, ~{before_toks} -> ~{after_toks} tokens.")
            elif cmd == "/history":
                if not session.messages:
                    print("(empty session)")
                else:
                    for msg in session.messages:
                        print(f"[{msg.role}] {msg.content}")
            elif cmd == "/reset":
                reset_session(session.workspace, session.session_id)
                session.messages = []
                print(f"Reset session '{session.session_id}'.")
            elif cmd == "/delete":
                if not arg:
                    print("Usage: /delete <session_id>")
                    continue
                try:
                    ok = delete_session(session.workspace, arg)
                    print(f"Deleted '{arg}': {ok}")
                except ValueError as exc:
                    print(_style_error(f"Error: {exc}"))
            else:
                print(_style_warn(f"Unknown command '{cmd}'. Type /help for commands."))
            continue

        prompt_to_send = line
        if pending_inline_refs:
            prompt_to_send = " ".join(pending_inline_refs) + f"\n\n{line}"
            pending_inline_refs.clear()
        prompt_to_send = _expand_inline_at_refs(prompt_to_send, active_sandbox)

        reply = session.send(
            prompt_to_send,
            preset=session.preset,
            inspect_mode=active_inspect,
            sandbox_root=active_sandbox if active_inspect else None,
            max_inspect_steps=max_inspect_steps,
            use_embeddings=active_embeddings,
            models_ini=models_ini,
        )
        print(reply)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for llama-mcp-chat."""
    import argparse

    parser = argparse.ArgumentParser(prog="llama-mcp-chat", description="Stateful local chat-lite CLI & TUI.")
    parser.add_argument("prompt", nargs="?", default="", help="Prompt text (or read from stdin).")
    parser.add_argument("--session", default="default", help="Session ID (default: default).")
    parser.add_argument("--preset", default=None, help="Preset name from models.ini.")
    parser.add_argument("--workspace", default="", help="Workspace directory override.")
    parser.add_argument("--sandbox-root", default="", help="Sandbox root for --inspect.")
    parser.add_argument("--inspect", action="store_true", help="Enable bounded read-only workspace inspection.")
    parser.add_argument("--max-inspect-steps", type=int, default=4, help="Max inspection steps.")
    parser.add_argument("--file", dest="files", action="append", default=[], help="Attach file or path:start-end slice.")
    parser.add_argument("--list", action="store_true", help="List saved sessions.")
    parser.add_argument("--reset", action="store_true", help="Reset the target session.")
    parser.add_argument("--delete", action="store_true", help="Delete the target session.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    cfg = load_config()
    ws = Path(args.workspace).expanduser() if args.workspace else Path(cfg.workspace or ".")
    if args.list:
        sessions = list_sessions(ws)
        print(json.dumps({"sessions": sessions}) if args.json else "\n".join(sessions))
        return 0
    if args.reset:
        ok = reset_session(ws, args.session)
        print(json.dumps({"reset": ok, "session": args.session}) if args.json else f"Reset {args.session}: {ok}")
        return 0 if ok else 1
    if args.delete:
        ok = delete_session(ws, args.session)
        print(json.dumps({"deleted": ok, "session": args.session}) if args.json else f"Deleted {args.session}: {ok}")
        return 0 if ok else 1

    prompt_text = args.prompt or (sys.stdin.read().strip() if not sys.stdin.isatty() else "")
    existing_path = resolve_session_path(ws, args.session)
    existing_preset = None
    if existing_path.is_file():
        existing_preset = ChatSession.load(ws, args.session).preset

    models_ini = Path(cfg.models_ini) if getattr(cfg, "models_ini", "") else Path(os.environ.get("LLAMA_MCP_HOME", ".")) / "models.ini"
    active_preset, runnable_presets = resolve_active_preset(
        cfg,
        explicit_preset=args.preset,
        session_preset=existing_preset,
        models_ini=models_ini,
    )
    if active_preset is None:
        print(_style_error("Error: No runnable presets found in models.ini — run llama-mcp-install or llama-mcp-models list"))
        return 1

    sess = ChatSession.load(ws, args.session, preset=active_preset)
    if args.preset:
        sess.preset = args.preset

    if not prompt_text:
        if sys.stdin.isatty():
            if args.preset is None and len(runnable_presets) > 1 and not getattr(cfg, "default_preset", ""):
                print(_style_banner("Select a preset:"))
                for idx, p in enumerate(runnable_presets, start=1):
                    print(f"  [{idx}] {p}")
                try:
                    choice = input(f"Preset [1-{len(runnable_presets)}] (default 1: {runnable_presets[0]}): ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    return 0
                if choice:
                    sess.preset = runnable_presets[int(choice) - 1] if choice.isdigit() and 1 <= int(choice) <= len(runnable_presets) else choice

            sandbox = Path(args.sandbox_root).expanduser() if args.sandbox_root else Path.cwd()
            nudge = ""
            if not args.workspace and Path.cwd().resolve() != ws.resolve():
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
    )
    if args.json:
        print(json.dumps({"session": args.session, "preset": sess.preset, "reply": reply}))
    else:
        print(reply)
    return 1 if reply.startswith("Error:") else 0
