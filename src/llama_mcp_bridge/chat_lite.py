"""Pure-Python stateful chat-lite session engine and 4-stage context shrinking."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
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

            clean_reply = run_bounded_inspection(
                user_prompt,
                query_fn=_step_query,
                final_query_fn=_step_query,
                sandbox_root=sb,
                max_steps=max_inspect_steps,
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


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for llama-mcp-chat."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="llama-mcp-chat", description="Stateful local chat-lite CLI.")
    parser.add_argument("prompt", nargs="?", default="", help="Prompt text (or read from stdin).")
    parser.add_argument("--session", default="default", help="Session ID (default: default).")
    parser.add_argument("--preset", default="digest", help="Preset name from models.ini.")
    parser.add_argument("--workspace", default="", help="Workspace directory override.")
    parser.add_argument("--sandbox-root", default="", help="Sandbox root for --inspect.")
    parser.add_argument("--inspect", action="store_true", help="Enable bounded read-only workspace inspection.")
    parser.add_argument("--max-inspect-steps", type=int, default=4, help="Max inspection steps.")
    parser.add_argument("--list", action="store_true", help="List saved sessions.")
    parser.add_argument("--reset", action="store_true", help="Reset the target session.")
    parser.add_argument("--delete", action="store_true", help="Delete the target session.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    ws = Path(args.workspace).expanduser() if args.workspace else Path(load_config().workspace or ".")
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
    if not prompt_text:
        parser.error("No prompt provided.")

    sess = ChatSession.load(ws, args.session, preset=args.preset)
    reply = sess.send(
        prompt_text,
        preset=args.preset,
        inspect_mode=args.inspect,
        sandbox_root=args.sandbox_root or None,
        max_inspect_steps=args.max_inspect_steps,
    )
    if args.json:
        print(json.dumps({"session": args.session, "preset": args.preset, "reply": reply}))
    else:
        print(reply)
    return 1 if reply.startswith("Error:") else 0
