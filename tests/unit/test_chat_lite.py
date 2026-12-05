"""Contract-first unit tests for stateful chat_lite engine and 4-stage context shrinking."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from llama_mcp_bridge.chat_lite import (
    ChatMessage,
    ChatSession,
    drop_oldest_turns,
    hard_truncate_latest,
    prune_old_tool_outputs,
    resolve_session_path,
    shrink_messages_to_budget,
    summarize_middle_turns,
    validate_session_id,
)


def test_s12_session_id_validation_and_symlink_guards(tmp_path: Path) -> None:
    """Reject invalid session_ids, path traversal, null bytes, and symlink escapes."""
    for bad in ("", "   ", ".", "..", "../evil", "a/b", "a\\b", "bad\x00id", "a b"):
        with pytest.raises(ValueError):
            validate_session_id(bad)

    assert validate_session_id("sess_01-a.b") == "sess_01-a.b"

    # Symlinked sessions directory must be rejected
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    (tmp_path / "sessions").symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        resolve_session_path(tmp_path, "valid_id")


def test_s12_hygiene_redaction_on_save(tmp_path: Path) -> None:
    """Think blocks/hygiene artifacts in messages must be cleaned by hygiene.py before writing to disk."""
    sess = ChatSession.load(tmp_path, "redact-test", system_prompt="You are helpful.")
    sess.messages.append(ChatMessage(role="assistant", content="<think>internal</think>Visible reply"))
    path = sess.save()
    raw = path.read_text(encoding="utf-8")
    assert "<think>" not in raw
    assert "Visible reply" in raw
    reloaded = ChatSession.load(tmp_path, "redact-test")
    assert len(reloaded.messages) == 2


def test_four_stage_shrinking_pipeline_stages() -> None:
    """Exercise each of the 4 shrinking stages independently and in cascade."""
    # Stage 1: prune_old_tool_outputs
    msgs1 = [
        ChatMessage(role="tool", content="old " * 50, tool_call_id="t1"),
        ChatMessage(role="user", content="u1"),
        ChatMessage(role="assistant", content="a1"),
        ChatMessage(role="user", content="u2"),
        ChatMessage(role="assistant", content="a2"),
    ]
    pruned = prune_old_tool_outputs(msgs1, keep_recent=4)
    assert pruned[0].content == "[pruned tool output]"

    # Stage 2: summarize_middle_turns
    msgs2 = [
        ChatMessage(role="system", content="sys", pinned=True),
        ChatMessage(role="user", content="turn 1"),
        ChatMessage(role="assistant", content="reply 1"),
        ChatMessage(role="user", content="turn 2"),
        ChatMessage(role="assistant", content="reply 2"),
        ChatMessage(role="user", content="latest"),
    ]
    summarized = summarize_middle_turns(msgs2, keep_recent=2)
    assert any("[Summary of " in m.content for m in summarized)
    assert summarized[0].content == "sys"
    assert summarized[-1].content == "latest"

    # Stage 3: drop_oldest_turns
    dropped = drop_oldest_turns(msgs2, max_tokens=20)
    assert len(dropped) < len(msgs2)
    assert dropped[-1].content == "latest"

    # Stage 4: hard_truncate_latest
    oversized = [ChatMessage(role="user", content="x" * 2000)]
    clamped = hard_truncate_latest(oversized, max_tokens=30)
    assert clamped[0].content.endswith("... [truncated]")
    assert len(clamped[0].content) < 2000

    # Cascade: shrink_messages_to_budget
    cascaded = shrink_messages_to_budget(msgs1 + [ChatMessage(role="user", content="z" * 1000)], max_tokens=60, keep_recent=2)
    assert len(cascaded) >= 1


def test_chat_session_send_lifecycle_and_errors(tmp_path: Path) -> None:
    """Exercise ChatSession.send happy path, HTTP 500, malformed JSON, and transport errors."""
    sess = ChatSession.load(tmp_path, "chat-1", preset="digest", system_prompt="Be concise.")

    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"choices": [{"message": {"content": "Hello back!"}}]}
    with patch("requests.post", return_value=ok_resp):
        reply = sess.send("Hi", server_url="http://127.0.0.1:8080")
        assert reply == "Hello back!"
    assert json.loads(sess.session_path.read_text(encoding="utf-8"))["messages"][-1]["content"] == "Hello back!"

    # HTTP 500
    err_resp = MagicMock(status_code=500, text="oom")
    with patch("requests.post", return_value=err_resp):
        assert "HTTP 500" in sess.send("Hi2", server_url="http://127.0.0.1:8080")

    # Malformed JSON
    bad_json = MagicMock(status_code=200)
    bad_json.json.side_effect = ValueError("bad json")
    with patch("requests.post", return_value=bad_json):
        assert "malformed upstream JSON" in sess.send("Hi3", server_url="http://127.0.0.1:8080")

    # Transport error
    with patch("requests.post", side_effect=requests.RequestException("down")):
        assert "Error:" in sess.send("Hi4", server_url="http://127.0.0.1:8080")


def test_preset_resolution_empty_models_ini_and_ansi_no_color(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """Verify empty models.ini exits non-zero with guidance and NO_COLOR disables ANSI."""
    from llama_mcp_bridge.chat_lite import _ansi_enabled, _style_banner, list_runnable_presets
    from llama_mcp_bridge.chat_lite import main as chat_main

    empty_ini = tmp_path / "models.ini"
    empty_ini.write_text("[*]\n\n[embed]\nmodalities_out = embedding\n", encoding="utf-8")
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nworkspace = {tmp_path}\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    assert list_runnable_presets(empty_ini) == []
    assert chat_main(["--workspace", str(tmp_path), "Hello"]) == 1
    assert "No runnable presets found in models.ini" in capsys.readouterr().out

    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert _ansi_enabled() is True
    assert "\033[" in _style_banner("hi")

    monkeypatch.setenv("NO_COLOR", "1")
    assert _ansi_enabled() is False
    assert _style_banner("hi") == "hi"
