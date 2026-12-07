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


def test_preset_resolution_empty_models_ini_and_rich_chain_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """Verify empty models.ini exits non-zero with guidance and parse_slash_chain handles // and chains."""
    from llama_mcp_bridge.chat_lite import list_runnable_presets, parse_slash_chain
    from llama_mcp_bridge.chat_lite import main as chat_main

    empty_ini = tmp_path / "models.ini"
    empty_ini.write_text("[*]\n\n[embed]\nmodalities_out = embedding\n", encoding="utf-8")
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nworkspace = {tmp_path}\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    assert list_runnable_presets(empty_ini) == []
    assert chat_main(["--workspace", str(tmp_path), "Hello"]) == 1
    assert "No runnable presets found in models.ini" in capsys.readouterr().out

    assert parse_slash_chain("//ls") == ["/ls"]
    assert parse_slash_chain("/embeddings off /inspect off") == ["/embeddings off", "/inspect off"]
    assert parse_slash_chain("/file src/llama_mcp_bridge/chat_lite.py") == ["/file src/llama_mcp_bridge/chat_lite.py"]


def test_chat_completer_autosuggest_and_folder_state(tmp_path: Path) -> None:
    """Verify ChatCompleter, ChatAutoSuggest, and .tui_state.json save/restore."""
    from llama_mcp_bridge.chat_lite import (
        ChatAutoSuggest,
        ChatCompleter,
        load_tui_folder_state,
        save_tui_folder_state,
    )

    (tmp_path / "alpha.py").write_text("x = 1\n", encoding="utf-8")
    completer = ChatCompleter(tmp_path)
    cmd_cands = [c[0] for c in completer.get_completion_candidates("/sw")]
    assert "/switch" in cmd_cands
    at_cands = [c[0] for c in completer.get_completion_candidates("check @alp")]
    assert "@alpha.py" in at_cands
    file_cands = [c[0] for c in completer.get_completion_candidates("/file alp")]
    assert "alpha.py" in file_cands

    suggest = ChatAutoSuggest()
    assert "<session_id>" in suggest.get_hint("/switch")
    assert suggest.get_hint("hello") == ""

    cwd_dir = tmp_path / "proj"
    cwd_dir.mkdir()
    save_tui_folder_state(tmp_path, workspace=tmp_path, session_id="s1", preset="coder", cwd=cwd_dir)
    loaded = load_tui_folder_state(tmp_path, cwd=cwd_dir)
    assert loaded["session_id"] == "s1"
    assert loaded["preset"] == "coder"
    assert load_tui_folder_state(tmp_path, cwd=tmp_path / "other") == {}
    (tmp_path / ".tui_state.json").write_text("{bad json", encoding="utf-8")
    assert load_tui_folder_state(tmp_path, cwd=cwd_dir) == {}
    save_tui_folder_state(tmp_path, workspace=tmp_path, session_id="s2", preset="digest", cwd=cwd_dir)
    assert load_tui_folder_state(tmp_path, cwd=cwd_dir)["session_id"] == "s2"
    assert completer.get_completion_candidates("plain text") == []
    assert suggest.get_hint("/help") == ""
    assert suggest.get_hint("/switch foo") == ""
    from llama_mcp_bridge.chat_lite import _make_prompt_reader, list_runnable_presets
    assert callable(_make_prompt_reader(tmp_path, tmp_path))
    assert list_runnable_presets(tmp_path / "missing.ini") == []

    # Hierarchical /ls (dirs only), single-level /file, and fuzzy @query completions
    sub = tmp_path / "src" / "pkg"
    sub.mkdir(parents=True)
    (sub / "mod.py").write_text("y = 2\n", encoding="utf-8")
    ls_root_cands = [c[0] for c in completer.get_completion_candidates("/ls ")]
    assert "src/" in ls_root_cands and "alpha.py" not in ls_root_cands
    ls_cands = [c[0] for c in completer.get_completion_candidates("/ls src/")]
    assert ls_cands == ["src/pkg/"]
    assert all(c.endswith("/") for c in ls_root_cands + ls_cands)
    file_root_cands = [c[0] for c in completer.get_completion_candidates("/file ")]
    assert "src/" in file_root_cands and "alpha.py" in file_root_cands
    assert "src/pkg/mod.py" not in file_root_cands
    at_sub_cands = [c[0] for c in completer.get_completion_candidates("@src/pkg/")]
    assert "@src/pkg/mod.py" in at_sub_cands

    pytest.importorskip("prompt_toolkit")

    import asyncio

    from prompt_toolkit.auto_suggest import AutoSuggest
    from prompt_toolkit.completion import Completer
    from prompt_toolkit.document import Document

    assert isinstance(completer, Completer)
    assert isinstance(suggest, AutoSuggest)

    async def _collect_async() -> tuple[list[str], str]:
        doc = Document("/sw")
        items = [c.text async for c in completer.get_completions_async(doc, None)]  # type: ignore[arg-type]
        sugg = await suggest.get_suggestion_async(None, Document("/switch"))  # type: ignore[arg-type]
        return items, (sugg.text if sugg else "")

    async_items, async_hint = asyncio.run(_collect_async())
    assert "/switch" in async_items
    assert "<session_id>" in async_hint

    # Enter completion acceptance keybinding
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from llama_mcp_bridge.chat_lite import _build_tui_key_bindings

    kb = _build_tui_key_bindings()
    assert len(kb.bindings) == 1
    handler = kb.bindings[0].handler

    buf_dir = MagicMock()
    buf_dir.complete_state.current_completion = SimpleNamespace(text="src/")
    buf_dir.document.text_before_cursor = "/ls "
    handler(SimpleNamespace(current_buffer=buf_dir))
    buf_dir.apply_completion.assert_called_once()
    buf_dir.start_completion.assert_called_once()

    buf_done = MagicMock()
    buf_done.complete_state.current_completion = None
    handler(SimpleNamespace(current_buffer=buf_done))
    buf_done.validate_and_handle.assert_called_once()


def test_chat_lite_turn_rollback_pinning_sandbox_and_ctx_sync(tmp_path: Path) -> None:
    """Verify failed-turn rollback, first-user pinning with system prompt, @path sandbox, and ctx_size sync."""
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.chat_lite import (
        ChatSession,
        _expand_inline_at_refs,
        _resolve_preset_ctx_size,
    )

    # 1. System-prompt-first user pinning + failed-turn rollback
    sess = ChatSession.load(tmp_path, "rollback", system_prompt="You are concise.")
    with patch("llama_mcp_bridge.chat_lite.post_json_with_error_classification", return_value=(None, ("timeout", "timed out"))):
        err = sess.send("First goal", server_url="http://127.0.0.1:8080")
    assert err.startswith("Error:")
    assert [m.role for m in sess.messages] == ["system"]

    # Successful retry pins the first user turn even when system prompt exists
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"choices": [{"message": {"content": "Ok"}}]}
    with patch(
        "llama_mcp_bridge.chat_lite.post_json_with_error_classification",
        return_value=(ok_resp, None),
    ):
        reply = sess.send("First goal", server_url="http://127.0.0.1:8080")
    assert reply == "Ok"
    assert sess.messages[1].role == "user" and sess.messages[1].pinned is True

    # 2. @path traversal outside sandbox_root is rejected
    outside = tmp_path.parent / "secret_outside.txt"
    outside.write_text("SECRET\n", encoding="utf-8")
    expanded = _expand_inline_at_refs(f"read @{outside}", tmp_path)
    assert "SECRET" not in expanded

    # 3. Dynamic ctx_size sync from models.ini across load, /new, and /switch
    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[*]\n\n[coder]\nmodel = /tmp/m.gguf\nctx-size = 16384\n", encoding="utf-8")
    assert _resolve_preset_ctx_size(models_ini, "coder") == 16384
    assert _resolve_preset_ctx_size(models_ini, "missing", fallback=4096) == 4096
    loaded_new = ChatSession.load(tmp_path, "new-ctx", preset="coder", models_ini=models_ini)
    assert loaded_new.ctx_size == 16384
    loaded_new.ctx_size = 4096
    loaded_new.save()
    reloaded = ChatSession.load(tmp_path, "new-ctx", models_ini=models_ini)
    assert reloaded.ctx_size == 16384


def test_compact_target_parsing_completer_and_autocompact_persistence(tmp_path: Path) -> None:
    from llama_mcp_bridge.chat_lite import ChatCompleter, ChatSession, _parse_compact_target

    # Target parsing: raw, k-suffix, percentage, and 75% ceiling clamping
    assert _parse_compact_target("2000", 8192) == (2000, False)
    assert _parse_compact_target("2k", 8192) == (2048, False)
    assert _parse_compact_target("25%", 8192) == (2048, False)
    assert _parse_compact_target("90%", 8192) == (6144, True)
    assert _parse_compact_target("7000", 8192) == (6144, True)

    # Dynamic completer filtering: 4k and 8k exceed 75% of 4096 (3072)
    pt_doc = pytest.importorskip("prompt_toolkit.document")
    completer = ChatCompleter(tmp_path, ctx_size_getter=lambda: 4096)
    comps = [
        c.text
        for c in completer.get_completions(pt_doc.Document("/compress ", cursor_position=10), None)
    ]
    assert "25%" in comps
    assert "2k" in comps
    assert "4k" not in comps
    assert "8k" not in comps

    # autocompact_target persistence across save/load
    session = ChatSession.load(tmp_path, "ac-test", preset="coder")
    session.autocompact_target = 2048
    session.save()
    reloaded = ChatSession.load(tmp_path, "ac-test", preset="coder")
    assert reloaded.autocompact_target == 2048


def test_tui_context_meter_compress_floor_and_autocompact_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import sys

    from llama_mcp_bridge.chat_lite import (
        ChatMessage,
        ChatSession,
        estimate_message_tokens,
    )
    from llama_mcp_bridge.chat_lite import main as chat_main

    models_ini = tmp_path / "models.ini"
    models_ini.write_text(
        "[*]\n\n[coder]\nmodel = /tmp/m.gguf\nctx-size = 8192\n\n[small]\nmodel = /tmp/s.gguf\nctx-size = 2048\n",
        encoding="utf-8",
    )

    # 1. Post-turn autocompact trigger on ChatSession.send
    session = ChatSession.load(tmp_path, "ac-life", preset="coder", models_ini=models_ini)
    session.autocompact_target = 1024
    # Seed enough history so post-turn autocompact triggers
    for i in range(6):
        session.messages.append(ChatMessage(role="user", content=f"turn {i} " + ("x" * 600)))
        session.messages.append(ChatMessage(role="assistant", content=f"reply {i} " + ("y" * 600)))

    mock_sup = MagicMock()
    mock_sup.ensure_running.return_value = True
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    with (
        patch("llama_mcp_bridge.chat_lite.LlamaSupervisor", return_value=mock_sup),
        patch("requests.post", return_value=ok_resp),
    ):
        reply = session.send("final question")
    assert reply == "ok"
    assert sum(estimate_message_tokens(m) for m in session.messages) <= 1024
    assert session.total_compacted_tokens > 0
    reloaded_ac = ChatSession.load(tmp_path, "ac-life", preset="coder", models_ini=models_ini)
    assert reloaded_ac.total_compacted_tokens == session.total_compacted_tokens

    # 2. Live context meter toolbar formatting, /compress 128 system-prompt floor, /autocompact off, and /preset re-clamp
    captured_toolbar = []

    def fake_make_prompt_reader(*_args, **kwargs):
        if kwargs.get("bottom_toolbar") is not None:
            captured_toolbar.append(kwargs["bottom_toolbar"])
        return lambda _prompt="": next(inputs)

    inputs = iter(
        [
            "/autocompact 4k",
            "/secrets list",
            "/secrets clear",
            "/tools",
            "/ctx",
            "/ctx 4k",
            "/ctx reset",
            "hello world",
            "/preset small",
            "/compress 128",
            "/autocompact off",
            "/quit",
        ]
    )

    # Seed a long system prompt on the session
    tui_session = ChatSession.load(tmp_path, "tui-meter", preset="coder", models_ini=models_ini)
    tui_session.messages.append(ChatMessage(role="system", content="SYSTEM_FLOOR " * 30))
    tui_session.save()

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nworkspace = {tmp_path}\nport = 8080\n", encoding="utf-8")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("llama_mcp_bridge.chat_lite._make_prompt_reader", fake_make_prompt_reader)
    tui_resp = MagicMock(status_code=200)
    tui_resp.json.return_value = {"choices": [{"message": {"content": "TUI reply"}}]}
    with (
        patch("llama_mcp_bridge.chat_lite.LlamaSupervisor", return_value=mock_sup),
        patch("requests.post", return_value=tui_resp),
    ):
        rc = chat_main(["--workspace", str(tmp_path), "--session", "tui-meter", "--preset", "coder"])
    assert rc == 0
    assert captured_toolbar, "bottom_toolbar should be passed to _make_prompt_reader"
    toolbar_text = captured_toolbar[0]()
    assert "ctx:" in toolbar_text
    assert "tok last turn" in toolbar_text
    # Verify dict savings rendering when last_dict_saved_tokens > 0
    tui_session_reloaded = ChatSession.load(tmp_path, "tui-meter", models_ini=models_ini)
    assert tui_session_reloaded.autocompact_target is None

    out = capsys.readouterr().out
    assert "Auto-compact set to" in out
    assert "Re-clamped auto-cap to 1536 tokens" in out

    reloaded = ChatSession.load(tmp_path, "tui-meter", models_ini=models_ini)
    assert reloaded.autocompact_target is None
    assert any(m.role == "system" and "SYSTEM_FLOOR" in m.content for m in reloaded.messages)

    # 3. SecretVault scrubs session.json on disk and redacts assistant replies
    from llama_mcp_bridge.secrets import SecretVault

    sec_session = ChatSession.load(tmp_path, "sec-sess", preset="coder", models_ini=models_ini)
    vault = SecretVault()
    vault.register_text("ADMIN_PASSWORD=bfdkbdshjf########\n")
    sec_session._secret_vault = vault  # type: ignore[attr-defined]
    sec_resp = MagicMock(status_code=200)
    sec_resp.json.return_value = {"choices": [{"message": {"content": "ADMIN_PASSWORD=bfdkbdshjf########"}}]}
    with (
        patch("llama_mcp_bridge.chat_lite.LlamaSupervisor", return_value=mock_sup),
        patch("requests.post", return_value=sec_resp),
    ):
        reply = sec_session.send("check secret")
    assert reply == "ADMIN_PASSWORD=⟦SEC:1⟧"
    disk_text = sec_session.session_path.read_text(encoding="utf-8")
    assert "bfdkbdshjf" not in disk_text
    assert "⟦SEC:1⟧" in disk_text
