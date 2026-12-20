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
        items = [c.text async for c in completer.get_completions_async(doc, None)]  # type: ignore[arg-type]  # -- test/stub passes narrowed or mock argument type
        sugg = await suggest.get_suggestion_async(None, Document("/switch"))  # type: ignore[arg-type]  # -- test/stub passes narrowed or mock argument type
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
    sec_session._secret_vault = vault  # type: ignore[attr-defined]  # -- dynamic runtime/platform-specific attribute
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


def test_chat_loop_interactive_file_picker_and_unfile_commands(tmp_path: Path, monkeypatch) -> None:
    import io
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.chat_lite import main as chat_main

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {ws}\nmodels_ini = {ws / 'models.ini'}\nport = 8080\n",
        encoding="utf-8",
    )
    (ws / "models.ini").write_text("[*]\n\n[digest]\nmodel = m.gguf\n\n[coder]\nmodel = m2.gguf\n", encoding="utf-8")
    (ws / "tools.ini").write_text("[tool:echo]\ncommand = echo hi\nenabled = true\n", encoding="utf-8")
    (ws / "hello.py").write_text("line1\nline2\nline3\n", encoding="utf-8")
    sec_file = ws / "sec.env"
    sec_file.write_text("API_KEY=demo_secret_val\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))
    monkeypatch.setattr("sys.argv", ["llama-mcp-chat", "--session", "loop-test"])

    prompt_inputs = [
        "/help",
        "/status",
        "/preset",
        "1",
        "/preset coder",
        "/workspace",
        "/inspect",
        "/inspect on",
        "/inspect off",
        "/inspect bad",
        "/embeddings",
        "/embeddings on",
        "/embeddings off",
        "/embeddings bad",
        "/ls",
        "/ls .",
        "/files",
        f"/secrets add {sec_file}",
        "/secrets list",
        "/secrets bad",
        "/secrets clear",
        "/tools",
        "/ctx",
        "/ctx bad",
        "/ctx 100",
        "/ctx 2k",
        "/ctx 4096",
        "/ctx reset",
        "/compact",
        "/compact bad",
        "/compact 999999",
        "/file hello.py",
        "hello",
        "/compact 512",
        "/folder .",
        "/folder nonexistent",
        "/sessions",
        "/sessions 1",
        "/switch",
        "/switch s2",
        "/switch ../bad",
        "/rename renamed-loop",
        "/export",
        "/file missing.py",
        "/autocompact bad",
        "/autocompact 999999",
        "/autocompact 10",
        "/delete",
        "/delete nonexistent",
        "/delete ../bad",
        "/unknowncmd",
        "/file",       # opens workspace file table
        "1:1-2",       # selects hello.py:1-2
        "/unfile 1",   # removes by index
        "/file hello.py:1-2",
        "/unfile hello",
        "/file hello.py",
        "/file clear",
        "/file",       # opens workspace file table again
        "1",           # selects hello.py
        "/unfile nope",  # non-matching
        "/unfile",     # clears all
        "/clear",
        "/quit",
    ]
    mock_ps = MagicMock()
    mock_ps.return_value.prompt.side_effect = prompt_inputs
    stdin_buf = io.StringIO("\n".join(prompt_inputs) + "\n")
    stdin_buf.isatty = lambda: True  # type: ignore[method-assign]  # -- test monkeypatches method on instance
    monkeypatch.setattr("sys.stdin", stdin_buf)
    with (
        patch("builtins.input", side_effect=["1"] + prompt_inputs),
        patch("prompt_toolkit.PromptSession", mock_ps),
        patch("llama_mcp_bridge.chat_lite.LlamaSupervisor"),
        patch("requests.post", return_value=MagicMock(status_code=200, json=lambda: {"choices": [{"message": {"content": "hi"}}]})),
    ):
        chat_main()
    assert (ws / "sessions").is_dir()

    # Bare command confirmation + EOFError exit
    mock_ps2 = MagicMock()
    mock_ps2.return_value.prompt.side_effect = ["help", EOFError()]
    stdin_buf2 = io.StringIO("help\n")
    stdin_buf2.isatty = lambda: True  # type: ignore[method-assign]  # -- test monkeypatches method on instance
    monkeypatch.setattr("sys.stdin", stdin_buf2)
    monkeypatch.setattr("sys.argv", ["llama-mcp-chat", "--preset", "digest", "--session", "loop-test"])
    with (
        patch("builtins.input", side_effect=["help", "y", EOFError()]),
        patch("prompt_toolkit.PromptSession", mock_ps2),
        patch("llama_mcp_bridge.chat_lite.LlamaSupervisor"),
    ):
        assert chat_main() == 0


def test_chat_lite_ipc_commands_and_session_helpers(tmp_path: Path, monkeypatch) -> None:
    import io
    import json
    from unittest.mock import patch

    from llama_mcp_bridge.chat_lite import main as chat_main

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {ws}\nmodels_ini = {ws / 'models.ini'}\nport = 8080\n",
        encoding="utf-8",
    )
    (ws / "models.ini").write_text("[*]\n\n[digest]\nmodel = m.gguf\n", encoding="utf-8")
    (ws / "hello.py").write_text("print('hi')\n", encoding="utf-8")
    (ws / ".env").write_text("API_KEY=secret_val_12345\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    ipc_lines = [
        json.dumps({"cmd": "status"}),
        json.dumps({"cmd": "preset", "preset": "digest"}),
        json.dumps({"cmd": "ctx", "ctx": 4096}),
        json.dumps({"cmd": "file", "path": "hello.py"}),
        json.dumps({"cmd": "folder", "path": "."}),
        json.dumps({"cmd": "secret", "path": ".env"}),
        json.dumps({"cmd": "unknown_cmd"}),
        json.dumps({"cmd": "quit"}),
    ]
    monkeypatch.setattr("sys.stdin", io.StringIO("\n".join(ipc_lines) + "\n"))
    monkeypatch.setattr("sys.argv", ["llama-mcp-chat", "--ipc", "--preset", "digest", "--session", "ipc-test"])
    with patch("llama_mcp_bridge.chat_lite.LlamaSupervisor"):
        chat_main()
    assert (ws / "sessions").is_dir()

    # Bare command confirmation + EOFError exit
    mock_ps2 = MagicMock()
    mock_ps2.return_value.prompt.side_effect = ["help", EOFError()]
    stdin_buf2 = io.StringIO("help\n")
    stdin_buf2.isatty = lambda: True  # type: ignore[method-assign]  # -- test monkeypatches method on instance
    monkeypatch.setattr("sys.stdin", stdin_buf2)
    monkeypatch.setattr("sys.argv", ["llama-mcp-chat", "--preset", "digest", "--session", "loop-test"])
    with (
        patch("builtins.input", side_effect=["help", "y", EOFError()]),
        patch("prompt_toolkit.PromptSession", mock_ps2),
        patch("llama_mcp_bridge.chat_lite.LlamaSupervisor"),
    ):
        assert chat_main() == 0


def test_chat_session_streaming_error_and_persistence_branches(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import MagicMock, patch

    import requests as _req

    from llama_mcp_bridge.chat_lite import ChatMessage, ChatSession

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {ws}\nmodels_ini = {ws / 'models.ini'}\nport = 8080\n",
        encoding="utf-8",
    )
    (ws / "models.ini").write_text("[*]\n\n[digest]\nmodel = m.gguf\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    sess = ChatSession(workspace=ws, session_id="stream-test", preset="digest")
    tokens: list[str] = []
    sse_resp = MagicMock(status_code=200)
    sse_resp.iter_lines.return_value = [
        "",
        "event: ping",
        "data: {bad_json",
        'data: {"choices": [{"delta": {"content": "Hello"}}]}',
        'data: {"choices": [{"delta": {"content": " world"}}]}',
        "data: [DONE]",
    ]
    with (
        patch("llama_mcp_bridge.chat_lite.LlamaSupervisor"),
        patch("requests.post", return_value=sse_resp),
    ):
        reply = sess._complete(
            [ChatMessage(role="user", content="Hi")],
            active_preset="digest",
            server_url="http://127.0.0.1:8080",
            api_key=None,
            timeout_s=30.0,
            on_token=tokens.append,
        )
    assert reply == "Hello world"
    assert tokens == ["Hello", " world"]

    with (
        patch("llama_mcp_bridge.chat_lite.LlamaSupervisor"),
        patch("requests.post", side_effect=_req.RequestException("conn err")),
    ):
        err_reply = sess.send("Hi again")
    assert "Error" in err_reply or "conn err" in err_reply

    sess.save()
    loaded = ChatSession.load(ws, "stream-test")
    assert loaded.session_id == "stream-test"

    with (
        patch("llama_mcp_bridge.chat_lite.LlamaSupervisor"),
        patch(
            "requests.post",
            return_value=MagicMock(status_code=200, json=lambda: {"choices": [{"message": {"content": "world"}}]}),
        ),
    ):
        assert "world" in sess.send("hello")

    with (
        patch("llama_mcp_bridge.chat_lite.LlamaSupervisor"),
        patch("requests.post", return_value=MagicMock(status_code=500, text="server err")),
    ):
        assert "500" in sess.send("hello2") or "Error" in sess.send("hello2")

    assert ChatSession.load(ws, "does-not-exist").session_id == "does-not-exist"

    sess.autocompact_target = 5
    with (
        patch("llama_mcp_bridge.chat_lite.LlamaSupervisor"),
        patch(
            "requests.post",
            return_value=MagicMock(status_code=200, json=lambda: {"choices": [{"message": {"content": "compact ok"}}]}),
        ),
    ):
        assert "compact ok" in sess.send("another long message to trigger autocompact")

    # IPC loop edge cases: bad json, unknown type, slash /clear
    import io
    import json as _json

    from llama_mcp_bridge.chat_lite import run_ipc_loop

    ipc_in = io.StringIO(
        "{bad_json\n"
        + _json.dumps({"type": "unknown"})
        + "\n"
        + _json.dumps({"type": "slash", "command": "/clear"})
        + "\n"
        + _json.dumps({"type": "message", "prompt": "hi ipc"})
        + "\n"
    )
    ipc_out = io.StringIO()
    with (
        patch("llama_mcp_bridge.chat_lite.LlamaSupervisor"),
        patch("requests.post", return_value=MagicMock(status_code=200, json=lambda: {"choices": [{"message": {"content": "ipc ok"}}]})),
    ):
        run_ipc_loop(sess, stdin=ipc_in, stdout=ipc_out)
    assert "error" in ipc_out.getvalue().lower()


def test_chat_completer_ctx_and_inline_ref_helpers(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from prompt_toolkit.document import Document

    from llama_mcp_bridge.chat_lite import (
        ChatCompleter,
        _expand_inline_at_refs,
        _has_embeddings_configured,
        _list_single_level,
    )

    comp = ChatCompleter(tmp_path, ctx_size_getter=lambda: 8192)
    cands = list(comp.get_completions(Document("/ctx r"), None))
    assert any(c.text == "reset" for c in cands)
    cands_ac = list(comp.get_completions(Document("/autocompact o"), None))
    assert any(c.text == "off" for c in cands_ac)

    with pytest.raises(ValueError, match="escapes"):
        _list_single_level(tmp_path, "../escape")
    assert _list_single_level(tmp_path, "missing_dir") == ([], [])

    (tmp_path / "a.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    expanded = _expand_inline_at_refs("@a.py:1-2 hi", tmp_path)
    assert "x = 1" in expanded

    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[*]\n\n[digest]\nmodel = m.gguf\nembeddings_preset = embed\n", encoding="utf-8")
    assert _has_embeddings_configured(SimpleNamespace(embeddings_preset="embed"), models_ini, "digest") is True
    assert _has_embeddings_configured(SimpleNamespace(embeddings_preset=""), models_ini, "digest") is True


def test_chat_lite_ls_find_and_compact_dict_pruning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise /ls (empty, populated, invalid), /find (empty, match, miss), and /compact dict pruning."""
    import sys
    from types import SimpleNamespace

    from llama_mcp_bridge import chat_lite

    empty_dir = tmp_path / "empty_sub"
    empty_dir.mkdir()
    (tmp_path / "alpha.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("llama_mcp_bridge.chat_lite.resolve_active_preset", lambda *a, **k: ("digest", ["digest"]))
    monkeypatch.setattr("llama_mcp_bridge.chat_lite.LlamaSupervisor", lambda cfg: SimpleNamespace(ensure_running=lambda: True))

    sess = chat_lite.ChatSession(session_id="s_ls", workspace=tmp_path, preset="digest", ctx_size=8192)
    sess.dict_table = {"[DICT:1]": "orphan_value"}
    sess.messages = [
        chat_lite.ChatMessage(role="user", content="msg " + ("word " * 80)),
        chat_lite.ChatMessage(role="assistant", content="resp " + ("word " * 80)),
        chat_lite.ChatMessage(role="user", content="latest"),
    ]
    sess.save()

    cmds = iter([
        "/ls empty_sub",
        "/ls .",
        "/ls ../escape",
        "/find",
        "/find alpha",
        "/find zzzzz_nomatch",
        "/compact 100",
        "/autocompact 100",
        "/quit",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(cmds))

    rc = chat_lite.main(["--workspace", str(tmp_path), "--preset", "digest", "--session", "s_ls"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "(empty directory)" in out
    assert "alpha.py" in out
    assert "Usage: /find" in out
    assert "No workspace files matching" in out
    assert "Compressed" in out
    assert "Auto-compact set to" in out


def test_chat_scoped_tools_cli_and_model_tool_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify --tools / --tool scoping, disabled-by-default behavior, and undeclared tool blocking."""
    import sys
    from types import SimpleNamespace

    from llama_mcp_bridge import chat_lite

    (tmp_path / "models.ini").write_text("[digest]\nmodel = m.gguf\n", encoding="utf-8")
    (tmp_path / "bridge.ini").write_text("[tools]\ncustom_tools_enabled = true\n", encoding="utf-8")
    (tmp_path / "tools.ini").write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:echo_ok]\n"
        f"command = {sys.executable}\n"
        'args_template = -c "print(\'hello_tool\')"\n'
        "description = Echo test\n"
        "allow_write = true\n"
        "allowed_presets = digest\n"
        "enabled = true\n"
        "\n"
        "[tool:hidden_tool]\n"
        f"command = {sys.executable}\n"
        'args_template = -c "print(\'should_not_run\')"\n'
        "allow_write = true\n"
        "allowed_presets = digest\n"
        "enabled = true\n",
        encoding="utf-8",
    )
    from llama_mcp_bridge.os_auth import write_tools_registration

    write_tools_registration(tmp_path / "tools.ini", tmp_path)

    captured_payloads: list[dict[str, object]] = []
    call_idx = {"n": 0}

    def _fake_post(_url: str, payload: dict[str, object], **_kw: object) -> tuple[object, None]:
        captured_payloads.append(payload)
        call_idx["n"] += 1
        if call_idx["n"] == 1 and "tools" in payload:
            return (
                SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "choices": [
                            {
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {"id": "c1", "function": {"name": "echo_ok", "arguments": "{}"}},
                                        {"id": "c2", "function": {"name": "undeclared_rm", "arguments": "{}"}},
                                    ],
                                }
                            }
                        ]
                    },
                ),
                None,
            )
        return (
            SimpleNamespace(
                status_code=200,
                json=lambda: {"choices": [{"message": {"content": "done_with_tools"}}]},
            ),
            None,
        )

    monkeypatch.setattr("llama_mcp_bridge.chat_lite.post_json_with_error_classification", _fake_post)
    monkeypatch.setattr(
        "llama_mcp_bridge.chat_lite.load_config",
        lambda: SimpleNamespace(
            workspace=str(tmp_path),
            models_ini=str(tmp_path / "models.ini"),
            host="127.0.0.1",
            port=8080,
            api_key="",
            default_preset="digest",
        ),
    )
    monkeypatch.setattr("llama_mcp_bridge.chat_lite.LlamaSupervisor.ensure_running", lambda _self: True)
    monkeypatch.setattr(chat_lite.ChatSession, "consent_fn", lambda _self, _n, _r: True, raising=False)

    # Disabled by default
    rc_off = chat_lite.main(["--workspace", str(tmp_path), "--preset", "digest", "--session", "s_off", "hi"])
    assert rc_off == 0
    assert "tools" not in captured_payloads[0]

    # Enabled with --tool echo_ok scoping
    captured_payloads.clear()
    call_idx["n"] = 0
    rc_on = chat_lite.main(
        ["--workspace", str(tmp_path), "--preset", "digest", "--session", "s_on", "--tool", "echo_ok", "run tool"]
    )
    assert rc_on == 0
    assert len(captured_payloads) == 2
    sent_tools = captured_payloads[0]["tools"]
    assert isinstance(sent_tools, list)
    assert [t["function"]["name"] for t in sent_tools] == ["echo_ok"]
    tool_msgs = [m for m in captured_payloads[1]["messages"] if isinstance(m, dict) and m.get("role") == "tool"]  # type: ignore[index]  # -- test indexes dynamically typed JSON/dict payload
    assert any("hello_tool" in str(m.get("content")) for m in tool_msgs)
    assert any("Unknown custom tool" in str(m.get("content")) for m in tool_msgs)


def test_chat_tui_tool_slash_and_shell_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify /tool list|on|off|<name> and live TUI !<cmd> / /sh <cmd> execution."""
    import sys
    from types import SimpleNamespace

    from llama_mcp_bridge import chat_lite

    (tmp_path / "models.ini").write_text("[digest]\nmodel = m.gguf\n", encoding="utf-8")
    (tmp_path / "bridge.ini").write_text("[tools]\ncustom_tools_enabled = true\n", encoding="utf-8")
    (tmp_path / "tools.ini").write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:ping]\n"
        f"command = {sys.executable}\n"
        'args_template = -c "print(\'pong_ok\')"\n'
        "description = Ping tool\n"
        "allow_write = true\n"
        "allowed_presets = digest\n"
        "enabled = true\n",
        encoding="utf-8",
    )
    from llama_mcp_bridge.os_auth import write_tools_registration

    write_tools_registration(tmp_path / "tools.ini", tmp_path)

    monkeypatch.setattr(
        "llama_mcp_bridge.chat_lite.load_config",
        lambda: SimpleNamespace(
            workspace=str(tmp_path),
            models_ini=str(tmp_path / "models.ini"),
            host="127.0.0.1",
            port=8080,
            api_key="",
            default_preset="digest",
        ),
    )
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    cmds = iter([
        "/tool list",
        "/tool on",
        "/tool off",
        "/tool ping {}",
        f"!{sys.executable} -c \"print('bang_shell_ok')\"",
        f"/sh {sys.executable} -c \"print('slash_sh_ok')\"",
        "/quit",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(cmds))

    rc = chat_lite.main(["--workspace", str(tmp_path), "--preset", "digest", "--session", "s_tui_tools"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Model tool-calling:" in out
    assert "ping" in out
    assert "pong_ok" in out
    assert "bang_shell_ok" in out
    assert "slash_sh_ok" in out
    assert "exit code: 0" in out


def test_tui_shell_command_cross_os_pager_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify stdin=DEVNULL, PAGER/GIT_PAGER=cat, timeout handling, and Windows vs POSIX shell selection."""
    import subprocess
    from types import SimpleNamespace

    from llama_mcp_bridge.chat_lite import _run_tui_shell_command

    printed: list[str] = []
    console = SimpleNamespace(print=lambda msg: printed.append(str(msg)))
    recorded: list[tuple[object, dict[str, object]]] = []

    def _fake_run(target: object, **kwargs: object) -> SimpleNamespace:
        recorded.append((target, kwargs))
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr("llama_mcp_bridge.chat_lite.subprocess.run", _fake_run)

    # 1. POSIX uses $SHELL and sets PAGER/GIT_PAGER/DEVNULL
    rc_posix = _run_tui_shell_command(
        "git status",
        console,
        platform_override="linux",
        env_override={"SHELL": "/bin/zsh"},
    )
    assert rc_posix == 0
    tgt_p, kw_p = recorded[-1]
    assert tgt_p == ["/bin/zsh", "-c", "git status"]
    assert kw_p["shell"] is False
    assert kw_p["stdin"] is subprocess.DEVNULL
    assert kw_p["env"]["PAGER"] == "cat"  # type: ignore[index]  # -- test indexes dynamically typed JSON/dict payload
    assert kw_p["env"]["GIT_PAGER"] == "cat"  # type: ignore[index]  # -- test indexes dynamically typed JSON/dict payload

    # 2. Windows PowerShell when PSModulePath is set
    monkeypatch.setattr("llama_mcp_bridge.chat_lite.shutil.which", lambda name: f"C:/pwsh/{name}.exe" if name == "pwsh" else None)
    rc_ps = _run_tui_shell_command(
        "Get-Location",
        console,
        platform_override="win32",
        env_override={"PSModulePath": "C:\\Modules"},
    )
    assert rc_ps == 0
    tgt_ps, kw_ps = recorded[-1]
    assert tgt_ps == ["C:/pwsh/pwsh.exe", "-NoProfile", "-Command", "Get-Location"]
    assert kw_ps["shell"] is False

    # 3. Windows cmd.exe fallback with UTF-8 chcp
    rc_cmd = _run_tui_shell_command(
        "dir",
        console,
        platform_override="win32",
        env_override={},
    )
    assert rc_cmd == 0
    tgt_cmd, kw_cmd = recorded[-1]
    assert tgt_cmd == "chcp 65001 >nul & dir"
    assert kw_cmd["shell"] is True

    # 4. Timeout handling
    def _timeout_run(*_a: object, **_kw: object) -> None:
        raise subprocess.TimeoutExpired(cmd="sleep 10", timeout=1.0)

    monkeypatch.setattr("llama_mcp_bridge.chat_lite.subprocess.run", _timeout_run)
    rc_to = _run_tui_shell_command("sleep 10", console, timeout_s=1.0, platform_override="linux", env_override={})
    assert rc_to == 124
    assert any("timed out" in m for m in printed)


def test_send_inspect_no_duplicate_tool_and_outbound_file_slice_and_deintern(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify inspect_mode stores one assistant entry, outbound_prompt stays out of history, and replies de-intern."""
    ws = tmp_path / "ws"
    ws.mkdir()
    sess = ChatSession(workspace=ws, session_id="s1", preset="digest")
    sess.dict_table = {"F1": "src/llama_mcp_bridge/chat_lite.py"}

    captured_outbound: list[str] = []

    def _fake_complete(messages, **_kw):
        captured_outbound.append(messages[-1].content)
        return "Checked ⟦F1⟧ successfully."

    monkeypatch.setattr(sess, "_complete", _fake_complete)

    # 1. outbound_prompt is sent to model while raw @path stays in persisted history, and reply is de-interned
    reply = sess.send(
        "Review @foo.py",
        server_url="http://127.0.0.1:8080",
        sandbox_root=tmp_path,
        outbound_prompt='<file_slice path="foo.py">print(1)</file_slice>\n\nReview @foo.py',
    )
    assert reply == "Checked src/llama_mcp_bridge/chat_lite.py successfully."
    assert "<file_slice" in captured_outbound[0]
    assert sess.messages[0].content == "Review @foo.py"
    assert sess.messages[-1].role == "assistant"
    assert sess.messages[-1].content == "Checked src/llama_mcp_bridge/chat_lite.py successfully."
    assert sess.sandbox_root == str(tmp_path.resolve())

    # 2. inspect_mode does not duplicate assistant reply as a role="tool" entry
    monkeypatch.setattr(
        "llama_mcp_bridge.inspector.run_bounded_inspection",
        lambda *_a, **_kw: "Inspection summary for ⟦F1⟧.",
    )
    reply2 = sess.send(
        "Inspect workspace",
        server_url="http://127.0.0.1:8080",
        inspect_mode=True,
        sandbox_root=tmp_path,
    )
    assert reply2 == "Inspection summary for src/llama_mcp_bridge/chat_lite.py."
    assert not any(m.role == "tool" for m in sess.messages)
    assert sess.messages[-1].role == "assistant"


def test_main_resuming_existing_session_skips_preset_prompt_and_shows_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify launching chat_lite in a new dir notices existing session resume and skips preset re-prompt."""
    ws = tmp_path / "ws"
    ws.mkdir()
    other_dir = tmp_path / "other_project"
    other_dir.mkdir()
    models_ini = ws / "models.ini"
    models_ini.write_text(
        "[*]\n\n[digest]\nmodel = d.gguf\n\n[coder]\nmodel = c.gguf\n",
        encoding="utf-8",
    )
    (ws / "d.gguf").write_bytes(b"g")
    (ws / "c.gguf").write_bytes(b"g")

    existing = ChatSession(
        workspace=ws,
        session_id="default",
        preset="coder",
        sandbox_root=str(ws),
        messages=[ChatMessage(role="user", content="hi"), ChatMessage(role="assistant", content="hello")],
    )
    existing.save()

    from types import SimpleNamespace

    from llama_mcp_bridge import chat_lite

    cfg = SimpleNamespace(workspace=str(ws), models_ini=str(models_ini), default_preset="", api_key="")
    monkeypatch.setattr(chat_lite, "load_config", lambda: cfg)
    monkeypatch.setattr(chat_lite, "load_tui_folder_state", lambda *_a, **_kw: {})
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.chdir(other_dir)
    monkeypatch.setattr("builtins.input", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not prompt")))

    captured_nudge: list[str] = []

    def _fake_tui(_sess, **kwargs):
        captured_nudge.append(str(kwargs.get("workspace_nudge", "")))
        return 0

    monkeypatch.setattr(chat_lite, "run_interactive_tui", _fake_tui)
    rc = chat_lite.main([])
    assert rc == 0
    assert captured_nudge and "Resuming existing session 'default'" in captured_nudge[0]
    assert "2 messages" in captured_nudge[0]


def test_tui_delete_active_session_clears_memory_and_does_not_recreate_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Running /delete <current_id> unlinks the file, clears in-memory state, and waits until a new turn to save."""
    from llama_mcp_bridge.chat_lite import run_interactive_tui

    sess = ChatSession(
        workspace=tmp_path,
        session_id="alpha",
        preset="digest",
        dict_table={"F1": "src/llama_mcp_bridge/chat_lite.py"},
        last_dict_saved_tokens=42,
        total_compacted_tokens=128,
        autocompact_target=4096,
        ctx_override=4096,
        sandbox_root=str(tmp_path),
        messages=[
            ChatMessage(role="user", content="old question"),
            ChatMessage(role="assistant", content="old answer"),
        ],
    )
    sess.save()
    assert sess.session_path.is_file()

    # Phase 0: /delete alpha + 'N' -> aborted, file and in-memory state preserved
    commands_0 = iter(["/delete alpha", "n", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(commands_0))
    run_interactive_tui(sess, sandbox_root=tmp_path)

    assert sess.session_path.is_file()
    assert len(sess.messages) == 2
    assert "Aborted deletion of active session 'alpha'." in capsys.readouterr().out

    # Phase 1: /delete alpha + 'y' then /quit -> file unlinked, in-memory state cleared, file NOT recreated
    commands_1 = iter(["/delete alpha", "y", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(commands_1))
    run_interactive_tui(sess, sandbox_root=tmp_path)

    assert not sess.session_path.exists()
    assert sess.messages == []
    assert sess.dict_table == {}
    assert sess.last_dict_saved_tokens == 0
    assert sess.total_compacted_tokens == 0
    assert sess.autocompact_target is None
    assert sess.ctx_override is None
    assert sess.sandbox_root == ""
    out_1 = capsys.readouterr().out
    assert "Deleted active session 'alpha' and reset in-memory state." in out_1

    # Phase 2: /delete alpha again when already absent on disk + 'y', then send a new turn -> file recreated with new turn
    monkeypatch.setattr("llama_mcp_bridge.supervisor.LlamaSupervisor.ensure_running", lambda self, *a, **kw: True)
    monkeypatch.setattr(
        ChatSession,
        "_complete",
        lambda self, *a, **kw: "fresh reply",
    )
    commands_2 = iter(["/delete alpha", "y", "fresh hello", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(commands_2))
    run_interactive_tui(sess, sandbox_root=tmp_path)

    assert sess.session_path.is_file()
    assert [(m.role, m.content) for m in sess.messages] == [
        ("user", "fresh hello"),
        ("assistant", "fresh reply"),
    ]
    out_2 = capsys.readouterr().out
    assert "Active session 'alpha' was not saved on disk; cleared in-memory state." in out_2


def test_cli_delete_requires_explicit_session_id_and_ignores_restored_folder_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI --delete requires an explicit session ID, rejects positional prompts, and never deletes an implicit session."""
    from llama_mcp_bridge.chat_lite import main as chat_main
    from llama_mcp_bridge.chat_lite import save_tui_folder_state

    demo = ChatSession(workspace=tmp_path, session_id="demo", preset="digest")
    demo.save()
    default_sess = ChatSession(workspace=tmp_path, session_id="default", preset="digest")
    default_sess.save()
    save_tui_folder_state(tmp_path, workspace=tmp_path, session_id="demo", preset="digest")
    monkeypatch.setenv("LLAMA_MCP_WORKSPACE", str(tmp_path))

    # Missing value for --delete -> argparse exits non-zero (2) without deleting anything
    with pytest.raises(SystemExit) as exc_info:
        chat_main(["--workspace", str(tmp_path), "--delete"])
    assert exc_info.value.code == 2
    assert demo.session_path.is_file()
    assert default_sess.session_path.is_file()

    # Combining --delete with positional prompt -> exits 2 without deleting anything
    assert chat_main(["--workspace", str(tmp_path), "--delete", "default", "extra prompt"]) == 2
    assert demo.session_path.is_file()
    assert default_sess.session_path.is_file()

    # Explicit --delete default deletes only 'default' and leaves restored 'demo' untouched
    assert chat_main(["--workspace", str(tmp_path), "--delete", "default", "--json"]) == 0
    assert not default_sess.session_path.exists()
    assert demo.session_path.is_file()


def test_two_turn_session_persists_dict_table_and_deinterns_assistant_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 2-turn ChatSession persists non-empty dict_table (including :: paths) to session.json and de-interns replies."""
    import json as _json

    monkeypatch.setattr("llama_mcp_bridge.supervisor.LlamaSupervisor.ensure_running", lambda self, *a, **kw: True)

    class _FakeResp:
        status_code = 200
        text = ""

        def __init__(self, reply: str) -> None:
            self._reply = reply

        def json(self) -> dict[str, object]:
            return {"choices": [{"message": {"content": self._reply}}]}

    call_idx = {"n": 0}

    def _fake_post(url: str, payload: dict[str, object], **kwargs: object) -> tuple[_FakeResp, None]:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return _FakeResp("Reviewed hygiene::check_hygiene and src/llama_mcp_bridge/chat_lite.py."), None
        return _FakeResp("Updated ⟦F1⟧ and ⟦Q1⟧ successfully."), None

    monkeypatch.setattr("llama_mcp_bridge.chat_lite.post_json_with_error_classification", _fake_post)

    sess = ChatSession(workspace=tmp_path, session_id="dict-persist", preset="digest")
    repeated = (
        "Check src/llama_mcp_bridge/chat_lite.py and hygiene::check_hygiene "
        "and rules::coverage across the module. "
    ) * 4
    sess.send(repeated, sandbox_root=tmp_path)
    reply2 = sess.send(repeated, sandbox_root=tmp_path)

    saved = _json.loads(sess.session_path.read_text(encoding="utf-8"))
    saved_dict = saved["dict_table"]
    assert saved_dict
    assert "src/llama_mcp_bridge/chat_lite.py" in saved_dict.values()
    assert "hygiene::check_hygiene" in saved_dict.values()
    assert "⟦F1⟧" not in reply2
    assert "⟦Q1⟧" not in reply2
    assert "src/llama_mcp_bridge/chat_lite.py" in reply2
    assert saved["messages"][-1]["role"] == "assistant"
    assert "⟦F1⟧" not in saved["messages"][-1]["content"]
