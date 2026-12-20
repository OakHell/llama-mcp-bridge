"""End-to-end workflow tests for chat_lite, bounded inspection, and llama-mcp-chat CLI/TUI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from llama_mcp_bridge.chat_lite import ChatSession
from llama_mcp_bridge.chat_lite import main as chat_main


def test_wf_chat_lite_multi_turn_and_inspect_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise multi-turn stateful conversation, inspect_mode=True, and tool output pruning."""
    (tmp_path / "src_file.py").write_text("def target_fn():\n    return 123\n", encoding="utf-8")
    sess = ChatSession.load(tmp_path, "wf-inspect", preset="digest", system_prompt="Be brief.", ctx_size=400, reserve_tokens=100)

    # Turn 1: inspect_mode=True (model requests list_dir then final)
    r1 = MagicMock(status_code=200)
    r1.json.return_value = {"choices": [{"message": {"content": '{"action": "list_dir", "path": "."}'}}]}
    r2 = MagicMock(status_code=200)
    r2.json.return_value = {"choices": [{"message": {"content": '{"action": "final", "answer": "Found src_file.py"}'}}]}

    with patch("requests.post", side_effect=[r1, r2]):
        reply1 = sess.send("Explore workspace", server_url="http://127.0.0.1:8080", inspect_mode=True, sandbox_root=tmp_path)
        assert "Found src_file.py" in reply1
    assert not any(m.role == "tool" for m in sess.messages)
    assert sess.messages[-1].role == "assistant"

    # Turn 2: normal turn
    r3 = MagicMock(status_code=200)
    r3.json.return_value = {"choices": [{"message": {"content": "Follow-up ok"}}]}
    with patch("requests.post", return_value=r3):
        reply2 = sess.send("And then?", server_url="http://127.0.0.1:8080")
        assert reply2 == "Follow-up ok"


def test_wf_chat_cli_and_interactive_tui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """Exercise llama-mcp-chat CLI flags (--file, --list, --reset, --delete) and interactive TUI."""
    gguf = tmp_path / "digest.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    (tmp_path / "models.ini").write_text(
        f"[*]\n\n[digest]\nmodel = {gguf}\nmodalities_in = text\nmodalities_out = text\n",
        encoding="utf-8",
    )
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nworkspace = {tmp_path}\nport = 8080\n", encoding="utf-8")
    (tmp_path / "sample.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    mock_sup = MagicMock()
    mock_sup.ensure_running.return_value = True
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"choices": [{"message": {"content": "CLI/TUI reply"}}]}

    with (
        patch("llama_mcp_bridge.chat_lite.LlamaSupervisor", return_value=mock_sup),
        patch("requests.post", return_value=ok_resp),
    ):
        assert (
            chat_main(
                [
                    "--workspace",
                    str(tmp_path),
                    "--session",
                    "cli-1",
                    "--file",
                    f"{tmp_path / 'sample.py'}:1-2",
                    "--json",
                    "Hi CLI",
                ]
            )
            == 0
        )
        cli_out = json.loads(capsys.readouterr().out)
        assert cli_out["reply"] == "CLI/TUI reply"

        # Interactive TUI when stdin.isatty() is True and no prompt is passed
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        inputs = iter(
            [
                "/help",
                "clear",
                "y",
                "help",
                "y",
                "/unknown",
                "/switch",
                "/preset",
                "/preset coder",
                "/embeddings off /inspect off",
                "//ls",
                "/find sample",
                "/file sample.py",
                "/unfile 1",
                "/file sample.py",
                "/unfile sample",
                "/unfile missing",
                "/unfile",
                "/file sample",
                "1",
                "/file clear",
                "/file sample.py:1-2",
                "/compress",
                "/compress 2k",
                "/autocompact 2k",
                "/autocompact",
                "/autocompact off",
                "/new tui-2",
                "/switch ../bad",
                "Hello TUI @sample.py:1-2",
                "/history",
                "/list",
                "1",
                f"/workspace {tmp_path}",
                "/reset",
                "/delete tui-2",
                "/quit",
            ]
        )
        monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
        assert chat_main(["--session", "cli-1"]) == 0
        tui_out = capsys.readouterr().out
        assert "CLI/TUI reply" in tui_out
        assert "Switched to session 'tui-2'" in tui_out
        assert "Invalid session_id" in tui_out
        assert "sample.py" in tui_out
        assert "Compressed " in tui_out

    # CLI --list, --reset, --delete
    assert chat_main(["--workspace", str(tmp_path), "--list", "--json"]) == 0
    assert "cli-1" in json.loads(capsys.readouterr().out)["sessions"]
    assert chat_main(["--workspace", str(tmp_path), "--session", "cli-1", "--reset", "--json"]) == 0
    capsys.readouterr()
    assert chat_main(["--workspace", str(tmp_path), "--session", "cli-1", "--delete", "--json"]) == 0
    capsys.readouterr()


def test_slice_minihash_stale_and_broken(tmp_path: Path) -> None:
    from llama_mcp_bridge.dict_interner import check_slice_status, compute_snippet_minihash

    target = tmp_path / "app.py"
    target.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")
    h = compute_snippet_minihash(target, 2, 3)
    assert check_slice_status(target, 2, 3, h) == "OK"

    # Edit outside range (line 4) -> still OK
    target.write_text("line1\nline2\nline3\nline4_edited\n", encoding="utf-8")
    assert check_slice_status(target, 2, 3, h) == "OK"

    # Edit inside range (line 2) -> STALE
    target.write_text("line1\nline2_changed\nline3\nline4_edited\n", encoding="utf-8")
    assert check_slice_status(target, 2, 3, h) == "STALE"

    # Delete file -> BROKEN
    target.unlink()
    assert check_slice_status(target, 2, 3, h) == "BROKEN"


def test_expand_folder_slices_and_sandbox(tmp_path: Path) -> None:
    from llama_mcp_bridge.chat_lite import expand_folder_slices
    from llama_mcp_bridge.sandbox import SandboxViolationError

    sub = tmp_path / "src"
    sub.mkdir()
    (tmp_path / ".gitignore").write_text("*.log\n", encoding="utf-8")
    (sub / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    (sub / "ignore.log").write_text("secret\n", encoding="utf-8")

    res = expand_folder_slices("src:1-2", tmp_path)
    assert len(res) == 1
    assert res[0][0].endswith("a.py")
    assert res[0][1] == 1 and res[0][2] == 2

    with pytest.raises(SandboxViolationError):
        expand_folder_slices("../outside", tmp_path)


def test_sse_on_token_and_ipc_loop(tmp_path: Path) -> None:
    import io
    import json
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.chat_lite import ChatMessage, ChatSession, run_ipc_loop

    session = ChatSession.load(tmp_path, "ipc-1", preset="digest")
    sse_resp = MagicMock(status_code=200)
    sse_resp.iter_lines.return_value = [
        'data: {"choices": [{"delta": {"content": "hello "}}]}',
        'data: {"choices": [{"delta": {"content": "world"}}]}',
        "data: [DONE]",
    ]
    tokens: list[str] = []
    with patch("requests.post", return_value=sse_resp):
        out = session._complete(
            [ChatMessage(role="user", content="hi")],
            active_preset="digest",
            server_url="http://127.0.0.1:8080",
            api_key="",
            timeout_s=5.0,
            on_token=tokens.append,
        )
    assert out == "hello world"
    assert tokens == ["hello ", "world"]

    stdin = io.StringIO(
        json.dumps({"cmd": "status"})
        + "\n"
        + json.dumps({"cmd": "prompt", "text": "ping"})
        + "\n"
        + json.dumps({"cmd": "unknown"})
        + "\n"
        + json.dumps({"cmd": "quit"})
        + "\n"
    )
    stdout = io.StringIO()
    with patch.object(session, "send", return_value="pong"):
        rc = run_ipc_loop(session, stdin=stdin, stdout=stdout)
    assert rc == 0
    events = [json.loads(line) for line in stdout.getvalue().strip().splitlines()]
    types = [e["type"] for e in events]
    assert "status" in types
    assert "token" in types
    assert "error" in types
    assert "done" in types

    stdin2 = io.StringIO(
        "{bad json\n"
        + json.dumps({"cmd": "preset", "preset": "coder"})
        + "\n"
        + json.dumps({"cmd": "ctx", "ctx_size": 8192})
        + "\n"
        + json.dumps({"cmd": "quit"})
        + "\n"
    )
    stdout2 = io.StringIO()
    assert run_ipc_loop(session, stdin=stdin2, stdout=stdout2) == 0
    assert session.preset == "coder"
    assert session.ctx_size == 8192


def test_tui_slash_commands_ctx_secrets_ls_find_tools(tmp_path: Path, capsys: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover /ctx, /secrets, /ls, /find, /tools, /embeddings, /inspect, /clear, /history in chat_lite."""
    from unittest.mock import patch

    from llama_mcp_bridge.chat_lite import main as chat_main

    (tmp_path / "models.ini").write_text("[*]\nctx-size = 8192\n\n[digest]\nmodel = d.gguf\n", encoding="utf-8")
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nworkspace = {tmp_path}\nmodels_ini = {tmp_path / 'models.ini'}\n", encoding="utf-8")
    (tmp_path / "sample.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    cmds = iter([
        "/ctx 4096",
        "/ctx reset",
        "/ls",
        "/find sample",
        "/secrets list",
        "/secrets clear",
        "/tools",
        "/embeddings off",
        "/inspect off",
        "/clear",
        "/history",
        "/quit",
    ])
    with (
        patch("sys.stdin.isatty", return_value=True),
        patch("builtins.input", side_effect=lambda *_a, **_kw: next(cmds)),
    ):
        rc = chat_main(["--session", "tui-slash", "--workspace", str(tmp_path), "--preset", "digest"])
    assert rc == 0
    out = capsys.readouterr().out  # type: ignore[attr-defined]  # -- dynamic runtime/platform-specific attribute
    assert "4096" in out
