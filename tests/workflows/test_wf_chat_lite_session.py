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
    assert any(m.role == "tool" and "[inspect_mode]" in m.content for m in sess.messages)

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
