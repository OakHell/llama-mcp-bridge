"""Regression tests for v1.5.2 hotfix: sandbox_root cwd fallback and XML tool_call parsing."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from llama_mcp_bridge.bridge import ask_batch, ask_preset, search_files
from llama_mcp_bridge.config import load_config
from llama_mcp_bridge.inspector import _parse_action, run_bounded_inspection


def test_load_config_leaves_sandbox_root_empty_when_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load_config() must not default config.sandbox_root to workspace/LLAMA_MCP_HOME."""
    home = tmp_path / "mnt_ai"
    home.mkdir()
    (home / "bridge.ini").write_text("[bridge]\nauto_spawn = false\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(home))

    cfg = load_config()
    assert cfg.workspace == str(home.resolve())
    assert cfg.sandbox_root == ""


def test_relative_paths_resolve_against_cwd_not_llama_mcp_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ask_preset, search_files, and ask_batch must resolve relative paths against cwd."""
    home = tmp_path / "mnt_ai"
    home.mkdir()
    (home / "bridge.ini").write_text("[bridge]\nauto_spawn = false\n", encoding="utf-8")
    (home / "models.ini").write_text(
        "[digest]\nmodel = dummy.gguf\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLAMA_MCP_HOME", str(home))

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "app.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
    monkeypatch.chdir(repo)

    # 1. search_files resolves relative 'src' against cwd (repo), not home
    search_raw = search_files(query="hello", file_paths=["src"], use_embeddings=False)
    search_data = json.loads(search_raw)
    assert "results" in search_data
    assert any("src/app.py" in Path(r["path"]).as_posix() for r in search_data["results"])

    # 2. ask_preset resolves relative 'src' against cwd (repo), not home
    mock_resp = SimpleNamespace(
        status_code=200,
        json=lambda: {"choices": [{"message": {"content": "ok"}}]},
        text="ok",
    )
    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", return_value=None),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=mock_resp),
    ):
        res = ask_preset(preset="digest", prompt="Check", file_paths=["src/app.py"])
        assert res == "ok"

        # 3. ask_batch resolves relative output_paths against cwd (repo), not home
        batch_raw = asyncio.run(
            ask_batch(
                preset="digest",
                prompts=["Check"],
                output_paths=["out.txt"],
            )
        )
        batch_data = json.loads(batch_raw)
        assert len(batch_data["results"]) == 1
        assert (repo / "out.txt").exists()
        assert not (home / "out.txt").exists()


def test_parse_action_xml_tool_call() -> None:
    """_parse_action() parses <tool_call><function=...> XML blocks and rejects malformed ones."""
    xml = (
        "<tool_call>\n"
        "<function=search_code>\n"
        "<parameter=path>\n"
        "src/llama_mcp_bridge/hygiene.py\n"
        "</parameter>\n"
        "<parameter=query>\n"
        "strip_explicit_tags\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    obj, err = _parse_action(xml)
    assert err is None
    assert obj == {
        "action": "search_code",
        "paths": ["src/llama_mcp_bridge/hygiene.py"],
        "query": "strip_explicit_tags",
    }

    bad_obj, bad_err = _parse_action("<tool_call><broken></tool_call>")
    assert bad_obj is None
    assert bad_err is not None
    assert "Malformed <tool_call>" in bad_err


def test_run_bounded_inspection_handles_xml_tool_call(tmp_path: Path) -> None:
    """run_bounded_inspection() executes XML <tool_call> actions without leaking tags."""
    (tmp_path / "hygiene.py").write_text("def strip_explicit_tags(x):\n    return x\n", encoding="utf-8")

    replies = iter([
        (
            "<tool_call>\n"
            "<function=search_code>\n"
            "<parameter=path>\n"
            "hygiene.py\n"
            "</parameter>\n"
            "<parameter=query>\n"
            "strip_explicit_tags\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        ),
        "Found strip_explicit_tags in hygiene.py.",
    ])

    result = run_bounded_inspection(
        "Find strip_explicit_tags",
        query_fn=lambda _p: next(replies),
        sandbox_root=tmp_path,
        max_steps=3,
    )
    assert "<tool_call>" not in result
    assert "Found strip_explicit_tags in hygiene.py." in result
