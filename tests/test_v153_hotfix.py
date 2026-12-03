"""Regression tests for v1.5.3 hotfix: models.server.ini materialisation and reload sync."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import llama_mcp_bridge.bridge as bridge_mod
from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.supervisor import LlamaSupervisor, materialize_server_models_ini


def test_materialize_server_models_ini_strips_bridge_keys_and_preserves_mtime(tmp_path: Path) -> None:
    """materialize_server_models_ini() strips bridge keys, keeps comments/options, and skips no-op writes."""
    ini = tmp_path / "models.ini"
    ini.write_text(
        "# Header comment\n"
        "[digest]\n"
        "model = /models/digest.gguf\n"
        "ctx-size = 8192\n"
        "system-prompt = You are helpful.\n"
        "system_prompt_file = prompt.txt\n"
        "fallback-preset = coder\n"
        "fallback_preset = coder\n"
        "embeddings-preset = embed\n"
        "embeddings_preset = embed\n"
        "show-thinking = false\n"
        "show_thinking = true\n"
        "modalities-in = text\n"
        "modalities_in = text,vision\n"
        "modalities-out = text\n"
        "modalities_out = audio\n",
        encoding="utf-8",
    )

    out = materialize_server_models_ini(ini)
    assert out == tmp_path / ".cache" / "models.server.ini"
    text = out.read_text(encoding="utf-8")
    assert "# Header comment" in text
    assert "model = /models/digest.gguf" in text
    assert "ctx-size = 8192" in text
    for forbidden in (
        "system-prompt",
        "system_prompt",
        "fallback-preset",
        "fallback_preset",
        "embeddings-preset",
        "embeddings_preset",
        "show-thinking",
        "show_thinking",
        "modalities-in",
        "modalities_in",
        "modalities-out",
        "modalities_out",
    ):
        assert forbidden not in text

    mtime1 = out.stat().st_mtime_ns
    out2 = materialize_server_models_ini(ini)
    assert out2 == out
    assert out2.stat().st_mtime_ns == mtime1


def test_check_and_reload_models_ini_updates_server_ini(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live edits to models.ini update .cache/models.server.ini on check_and_reload_models_ini()."""
    ini = tmp_path / "models.ini"
    ini.write_text(
        "[digest]\nmodel = /models/a.gguf\nshow_thinking = false\n",
        encoding="utf-8",
    )
    (tmp_path / "bridge.ini").write_text("[bridge]\nauto_spawn = false\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    monkeypatch.setattr(bridge_mod, "_MODELS_INI_STATE", None)
    monkeypatch.setattr(bridge_mod, "_MODELS_INI_STAT_CACHE", None)

    # Initial snapshot materialises models.server.ini
    assert bridge_mod.check_and_reload_models_ini() is False
    server_ini = tmp_path / ".cache" / "models.server.ini"
    assert server_ini.is_file()
    assert "model = /models/a.gguf" in server_ini.read_text(encoding="utf-8")
    assert "show_thinking" not in server_ini.read_text(encoding="utf-8")

    # Live edit to models.ini
    ini.write_text(
        "[digest]\nmodel = /models/b.gguf\nsystem-prompt = secret\n",
        encoding="utf-8",
    )
    assert bridge_mod.check_and_reload_models_ini() is True
    updated = server_ini.read_text(encoding="utf-8")
    assert "model = /models/b.gguf" in updated
    assert "system-prompt" not in updated


def test_supervisor_spawns_with_sanitised_server_models_ini(tmp_path: Path) -> None:
    """LlamaSupervisor passes .cache/models.server.ini to --models-preset."""
    ini = tmp_path / "models.ini"
    ini.write_text("[digest]\nmodel = /models/a.gguf\nshow_thinking = false\n", encoding="utf-8")
    cfg = BridgeConfig(
        workspace=str(tmp_path),
        models_ini=str(ini),
        models_dir=str(tmp_path / "models"),
        llama_server_bin="llama-server",
    )
    sup = LlamaSupervisor(cfg)
    mock_proc = MagicMock()
    mock_proc.poll.return_value = None
    with patch("llama_mcp_bridge.supervisor.subprocess.Popen", return_value=mock_proc) as popen_mock:
        assert sup._start_server() is True
        cmd = popen_mock.call_args[0][0]
        idx = cmd.index("--models-preset")
        assert cmd[idx + 1] == str(tmp_path / ".cache" / "models.server.ini")
