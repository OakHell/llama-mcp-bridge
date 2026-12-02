"""Wave 4 tests for unified multi-prompt ask_preset and ask_batch deprecation."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from llama_mcp_bridge.bridge import ask_batch, ask_preset
from llama_mcp_bridge.config import BridgeConfig


def test_ask_preset_single_prompt_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text("[coder]\nmodel = c.gguf\n", encoding="utf-8")
    monkeypatch.setattr("llama_mcp_bridge.bridge.load_config", lambda *a, **kw: BridgeConfig(models_ini=str(ini)))
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.requests.post",
        lambda *a, **kw: SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "single-ok"}}]},
            text="single-ok",
        ),
    )
    assert ask_preset(preset="coder", prompt="hi") == "single-ok"


def test_ask_preset_multi_prompt_parallel_and_shared_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text("[vision]\nmodel = v.gguf\nmmproj = mm.gguf\nmodalities_in = text,image\nparallel = 2\n", encoding="utf-8")
    (tmp_path / "mm.gguf").write_bytes(b"GGUF")
    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini), sandbox_root=str(tmp_path)),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.requests.post",
        lambda url, json, **kw: SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": f"ans:{json['messages'][-1]['content'][-1]['text']}"}}]},
            text="ok",
        ),
    )

    with patch("llama_mcp_bridge.bridge._collect_image_uris", return_value=(["data:image/png;base64,AA=="], None)) as mock_img:
        raw = ask_preset(preset="vision", prompt=["q1", "q2", "q3"], image_paths=[str(img)], parallel=4)

    mock_img.assert_called_once()
    data = json.loads(raw)
    assert data["preset"] == "vision"
    assert data["parallel"] == 2  # capped by slot_parallel=2
    assert [r["index"] for r in data["results"]] == [0, 1, 2]
    assert [r["prompt"] for r in data["results"]] == ["q1", "q2", "q3"]
    assert all(r["ok"] is True for r in data["results"])


def test_ask_preset_empty_prompt_list_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text("[coder]\nmodel = c.gguf\n", encoding="utf-8")
    monkeypatch.setattr("llama_mcp_bridge.bridge.load_config", lambda *a, **kw: BridgeConfig(models_ini=str(ini)))
    err = json.loads(ask_preset(preset="coder", prompt=[]))
    assert "error" in err


def test_ask_batch_delegates_and_warns_deprecated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text("[coder]\nmodel = c.gguf\nparallel = 2\n", encoding="utf-8")
    monkeypatch.setattr("llama_mcp_bridge.bridge.load_config", lambda *a, **kw: BridgeConfig(models_ini=str(ini)))
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.requests.post",
        lambda url, json, **kw: SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": f"ok:{json['messages'][-1]['content']}"}}]},
            text="ok",
        ),
    )
    with caplog.at_level(logging.WARNING):
        raw = asyncio.run(ask_batch(preset="coder", prompts=["p1", "p2"]))
    data = json.loads(raw)
    assert data["deprecated"] is True
    assert data["preset"] == "coder"
    assert data["parallel"] == 2
    assert len(data["results"]) == 2
    assert any("ask_batch is deprecated" in r.message for r in caplog.records)
