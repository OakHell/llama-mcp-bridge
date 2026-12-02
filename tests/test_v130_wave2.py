"""Unit tests for v1.3.0 Wave 2: workspace-bounded output_path (S10) and TTS routing (F33)."""

from __future__ import annotations

import asyncio
import configparser
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llama_mcp_bridge.bridge import ask_batch, ask_preset
from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.discovery import resolve_safe_output_path


def _write_ini(ini_path: Path, *, modalities_out: str = "text") -> None:
    cp = configparser.ConfigParser(interpolation=None)
    cp["speaker"] = {"model": "/tmp/tts.gguf", "modalities_out": modalities_out}
    cp["digest"] = {"model": "/tmp/digest.gguf"}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)


def test_resolve_safe_output_path_rejects_escapes_and_dirs(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    # Traversal
    with pytest.raises(ValueError, match="escapes"):
        resolve_safe_output_path("../escape.wav", ws)

    # Symlinked parent directory pointing outside workspace
    sym_dir = ws / "sym_dir"
    os.symlink(outside, sym_dir)
    with pytest.raises(ValueError, match="escapes"):
        resolve_safe_output_path("sym_dir/out.wav", ws)

    # Symlinked target file pointing outside workspace
    ext_file = outside / "target.wav"
    ext_file.write_bytes(b"x")
    sym_file = ws / "sym_file.wav"
    os.symlink(ext_file, sym_file)
    with pytest.raises(ValueError, match="symlink escapes"):
        resolve_safe_output_path("sym_file.wav", ws)

    # Directory target
    sub = ws / "subdir"
    sub.mkdir()
    with pytest.raises(ValueError, match="directory"):
        resolve_safe_output_path("subdir", ws)

    # Valid nested relative path
    ok = resolve_safe_output_path("nested/out.wav", ws)
    assert ok == ws.resolve() / "nested" / "out.wav"


def test_ask_preset_text_output_path_and_upfront_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    (ws / "models").mkdir(parents=True)
    monkeypatch.chdir(ws)
    ini_path = ws / "models.ini"
    _write_ini(ini_path, modalities_out="text")

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_path), models_dir=str(ws / "models")),
    )
    called = False

    def _fail_if_called(*a: Any, **kw: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("llama-server should not be called on invalid output_path")

    monkeypatch.setattr("llama_mcp_bridge.bridge.requests.post", _fail_if_called)

    err = ask_preset(preset="digest", prompt="Hi", output_path="../escape.txt")
    assert err.startswith("Error:")
    assert not called

    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.requests.post",
        lambda *a, **kw: SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "hello world"}}]},
            text="hello world",
        ),
    )

    ok = ask_preset(preset="digest", prompt="Hi", output_path="notes/reply.txt")
    assert "Saved output" in ok
    saved = ws / "notes" / "reply.txt"
    assert saved.is_file()
    assert "hello world" in saved.read_text(encoding="utf-8")


def test_ask_preset_tts_routes_speech_and_falls_back_to_tts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    (ws / "models").mkdir(parents=True)
    monkeypatch.chdir(ws)
    ini_path = ws / "models.ini"
    _write_ini(ini_path, modalities_out="text,audio")

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_path), models_dir=str(ws / "models")),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)

    urls: list[str] = []

    def _fake_post(url: str, json: dict[str, Any], **kwargs: Any) -> SimpleNamespace:
        urls.append(url)
        if url.endswith("/v1/audio/speech"):
            return SimpleNamespace(status_code=404, content=b"", text="Not Found")
        return SimpleNamespace(status_code=200, content=b"RIFFWAVEDATA", text="")

    monkeypatch.setattr("llama_mcp_bridge.bridge.requests.post", _fake_post)

    out = ask_preset(preset="speaker", prompt="Say hello", output_path="audio/hello.wav")
    assert "Saved TTS audio (wav, 12 bytes)" in out
    assert urls[0].endswith("/v1/audio/speech")
    assert urls[1].endswith("/tts")
    assert (ws / "audio" / "hello.wav").read_bytes() == b"RIFFWAVEDATA"


def test_ask_batch_per_item_output_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    (ws / "models").mkdir(parents=True)
    monkeypatch.chdir(ws)
    ini_path = ws / "models.ini"
    _write_ini(ini_path, modalities_out="text")

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_path), models_dir=str(ws / "models")),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.requests.post",
        lambda *a, **kw: SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "batch-ok"}}]},
            text="batch-ok",
        ),
    )

    raw = asyncio.run(
        ask_batch(
            preset="digest",
            prompts=["One", "Two"],
            output_paths=["out/one.txt", None],
        )
    )
    parsed = json.loads(raw)
    assert parsed["results"][0]["ok"] is True
    assert "Saved output" in parsed["results"][0]["output"]
    assert (ws / "out" / "one.txt").is_file()
    assert "batch-ok" in parsed["results"][1]["output"]
