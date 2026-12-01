"""Unit tests for v1.3.0 Wave 1: audio input support (F32)."""

from __future__ import annotations

import asyncio
import base64
import configparser
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llama_mcp_bridge.bridge import ask_batch, ask_preset
from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.discovery import encode_audio_parts


def _write_audio_ini(ini_path: Path, *, with_audio: bool = True, with_mmproj: bool = True) -> None:
    cp = configparser.ConfigParser(interpolation=None)
    sec: dict[str, str] = {"model": "/tmp/audio.gguf"}
    if with_audio:
        sec["modalities_in"] = "text,audio"
    else:
        sec["modalities_in"] = "text"
    if with_mmproj:
        sec["mmproj"] = "/tmp/mmproj.gguf"
    cp["audio_preset"] = sec
    cp["digest"] = {"model": "/tmp/digest.gguf"}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)


def test_encode_audio_parts_validation_errors(tmp_path: Path) -> None:
    missing = tmp_path / "missing.wav"
    with pytest.raises(ValueError, match="not found"):
        encode_audio_parts(audio_path=str(missing))

    subdir = tmp_path / "dir.wav"
    subdir.mkdir()
    with pytest.raises(ValueError, match="not a regular file"):
        encode_audio_parts(audio_path=str(subdir))

    bad_ext = tmp_path / "clip.txt"
    bad_ext.write_bytes(b"hello")
    with pytest.raises(ValueError, match="Unsupported audio extension"):
        encode_audio_parts(audio_path=str(bad_ext))

    big = tmp_path / "big.wav"
    big.write_bytes(b"0" * 32)
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        encode_audio_parts(audio_path=str(big), max_bytes=16)


def test_ask_preset_audio_preflight_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav = tmp_path / "sample.wav"
    wav.write_bytes(b"RIFFdata")

    ini_no_audio = tmp_path / "no_audio.ini"
    _write_audio_ini(ini_no_audio, with_audio=False, with_mmproj=True)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_no_audio)),
    )
    out = ask_preset(preset="audio_preset", prompt="Transcribe", audio_path=str(wav))
    assert out.startswith("Error:")
    assert "modalities_in = text,audio" in out

    ini_no_mmproj = tmp_path / "no_mmproj.ini"
    _write_audio_ini(ini_no_mmproj, with_audio=True, with_mmproj=False)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_no_mmproj)),
    )
    out2 = ask_preset(preset="audio_preset", prompt="Transcribe", audio_paths=[str(wav)])
    assert out2.startswith("Error:")
    assert "mmproj" in out2


def test_ask_preset_encodes_wav_and_mp3_in_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav = tmp_path / "a.wav"
    mp3 = tmp_path / "b.mp3"
    wav.write_bytes(b"WAVBYTES")
    mp3.write_bytes(b"MP3BYTES")

    ini_path = tmp_path / "models.ini"
    _write_audio_ini(ini_path, with_audio=True, with_mmproj=True)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_path)),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)

    captured_payloads: list[dict[str, Any]] = []

    def _fake_post(url: str, json: dict[str, Any], **kwargs: Any) -> SimpleNamespace:
        captured_payloads.append(json)
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "ok"}}]},
            text="ok",
        )

    monkeypatch.setattr("llama_mcp_bridge.bridge.requests.post", _fake_post)

    out = ask_preset(
        preset="audio_preset",
        prompt="Describe audio",
        audio_path=str(wav),
        audio_paths=[str(mp3), str(wav)],
    )
    assert "ok" in out
    assert len(captured_payloads) == 1
    user_content = captured_payloads[0]["messages"][-1]["content"]
    audio_parts = [p for p in user_content if p.get("type") == "input_audio"]
    assert len(audio_parts) == 2
    assert audio_parts[0]["input_audio"]["format"] == "wav"
    assert audio_parts[0]["input_audio"]["data"] == base64.b64encode(b"WAVBYTES").decode("utf-8")
    assert audio_parts[1]["input_audio"]["format"] == "mp3"
    assert audio_parts[1]["input_audio"]["data"] == base64.b64encode(b"MP3BYTES").decode("utf-8")


def test_ask_batch_audio_and_oom_fallback_drops_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"WAVBYTES")
    ini_path = tmp_path / "models.ini"
    _write_audio_ini(ini_path, with_audio=True, with_mmproj=True)

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_path), fallback_on_oom=True),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.get_stderr_tail", lambda self: ["CUDA out of memory"])

    calls: list[dict[str, Any]] = []

    def _fake_post(url: str, json: dict[str, Any], **kwargs: Any) -> SimpleNamespace:
        calls.append(json)
        if json["model"] == "audio_preset":
            raise TimeoutError("CUDA out of memory")
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "digest-ok"}}]},
            text="digest-ok",
        )

    monkeypatch.setattr("llama_mcp_bridge.bridge.requests.post", _fake_post)

    raw_batch = asyncio.run(
        ask_batch(
            preset="audio_preset",
            prompts=["Transcribe"],
            audio_paths=[str(wav)],
        )
    )
    parsed = json.loads(raw_batch)
    assert parsed["results"][0]["ok"] is True
    assert "(text-only; audio dropped)" in parsed["results"][0]["output"]
    # Second call (digest fallback) must be text-only
    assert isinstance(calls[1]["messages"][-1]["content"], str)
