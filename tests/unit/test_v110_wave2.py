"""Regression tests for v1.1.0 Wave 2: F29, F30, F31, and B26."""

from __future__ import annotations

import configparser
import json
import struct
from pathlib import Path
from unittest.mock import patch

import pytest

from llama_mcp_bridge import gguf_header, installer, models_cli, presets
from llama_mcp_bridge.supervisor import LlamaSupervisor


def _pack_gguf_kv_str(key: str, val: str) -> bytes:
    kb = key.encode("utf-8")
    vb = val.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb


def _pack_gguf_kv_u32(key: str, val: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, val)


def _pack_gguf_kv_bool(key: str, val: bool) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I?", 7, val)


def test_f29_prune_unreferenced_models_recursive_and_empty_dirs(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    (models_dir / "digest").mkdir(parents=True)
    (models_dir / "a" / "b").mkdir(parents=True)
    kept = models_dir / "digest" / "kept.gguf"
    kept.write_bytes(b"GGUF")
    stale = models_dir / "a" / "b" / "stale.gguf"
    stale.write_bytes(b"GGUF")
    ini = tmp_path / "models.ini"
    ini.write_text(f"[digest]\nmodel = {kept}\n", encoding="utf-8")

    pruned = presets.prune_unreferenced_models(ini, models_dir, dry_run=False)
    assert pruned == ["a/b/stale.gguf"]
    assert kept.is_file()
    assert not (models_dir / "a").exists()

    cp = configparser.ConfigParser(interpolation=None)
    cp.read(ini, encoding="utf-8")
    assert cp.get("digest", "model") == str(kept)


def test_f30_migrate_layout_dry_run_and_online_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    flat_gguf = models_dir / "digest.gguf"
    flat_gguf.write_bytes(b"GGUF")
    ini = tmp_path / "models.ini"
    ini.write_text(f"[digest]\nmodel = {flat_gguf}\n", encoding="utf-8")
    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nmodels_dir = {models_dir}\nmodels_ini = {ini}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    dry_moves = presets.migrate_models_layout(ini, models_dir, dry_run=True)
    assert len(dry_moves) == 2
    assert flat_gguf.is_file()
    assert str(flat_gguf) in ini.read_text(encoding="utf-8")

    with (
        patch.object(LlamaSupervisor, "_check_health", return_value=True),
        patch("sys.argv", ["llama-mcp-models", "migrate-layout"]),
        pytest.raises(SystemExit) as exc_info,
    ):
        models_cli.main()
    assert exc_info.value.code == 1
    assert "ONLINE" in capsys.readouterr().out

    # Shared flat file across two presets migrates into canonical/shared/ + symlinks in p1/ and p2/
    shared_gguf = models_dir / "shared.gguf"
    shared_gguf.write_bytes(b"GGUF")
    shared_ini = tmp_path / "shared.ini"
    shared_ini.write_text(f"[p1]\nmodel = {shared_gguf}\n\n[p2]\nmodel = {shared_gguf}\n", encoding="utf-8")
    shared_moves = presets.migrate_models_layout(shared_ini, models_dir, dry_run=False)
    assert len(shared_moves) == 3
    assert (models_dir / "canonical" / "shared" / "shared.gguf").is_file()
    assert (models_dir / "p1" / "shared.gguf").is_symlink()
    assert (models_dir / "p2" / "shared.gguf").is_symlink()

    moves = presets.migrate_models_layout(ini, models_dir, dry_run=False)
    assert len(moves) == 2
    assert not flat_gguf.exists()
    migrated = models_dir / "digest" / "digest.gguf"
    assert migrated.is_symlink()
    assert (models_dir / "canonical" / "digest" / "digest.gguf").is_file()
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(ini, encoding="utf-8")
    assert cp.get("digest", "model") == str(migrated)


def test_f31_gguf_binary_header_multimodal_detection(tmp_path: Path) -> None:
    gguf_path = tmp_path / "mm.gguf"
    kvs = (
        _pack_gguf_kv_str("general.architecture", "qwen2vl_tts")
        + _pack_gguf_kv_u32("qwen2vl_tts.block_count", 24)
        + _pack_gguf_kv_bool("clip.has_vision_encoder", True)
        + _pack_gguf_kv_bool("clip.has_audio_encoder", True)
    )
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, 4) + kvs
    gguf_path.write_bytes(header)

    meta = gguf_header.parse_gguf_header(gguf_path)
    assert meta.has_vision_encoder is True
    assert meta.has_audio_encoder is True
    assert meta.is_tts is True


def test_b26_doctor_warns_on_case_folded_mmproj_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    gguf = ws / "m.gguf"
    gguf.write_bytes(b"GGUF")
    mm1 = ws / "mmproj-BF16.gguf"
    mm1.write_bytes(b"GGUF")
    (ws / "models.ini").write_text(
        f"[vision]\nmodel = {gguf}\nmmproj = {mm1}\n\n"
        f"[vision-deep]\nmodel = {gguf}\nmmproj = {ws / 'mmproj-bf16.gguf'}\n",
        encoding="utf-8",
    )
    (ws / "bridge.ini").write_text(f"[bridge]\nworkspace = {ws}\nmodels_ini = {ws / 'models.ini'}\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    with (
        patch("llama_mcp_bridge.installer._find_llama_server", return_value="/usr/bin/llama-server"),
        patch("llama_mcp_bridge.installer.subprocess.run", return_value=type("R", (), {"returncode": 0, "stdout": "version: 1\n", "stderr": ""})()),
        patch.object(LlamaSupervisor, "get_status", return_value={"healthy": False, "tier": "8gb", "residency": "moderate", "models": {}}),
    ):
        installer._run_doctor(json_output=True)
    payload = json.loads(capsys.readouterr().out)
    checks = {c["check"]: c for c in payload["checks"]}
    assert "Model path collisions" in checks
    assert checks["Model path collisions"]["status"] == "WARN"
    details = checks["Model path collisions"]["details"]
    assert "vision" in details
    assert "vision-deep" in details
    assert "migrate-layout" in details
