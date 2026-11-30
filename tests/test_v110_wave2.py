"""Regression tests for v1.1.0 Wave 2: F29, F30, F31, and B26."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from llama_mcp_bridge import gguf_header, installer, models_cli, presets
from llama_mcp_bridge.supervisor import LlamaSupervisor


def test_f29_prune_unreferenced_models_recursive_and_empty_dirs(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    (models_dir / "digest").mkdir(parents=True)
    (models_dir / "orphan").mkdir(parents=True)
    kept = models_dir / "digest" / "kept.gguf"
    kept.write_bytes(b"GGUF")
    stale = models_dir / "orphan" / "stale.gguf"
    stale.write_bytes(b"GGUF")
    (tmp_path / "models.ini").write_text(f"[digest]\nmodel = {kept}\n", encoding="utf-8")

    pruned = presets.prune_unreferenced_models(tmp_path / "models.ini", models_dir, dry_run=False)
    assert pruned == ["orphan/stale.gguf"]
    assert kept.is_file()
    assert not (models_dir / "orphan").exists()


def test_f30_migrate_layout_dry_run_and_online_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    assert len(dry_moves) == 1
    assert flat_gguf.is_file()

    with (
        patch.object(LlamaSupervisor, "_check_health", return_value=True),
        patch("sys.argv", ["llama-mcp-models", "migrate-layout"]),
        pytest.raises(SystemExit) as exc_info,
    ):
        models_cli.main()
    assert exc_info.value.code == 1

    moves = presets.migrate_models_layout(ini, models_dir, dry_run=False)
    assert len(moves) == 1
    assert not flat_gguf.exists()
    assert (models_dir / "digest" / "digest.gguf").is_file()


def test_f31_gguf_metadata_multimodal_defaults() -> None:
    meta = gguf_header.GgufMetadata(
        architecture="qwen2vl",
        n_layers=24,
        max_context_length=32768,
        embedding_length=2048,
        n_heads=16,
        head_count_kv=[8] * 24,
        key_length=128,
        value_length=128,
        sliding_window=None,
        swa_layers=[False] * 24,
        has_vision_encoder=True,
        has_audio_encoder=True,
        is_tts=False,
    )
    assert meta.has_vision_encoder is True
    assert meta.has_audio_encoder is True
    assert meta.is_tts is False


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

    installer._run_doctor(json_output=True)
    payload = json.loads(capsys.readouterr().out)
    checks = {c["check"]: c for c in payload["checks"]}
    assert "Model path collisions" in checks
    assert checks["Model path collisions"]["status"] == "WARN"
    assert "migrate-layout" in checks["Model path collisions"]["details"]
