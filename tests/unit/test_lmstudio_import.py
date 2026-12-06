"""Unit tests for LM Studio model importer and --import-lmstudio CLI."""

from __future__ import annotations

import struct
from pathlib import Path
from unittest.mock import patch

from llama_mcp_bridge.gguf_header import GgufMetadata
from llama_mcp_bridge.hardware import detect_hardware
from llama_mcp_bridge.lmstudio_import import import_lmstudio_models, resolve_lmstudio_models_dir


def _write_minimal_gguf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # GGUF v3 header with 0 tensors, 0 kv pairs
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))


def _fake_profile():
    return detect_hardware()


def test_resolve_lmstudio_models_dir_env_and_explicit(tmp_path: Path, monkeypatch) -> None:
    lms_dir = tmp_path / "lms"
    lms_dir.mkdir()
    assert resolve_lmstudio_models_dir(lms_dir) == lms_dir
    assert resolve_lmstudio_models_dir(tmp_path / "missing") is None
    monkeypatch.setenv("LMSTUDIO_MODELS_DIR", str(lms_dir))
    assert resolve_lmstudio_models_dir() == lms_dir


def test_import_lmstudio_multishard_mmproj_and_orphan(tmp_path: Path) -> None:
    lms_root = tmp_path / "lmstudio_models"
    repo = lms_root / "pub" / "qwen-vl"
    _write_minimal_gguf(repo / "qwen-vl-00001-of-00002.gguf")
    _write_minimal_gguf(repo / "qwen-vl-00002-of-00002.gguf")
    _write_minimal_gguf(repo / "mmproj-qwen-vl.gguf")

    orphan_repo = lms_root / "pub" / "orphan-mm"
    _write_minimal_gguf(orphan_repo / "mmproj-only.gguf")

    models_dir = tmp_path / "models"
    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[*]\n\n", encoding="utf-8")

    # Seed a dangling symlink to verify pruning during import
    dead_dir = models_dir / "canonical" / "dead"
    dead_dir.mkdir(parents=True)
    (dead_dir / "dead.gguf").symlink_to(tmp_path / "nonexistent.gguf")

    fake_meta = GgufMetadata(
        architecture="qwen2vl",
        n_layers=32,
        embedding_length=4096,
        n_heads=32,
        head_count_kv=[8] * 32,
        key_length=128,
        value_length=128,
        max_context_length=8192,
        sliding_window=0,
        swa_layers=[],
        file_size_bytes=1024,
        has_vision_encoder=True,
    )
    with patch("llama_mcp_bridge.lmstudio_import.parse_gguf_header", return_value=fake_meta):
        rep = import_lmstudio_models(
            lmstudio_dir=lms_root,
            models_dir=models_dir,
            models_ini=models_ini,
            profile=_fake_profile(),
        )
    assert rep.imported == ["qwen-vl"]
    assert any(s[0] == "mmproj-only.gguf" for s in rep.skipped)
    assert len(rep.pruned) == 1
    assert (models_dir / "canonical" / "qwen-vl" / "qwen-vl-00001-of-00002.gguf").exists()
    assert (models_dir / "canonical" / "qwen-vl" / "qwen-vl-00002-of-00002.gguf").exists()
    assert (models_dir / "canonical" / "qwen-vl" / "mmproj-qwen-vl.gguf").exists()
    assert (models_dir / "qwen-vl" / "qwen-vl-00001-of-00002.gguf").exists()
    assert (models_dir / "qwen-vl" / "mmproj-qwen-vl.gguf").exists()


def test_models_cli_import_lmstudio_and_prune_links(tmp_path: Path, monkeypatch) -> None:
    from llama_mcp_bridge.models_cli import main as models_main

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "bridge.ini").write_text(f"[bridge]\nworkspace = {ws}\nmodels_dir = {ws / 'models'}\n", encoding="utf-8")
    (ws / "models.ini").write_text("[*]\n\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    lms_root = tmp_path / "lms"
    lms_root.mkdir()
    monkeypatch.setattr("sys.argv", ["llama-mcp-models", "--dir", str(ws), "--import-lmstudio", "--lmstudio-dir", str(lms_root)])
    models_main()
    monkeypatch.setattr("sys.argv", ["llama-mcp-models", "--dir", str(ws), "--prune-links", "list"])
    models_main()
