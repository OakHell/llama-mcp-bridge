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
    assert (ws / "models.ini").is_file()


def test_lmstudio_resolve_dir_missing_corrupt_gguf_and_dry_run(tmp_path: Path, monkeypatch) -> None:
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.lmstudio_import import import_lmstudio_models, resolve_lmstudio_models_dir

    monkeypatch.delenv("LMSTUDIO_MODELS_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "winhome"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert resolve_lmstudio_models_dir(None) is None

    lms_home = tmp_path / ".lmstudio" / "models"
    lms_home.mkdir(parents=True)
    assert resolve_lmstudio_models_dir(None) == lms_home

    profile = SystemProfile(
        os_name="linux",
        arch="x86_64",
        gpu_vendor="nvidia",
        gpu_name="RTX 4060",
        vram_gb=8.0,
        compute_cap="8.9",
        distro_family="ubuntu",
        tier="8gb",
    )
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    monkeypatch.setenv("HOME", str(empty_home))
    monkeypatch.delenv("USERPROFILE", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: empty_home))
    missing_rep = import_lmstudio_models(
        models_dir=tmp_path / "models",
        models_ini=tmp_path / "models.ini",
        profile=profile,
        lmstudio_dir=None,
    )
    assert "LM Studio models directory not found." in missing_rep.warnings

    repo = lms_home / "pub" / "broken-repo"
    repo.mkdir(parents=True)
    (repo / "broken.gguf").write_bytes(b"BAD!")
    dry_rep = import_lmstudio_models(
        models_dir=tmp_path / "models",
        models_ini=tmp_path / "models.ini",
        profile=profile,
        lmstudio_dir=lms_home,
        dry_run=True,
    )
    assert len(dry_rep.skipped) == 1
    assert dry_rep.skipped[0][0] == "broken"
    assert not (tmp_path / "models").exists()


def test_ollama_import_helpers_system_layer_and_missing_projector(tmp_path: Path) -> None:
    import json
    import struct

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.ollama_import import (
        _create_symlink,
        _digest_to_blob_path,
        _manifest_model_and_tag,
        import_ollama_models,
    )

    assert _digest_to_blob_path(tmp_path, "nocolon") is None
    assert _digest_to_blob_path(tmp_path, "sha256:") is None
    manifests_root = tmp_path / "manifests"
    manifests_root.mkdir()
    assert _manifest_model_and_tag(manifests_root / "my-model", manifests_root) == ("my-model", "latest")

    target_a = tmp_path / "a.bin"
    target_b = tmp_path / "b.bin"
    target_a.write_bytes(b"a")
    target_b.write_bytes(b"b")
    link = tmp_path / "link.bin"
    _create_symlink(target_a, link)
    _create_symlink(target_a, link)  # same target -> no-op
    _create_symlink(target_b, link)  # different target -> replaced
    assert link.resolve() == target_b.resolve()

    reg = tmp_path / "regular.bin"
    reg.write_bytes(b"reg")
    try:
        _create_symlink(target_a, reg)
        raise AssertionError("Expected FileExistsError")
    except FileExistsError:
        pass

    ollama_dir = tmp_path / "ollama"
    blobs = ollama_dir / "blobs"
    blobs.mkdir(parents=True)
    key = b"general.architecture"
    val = b"llama"
    k2 = b"llama.block_count"
    gguf_bytes = (
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 2)
        + struct.pack("<Q", len(key))
        + key
        + struct.pack("<I", 8)
        + struct.pack("<Q", len(val))
        + val
        + struct.pack("<Q", len(k2))
        + k2
        + struct.pack("<II", 4, 32)
    )
    (blobs / "sha256-model1").write_bytes(gguf_bytes)
    (blobs / "sha256-sys1").write_text("You are helpful.", encoding="utf-8")

    man_dir = ollama_dir / "manifests" / "registry.ollama.ai" / "library" / "mymodel"
    man_dir.mkdir(parents=True)
    (man_dir / "latest").write_text(
        json.dumps(
            {
                "layers": [
                    {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:model1"},
                    {"mediaType": "application/vnd.ollama.image.projector", "digest": "sha256:missingproj"},
                    {"mediaType": "application/vnd.ollama.image.system", "digest": "sha256:sys1"},
                ]
            }
        ),
        encoding="utf-8",
    )

    profile = SystemProfile(
        os_name="linux",
        arch="x86_64",
        gpu_vendor="nvidia",
        gpu_name="RTX 4060",
        vram_gb=8.0,
        compute_cap="8.9",
        distro_family="ubuntu",
        tier="8gb",
    )
    rep = import_ollama_models(
        models_dir=tmp_path / "models",
        models_ini=tmp_path / "models.ini",
        profile=profile,
        ollama_dir=ollama_dir,
        dry_run=False,
    )
    assert len(rep.imported) == 1
