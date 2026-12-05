"""Regression tests for v1.2.0 Wave 2: canonical ingestion, import CLI, and add --canonical."""

from __future__ import annotations

import configparser
from pathlib import Path
from unittest.mock import patch

import pytest

from llama_mcp_bridge import models_cli, presets


def test_v120_import_to_canonical_modes_and_exdev(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    ext_dir = tmp_path / "external"
    ext_dir.mkdir()
    src = ext_dir / "qwen.gguf"
    src.write_bytes(b"GGUF")

    # symlink mode
    c_sym, _ = presets.import_to_canonical(src, models_dir, mode="symlink", canonical_name="qwen-sym")
    assert c_sym.is_symlink()
    assert c_sym.resolve() == src.resolve()

    # copy mode
    c_copy, _ = presets.import_to_canonical(src, models_dir, mode="copy", canonical_name="qwen-copy")
    assert c_copy.is_file() and not c_copy.is_symlink()

    # hardlink EXDEV error
    def _fail_link(*_a: object, **_kw: object) -> None:
        raise OSError("Invalid cross-device link")

    monkeypatch.setattr(presets.os, "link", _fail_link)
    with pytest.raises(RuntimeError, match="Hardlink failed"):
        presets.import_to_canonical(src, models_dir, mode="hardlink", canonical_name="qwen-hl")


def test_v120_cli_import_and_add_canonical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    ext_gguf = tmp_path / "ext.gguf"
    ext_gguf.write_bytes(b"GGUF")
    ini = tmp_path / "models.ini"
    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nmodels_dir = {models_dir}\nmodels_ini = {ini}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    with patch("sys.argv", ["llama-mcp-models", "import", str(ext_gguf), "--mode", "copy", "--name", "ext-model"]):
        models_cli.main()
    assert (models_dir / "canonical" / "ext-model" / "ext.gguf").is_file()
    assert not ini.exists()

    with patch("sys.argv", ["llama-mcp-models", "add", "my-coder", "--canonical", "ext-model"]):
        models_cli.main()
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(ini, encoding="utf-8")
    assert cp.has_section("my-coder")
    assert (models_dir / "my-coder" / "ext.gguf").is_symlink()
