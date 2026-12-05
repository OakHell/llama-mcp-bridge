"""Regression tests for v1.6.1 legacy 0.8.0 flat layout migration in --migrate-config."""

from __future__ import annotations

import sys
from pathlib import Path

from llama_mcp_bridge.config import get_models_ini_snapshot, invalidate_models_ini_snapshot
from llama_mcp_bridge.installer import main as installer_main


def test_migrate_config_upgrades_080_flat_lfm3_layout(tmp_path: Path, monkeypatch) -> None:
    """--migrate-config upgrades legacy 0.8.0 flat models/*.gguf into canonical + preset symlinks."""
    invalidate_models_ini_snapshot()
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    flat_gguf = models_dir / "lfm3-1.2b.gguf"
    flat_gguf.write_bytes(b"GGUF" + b"\x00" * 64)

    bridge_ini = tmp_path / "bridge.ini"
    bridge_ini.write_text(f"[bridge]\nworkspace = {tmp_path}\nschema_version = 1\n", encoding="utf-8")

    models_ini = tmp_path / "models.ini"
    models_ini.write_text(
        f"[lfm3]\nmodel = {flat_gguf}\nctx-size = 4096\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["llama-mcp-install", "--migrate-config"])

    installer_main()

    canonical_dir = models_dir / "canonical"
    assert canonical_dir.is_dir()
    canonical_files = list(canonical_dir.rglob("lfm3-1.2b.gguf"))
    assert len(canonical_files) == 1
    assert not flat_gguf.exists()

    snap = get_models_ini_snapshot(models_ini)
    assert "lfm3" in snap.presets
    resolved_model = Path(snap.presets["lfm3"].model_path)
    assert resolved_model.exists()
    assert snap.presets["lfm3"].modalities_in == ("text",)
    assert snap.presets["lfm3"].modalities_out == ("text",)
