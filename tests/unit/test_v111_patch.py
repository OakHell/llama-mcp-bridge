"""Regression tests for v1.1.1 patch: shared _shared/ layout migration and bridge CLI flags."""

from __future__ import annotations

import configparser
from pathlib import Path
from unittest.mock import patch

import pytest

from llama_mcp_bridge import bridge, models_cli, presets
from llama_mcp_bridge.supervisor import LlamaSupervisor


def test_v111_migrate_layout_moves_shared_to_underscore_shared_and_refuses_online_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    shared_gguf = models_dir / "shared.gguf"
    shared_gguf.write_bytes(b"GGUF")
    solo_gguf = models_dir / "digest.gguf"
    solo_gguf.write_bytes(b"GGUF")
    ini = tmp_path / "models.ini"
    ini.write_text(
        f"[coder]\nmodel = {shared_gguf}\n\n[coder-long]\nmodel = {shared_gguf}\n\n[digest]\nmodel = {solo_gguf}\n",
        encoding="utf-8",
    )
    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nmodels_dir = {models_dir}\nmodels_ini = {ini}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    with (
        patch.object(LlamaSupervisor, "_check_health", return_value=True),
        patch("sys.argv", ["llama-mcp-models", "migrate-layout", "--dry-run"]),
        pytest.raises(SystemExit) as exc_info,
    ):
        models_cli.main()
    assert exc_info.value.code == 1
    assert "ONLINE" in capsys.readouterr().out

    moves = presets.migrate_models_layout(ini, models_dir, dry_run=False)
    assert len(moves) == 5
    assert (models_dir / "canonical" / "shared" / "shared.gguf").is_file()
    assert (models_dir / "canonical" / "digest" / "digest.gguf").is_file()
    assert (models_dir / "coder" / "shared.gguf").is_symlink()
    assert (models_dir / "coder-long" / "shared.gguf").is_symlink()
    assert (models_dir / "digest" / "digest.gguf").is_symlink()
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(ini, encoding="utf-8")
    assert cp.get("coder", "model") == str(models_dir / "coder" / "shared.gguf")
    assert cp.get("coder-long", "model") == str(models_dir / "coder-long" / "shared.gguf")
    assert cp.get("digest", "model") == str(models_dir / "digest" / "digest.gguf")


def test_v111_migrate_layout_symlink_oserror_falls_back_to_hardlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    shared_gguf = models_dir / "shared.gguf"
    shared_gguf.write_bytes(b"GGUF")
    ini = tmp_path / "models.ini"
    ini.write_text(f"[p1]\nmodel = {shared_gguf}\n\n[p2]\nmodel = {shared_gguf}\n", encoding="utf-8")

    def _fail_symlink(*_a: object, **_kw: object) -> None:
        raise OSError("SeCreateSymbolicLinkPrivilege required")

    monkeypatch.setattr(presets.os, "symlink", _fail_symlink)
    moves = presets.migrate_models_layout(ini, models_dir, dry_run=False)
    assert len(moves) == 3
    canon_file = models_dir / "canonical" / "shared" / "shared.gguf"
    p1_file = models_dir / "p1" / "shared.gguf"
    p2_file = models_dir / "p2" / "shared.gguf"
    assert canon_file.is_file()
    assert p1_file.is_file()
    assert p2_file.is_file()
    assert not p2_file.is_symlink()
    assert canon_file.stat().st_ino == p2_file.stat().st_ino


def test_v111_bridge_cli_rejects_unknown_flag_and_supports_stop_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nworkspace = {tmp_path}\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    with (
        patch("sys.argv", ["llama-mcp-bridge", "--unknown-flag"]),
        pytest.raises(SystemExit) as exc_info,
    ):
        bridge.main()
    assert exc_info.value.code == 2

    with (
        patch("sys.argv", ["llama-mcp-bridge", "--stop"]),
        patch.object(LlamaSupervisor, "stop") as mock_stop,
    ):
        bridge.main()
    mock_stop.assert_called_once()
    assert "Stopped managed llama-server" in capsys.readouterr().out

    with (
        patch("sys.argv", ["llama-mcp-bridge", "--status"]),
        patch.object(
            LlamaSupervisor,
            "get_status",
            return_value={"healthy": False, "residency": "moderate", "tier": "8gb"},
        ),
    ):
        bridge.main()
    assert "State: STANDBY" in capsys.readouterr().out


def test_v120_reference_counted_removal_preserves_shared_canonical_until_last(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    shared_gguf = models_dir / "shared.gguf"
    shared_gguf.write_bytes(b"GGUF")
    ini = tmp_path / "models.ini"
    ini.write_text(f"[coder]\nmodel = {shared_gguf}\n\n[coder-long]\nmodel = {shared_gguf}\n", encoding="utf-8")

    presets.migrate_models_layout(ini, models_dir, dry_run=False)
    canon = models_dir / "canonical" / "shared" / "shared.gguf"
    assert canon.is_file()

    # Remove coder -> coder-long still references canonical file
    presets.remove_models_from_ini(ini, ["coder"], models_dir, delete_files=True)
    assert not (models_dir / "coder").exists()
    assert canon.is_file()
    assert (models_dir / "coder-long" / "shared.gguf").is_symlink()

    # Remove coder-long -> zero references left, canonical file and directory deleted
    presets.remove_models_from_ini(ini, ["coder-long"], models_dir, delete_files=True)
    assert not canon.exists()
    assert not (models_dir / "canonical").exists()


def test_v120_supervisor_stop_warns_when_externally_managed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from llama_mcp_bridge.config import BridgeConfig

    sup = LlamaSupervisor(BridgeConfig(workspace=str(tmp_path)))
    with patch.object(sup, "_check_health", return_value=True):
        ok = sup.stop()
    assert ok is False
    assert "externally managed" in capsys.readouterr().out


def test_v120_migrate_v111_layout_with_sibling_symlink(tmp_path: Path) -> None:
    import os

    models_dir = tmp_path / "models"
    (models_dir / "coder").mkdir(parents=True)
    (models_dir / "coder-long").mkdir(parents=True)
    coder_file = models_dir / "coder" / "shared.gguf"
    coder_file.write_bytes(b"GGUF")
    sibling_link = models_dir / "coder-long" / "shared.gguf"
    os.symlink(os.path.relpath(coder_file, sibling_link.parent), sibling_link)

    ini = tmp_path / "models.ini"
    ini.write_text(
        f"[coder]\nmodel = {coder_file}\n\n[coder-long]\nmodel = {sibling_link}\n",
        encoding="utf-8",
    )

    presets.migrate_models_layout(ini, models_dir, dry_run=False)
    canon = models_dir / "canonical" / "shared" / "shared.gguf"
    assert canon.is_file()
    assert (models_dir / "coder" / "shared.gguf").is_symlink()
    assert (models_dir / "coder-long" / "shared.gguf").is_symlink()
    assert (models_dir / "coder" / "shared.gguf").resolve() == canon.resolve()
    assert (models_dir / "coder-long" / "shared.gguf").resolve() == canon.resolve()
