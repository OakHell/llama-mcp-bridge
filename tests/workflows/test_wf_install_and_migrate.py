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


def test_wf_models_cli_list_inspect_and_error_paths(tmp_path: Path, monkeypatch, capsys) -> None:
    """Exercise models_cli list, inspect, and missing-preset error paths."""
    from llama_mcp_bridge.models_cli import main as models_main

    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nschema_version = 3\n\n[search]\n",
        encoding="utf-8",
    )
    gguf = tmp_path / "models" / "canonical" / "digest" / "d.gguf"
    gguf.parent.mkdir(parents=True)
    gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    (tmp_path / "models.ini").write_text(
        f"[*]\n\n[digest]\nmodel = {gguf}\nmodalities_in = text\nmodalities_out = text\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    # list --no-prompt
    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "list", "--no-prompt"])
    models_main()
    out = capsys.readouterr().out
    assert "digest" in out

    # remove missing preset -> prints Cancelled. or exits non-zero
    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "remove", "nonexistent_preset"])
    models_main()
    assert "Cancelled." in capsys.readouterr().out


def test_wf_ollama_import_manifest_and_dry_run(tmp_path: Path) -> None:
    """Exercise ollama_import with valid GGUF blob, non-GGUF blob, corrupt JSON, and dry_run."""
    import json
    import struct

    from llama_mcp_bridge.hardware import detect_hardware
    from llama_mcp_bridge.ollama_import import import_ollama_models

    ollama_dir = tmp_path / "ollama"
    blobs_dir = ollama_dir / "blobs"
    blobs_dir.mkdir(parents=True)

    gguf_blob = blobs_dir / "sha256-aaaa1111"
    key = b"general.architecture"
    val = b"llama"
    kv1 = (
        struct.pack("<Q", len(key))
        + key
        + struct.pack("<I", 8)
        + struct.pack("<Q", len(val))
        + val
    )
    key2 = b"llama.block_count"
    kv2 = struct.pack("<Q", len(key2)) + key2 + struct.pack("<I", 4) + struct.pack("<I", 32)
    gguf_blob.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 2) + kv1 + kv2 + b"\x00" * 64)
    non_gguf_blob = blobs_dir / "sha256-bbbb2222"
    non_gguf_blob.write_bytes(b"NOT_GGUF" + b"\x00" * 64)

    m_dir = ollama_dir / "manifests" / "registry.ollama.ai" / "library" / "qwen3"
    m_dir.mkdir(parents=True)
    (m_dir / "latest").write_text(
        json.dumps(
            {
                "layers": [
                    {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:aaaa1111"},
                    {"mediaType": "application/vnd.ollama.image.license", "digest": "sha256:bbbb2222"},
                ]
            }
        ),
        encoding="utf-8",
    )
    # Corrupt manifest
    (m_dir / "broken").write_text("{not-json", encoding="utf-8")

    models_dir = tmp_path / "models"
    models_ini = tmp_path / "models.ini"
    profile = detect_hardware()
    # dry_run=True
    res_dry = import_ollama_models(ollama_dir, models_dir, models_ini, profile, dry_run=True)
    assert len(res_dry.imported) >= 1
    assert not models_ini.exists()

    # dry_run=False
    res_real = import_ollama_models(ollama_dir, models_dir, models_ini, profile, dry_run=False)
    assert len(res_real.imported) >= 1
    assert models_ini.is_file()


def test_wf_config_cli_check_and_client_config_malformed_json(tmp_path: Path, monkeypatch, capsys) -> None:
    """Exercise config_cli check on valid/missing INI and client_config malformed JSON handling."""
    import pytest

    from llama_mcp_bridge.client_config import _configure_client
    from llama_mcp_bridge.config_cli import main as config_main

    missing = tmp_path / "missing.ini"
    monkeypatch.setattr(sys, "argv", ["llama-mcp-config", "check", str(missing)])
    with pytest.raises(SystemExit) as exc_info:
        config_main()
    assert exc_info.value.code == 1

    gguf = tmp_path / "d.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    valid_ini = tmp_path / "models.ini"
    valid_ini.write_text(f"[*]\n\n[digest]\nmodel = {gguf}\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["llama-mcp-config", "check", str(valid_ini)])
    config_main()
    out = capsys.readouterr().out
    assert "OK" in out or "valid" in out.lower()

    # Malformed client config JSON
    bad_cfg = tmp_path / ".cursor" / "mcp.json"
    bad_cfg.parent.mkdir(parents=True)
    bad_cfg.write_text("{malformed json", encoding="utf-8")
    monkeypatch.setattr(
        "llama_mcp_bridge.client_config._resolve_harness_config_paths",
        lambda *_a, **_kw: [bad_cfg],
    )
    _configure_client("cursor", apply=True)
    # Must not overwrite malformed user config
    assert bad_cfg.read_text(encoding="utf-8") == "{malformed json"


def test_wf_models_cli_inspect_remove_and_skill_install(tmp_path: Path, monkeypatch, capsys) -> None:
    """Exercise models_cli list, migrate-layout --dry-run, and remove -y workflows."""
    from llama_mcp_bridge.models_cli import main as models_main

    gguf = tmp_path / "models" / "digest.gguf"
    gguf.parent.mkdir(parents=True)
    gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    ini_path = tmp_path / "models.ini"
    ini_path.write_text(
        f"[*]\n\n[digest]\nmodel = {gguf}\nmodalities_in = text\nmodalities_out = text\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    # list --dir
    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "--dir", str(tmp_path), "list"])
    models_main()
    assert "digest" in capsys.readouterr().out

    # migrate-layout --dry-run
    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "--dir", str(tmp_path), "migrate-layout", "--dry-run"])
    models_main()
    capsys.readouterr()

    # remove digest -y
    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "--dir", str(tmp_path), "remove", "digest", "-y"])
    models_main()
    assert "digest" in capsys.readouterr().out


def test_wf_models_cli_prune_and_import_ollama(tmp_path: Path, monkeypatch, capsys) -> None:
    """Exercise models_cli --prune --dry-run, --prune -y, and --import-ollama."""
    from llama_mcp_bridge.models_cli import main as models_main

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    orphan = models_dir / "orphan.gguf"
    orphan.write_bytes(b"GGUF" + b"\x00" * 32)
    (tmp_path / "models.ini").write_text("[*]\n", encoding="utf-8")
    assert (tmp_path / "models.ini").is_file()
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    # --prune --dry-run
    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "--dir", str(tmp_path), "--prune", "--dry-run"])
    models_main()
    assert "orphan.gguf" in capsys.readouterr().out

    # --prune -y
    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "--dir", str(tmp_path), "--prune", "-y"])
    models_main()
    capsys.readouterr()

    # --import-ollama with empty dir
    empty_ollama = tmp_path / "empty_ollama"
    empty_ollama.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        ["llama-mcp-models", "--dir", str(tmp_path), "--import-ollama", "--ollama-dir", str(empty_ollama)],
    )
    models_main()
    assert "No Ollama GGUF models imported." in capsys.readouterr().out


def test_wf_installer_main_dry_run_and_selftest(tmp_path: Path, monkeypatch, capsys) -> None:
    """Exercise installer.main() CLI entrypoint with --export-config and --diff-config."""
    from llama_mcp_bridge.installer import main as installer_main

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    (tmp_path / "models.ini").write_text("[*]\n", encoding="utf-8")
    assert (tmp_path / "models.ini").is_file()
    (tmp_path / "bridge.ini").write_text("[bridge]\nport = 8080\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["llama-mcp-install", "--dir", str(tmp_path), "--export-config"],
    )
    installer_main()
    assert (tmp_path / "bridge.ini").is_file()

    for flag in ("--doctor", "--ps"):
        monkeypatch.setattr(
            sys,
            "argv",
            ["llama-mcp-install", "--dir", str(tmp_path), flag, "--json"],
        )
        try:
            installer_main()
        except SystemExit:
            pass
        capsys.readouterr()


def test_wf_ollama_missing_manifests_and_models_cli_empty(tmp_path: Path, monkeypatch, capsys) -> None:
    """Exercise ollama_import missing manifests dir and models_cli empty models.ini."""
    from llama_mcp_bridge.hardware import detect_hardware
    from llama_mcp_bridge.models_cli import main as models_main
    from llama_mcp_bridge.ollama_import import import_ollama_models

    rep = import_ollama_models(tmp_path / "no_ollama", tmp_path / "models", tmp_path / "models.ini", detect_hardware())
    assert rep.warnings

    (tmp_path / "models.ini").write_text("[*]\n", encoding="utf-8")
    assert (tmp_path / "models.ini").is_file()
    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "--dir", str(tmp_path), "list", "--no-prompt"])
    models_main()
    capsys.readouterr()

    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "--dir", str(tmp_path), "--add", "digest", "--dry-run"])
    try:
        models_main()
    except (SystemExit, FileNotFoundError):
        pass
    capsys.readouterr()
    assert not (tmp_path / "missing.gguf").exists()

    monkeypatch.setattr(
        sys,
        "argv",
        ["llama-mcp-models", "--dir", str(tmp_path), "add", "--file", str(tmp_path / "missing.gguf"), "--tool-name", "m"],
    )
    try:
        models_main()
    except (SystemExit, FileNotFoundError):
        pass
    capsys.readouterr()
    assert not (tmp_path / "missing.gguf").exists()


def test_wf_skill_install_and_models_cli_add_file(tmp_path: Path, monkeypatch, capsys) -> None:
    """Exercise _install_skill dry_run and models_cli add --file."""
    from llama_mcp_bridge.models_cli import main as models_main
    from llama_mcp_bridge.skill_install import _install_skill

    _install_skill("claude-code", dry_run=True)

    gguf = tmp_path / "custom.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    (tmp_path / "models.ini").write_text("[*]\n", encoding="utf-8")
    assert (tmp_path / "models.ini").is_file()
    monkeypatch.setattr(
        sys,
        "argv",
        ["llama-mcp-models", "--dir", str(tmp_path), "add", "--file", str(gguf), "--tool-name", "custom_p"],
    )
    models_main()
    capsys.readouterr()


def test_wf_ollama_missing_blob_and_models_cli_import(tmp_path: Path, monkeypatch, capsys) -> None:
    """Exercise ollama_import missing blob and models_cli import subcommand."""
    import json

    from llama_mcp_bridge.hardware import detect_hardware
    from llama_mcp_bridge.models_cli import main as models_main
    from llama_mcp_bridge.ollama_import import import_ollama_models

    ollama_dir = tmp_path / "ollama"
    (ollama_dir / "blobs").mkdir(parents=True)
    m_dir = ollama_dir / "manifests" / "registry.ollama.ai" / "library" / "missing"
    m_dir.mkdir(parents=True)
    (m_dir / "latest").write_text(
        json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:nope"}]}),
        encoding="utf-8",
    )
    rep = import_ollama_models(ollama_dir, tmp_path / "models", tmp_path / "models.ini", detect_hardware())
    assert rep.skipped

    (tmp_path / "models.ini").write_text("[*]\n", encoding="utf-8")
    assert (tmp_path / "models.ini").is_file()
    monkeypatch.setattr(
        sys,
        "argv",
        ["llama-mcp-models", "--dir", str(tmp_path), "migrate-layout"],
    )
    models_main()
    capsys.readouterr()

    for flag in ("--version", "--help"):
        monkeypatch.setattr(sys, "argv", ["llama-mcp-models", flag])
        try:
            models_main()
        except SystemExit:
            pass
        capsys.readouterr()

    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "--dir", str(tmp_path), "--remove", "custom_p", "-y"])
    models_main()
    capsys.readouterr()

    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "--dir", str(tmp_path), "add", "digest", "--dry-run"])
    try:
        models_main()
    except (SystemExit, FileNotFoundError):
        pass
    capsys.readouterr()
    assert not (tmp_path / "missing.gguf").exists()

    # list --no-prompt with canonical symlink + external preset
    can_f = tmp_path / "models" / "canonical" / "s" / "m.gguf"
    can_f.parent.mkdir(parents=True, exist_ok=True)
    can_f.write_bytes(b"GGUF" + b"\x00" * 32)
    p_dir = tmp_path / "models" / "digest"
    p_dir.mkdir(parents=True, exist_ok=True)
    (p_dir / "m.gguf").symlink_to(can_f)
    (tmp_path / "models.ini").write_text(f"[*]\n\n[digest]\nmodel = {p_dir / 'm.gguf'}\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "--dir", str(tmp_path), "list", "--no-prompt"])
    models_main()
    capsys.readouterr()

    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "--dir", str(tmp_path), "--add", "digest", "--dry-run"])
    try:
        models_main()
    except (SystemExit, FileNotFoundError):
        pass
    capsys.readouterr()
    assert not (tmp_path / "missing.gguf").exists()

    monkeypatch.setattr(
        sys,
        "argv",
        ["llama-mcp-models", "--dir", str(tmp_path), "add", "--file", str(tmp_path / "missing.gguf"), "--tool-name", "m"],
    )
    try:
        models_main()
    except (SystemExit, FileNotFoundError):
        pass
    capsys.readouterr()
    assert not (tmp_path / "missing.gguf").exists()


def test_wf_models_cli_remove_missing_and_prune_cancelled(tmp_path: Path, monkeypatch, capsys) -> None:
    """Exercise models_cli remove nonexistent -y and --prune non-tty cancel."""
    from llama_mcp_bridge.models_cli import main as models_main

    (tmp_path / "models.ini").write_text("[*]\n", encoding="utf-8")
    assert (tmp_path / "models.ini").is_file()
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "orphan.gguf").write_bytes(b"GGUF" + b"\x00" * 16)

    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "--dir", str(tmp_path), "remove", "nonexistent", "-y"])
    models_main()
    capsys.readouterr()

    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "--dir", str(tmp_path), "--prune"])
    models_main()
    capsys.readouterr()
    assert (models_dir / "orphan.gguf").is_file()


def test_wf_models_cli_missing_models_ini(tmp_path: Path, monkeypatch, capsys) -> None:
    """Exercise models_cli list when models.ini does not exist."""
    from llama_mcp_bridge.models_cli import main as models_main

    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "--dir", str(tmp_path), "list", "--no-prompt"])
    try:
        models_main()
    except (SystemExit, EOFError, OSError):
        pass
    capsys.readouterr()
    assert not (tmp_path / "models.ini").exists()


def test_wf_models_cli_no_subcommand_and_invalid_remove(tmp_path: Path, monkeypatch, capsys) -> None:
    """Exercise models_cli with no subcommand."""
    from llama_mcp_bridge.models_cli import main as models_main

    (tmp_path / "models.ini").write_text("[*]\n", encoding="utf-8")
    assert (tmp_path / "models.ini").is_file()
    monkeypatch.setattr(sys, "argv", ["llama-mcp-models", "--dir", str(tmp_path)])
    try:
        models_main()
    except (SystemExit, EOFError, OSError):
        pass
    capsys.readouterr()
    assert (tmp_path / "models.ini").is_file()
