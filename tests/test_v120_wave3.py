"""Unit tests for v1.2.0 Wave 3: two-pass pruning, workspace relocation, and two-table list."""

from __future__ import annotations

import configparser
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from llama_mcp_bridge.hardware import SystemProfile
from llama_mcp_bridge.installer import _rewrite_models_ini_dir
from llama_mcp_bridge.models_cli import _print_models_list
from llama_mcp_bridge.presets import (
    link_canonical_to_preset,
    prune_unreferenced_models,
)


def _dummy_profile() -> SystemProfile:
    return SystemProfile(
        os_name="Linux",
        arch="x86_64",
        gpu_vendor="none",
        gpu_name="none",
        vram_gb=0.0,
        compute_cap="",
        distro_family="debian",
        tier="medium",
    )


def test_two_pass_prune_unreferenced_models(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    canon_dir = models_dir / "canonical"
    (canon_dir / "kept-model").mkdir(parents=True)
    (canon_dir / "orphan-model").mkdir(parents=True)

    kept_gguf = canon_dir / "kept-model" / "kept.gguf"
    kept_gguf.write_bytes(b"GGUF-kept")
    orphan_gguf = canon_dir / "orphan-model" / "orphan.gguf"
    orphan_gguf.write_bytes(b"GGUF-orphan")

    # External symlink target that must never be deleted
    ext_dir = tmp_path / "external"
    ext_dir.mkdir()
    ext_gguf = ext_dir / "ext.gguf"
    ext_gguf.write_bytes(b"GGUF-ext")
    (canon_dir / "ext-model").mkdir(parents=True)
    ext_canon_link = canon_dir / "ext-model" / "ext.gguf"
    os.symlink(ext_gguf, ext_canon_link)

    # Link kept_gguf to preset 'coder' and reference it in models.ini
    link_m = link_canonical_to_preset(kept_gguf, models_dir / "coder")
    # Also create an unreferenced preset link
    (models_dir / "stale").mkdir(parents=True)
    stale_gguf = models_dir / "stale" / "stale.gguf"
    stale_gguf.write_bytes(b"GGUF-stale")

    ini_path = tmp_path / "models.ini"
    cp = configparser.ConfigParser(interpolation=None)
    cp["coder"] = {"model": str(link_m)}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)

    deleted = prune_unreferenced_models(ini_path, models_dir, dry_run=False)
    assert "stale/stale.gguf" in deleted
    assert "canonical/orphan-model/orphan.gguf" in deleted
    assert "canonical/ext-model/ext.gguf" in deleted
    assert kept_gguf.is_file()
    assert ext_gguf.is_file()
    assert not stale_gguf.exists()
    assert not orphan_gguf.exists()


def test_rewrite_models_ini_dir_preserves_preset_subdir(tmp_path: Path) -> None:
    old_dir = tmp_path / "old_models"
    new_dir = tmp_path / "new_models"
    ini_path = tmp_path / "models.ini"

    cp = configparser.ConfigParser(interpolation=None)
    cp["coder"] = {
        "model": str(old_dir / "coder" / "model.gguf"),
        "mmproj": str(old_dir / "coder" / "mmproj.gguf"),
    }
    cp["flat"] = {"model": str(old_dir / "flat.gguf")}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)

    _rewrite_models_ini_dir(ini_path, new_dir)

    out = configparser.ConfigParser(interpolation=None)
    out.read(ini_path, encoding="utf-8")
    assert Path(out["coder"]["model"]) == new_dir / "coder" / "model.gguf"
    assert Path(out["coder"]["mmproj"]) == new_dir / "coder" / "mmproj.gguf"
    assert Path(out["flat"]["model"]) == new_dir / "flat.gguf"


def test_print_models_list_two_tables_and_statuses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models_dir = tmp_path / "models"
    canon_dir = models_dir / "canonical"
    (canon_dir / "ready-model").mkdir(parents=True)
    (canon_dir / "unassigned-model").mkdir(parents=True)

    ready_gguf = canon_dir / "ready-model" / "ready.gguf"
    ready_gguf.write_bytes(b"GGUF-ready")
    unassigned_gguf = canon_dir / "unassigned-model" / "unassigned.gguf"
    unassigned_gguf.write_bytes(b"GGUF-unassigned")

    link_m = link_canonical_to_preset(ready_gguf, models_dir / "digest")

    # Broken symlink preset
    (models_dir / "coder").mkdir(parents=True)
    broken_link = models_dir / "coder" / "broken.gguf"
    os.symlink(tmp_path / "does_not_exist.gguf", broken_link)

    ini_path = tmp_path / "models.ini"
    cp = configparser.ConfigParser(interpolation=None)
    cp["digest"] = {"model": str(link_m)}
    cp["coder"] = {"model": str(broken_link)}
    cp["reasoner"] = {"model": str(models_dir / "reasoner" / "missing.gguf")}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)

    _print_models_list(_dummy_profile(), ini_path, models_dir, no_prompt=True)
    out = capsys.readouterr().out
    assert "Presets (tier=medium)" in out
    assert "READY" in out
    assert "BROKEN LINK" in out
    assert "MISSING" in out
    assert "NOT CONFIGURED" in out
    assert "Warning:" in out
    assert "Canonical Models (models/canonical/)" in out
    assert "UNASSIGNED" in out
    assert "unassigned-model" in out


def test_print_models_list_tty_guided_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    canon_dir = models_dir / "canonical" / "my-model"
    canon_dir.mkdir(parents=True)
    gguf = canon_dir / "my-model.gguf"
    gguf.write_bytes(b"GGUF-data")
    ini_path = tmp_path / "models.ini"

    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("llama_mcp_bridge.models_cli.Confirm.ask", lambda *a, **kw: True)
    monkeypatch.setattr("llama_mcp_bridge.models_cli.Prompt.ask", lambda *a, **kw: "my_preset")

    _print_models_list(_dummy_profile(), ini_path, models_dir, no_prompt=False)

    cp = configparser.ConfigParser(interpolation=None)
    cp.read(ini_path, encoding="utf-8")
    assert cp.has_section("my_preset")
    assert (models_dir / "my_preset" / "my-model.gguf").is_symlink()


def test_prune_unreferenced_removes_orphan_preset_symlink_sharing_filename(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    canon_dir = models_dir / "canonical" / "shared"
    canon_dir.mkdir(parents=True)
    shared_gguf = canon_dir / "shared.gguf"
    shared_gguf.write_bytes(b"GGUF-shared")

    coder_link = link_canonical_to_preset(shared_gguf, models_dir / "coder")
    orphan_link = link_canonical_to_preset(shared_gguf, models_dir / "orphan-preset")

    ini_path = tmp_path / "models.ini"
    cp = configparser.ConfigParser(interpolation=None)
    cp["coder"] = {"model": str(coder_link)}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)

    deleted = prune_unreferenced_models(ini_path, models_dir, dry_run=False)
    assert "orphan-preset/shared.gguf" in deleted
    assert not orphan_link.exists()
    assert coder_link.is_symlink()
    assert shared_gguf.is_file()


def test_rewrite_models_ini_dir_preserves_external_paths(tmp_path: Path) -> None:
    old_dir = tmp_path / "old_models"
    new_dir = tmp_path / "new_models"
    ext_path = tmp_path / "external_shared" / "ext.gguf"
    ini_path = tmp_path / "models.ini"

    cp = configparser.ConfigParser(interpolation=None)
    cp["coder"] = {"model": str(old_dir / "coder" / "model.gguf")}
    cp["external"] = {"model": str(ext_path)}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)

    _rewrite_models_ini_dir(ini_path, new_dir, old_models_dir=old_dir)

    out = configparser.ConfigParser(interpolation=None)
    out.read(ini_path, encoding="utf-8")
    assert Path(out["coder"]["model"]) == new_dir / "coder" / "model.gguf"
    assert Path(out["external"]["model"]) == ext_path


def test_download_spec_list_routes_to_canonical_and_links_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llama_mcp_bridge.model_download import _download_spec_list

    models_dir = tmp_path / "models"
    canon_dir = models_dir / "canonical" / "qwen3-5-9b-ud-q4-k-xl"
    canon_dir.mkdir(parents=True)
    # Pre-populate canonical file to test skip + link without network
    canon_file = canon_dir / "Qwen3.5-9B-UD-Q4_K_XL.gguf"
    canon_file.write_bytes(b"GGUF-data")

    specs = [
        {
            "role": "coder",
            "subdir": "coder",
            "filename": "Qwen3.5-9B-UD-Q4_K_XL.gguf",
            "url": "https://example.invalid/Qwen3.5-9B-UD-Q4_K_XL.gguf",
            "size_gb": 5.5,
        }
    ]
    _download_spec_list(specs, models_dir, dry_run=False)

    preset_link = models_dir / "coder" / "Qwen3.5-9B-UD-Q4_K_XL.gguf"
    assert preset_link.is_symlink()
    assert preset_link.resolve() == canon_file.resolve()


def test_migrate_models_layout_flattens_chained_symlinks(tmp_path: Path) -> None:
    from llama_mcp_bridge.presets import migrate_models_layout, remove_models_from_ini

    models_dir = tmp_path / "models"
    canon_dir = models_dir / "canonical" / "shared"
    canon_dir.mkdir(parents=True)
    shared_gguf = canon_dir / "shared.gguf"
    shared_gguf.write_bytes(b"GGUF-shared")

    coder_link = link_canonical_to_preset(shared_gguf, models_dir / "coder")
    coder_long_dir = models_dir / "coder-long"
    coder_long_dir.mkdir(parents=True)
    coder_long_link = coder_long_dir / "shared.gguf"
    os.symlink(os.path.relpath(coder_link, coder_long_dir), coder_long_link)

    ini_path = tmp_path / "models.ini"
    cp = configparser.ConfigParser(interpolation=None)
    cp["coder"] = {"model": str(coder_link)}
    cp["coder-long"] = {"model": str(coder_long_link)}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)

    migrate_models_layout(ini_path, models_dir, dry_run=False)

    assert coder_long_link.is_symlink()
    assert Path(os.readlink(coder_long_link)) == Path("..") / "canonical" / "shared" / "shared.gguf"

    remove_models_from_ini(ini_path, ["coder"], models_dir=models_dir, delete_files=True)
    assert not coder_link.exists()
    assert coder_long_link.is_symlink()
    assert coder_long_link.exists()
    assert shared_gguf.is_file()
