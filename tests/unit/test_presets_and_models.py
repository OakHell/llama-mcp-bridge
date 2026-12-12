"""Consolidated domain unit tests."""

from __future__ import annotations

# --- Merged from test_presets.py ---
import configparser
from pathlib import Path
from types import SimpleNamespace

import pytest

from llama_mcp_bridge.presets import (
    generate_models_ini,
    get_tier_model_specs,
    merge_custom_preset_ini,
)

ALL_TIERS = ("6gb", "8gb", "12gb", "16gb", "24gb+")

ALL_PRESETS = (
    "digest",
    "coder-fast",
    "coder",
    "coder-long",
    "vision",
    "vision-deep",
    "reasoner",
    "analyst",
    "generalist",
)

@pytest.mark.parametrize("tier", ALL_TIERS)
@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_tier_x_preset_models_ini_parity_with_get_tier_model_specs(
    tmp_path: Path, tier: str, preset: str
) -> None:
    """Every model filename in generate_models_ini(tier, [preset]) must appear in get_tier_model_specs."""
    profile = SimpleNamespace(
        os_name="linux",
        arch="x86_64",
        gpu_vendor="cpu" if tier == "6gb" else "nvidia",
        backend="cpu" if tier == "6gb" else "cuda",
        vram_gb=6.0 if tier == "6gb" else 24.0,
        ram_gb=32.0,
        tier=tier,
    )
    ini_text = generate_models_ini(profile, str(tmp_path), selected_presets=[preset])
    cp = configparser.ConfigParser(interpolation=None)
    cp.read_string(ini_text)

    specs = get_tier_model_specs(tier, presets=[preset])
    spec_filenames = {s["filename"] for s in specs}

    assert preset in cp
    model_name = Path(cp[preset]["model"]).name
    assert model_name in spec_filenames
    if "mmproj" in cp[preset]:
        mmproj_name = Path(cp[preset]["mmproj"]).name
        assert mmproj_name in spec_filenames

def test_kv_cache_and_ctx_overrides_and_merge_custom_preset(tmp_path: Path) -> None:
    """Verify tier KV cache/ctx_overrides and merge_custom_preset_ini preservation."""
    profile = SimpleNamespace(
        os_name="linux",
        arch="x86_64",
        gpu_vendor="nvidia",
        backend="cuda",
        vram_gb=24.0,
        ram_gb=64.0,
        tier="24gb+",
    )
    ini_text = generate_models_ini(profile, str(tmp_path))
    cp = configparser.ConfigParser(interpolation=None)
    cp.read_string(ini_text)
    assert cp["*"]["cache-type-k"] == "q8_0"
    assert cp["coder-long"]["ctx-size"] == "131072"

    models_ini = tmp_path / "models.ini"
    models_ini.write_text(ini_text, encoding="utf-8")
    merge_custom_preset_ini(
        models_ini,
        profile=profile,
        residency="moderate",
        models_dir=tmp_path,
        preset_name="my-custom",
        model_path=tmp_path / "custom.gguf",
        ctx_size=8192,
    )
    cp2 = configparser.ConfigParser(interpolation=None)
    cp2.read(models_ini, encoding="utf-8")
    assert "my-custom" in cp2
    assert cp2["my-custom"]["ctx-size"] == "8192"

def test_b17_resolve_hf_gguf_repo_wraps_network_and_json_errors() -> None:
    """B17: resolve_hf_gguf_repo must wrap URLError/JSONDecodeError into RuntimeError."""
    import urllib.error
    from unittest.mock import patch

    from llama_mcp_bridge.presets import resolve_hf_gguf_repo

    with (
        patch(
            "llama_mcp_bridge.presets.DEFAULT_HTTP_CLIENT.urlopen",
            side_effect=urllib.error.URLError("offline"),
        ),
        pytest.raises(RuntimeError, match="Failed to query Hugging Face repository"),
    ):
        resolve_hf_gguf_repo("owner/repo")

def test_m24_m25_m26_n19_presets_safety_pruning_atomic_cache_and_drift(tmp_path: Path) -> None:
    """M24: reject DEFAULT; M25: .GGUF/.part pruning; M26: atomic cache; N19: size_drift_pct."""
    from unittest.mock import patch

    from llama_mcp_bridge.presets import prune_unreferenced_models, verify_tier_models

    profile = SimpleNamespace(
        os_name="linux",
        arch="x86_64",
        gpu_vendor="nvidia",
        backend="cuda",
        vram_gb=8.0,
        ram_gb=32.0,
        tier="8gb",
    )
    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[*]\n[digest]\nmodel = keep.gguf\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid preset name"):
        merge_custom_preset_ini(
            models_ini,
            profile=profile,
            residency="moderate",
            models_dir=tmp_path,
            preset_name="DEFAULT",
            model_path=tmp_path / "x.gguf",
        )

    (tmp_path / "keep.gguf").write_bytes(b"1")
    (tmp_path / "STALE.GGUF").write_bytes(b"2")
    (tmp_path / "orphan.gguf.part").write_bytes(b"3")
    pruned = prune_unreferenced_models(models_ini, tmp_path, include_partials=True)
    assert set(pruned) == {"STALE.GGUF", "orphan.gguf.part"}
    assert (tmp_path / "keep.gguf").exists()

    cache_file = tmp_path / "verify_cache.json"
    with (
        patch("llama_mcp_bridge.presets.verify_model_url", return_value=(True, 10 * 1024**3)),
        patch("llama_mcp_bridge.presets.search_hf_gguf_models", return_value=[]),
    ):
        res = verify_tier_models(tier="6gb", cache_path=cache_file, use_cache=True)
    assert cache_file.is_file()
    assert any(r.get("size_drift_pct") is not None and r["size_drift_pct"] > 20.0 for r in res)

def test_readme_tier_table_matches_presets_py() -> None:
    """README.md Hardware Tiers table must match presets.py parallel and coder/coder-long ctx."""
    import re

    readme = Path(__file__).resolve().parents[2] / "README.md"
    text = readme.read_text(encoding="utf-8")
    rows = re.findall(
        r"^\|\s*`(6gb|8gb|12gb|16gb|24gb\+)`\s*\|[^|]+\|[^|]+\|\s*(\d+)K\s*/\s*(\d+)K\s*\|\s*(\d+)\s*\|",
        text,
        flags=re.MULTILINE,
    )
    assert len(rows) == 5
    for tier, coder_k, long_k, parallel in rows:
        profile = SimpleNamespace(
            os_name="linux",
            arch="x86_64",
            gpu_vendor="cpu" if tier == "6gb" else "nvidia",
            backend="cpu" if tier == "6gb" else "cuda",
            vram_gb=6.0 if tier == "6gb" else 24.0,
            ram_gb=32.0,
            tier=tier,
        )
        cp = configparser.ConfigParser(interpolation=None)
        cp.read_string(generate_models_ini(profile, "/tmp/models"))
        assert cp["*"]["parallel"] == parallel
        assert int(cp["coder"]["ctx-size"]) // 1024 == int(coder_k)
        assert int(cp["coder-long"]["ctx-size"]) // 1024 == int(long_k)

def test_f24_rank_presets_by_heuristics_prefers_warm_under_stingy() -> None:
    """F24: rank_presets_by_heuristics prefers warm/loaded presets and lighter GGUF geometry."""
    from llama_mcp_bridge.presets import rank_presets_by_heuristics

    ranked = rank_presets_by_heuristics(
        ["coder", "digest"],
        gguf_meta={
            "coder": {"params_b": 9.0, "bpw": 4.5, "kv_bytes_per_token": 1000.0},
            "digest": {"params_b": 1.7, "bpw": 8.0, "kv_bytes_per_token": 500.0},
        },
        loaded_models={"coder"},
        residency="stingy",
    )
    assert ranked[0] == "coder"


# --- Merged from test_model_download.py ---
import email.message
import io
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from llama_mcp_bridge.model_download import _download_spec_list


def test_b14_head_size_bytes_preflight_used_over_static_size_gb(tmp_path: Path) -> None:
    """B14: ensure_disk_space must use HEAD size_bytes when available, falling back to size_gb."""
    spec = {
        "filename": "m.gguf",
        "url": "https://example.com/m.gguf",
        "size_gb": 1.0,
    }
    resp = MagicMock()
    resp.status = 200
    resp.headers = {"Content-Length": "4"}
    resp.read.side_effect = [b"data", b""]
    resp.__enter__ = lambda s: s
    resp.__exit__ = lambda s, *a: None

    with (
        patch("llama_mcp_bridge.installer.probe_model_metadata", return_value=(True, 123456, None)),
        patch("llama_mcp_bridge.model_download.ensure_disk_space") as mock_space,
        patch("llama_mcp_bridge.model_download.DEFAULT_HTTP_CLIENT.urlopen", return_value=resp),
    ):
        _download_spec_list([spec], tmp_path)

    mock_space.assert_called_once_with(tmp_path, 123456, "m.gguf")

def test_b15_http_416_validates_content_range_before_finalizing(tmp_path: Path) -> None:
    """B15: HTTP 416 finalizes .part only when offset == Content-Range total."""
    spec = {"filename": "m.gguf", "url": "https://example.com/m.gguf", "size_gb": 0.0}
    part = tmp_path / "m.gguf.part"
    part.write_bytes(b"12345")

    hdr_ok = email.message.Message()
    hdr_ok["Content-Range"] = "bytes */5"
    err_ok = urllib.error.HTTPError(spec["url"], 416, "Range Not Satisfiable", hdr_ok, io.BytesIO())

    with (
        patch("llama_mcp_bridge.installer.probe_model_metadata", return_value=(True, 5, None)),
        patch("llama_mcp_bridge.model_download.DEFAULT_HTTP_CLIENT.urlopen", side_effect=err_ok),
    ):
        _download_spec_list([spec], tmp_path)
    assert (tmp_path / "m.gguf").read_bytes() == b"12345"

    # Mismatched / oversized .part must raise
    (tmp_path / "m.gguf").unlink()
    part.write_bytes(b"123456789")
    hdr_bad = email.message.Message()
    hdr_bad["Content-Range"] = "bytes */5"
    err_bad = urllib.error.HTTPError(spec["url"], 416, "Range Not Satisfiable", hdr_bad, io.BytesIO())

    with (
        patch("llama_mcp_bridge.installer.probe_model_metadata", return_value=(True, 5, None)),
        patch("llama_mcp_bridge.model_download.DEFAULT_HTTP_CLIENT.urlopen", side_effect=err_bad),
        pytest.raises(RuntimeError, match="HTTP 416"),
    ):
        _download_spec_list([spec], tmp_path)

def test_b16_chunk_read_timeout_retries_and_resumes(tmp_path: Path) -> None:
    """B16: Transient TimeoutError mid-stream must retry and resume from current .part offset."""
    spec = {"filename": "m.gguf", "url": "https://example.com/m.gguf", "size_gb": 0.0}

    resp1 = MagicMock()
    resp1.status = 200
    resp1.headers = {"Content-Length": "6"}
    resp1.read.side_effect = [b"abc", TimeoutError("socket timed out")]
    resp1.__enter__ = lambda s: s
    resp1.__exit__ = lambda s, *a: None

    resp2 = MagicMock()
    resp2.status = 206
    resp2.headers = {"Content-Length": "3"}
    resp2.read.side_effect = [b"def", b""]
    resp2.__enter__ = lambda s: s
    resp2.__exit__ = lambda s, *a: None

    with (
        patch("llama_mcp_bridge.installer.probe_model_metadata", return_value=(True, 6, None)),
        patch("llama_mcp_bridge.model_download.time.sleep"),
        patch("llama_mcp_bridge.model_download.DEFAULT_HTTP_CLIENT.urlopen", side_effect=[resp1, resp2]),
    ):
        _download_spec_list([spec], tmp_path)

    assert (tmp_path / "m.gguf").read_bytes() == b"abcdef"

def test_n13_sha256_mismatch_preserves_part_corrupt(tmp_path: Path) -> None:
    """N13: SHA-256 mismatch renames .part to .part.corrupt and includes path in error."""
    spec = {"filename": "bad.gguf", "url": "https://example.com/bad.gguf", "size_gb": 0.0}
    resp = MagicMock()
    resp.status = 200
    resp.headers = {"Content-Length": "7"}
    resp.read.side_effect = [b"corrupt", b""]
    resp.__enter__ = lambda s: s
    resp.__exit__ = lambda s, *a: None

    with (
        patch("llama_mcp_bridge.installer.probe_model_metadata", return_value=(True, 7, "0" * 64)),
        patch("llama_mcp_bridge.model_download.DEFAULT_HTTP_CLIENT.urlopen", return_value=resp),
        pytest.raises(RuntimeError, match=r"bad\.gguf\.part\.corrupt"),
    ):
        _download_spec_list([spec], tmp_path)

    assert (tmp_path / "bad.gguf.part.corrupt").read_bytes() == b"corrupt"
    assert not (tmp_path / "bad.gguf.part").exists()


# --- Merged from test_v120_wave2.py ---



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


# --- Merged from test_v120_wave3.py ---

import os
import sys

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


# --- Merged from test_v130_wave1.py ---
import base64
from typing import Any

import pytest

from llama_mcp_bridge.bridge import ask_preset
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
    out = ask_preset(preset="audio_preset", prompt="Transcribe", audio_paths=[str(wav)])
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
        audio_paths=[str(wav), str(mp3)],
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


# --- Merged from test_v130_wave2.py ---





import pytest

from llama_mcp_bridge.discovery import resolve_safe_output_path


def _write_ini(ini_path: Path, *, modalities_out: str = "text") -> None:
    cp = configparser.ConfigParser(interpolation=None)
    cp["speaker"] = {"model": "/tmp/tts.gguf", "modalities_out": modalities_out}
    cp["digest"] = {"model": "/tmp/digest.gguf"}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)

def test_resolve_safe_output_path_rejects_escapes_and_dirs(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    # Traversal
    with pytest.raises(ValueError, match="escapes"):
        resolve_safe_output_path("../escape.wav", ws)

    # Symlinked parent directory pointing outside workspace
    sym_dir = ws / "sym_dir"
    os.symlink(outside, sym_dir)
    with pytest.raises(ValueError, match="escapes"):
        resolve_safe_output_path("sym_dir/out.wav", ws)

    # Symlinked target file pointing outside workspace
    ext_file = outside / "target.wav"
    ext_file.write_bytes(b"x")
    sym_file = ws / "sym_file.wav"
    os.symlink(ext_file, sym_file)
    with pytest.raises(ValueError, match="symlink escapes"):
        resolve_safe_output_path("sym_file.wav", ws)

    # Directory target
    sub = ws / "subdir"
    sub.mkdir()
    with pytest.raises(ValueError, match="directory"):
        resolve_safe_output_path("subdir", ws)

    # Valid nested relative path
    ok = resolve_safe_output_path("nested/out.wav", ws)
    assert ok == ws.resolve() / "nested" / "out.wav"

def test_ask_preset_text_output_path_and_upfront_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    (ws / "models").mkdir(parents=True)
    monkeypatch.chdir(ws)
    ini_path = ws / "models.ini"
    _write_ini(ini_path, modalities_out="text")

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_path), models_dir=str(ws / "models")),
    )
    called = False

    def _fail_if_called(*a: Any, **kw: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("llama-server should not be called on invalid output_path")

    monkeypatch.setattr("llama_mcp_bridge.bridge.requests.post", _fail_if_called)

    err = ask_preset(preset="digest", prompt="Hi", output_path="../escape.txt")
    assert err.startswith("Error:")
    assert not called

    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.requests.post",
        lambda *a, **kw: SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "hello world"}}]},
            text="hello world",
        ),
    )

    ok = ask_preset(preset="digest", prompt="Hi", output_path="notes/reply.txt")
    assert "Saved output" in ok
    saved = ws / "notes" / "reply.txt"
    assert saved.is_file()
    assert "hello world" in saved.read_text(encoding="utf-8")

def test_ask_preset_tts_routes_speech_and_falls_back_to_tts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    (ws / "models").mkdir(parents=True)
    monkeypatch.chdir(ws)
    ini_path = ws / "models.ini"
    _write_ini(ini_path, modalities_out="text,audio")

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_path), models_dir=str(ws / "models")),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)

    urls: list[str] = []

    def _fake_post(url: str, json: dict[str, Any], **kwargs: Any) -> SimpleNamespace:
        urls.append(url)
        if url.endswith("/v1/audio/speech"):
            return SimpleNamespace(status_code=404, content=b"", text="Not Found")
        return SimpleNamespace(status_code=200, content=b"RIFFWAVEDATA", text="")

    monkeypatch.setattr("llama_mcp_bridge.bridge.requests.post", _fake_post)

    out = ask_preset(preset="speaker", prompt="Say hello", output_path="audio/hello.wav")
    assert "Saved TTS audio (wav, 12 bytes)" in out
    assert urls[0].endswith("/v1/audio/speech")
    assert urls[1].endswith("/tts")
    assert (ws / "audio" / "hello.wav").read_bytes() == b"RIFFWAVEDATA"


# --- Merged from test_v130_wave3.py ---

import json

import pytest

from llama_mcp_bridge.bridge import get_bridge_status
from llama_mcp_bridge.config import load_config
from llama_mcp_bridge.discovery import (
    _build_prompt_with_files,
    detect_renderers,
    render_ephemeral_images,
)
from llama_mcp_bridge.installer import ensure_renderers_in_bridge_ini


def _write_vision_ini(ini_path: Path, *, with_image: bool = True, with_mmproj: bool = True) -> None:
    cp = configparser.ConfigParser(interpolation=None)
    sec: dict[str, str] = {"model": "/tmp/vision.gguf"}
    sec["modalities_in"] = "text,image" if with_image else "text"
    if with_mmproj:
        sec["mmproj"] = "/tmp/mmproj.gguf"
    cp["vision"] = sec
    cp["digest"] = {"model": "/tmp/digest.gguf"}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)

def test_mermaid_rejected_in_render_paths_and_accepted_as_text(tmp_path: Path) -> None:
    mmd = tmp_path / "flow.mmd"
    mmd.write_text("graph TD;\n  A-->B;\n", encoding="utf-8")

    with pytest.raises(ValueError, match="target_files"), render_ephemeral_images([str(mmd)]):
        pass

    prompt, err = _build_prompt_with_files("Explain", [str(mmd)])
    assert err is None
    assert "graph TD;" in prompt

def test_detect_renderers_and_bridge_ini_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "llama_mcp_bridge.discovery.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in {"mutool", "resvg"} else None,
    )
    detected = detect_renderers()
    assert detected == {"pdf_renderer": "mutool", "svg_renderer": "resvg"}

    bridge_ini = tmp_path / "bridge.ini"
    bridge_ini.write_text("[bridge]\nhost = 127.0.0.1\n", encoding="utf-8")
    ensure_renderers_in_bridge_ini(bridge_ini)

    cp = configparser.ConfigParser(interpolation=None)
    cp.read(bridge_ini, encoding="utf-8")
    assert cp.get("renderers", "pdf_renderer") == "mutool"
    assert cp.get("renderers", "svg_renderer") == "resvg"

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    cfg = load_config(explicit_dir=tmp_path)
    assert cfg.pdf_renderer == "mutool"
    assert cfg.svg_renderer == "resvg"

    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.get_status", lambda self: {"status": "standby"})
    status = json.loads(get_bridge_status())
    assert status["renderers"] == {"pdf_renderer": "mutool", "svg_renderer": "resvg"}

def test_ask_preset_render_paths_preflight_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    ini_no_img = tmp_path / "no_img.ini"
    _write_vision_ini(ini_no_img, with_image=False, with_mmproj=True)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_no_img)),
    )
    out = ask_preset(preset="vision", prompt="Read", render_paths=[str(pdf)])
    assert out.startswith("Error:")
    assert "modalities_in = text,image" in out

    ini_no_mm = tmp_path / "no_mm.ini"
    _write_vision_ini(ini_no_mm, with_image=True, with_mmproj=False)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_no_mm)),
    )
    out2 = ask_preset(preset="vision", prompt="Read", render_paths=[str(pdf)])
    assert out2.startswith("Error:")
    assert "mmproj" in out2

def test_render_ephemeral_images_missing_renderer_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "doc.pdf"
    svg = tmp_path / "diag.svg"
    pdf.write_bytes(b"%PDF")
    svg.write_text("<svg/>", encoding="utf-8")

    monkeypatch.setattr("llama_mcp_bridge.discovery.shutil.which", lambda name: None)

    with pytest.raises(RuntimeError, match="pdftoppm"), render_ephemeral_images([str(pdf)]):
        pass

    with pytest.raises(RuntimeError, match="rsvg-convert"), render_ephemeral_images([str(svg)]):
        pass

def test_ask_preset_render_paths_encodes_png_and_cleans_tmpdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "doc.pdf"
    svg = tmp_path / "diag.svg"
    pdf.write_bytes(b"%PDF")
    svg.write_text("<svg/>", encoding="utf-8")

    ini_path = tmp_path / "models.ini"
    _write_vision_ini(ini_path, with_image=True, with_mmproj=True)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_path)),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr("llama_mcp_bridge.discovery.shutil.which", lambda name: f"/usr/bin/{name}")

    created_tmpdirs: list[Path] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        exe = Path(cmd[0]).name
        if exe == "pdftoppm":
            prefix = Path(cmd[-1])
            created_tmpdirs.append(prefix.parent)
            (prefix.parent / f"{prefix.name}-1.png").write_bytes(b"\x89PNGPDF")
        elif exe == "rsvg-convert":
            out_png = Path(cmd[cmd.index("-o") + 1])
            created_tmpdirs.append(out_png.parent)
            out_png.write_bytes(b"\x89PNGSVG")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("llama_mcp_bridge.discovery.subprocess.run", _fake_run)

    captured_payloads: list[dict[str, Any]] = []

    def _fake_post(url: str, json: dict[str, Any], **kwargs: Any) -> SimpleNamespace:
        captured_payloads.append(json)
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "vision-ok"}}]},
            text="vision-ok",
        )

    monkeypatch.setattr("llama_mcp_bridge.bridge.requests.post", _fake_post)

    out = ask_preset(
        preset="vision",
        prompt="Inspect",
        render_paths=[str(pdf), str(svg)],
    )
    assert "vision-ok" in out
    user_content = captured_payloads[0]["messages"][-1]["content"]
    img_parts = [p for p in user_content if p.get("type") == "image_url"]
    assert len(img_parts) == 2
    assert all(p["image_url"]["url"].startswith("data:image/png;base64,") for p in img_parts)
    assert created_tmpdirs and all(not d.exists() for d in created_tmpdirs)

    # Also verify cleanup when llama-server fails
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.requests.post",
        lambda *a, **kw: SimpleNamespace(status_code=500, text="server error"),
    )
    err = ask_preset(preset="vision", prompt="Inspect", render_paths=[str(pdf)])
    assert "500" in err or "Error" in err
    assert all(not d.exists() for d in created_tmpdirs)

def test_migrate_bridge_ini_v1_to_v2_and_refresh_renderers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llama_mcp_bridge.config import CURRENT_SCHEMA_VERSION, migrate_bridge_ini

    ini = tmp_path / "bridge.ini"
    ini.write_text("[bridge]\nschema_version = 1\nhost = 127.0.0.1\n", encoding="utf-8")
    monkeypatch.setattr(
        "llama_mcp_bridge.discovery.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in {"pdftoppm", "rsvg-convert"} else None,
    )
    changed, msg = migrate_bridge_ini(ini, dry_run=False)
    assert changed is True
    assert f"v1 -> v{CURRENT_SCHEMA_VERSION}" in msg

    cp = configparser.ConfigParser(interpolation=None)
    cp.read(ini, encoding="utf-8")
    assert cp.get("bridge", "schema_version") == str(CURRENT_SCHEMA_VERSION)
    assert cp.get("renderers", "pdf_renderer") == "pdftoppm"
    assert cp.get("renderers", "svg_renderer") == "rsvg-convert"

    # When already at v2, newly installed renderers are refreshed
    monkeypatch.setattr(
        "llama_mcp_bridge.discovery.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in {"mutool", "inkscape"} else None,
    )
    changed2, msg2 = migrate_bridge_ini(ini, dry_run=False)
    assert changed2 is True
    assert "Refreshed [renderers]" in msg2
    cp2 = configparser.ConfigParser(interpolation=None)
    cp2.read(ini, encoding="utf-8")
    assert cp2.get("renderers", "pdf_renderer") == "mutool"
    assert cp2.get("renderers", "svg_renderer") == "inkscape"

def test_vision_preflight_infers_image_from_mmproj_when_modalities_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    ini_path = tmp_path / "models.ini"
    cp = configparser.ConfigParser(interpolation=None)
    cp["vision"] = {"model": "/tmp/vision.gguf", "mmproj": "/tmp/mmproj.gguf"}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_path)),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr("llama_mcp_bridge.discovery.shutil.which", lambda name: f"/usr/bin/{name}")

    def _fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        if Path(cmd[0]).name == "pdftoppm":
            prefix = Path(cmd[-1])
            (prefix.parent / f"{prefix.name}-1.png").write_bytes(b"\x89PNGPDF")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("llama_mcp_bridge.discovery.subprocess.run", _fake_run)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.requests.post",
        lambda *a, **kw: SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "inferred-ok"}}]},
            text="inferred-ok",
        ),
    )

    out = ask_preset(preset="vision", prompt="Inspect", render_paths=[str(pdf)])
    assert "inferred-ok" in out

def test_migrate_models_ini_backfills_modalities_and_doctor_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from llama_mcp_bridge.installer import _run_doctor
    from llama_mcp_bridge.presets import migrate_models_ini

    models_ini = tmp_path / "models.ini"
    models_ini.write_text(
        "# User comment\n"
        "[*]\n"
        "models-max = 2\n\n"
        "[vision]\n"
        "model = /tmp/vision.gguf\n"
        "mmproj = /tmp/mmproj.gguf\n\n"
        "[coder]\n"
        "model = /tmp/coder.gguf\n\n"
        "[speaker]\n"
        "model = /tmp/tts.gguf\n"
        "modalities_in = text,audio\n"
        "modalities_out = audio\n",
        encoding="utf-8",
    )

    bridge_ini = tmp_path / "bridge.ini"
    bridge_ini.write_text(
        "[bridge]\nschema_version = 2\n[renderers]\npdf_renderer = none\nsvg_renderer = none\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    monkeypatch.setattr("llama_mcp_bridge.installer.load_config", lambda *a, **kw: BridgeConfig(
        workspace=str(tmp_path),
        models_dir=str(tmp_path / "models"),
        models_ini=str(models_ini),
    ))
    _run_doctor(json_output=True)
    doc_out = json.loads(capsys.readouterr().out)
    mod_checks = [c for c in doc_out["checks"] if c["check"] == "Model modalities"]
    assert mod_checks and mod_checks[0]["status"] == "WARN"

    changed = migrate_models_ini(models_ini, dry_run=False)
    assert changed is True
    text = models_ini.read_text(encoding="utf-8")
    assert "# User comment" in text

    cp = configparser.ConfigParser(interpolation=None)
    cp.read(models_ini, encoding="utf-8")
    assert cp.get("vision", "modalities_in") == "text,image"
    assert cp.get("vision", "modalities_out") == "text"
    assert cp.get("coder", "modalities_in") == "text"
    assert cp.get("coder", "modalities_out") == "text"
    assert cp.get("speaker", "modalities_in") == "text,audio"
    assert cp.get("speaker", "modalities_out") == "audio"
    assert not cp.has_option("*", "modalities_in")

    # Idempotent second run
    assert migrate_models_ini(models_ini, dry_run=False) is False


# --- Merged from test_v140_wave1.py ---

import pytest

from llama_mcp_bridge.discovery import (
    build_file_slices_context,
    merge_line_ranges,
    parse_file_slice_spec,
)


def test_parse_file_slice_spec_valid_and_invalid() -> None:
    assert parse_file_slice_spec("src/app.py:20", context_lines=8) == ("src/app.py", 12, 28)
    assert parse_file_slice_spec("src/app.py:3", context_lines=8) == ("src/app.py", 1, 11)
    assert parse_file_slice_spec("src/app.py:10-55") == ("src/app.py", 10, 55)
    assert parse_file_slice_spec(r"C:\foo\bar.py:10-20") == (r"C:\foo\bar.py", 10, 20)

    with pytest.raises(ValueError, match="Invalid file slice spec"):
        parse_file_slice_spec("src/app.py")
    with pytest.raises(ValueError, match="Invalid line range"):
        parse_file_slice_spec("src/app.py:20-10")
    with pytest.raises(ValueError, match="Invalid line number"):
        parse_file_slice_spec("src/app.py:0")

def test_merge_line_ranges() -> None:
    assert merge_line_ranges([]) == []
    assert merge_line_ranges([(10, 15), (12, 20), (22, 25), (40, 45)], gap_tolerance=2) == [
        (10, 25),
        (40, 45),
    ]

def test_build_file_slices_context_clamping_escaping_and_budget(tmp_path: Path) -> None:
    f = tmp_path / "sample.py"
    f.write_text(
        "\n".join([f"line {i}" for i in range(1, 20)] + ["</file_slice>"]),
        encoding="utf-8",
    )

    ctx, accessed = build_file_slices_context([f"{f}:18-50"], max_total_chars=5000)
    assert len(accessed) == 1
    assert 'lines="18-20"' in ctx
    assert "&lt;/file_slice&gt;" in ctx
    assert "  18 | line 18" in ctx

    f2 = tmp_path / "other.py"
    f2.write_text("a = 1\nb = 2\n", encoding="utf-8")
    budget = len(str(f)) + 120
    ctx_trunc, _ = build_file_slices_context([f"{f}:1-20", f"{f2}:1-2"], max_total_chars=budget)
    assert len(ctx_trunc) <= budget
    assert "sample.py" in ctx_trunc
    assert "other.py" not in ctx_trunc


def test_discovery_safe_output_and_render_validation_errors(tmp_path: Path) -> None:
    from llama_mcp_bridge.discovery import render_ephemeral_images, resolve_safe_output_path

    with pytest.raises(ValueError, match="not a directory"):
        resolve_safe_output_path(str(tmp_path), tmp_path)

    outside = tmp_path.parent / "outside_target.txt"
    outside.write_text("hi", encoding="utf-8")
    link = tmp_path / "esc.txt"
    try:
        link.symlink_to(outside)
    except OSError:
        pass
    else:
        with pytest.raises(ValueError, match="symlink escapes"):
            resolve_safe_output_path(str(link), tmp_path)

    with pytest.raises(ValueError, match="Render file not found"), render_ephemeral_images([str(tmp_path / "missing.pdf")]):
        pass

    with pytest.raises(ValueError, match="not a regular file"), render_ephemeral_images([str(tmp_path)]):
        pass

    txt = tmp_path / "note.txt"
    txt.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported render extension"), render_ephemeral_images([str(txt)]):
        pass

    big_pdf = tmp_path / "big.pdf"
    big_pdf.write_bytes(b"%PDF-1.4" + b"0" * 50)
    with pytest.raises(ValueError, match="exceeds maximum allowed size"), render_ephemeral_images([str(big_pdf)], max_bytes=5):
        pass


def test_presets_canonical_linking_and_import_edge_cases(tmp_path: Path) -> None:
    from unittest.mock import patch

    from llama_mcp_bridge.presets import import_to_canonical, link_canonical_to_preset

    canon_dir = tmp_path / "models" / "canonical" / "m"
    canon_dir.mkdir(parents=True)
    canon_file = canon_dir / "m.gguf"
    canon_file.write_bytes(b"GGUF" + b"\x00" * 16)
    preset_dir = tmp_path / "models" / "digest"

    lnk = link_canonical_to_preset(canon_file, preset_dir)
    assert lnk.exists()
    # Idempotent when already pointing to same canonical file
    assert link_canonical_to_preset(canon_file, preset_dir) == lnk

    # Fallback to shutil.copy2 when os.symlink and os.link raise OSError
    preset_dir2 = tmp_path / "models" / "coder"
    with (
        patch("llama_mcp_bridge.presets.os.symlink", side_effect=OSError("no symlink")),
        patch("llama_mcp_bridge.presets.os.link", side_effect=OSError("no hardlink")),
    ):
        copied = link_canonical_to_preset(canon_file, preset_dir2)
        assert copied.is_file() and not copied.is_symlink()

    # import_to_canonical with missing mmproj and valid mmproj
    src_m = tmp_path / "src_m.gguf"
    src_m.write_bytes(b"GGUF" + b"\x00" * 16)
    with pytest.raises(FileNotFoundError, match="mmproj file not found"):
        import_to_canonical(src_m, tmp_path / "models", mmproj_path=tmp_path / "missing_mm.gguf")

    src_mm = tmp_path / "mm.gguf"
    src_mm.write_bytes(b"GGUF" + b"\x00" * 16)
    cm, cmm = import_to_canonical(src_m, tmp_path / "models", mmproj_path=src_mm, mode="copy")
    assert cm.is_file() and cmm is not None and cmm.is_file()

    from llama_mcp_bridge.presets import _parse_bool_flag

    assert _parse_bool_flag(None) is None
    assert _parse_bool_flag("yes") is True
    assert _parse_bool_flag("off") is False
    assert _parse_bool_flag("maybe") is None

    from llama_mcp_bridge.discovery import _build_prompt_with_files

    (tmp_path / "keep.py").write_text("def foo(): return 1\n", encoding="utf-8")
    (tmp_path / "skip.tmp").write_text("temp\n", encoding="utf-8")
    (tmp_path / "bin.dat").write_bytes(b"\x00\x01\x02\x03")
    chunks, err = _build_prompt_with_files(
        "find foo",
        [str(tmp_path)],
        include=["*.py", "*.dat"],
        ignore=["*.tmp"],
    )
    assert err is None and len(chunks) >= 1

    from llama_mcp_bridge.discovery import _safe_which, detect_renderers
    from llama_mcp_bridge.presets import (
        get_configured_presets,
        get_selftest_preset,
        preset_total_size_gb,
    )

    assert get_configured_presets(tmp_path / "no_models.ini") == set()
    (tmp_path / "m_custom.ini").write_text("[*]\n\n[mycustom]\nmodel = m.gguf\n", encoding="utf-8")
    assert "mycustom" in get_configured_presets(tmp_path / "m_custom.ini", include_custom=True)
    assert preset_total_size_gb("8gb", "digest") > 0
    assert get_selftest_preset(tmp_path / "no_models.ini") is None
    assert get_selftest_preset(tmp_path / "m_custom.ini") is None

    with patch("llama_mcp_bridge.discovery.shutil.which", side_effect=OSError("which err")):
        assert _safe_which("pdftoppm") is None
        assert detect_renderers() == {"pdf_renderer": "none", "svg_renderer": "none"}

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.presets import generate_models_ini

    prof_vk = SystemProfile(
        os_name="linux",
        arch="x86_64",
        gpu_vendor="amd",
        gpu_name="RX 7900",
        vram_gb=24.0,
        compute_cap="",
        distro_family="ubuntu",
        tier="24gb+",
    )
    ini_vk = generate_models_ini(prof_vk, tmp_path / "models", residency="snappy")
    assert "[digest]" in ini_vk and "[coder]" in ini_vk



def test_regenerate_models_ini_with_valid_gguf_and_dry_run(tmp_path: Path) -> None:
    """Exercise regenerate_models_ini with a valid GGUF file under dry_run=True and dry_run=False."""
    import struct

    from llama_mcp_bridge.presets import regenerate_models_ini

    gguf = tmp_path / "digest.gguf"
    key = b"general.architecture"
    val = b"llama"
    kv1 = struct.pack("<Q", len(key)) + key + struct.pack("<I", 8) + struct.pack("<Q", len(val)) + val
    key2 = b"llama.block_count"
    kv2 = struct.pack("<Q", len(key2)) + key2 + struct.pack("<I", 4) + struct.pack("<I", 32)
    gguf.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 2) + kv1 + kv2 + b"\x00" * 64)

    ini_path = tmp_path / "models.ini"
    ini_path.write_text(
        f"[*]\n\n[digest]\nmodel = {gguf}\nctx-size = 1024\nmodalities_in = text\nmodalities_out = text\n",
        encoding="utf-8",
    )

    changed_dry, msg_dry = regenerate_models_ini(ini_path, dry_run=True)
    assert isinstance(changed_dry, bool)
    assert isinstance(msg_dry, str)

    changed_real, msg_real = regenerate_models_ini(ini_path, dry_run=False)
    assert isinstance(changed_real, bool)
    assert isinstance(msg_real, str)


def test_prune_dangling_model_links_and_canonical_shards(tmp_path: Path) -> None:
    """Verify dangling symlinks are pruned safely while valid symlinks and multi-shard canonical links remain."""
    from llama_mcp_bridge.paths import prune_dangling_model_links

    models_dir = tmp_path / "models"
    canon_ok = models_dir / "canonical" / "ok-model"
    canon_dead = models_dir / "canonical" / "dead-model"
    preset_dir = models_dir / "coder"
    canon_ok.mkdir(parents=True)
    canon_dead.mkdir(parents=True)
    preset_dir.mkdir(parents=True)

    real_file = tmp_path / "real-00001-of-00002.gguf"
    real_file.write_bytes(b"GGUF")
    (canon_ok / real_file.name).symlink_to(real_file)
    (preset_dir / real_file.name).symlink_to(canon_ok / real_file.name)

    missing_target = tmp_path / "deleted.gguf"
    (canon_dead / "deleted.gguf").symlink_to(missing_target)
    (preset_dir / "deleted.gguf").symlink_to(canon_dead / "deleted.gguf")

    removed = prune_dangling_model_links(models_dir)
    assert len(removed) == 2
    assert not canon_dead.exists()
    assert (canon_ok / real_file.name).is_symlink()
    assert (preset_dir / real_file.name).is_symlink()


def test_presets_remove_and_prune_edge_cases(tmp_path: Path) -> None:
    """Exercise remove_models_from_ini and prune_unreferenced_models with .part, broken symlinks, and empty dirs."""
    from llama_mcp_bridge.presets import prune_unreferenced_models, remove_models_from_ini

    models_dir = tmp_path / "models"
    canon_dir = models_dir / "canonical" / "m1"
    canon_dir.mkdir(parents=True)
    gguf = canon_dir / "m1.gguf"
    gguf.write_bytes(b"GGUF")

    preset_dir = models_dir / "digest"
    preset_dir.mkdir(parents=True)
    link = preset_dir / "m1.gguf"
    link.symlink_to(gguf)

    # Unreferenced .gguf, .part, and hidden .part
    orphan = models_dir / "orphan.gguf"
    orphan.write_bytes(b"ORPHAN")
    partial = models_dir / ".download.gguf.part"
    partial.write_bytes(b"PART")
    hidden_non_part = models_dir / ".keep"
    hidden_non_part.write_bytes(b"KEEP")

    ini = tmp_path / "models.ini"
    ini.write_text(f"[digest]\nmodel = {link}\n", encoding="utf-8")

    # Prune dry_run first
    dry_pruned = prune_unreferenced_models(ini, models_dir, dry_run=True, include_partials=True)
    assert any("orphan.gguf" in p for p in dry_pruned)
    assert orphan.exists()

    # Prune for real
    pruned = prune_unreferenced_models(ini, models_dir, dry_run=False, include_partials=True)
    assert any("orphan.gguf" in p for p in pruned)
    assert not orphan.exists()
    assert not partial.exists()
    assert hidden_non_part.exists()

    # Remove preset and delete files
    deleted = remove_models_from_ini(ini, ["digest"], models_dir, delete_files=True)
    assert "m1.gguf" in deleted
    assert not gguf.exists()
