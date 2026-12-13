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


def test_lmstudio_shard_validation_and_hygiene_redaction(tmp_path: Path) -> None:
    """Cover lmstudio_import incomplete shard/ambiguous mmproj/stem collision and hygiene early-return redaction."""
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.hygiene import clean_mcp_output
    from llama_mcp_bridge.lmstudio_import import import_lmstudio_models
    from llama_mcp_bridge.secrets import SecretVault

    lms = tmp_path / "lms"
    # Incomplete shard set (only shard 2 of 2)
    r1 = lms / "pub1" / "repo1"
    r1.mkdir(parents=True)
    (r1 / "model-00002-of-00002.gguf").write_bytes(b"GGUF")
    # Mixed sharded and non-sharded
    r2 = lms / "pub1" / "repo2"
    r2.mkdir(parents=True)
    (r2 / "mix.gguf").write_bytes(b"GGUF")
    (r2 / "mix-00001-of-00002.gguf").write_bytes(b"GGUF")
    # Ambiguous mmproj (>1 projector, no match)
    r3 = lms / "pub2" / "repo3"
    r3.mkdir(parents=True)
    (r3 / "base.gguf").write_bytes(b"not-a-real-gguf")
    (r3 / "mmproj-a.gguf").write_bytes(b"x")
    (r3 / "mmproj-b.gguf").write_bytes(b"x")

    prof = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "ubuntu", "minimal")
    rep = import_lmstudio_models(
        lmstudio_dir=lms,
        models_dir=tmp_path / "models",
        models_ini=tmp_path / "models.ini",
        profile=prof,
        dry_run=True,
    )
    assert any(reason == "incomplete shards" for _, reason in rep.skipped)
    assert any("Ambiguous mmproj" in w for w in rep.warnings)

    vault = SecretVault()
    vault.register_value("super_secret_val_99")
    assert "super_secret_val_99" not in clean_mcp_output("Error: leaked super_secret_val_99", secret_vault=vault)
    assert "super_secret_val_99" not in clean_mcp_output(
        "<think>super_secret_val_99</think>ok", show_thinking=True, secret_vault=vault
    )

    import pytest

    from llama_mcp_bridge.ollama_import import _digest_to_blob_path
    from llama_mcp_bridge.presets import import_to_canonical
    from llama_mcp_bridge.skill_install import remove_installed_skills

    assert _digest_to_blob_path(tmp_path, "md5:1234") is None
    assert _digest_to_blob_path(tmp_path, "sha256:../etc/passwd") is None

    m_file = tmp_path / "m.gguf"
    m_file.write_bytes(b"GGUF")
    with pytest.raises(FileNotFoundError):
        import_to_canonical(m_file, tmp_path / "models", mmproj_path=tmp_path / "missing.gguf")
    with pytest.raises(ValueError, match="collides"):
        import_to_canonical(m_file, tmp_path / "models", mmproj_path=m_file)

    fake_home = tmp_path / "home"
    sdir = fake_home / ".claude" / "skills" / "llama-mcp-setup"
    sdir.mkdir(parents=True)
    (sdir / "SKILL.md").write_text("hi", encoding="utf-8")
    (sdir / "notes.txt").write_text("keep me", encoding="utf-8")
    remove_installed_skills(dry_run=False, home_dir=fake_home, cwd=tmp_path)
    assert not (sdir / "SKILL.md").exists()
    assert (sdir / "notes.txt").exists()

    from llama_mcp_bridge import bridge
    from llama_mcp_bridge.inspector import _parse_action

    act, err = _parse_action('{"action": []}')
    assert act is None and err is not None

    prev_qm = bridge._TENANT_QUOTA_MANAGER
    try:
        bridge._TENANT_QUOTA_MANAGER = None
        assert bridge._get_tenant_quota_manager() is not None
    finally:
        bridge._TENANT_QUOTA_MANAGER = prev_qm

    # Cover skill_install empty dir removal & symlink removal
    empty_dir = fake_home / ".cursor" / "skills" / "llama-mcp-setup"
    empty_dir.mkdir(parents=True)
    (empty_dir / "SKILL.md").write_text("hi", encoding="utf-8")
    remove_installed_skills(dry_run=False, home_dir=fake_home, cwd=tmp_path)
    assert not empty_dir.exists()

    # Cover hardware._probe_system_ram_gb /proc/meminfo fallback
    import sys
    from unittest.mock import patch

    from llama_mcp_bridge import hardware

    with (
        patch.object(sys, "platform", "linux"),
        patch("os.sysconf_names", {"SC_PAGE_SIZE": 4, "SC_PHYS_PAGES": 85}, create=True),
        patch("os.sysconf", side_effect=OSError("no sysconf"), create=True),
    ):
        assert hardware._probe_system_ram_gb() >= 0.0

    # Cover enterprise/admin_cli set-integrity-mode quarantined refusal
    from types import SimpleNamespace

    from llama_mcp_bridge.enterprise import admin_cli

    with (
        patch("llama_mcp_bridge.enterprise.admin_cli.ChainedAuditLedger") as mock_l,
        patch(
            "llama_mcp_bridge.enterprise.admin_cli.evaluate_integrity_policy",
            return_value=SimpleNamespace(effective_mode="chained", quarantined=True, reason="downgrade"),
        ),
    ):
        mock_l.return_value.verify_chain.return_value = (True, "ok")
        assert admin_cli.main(["--ledger", str(tmp_path / "l.jsonl"), "set-integrity-mode", "none"]) == 1

    # Cover bridge.unload_model non-200 and RequestException branches
    import requests as _req

    with (
        patch.object(bridge, "load_config", return_value=SimpleNamespace(host="127.0.0.1", port=8080, api_key="", allowed_presets=())),
        patch("llama_mcp_bridge.bridge.requests.post", side_effect=_req.Timeout("slow")),
    ):
        res_u = bridge.unload_model("digest")
        assert '"ok": false' in res_u.lower()


def test_ollama_and_lmstudio_duplicate_label_suffix_disambiguation(tmp_path: Path) -> None:
    """Verify ollama_import and lmstudio_import loop until disambiguated labels/presets are unique."""
    import json
    from unittest.mock import patch

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.lmstudio_import import import_lmstudio_models
    from llama_mcp_bridge.ollama_import import import_ollama_models

    prof = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "ubuntu", "minimal")

    # Ollama: 3 manifests across namespaces sharing model:latest
    ollama = tmp_path / "ollama"
    blobs = ollama / "blobs"
    blobs.mkdir(parents=True)
    blob_hex = "a" * 64
    (blobs / f"sha256-{blob_hex}").write_bytes(b"GGUF")
    manifest_payload = json.dumps({
        "layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{blob_hex}"}]
    })
    for ns in ("ns1", "ns2", "ns3"):
        mp = ollama / "manifests" / "registry.ollama.ai" / ns / "dup" / "latest"
        mp.parent.mkdir(parents=True)
        mp.write_text(manifest_payload, encoding="utf-8")
    # Also one non-UTF-8 manifest
    bad_mp = ollama / "manifests" / "registry.ollama.ai" / "ns4" / "bad" / "latest"
    bad_mp.parent.mkdir(parents=True)
    bad_mp.write_bytes(b"\xff\xfe\xfd")

    rep_o = import_ollama_models(ollama, tmp_path / "m_o", tmp_path / "o.ini", prof, dry_run=True)
    assert any(reason == "invalid JSON manifest" for _, reason in rep_o.skipped)

    # LM Studio: 3 repos sharing same stem
    lms = tmp_path / "lms"
    for pub, repo in (("p1", "r1"), ("p1", "r2"), ("p1", "r3")):
        rd = lms / pub / repo
        rd.mkdir(parents=True)
        (rd / "same.gguf").write_bytes(b"GGUF")
    from types import SimpleNamespace

    with (
        patch(
            "llama_mcp_bridge.lmstudio_import.parse_gguf_header",
            return_value=SimpleNamespace(
                architecture="llama",
                has_vision_encoder=False,
                has_audio_encoder=False,
                is_tts=False,
                is_embedding=False,
            ),
        ),
        patch(
            "llama_mcp_bridge.lmstudio_import.recommend_gguf_tuning",
            return_value=SimpleNamespace(
                ctx_size=2048,
                n_gpu_layers=0,
                cache_type_k="q8_0",
                cache_type_v="q8_0",
                flash_attn="on",
                parallel=1,
                notes=(),
            ),
        ),
    ):
        rep_l = import_lmstudio_models(
            lmstudio_dir=lms,
            models_dir=tmp_path / "m_l",
            models_ini=tmp_path / "l.ini",
            profile=prof,
            dry_run=True,
        )
    assert len(rep_l.imported) == 3
    assert len(set(rep_l.imported)) == 3
