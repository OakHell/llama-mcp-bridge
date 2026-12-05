"""Unit tests for v1.6.0 mtime_ns-keyed IniSnapshot and PresetSpec."""

from __future__ import annotations

import os
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from llama_mcp_bridge.config import (
    IniSnapshot,
    PresetSpec,
    get_models_ini_snapshot,
    invalidate_models_ini_snapshot,
)
from llama_mcp_bridge.presets import resolve_preset_metadata


def test_ini_snapshot_caches_by_mtime_ns_and_rebuilds_on_edit(tmp_path: Path) -> None:
    """Repeated get_models_ini_snapshot() returns the same instance until models.ini changes."""
    invalidate_models_ini_snapshot()
    ini = tmp_path / "models.ini"
    ini.write_text("[*]\nctx-size = 4096\n\n[digest]\nmodel = a.gguf\n", encoding="utf-8")

    snap1 = get_models_ini_snapshot(ini)
    snap2 = get_models_ini_snapshot(ini)
    assert snap1 is snap2

    # Edit file and bump mtime_ns + size
    ini.write_text("[*]\nctx-size = 8192\n\n[digest]\nmodel = b.gguf\n", encoding="utf-8")
    st = ini.stat()
    os.utime(ini, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    snap3 = get_models_ini_snapshot(ini)
    assert snap3 is not snap1
    assert snap3.presets["digest"].model_path == "b.gguf"
    assert snap3.presets["digest"].ctx_size == 8192


def test_ini_snapshot_and_preset_spec_are_immutable_and_inherit_defaults(tmp_path: Path) -> None:
    """PresetSpec and IniSnapshot are frozen and inherit [*] defaults, system-prompt-file, and modalities."""
    invalidate_models_ini_snapshot()
    prompt_file = tmp_path / "sys.txt"
    prompt_file.write_text("From file prompt.", encoding="utf-8")

    ini = tmp_path / "models.ini"
    ini.write_text(
        "[*]\n"
        "ctx-size = 4096\n"
        "fallback-preset = digest\n"
        "embeddings-preset = embed\n"
        "show_thinking = true\n"
        "\n"
        "[digest]\n"
        "model = digest.gguf\n"
        f"system-prompt-file = {prompt_file.name}\n"
        "modalities_in = text\n"
        "modalities_out = text\n"
        "\n"
        "[vision]\n"
        "model = vision.gguf\n"
        "system-prompt = Inline vision.\n"
        "modalities_in = text,image\n"
        "modalities_out = text\n"
        "ctx-size = 16384\n"
        "\n"
        "[embed]\n"
        "model = embed.gguf\n"
        "embeddings = true\n"
        "modalities_out = embedding\n",
        encoding="utf-8",
    )

    snap = get_models_ini_snapshot(ini)
    assert isinstance(snap, IniSnapshot)
    digest_spec = snap.presets["digest"]
    assert isinstance(digest_spec, PresetSpec)
    assert digest_spec.system_prompt == "From file prompt."
    assert digest_spec.ctx_size == 4096
    assert digest_spec.show_thinking is True
    assert digest_spec.embeddings_preset == "embed"
    assert digest_spec.is_embedding_only is False

    vision_spec = snap.presets["vision"]
    assert vision_spec.system_prompt == "Inline vision."
    assert vision_spec.modalities_in == ("text", "image")
    assert vision_spec.modalities_out == ("text",)
    assert vision_spec.fallback_preset == "digest"
    assert vision_spec.ctx_size == 16384

    assert snap.presets["embed"].is_embedding_only is True

    # Self-exclusion on fallback_preset via resolve_preset_metadata
    digest_meta = resolve_preset_metadata(ini, "digest")
    assert digest_meta["fallback_preset"] is None

    with pytest.raises(FrozenInstanceError):
        snap.path = "mutated"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        digest_spec.ctx_size = 1234  # type: ignore[misc]
    with pytest.raises(TypeError):
        snap.presets["new"] = digest_spec  # type: ignore[index]


def test_invalidate_models_ini_snapshot_forces_fresh_parse(tmp_path: Path) -> None:
    """invalidate_models_ini_snapshot() evicts the cached snapshot so the next call rebuilds it."""
    invalidate_models_ini_snapshot()
    ini = tmp_path / "models.ini"
    ini.write_text("[digest]\nmodel = a.gguf\n", encoding="utf-8")

    snap1 = get_models_ini_snapshot(ini)
    invalidate_models_ini_snapshot(ini)
    snap2 = get_models_ini_snapshot(ini)
    assert snap2 is not snap1
    assert snap2.presets["digest"].model_path == "a.gguf"
