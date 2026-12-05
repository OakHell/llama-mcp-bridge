"""Wave 1 tests for config-driven presets, fallback-preset, embeddings-preset, and --regenerate-config."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.presets import regenerate_models_ini, resolve_preset_metadata


def test_system_prompt_inheritance_and_file(tmp_path: Path) -> None:
    prompt_file = tmp_path / "coder.txt"
    prompt_file.write_text("From file", encoding="utf-8")
    ini = tmp_path / "models.ini"
    ini.write_text(
        "[*]\nsystem-prompt = Wildcard prompt\n\n"
        "[coder]\nmodel = c.gguf\nsystem-prompt = Coder prompt\n\n"
        "[analyst]\nmodel = a.gguf\n\n"
        "[file_preset]\nmodel = f.gguf\n",
        encoding="utf-8",
    )

    assert resolve_preset_metadata(ini, "coder")["system_prompt"] == "Coder prompt"
    assert resolve_preset_metadata(ini, "analyst")["system_prompt"] == "Wildcard prompt"
    assert resolve_preset_metadata(ini, "coder", system_prompt="Override")["system_prompt"] == "Override"

    ini.write_text("[file_preset]\nmodel = f.gguf\nsystem-prompt-file = coder.txt\n", encoding="utf-8")
    assert resolve_preset_metadata(ini, "file_preset")["system_prompt"] == "From file"


def test_fallback_preset_self_exclusion_opt_out_and_cycle_guard(tmp_path: Path, monkeypatch) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text(
        "[*]\nfallback-preset = digest\n\n"
        "[coder]\nmodel = c.gguf\n\n"
        "[digest]\nmodel = d.gguf\n\n"
        "[no_fb]\nmodel = n.gguf\nfallback-preset =\n\n"
        "[a]\nmodel = a.gguf\nfallback-preset = b\n\n"
        "[b]\nmodel = b.gguf\nfallback-preset = a\n",
        encoding="utf-8",
    )

    assert resolve_preset_metadata(ini, "coder")["fallback_preset"] == "digest"
    assert resolve_preset_metadata(ini, "digest")["fallback_preset"] is None
    assert resolve_preset_metadata(ini, "no_fb")["fallback_preset"] is None

    from llama_mcp_bridge.bridge import query_llama

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini), fallback_on_oom=True),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    oom_resp = MagicMock(status_code=500, text="out of memory")
    with patch("llama_mcp_bridge.bridge.requests.post", side_effect=[oom_resp, oom_resp]) as mock_post:
        out = query_llama(
            model="a",
            system_prompt="",
            prompt="hi",
            fallback_preset="b",
        )
    assert mock_post.call_count == 2
    assert "out of memory" in out.lower()


def test_embeddings_preset_cascade(tmp_path: Path) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text(
        "[*]\nembeddings-preset = embed-wild\n\n"
        "[coder]\nmodel = c.gguf\nembeddings-preset = embed-coder\n\n"
        "[analyst]\nmodel = a.gguf\n\n"
        "[embed-top]\nmodel = e.gguf\nembeddings = true\n",
        encoding="utf-8",
    )
    assert resolve_preset_metadata(ini, "coder")["embeddings_preset"] == "embed-coder"
    assert resolve_preset_metadata(ini, "analyst")["embeddings_preset"] == "embed-wild"

    ini.write_text(
        "[analyst]\nmodel = a.gguf\n\n[embed-top]\nmodel = e.gguf\nembeddings = true\n",
        encoding="utf-8",
    )
    assert resolve_preset_metadata(ini, "analyst")["embeddings_preset"] == "embed-top"


def test_regenerate_models_ini_preserves_comments_and_backfills(tmp_path: Path) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text(
        "# User header comment\n"
        "[*]\nthreads = 8\n\n"
        "[coder]\nmodel = missing.gguf\ncustom-key = keep-me\n\n"
        "[digest]\nmodel = missing-d.gguf\n",
        encoding="utf-8",
    )
    changed, msg = regenerate_models_ini(ini)
    assert changed is True
    assert "Regenerated" in msg
    text = ini.read_text(encoding="utf-8")
    assert "# User header comment" in text
    assert "custom-key = keep-me" in text
    assert "fallback-preset = digest" in text
    assert "system-prompt =" in text
    assert list(tmp_path.glob("models.ini.bak.*"))


def test_multiline_system_prompt_roundtrip_and_migrate_preserves_ctx_size(tmp_path: Path, monkeypatch) -> None:
    from llama_mcp_bridge.presets import _BUILTIN_SYSTEM_PROMPTS, migrate_models_ini

    monkeypatch.setitem(_BUILTIN_SYSTEM_PROMPTS, "coder", "Line one.\nLine two.")
    ini = tmp_path / "models.ini"
    ini.write_text(
        "[*]\nthreads = 8\n\n"
        "[coder]\nmodel = c.gguf\nctx-size = 12345\n\n"
        "[digest]\nmodel = d.gguf\n\n"
        "[embed]\nmodel = e.gguf\nembeddings = true\n",
        encoding="utf-8",
    )

    assert migrate_models_ini(ini) is True
    assert resolve_preset_metadata(ini, "coder")["system_prompt"] == "Line one.\nLine two."
    assert resolve_preset_metadata(ini, "coder")["fallback_preset"] == "digest"
    assert resolve_preset_metadata(ini, "coder")["embeddings_preset"] == "embed"
    assert "ctx-size = 12345" in ini.read_text(encoding="utf-8")

    changed, _ = regenerate_models_ini(ini)
    assert changed is False
    assert resolve_preset_metadata(ini, "coder")["system_prompt"] == "Line one.\nLine two."
