"""Regression tests for v1.1.0 F28: configurable system_prompt, show_thinking, and log reclassification."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from llama_mcp_bridge import bridge, hygiene, presets
from llama_mcp_bridge.supervisor import (
    LlamaServerConfig,
    LlamaSupervisor,
    reclassify_bridge_key_log_line,
)


def test_f28_resolve_preset_metadata_precedence(tmp_path: Path) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text(
        "[*]\nsystem_prompt = Global prompt\nshow_thinking = true\n\n"
        "[coder]\nmodel = c.gguf\nsystem_prompt = Coder prompt\nshow_thinking = false\n\n"
        "[custom]\nmodel = u.gguf\nmodalities_in = text,image\nmodalities_out = text\n",
        encoding="utf-8",
    )

    m_coder = presets.resolve_preset_metadata(ini, "coder")
    assert m_coder["system_prompt"] == "Coder prompt"
    assert m_coder["show_thinking"] is False

    m_override = presets.resolve_preset_metadata(ini, "coder", system_prompt="Call prompt", show_thinking=True)
    assert m_override["system_prompt"] == "Call prompt"
    assert m_override["show_thinking"] is True

    m_custom = presets.resolve_preset_metadata(ini, "custom")
    assert m_custom["system_prompt"] == "Global prompt"
    assert m_custom["show_thinking"] is True
    assert m_custom["modalities_in"] == ["text", "image"]
    assert m_custom["modalities_out"] == ["text"]


def test_f28_reclassify_bridge_key_log_line() -> None:
    bridge_warn = "WARNING: unrecognized key 'show_thinking' in models.ini"
    other_warn = "WARNING: unrecognized key 'ctx_sze' in models.ini"
    assert reclassify_bridge_key_log_line(bridge_warn).startswith("INFO:")
    assert reclassify_bridge_key_log_line(other_warn) == other_warn


def test_f28_clean_mcp_output_show_thinking_and_json_schema_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = "<think>step 1</think>\n{\"ok\": true}"
    assert "<think>" in hygiene.clean_mcp_output(raw, show_thinking=True)
    assert "<think>" not in hygiene.clean_mcp_output(raw, show_thinking=False)

    (tmp_path / "models.ini").write_text("[*]\nshow_thinking = true\n\n[digest]\nmodel = d.gguf\n", encoding="utf-8")
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nmodels_ini = {tmp_path / 'models.ini'}\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    with patch.object(bridge, "query_llama", return_value=raw):
        out = bridge.ask_preset(
            preset="digest",
            prompt="test",
            show_thinking=True,
            json_schema={"type": "object"},
        )
    assert out == '{"ok": true}'


def test_f28_get_status_exposes_preset_metadata(tmp_path: Path) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text("[*]\nmodels-max = 1\n\n[digest]\nmodel = d.gguf\nshow_thinking = true\n", encoding="utf-8")
    cfg = LlamaServerConfig(models_ini=str(ini))
    sup = LlamaSupervisor(cfg)
    with patch.object(sup, "_check_health", return_value=False):
        status = sup.get_status()
    assert "preset_metadata" in status
    assert status["preset_metadata"]["digest"]["show_thinking"] is True
    assert status["preset_metadata"]["digest"]["modalities_in"] == ["text"]
    assert MagicMock is not None


def test_f28_empty_system_prompt_overrides_wildcard(tmp_path: Path) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text("[*]\nsystem_prompt = Global\n\n[digest]\nmodel = d.gguf\nsystem_prompt =\n", encoding="utf-8")
    meta = presets.resolve_preset_metadata(ini, "digest")
    assert meta["system_prompt"] == ""


def test_f28_query_llama_prepends_reasoning_content_when_show_thinking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "models.ini").write_text("[digest]\nmodel = d.gguf\n", encoding="utf-8")
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nmodels_ini = {tmp_path / 'models.ini'}\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "42", "reasoning_content": "6 * 7"}}]
    }
    with (
        patch.object(LlamaSupervisor, "ensure_running", return_value=True),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=mock_resp),
    ):
        out = bridge.query_llama("digest", "", "6*7?", show_thinking=True)
    assert out == "<think>\n6 * 7\n</think>\n42"
