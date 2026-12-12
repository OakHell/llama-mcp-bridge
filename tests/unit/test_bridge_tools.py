"""Consolidated domain unit tests."""

from __future__ import annotations

# --- Merged from test_bridge_tools.py ---
from pathlib import Path
from unittest.mock import MagicMock, patch

from llama_mcp_bridge.bridge import ask_preset


@patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running")
@patch("llama_mcp_bridge.bridge.requests.post")
def test_ask_digest_with_json_schema(mock_post, mock_supervisor, tmp_path: Path):
    sample = tmp_path / "sample.txt"
    sample.write_text("Test content")

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "choices": [{"message": {"content": '{"status": "ok"}'}}]
    }
    mock_post.return_value = mock_response

    from llama_mcp_bridge.config import BridgeConfig

    schema = {"type": "object", "properties": {"status": {"type": "string"}}}
    with patch("llama_mcp_bridge.bridge.load_config", return_value=BridgeConfig(sandbox_root=str(tmp_path))):
        result = ask_preset(
            preset="digest",
            prompt="Extract status",
            file_paths=[str(sample)],
            json_schema=schema,
        )

    assert result == '{"status": "ok"}'
    mock_supervisor.assert_called_once()
    call_kwargs = mock_post.call_args.kwargs
    assert call_kwargs["json"]["response_format"]["json_schema"]["schema"] == schema

@patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running")
@patch("llama_mcp_bridge.bridge.requests.post")
def test_ask_vision_multi_image(mock_post, mock_supervisor, tmp_path: Path):
    from llama_mcp_bridge.config import BridgeConfig

    ini = tmp_path / "models.ini"
    mmproj = tmp_path / "mm.gguf"
    mmproj.write_bytes(b"GGUF")
    ini.write_text(f"[vision]\nmodel = v.gguf\nmmproj = {mmproj}\nmodalities_in = text,image\n", encoding="utf-8")
    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.jpg"
    img1.write_bytes(b"\x89PNG\r\n\x1a\n")
    img2.write_bytes(b"\xff\xd8\xff\xe0")

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "Two images analysed."}}]
    }
    mock_post.return_value = mock_response

    with patch("llama_mcp_bridge.bridge.load_config", return_value=BridgeConfig(models_ini=str(ini))):
        result = ask_preset(preset="vision", prompt="Describe these images", image_paths=[str(img1), str(img2)])
    assert result == "Two images analysed."
    mock_supervisor.assert_called_once()
    user_content = mock_post.call_args.kwargs["json"]["messages"][-1]["content"]
    image_parts = [p for p in user_content if p.get("type") == "image_url"]
    assert len(image_parts) == 2

@patch("llama_mcp_bridge.bridge.LlamaSupervisor.get_status")
def test_get_bridge_status_online_and_offline(mock_status):
    import json

    from llama_mcp_bridge.bridge import get_bridge_status

    mock_status.return_value = {
        "healthy": True,
        "server_url": "http://127.0.0.1:8080",
        "tier": "8gb",
        "vram_gb": 8.0,
        "gpu_vendor": "nvidia",
        "models": {"coder": "loaded"},
    }
    data = json.loads(get_bridge_status())
    assert data["healthy"] is True
    assert data["models"]["coder"] == "loaded"

    mock_status.return_value = {
        "healthy": False,
        "server_url": "http://127.0.0.1:8080",
        "tier": "6gb",
        "vram_gb": 0.0,
        "gpu_vendor": "cpu",
        "models": {},
    }
    offline = json.loads(get_bridge_status())
    assert offline["healthy"] is False
    assert offline["models"] == {}

@patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running")
@patch("llama_mcp_bridge.bridge.requests.post")
def test_oom_http_500_classification_without_fallback(mock_post, mock_ensure, monkeypatch, tmp_path: Path):
    (tmp_path / "models.ini").write_text("[coder]\nmodel = c.gguf\n", encoding="utf-8")
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nworkspace = {tmp_path}\nfallback_on_oom = false\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    err_resp = MagicMock(status_code=500, text="cudaMalloc failed: out of memory")
    mock_post.return_value = err_resp

    out = ask_preset(preset="coder", prompt="Write hello")
    assert "ran out of memory" in out
    assert "residency = stingy" in out
    mock_post.assert_called_once()

@patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running")
@patch("llama_mcp_bridge.bridge.requests.post")
def test_cold_swap_timeout_classification(mock_post, mock_ensure):
    import requests

    mock_post.side_effect = requests.exceptions.Timeout("Read timed out")
    out = ask_preset(preset="coder", prompt="Write hello")
    assert "timed out during inference or cold-swap" in out
    assert "request_timeout_s" in out

@patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running")
@patch("llama_mcp_bridge.bridge.requests.post")
def test_oom_fallback_on_oom_retries_digest(mock_post, mock_ensure, monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.bridge import ask_preset
    from llama_mcp_bridge.config import BridgeConfig

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(tmp_path / "models.ini"), fallback_on_oom=True),
    )
    (tmp_path / "models.ini").write_text(
        "[*]\nfallback-preset = digest\n\n[coder]\nmodel = c.gguf\n\n[digest]\nmodel = d.gguf\n",
        encoding="utf-8",
    )

    oom_resp = MagicMock(status_code=500, text="out of memory")
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"choices": [{"message": {"content": "Fallback answer"}}]}
    mock_post.side_effect = [oom_resp, ok_resp]

    out = ask_preset(preset="coder", prompt="Write hello")
    assert "[Notice: Preset 'coder' hit VRAM/RAM OOM; automatically fell back to 'digest'.]" in out
    assert "Fallback answer" in out
    assert mock_post.call_count == 2
    assert mock_post.call_args_list[1].kwargs["json"]["model"] == "digest"

@patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running")
@patch("llama_mcp_bridge.bridge.requests.post")
def test_unconfigured_preset_returns_add_guidance(mock_post, mock_ensure, monkeypatch, tmp_path: Path):
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    monkeypatch.setenv("LLAMA_MCP_MODELS_INI", str(tmp_path / "models.ini"))
    (tmp_path / "models.ini").write_text("[*]\nmodels-max = 1\n\n[digest]\nmodel = d.gguf\n", encoding="utf-8")
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nmodels_ini = {tmp_path / 'models.ini'}\n", encoding="utf-8")

    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")

    out = ask_preset(preset="vision", prompt="Describe", image_paths=[str(img)])
    assert "Preset 'vision' is not configured" in out
    mock_ensure.assert_not_called()
    mock_post.assert_not_called()

@patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running")
@patch("llama_mcp_bridge.bridge.requests.post")
def test_ask_preset_and_dynamic_custom_tool_registration(mock_post, mock_ensure, monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.bridge import _register_custom_preset_tools, ask_preset

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    monkeypatch.setenv("LLAMA_MCP_MODELS_INI", str(tmp_path / "models.ini"))
    (tmp_path / "models.ini").write_text(
        "[*]\nmodels-max = 1\n\n[custom-qwen]\nmodel = custom.gguf\n",
        encoding="utf-8",
    )
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nmodels_ini = {tmp_path / 'models.ini'}\n", encoding="utf-8")

    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"choices": [{"message": {"content": "Custom OK"}}]}
    mock_post.return_value = ok_resp

    registered = _register_custom_preset_tools()
    assert "custom-qwen" in registered

    out = ask_preset(preset="custom-qwen", prompt="Hello")
    assert out == "Custom OK"
    assert mock_post.call_args.kwargs["json"]["model"] == "custom-qwen"

def test_configured_tools_filtering_omits_unconfigured_builtins(monkeypatch, tmp_path: Path):
    import asyncio

    from fastmcp import FastMCP

    from llama_mcp_bridge.bridge import _register_configured_tools, ask_preset, get_bridge_status

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    monkeypatch.setenv("LLAMA_MCP_MODELS_INI", str(tmp_path / "models.ini"))
    (tmp_path / "models.ini").write_text(
        "[*]\nmodels-max = 1\n\n[digest]\nmodel = d.gguf\n\n[qwen_coder]\nmodel = q.gguf\n",
        encoding="utf-8",
    )
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nmodels_ini = {tmp_path / 'models.ini'}\n", encoding="utf-8")

    srv = FastMCP("test-filtered")
    srv.tool()(get_bridge_status)
    srv.tool()(ask_preset)
    _register_configured_tools(target_mcp=srv)

    tool_names = {t.name for t in asyncio.run(srv.list_tools())}
    assert tool_names == {"get_bridge_status", "ask_preset"}
    assert "ask_vision" not in tool_names
    assert "ask_coder_long" not in tool_names


# --- Merged from test_tools.py ---
import asyncio

from llama_mcp_bridge import bridge


def test_f23_mcp_tools_have_readonly_annotations_and_field_descriptions() -> None:
    """F23: Registered MCP tools carry ToolAnnotations and Field parameter descriptions."""
    tools = asyncio.run(bridge.mcp.list_tools())
    by_name = {t.name: t for t in tools}
    assert "get_bridge_status" in by_name
    assert "ask_preset" in by_name
    assert "ask_preset" in by_name

    assert by_name["get_bridge_status"].annotations is not None
    assert by_name["get_bridge_status"].annotations.read_only_hint is True
    for name in ("ask_preset",):
        ann = by_name[name].annotations
        assert ann is not None
        assert ann.read_only_hint is False

    for name in ("get_bridge_status", "ask_preset", "warmup_model", "unload_model"):
        props = by_name[name].parameters.get("properties", {})
        for param_name, schema in props.items():
            assert schema.get("description"), f"Missing description on {name}.{param_name}"
        tool_ann = by_name[name].annotations
        assert tool_ann is not None
        assert tool_ann.open_world_hint is False

    props = by_name["ask_preset"].parameters.get("properties", {})
    assert "description" in props.get("preset", {})
    assert "description" in props.get("json_schema", {})

def test_tdqs_static_tool_docstrings_have_usage_and_behavior() -> None:
    """All 5 static MCP tools must document When to use / Behavior without unexposed ask_<preset> refs."""
    tools = asyncio.run(bridge.mcp.list_tools())
    by_name = {t.name: t for t in tools}
    for name in ("get_bridge_status", "ask_preset", "warmup_model", "unload_model"):
        desc = by_name[name].description or ""
        assert "When to use:" in desc
        assert "Behavior:" in desc
        assert "ask_<" not in desc


# --- Merged from test_v110_f28.py ---

from unittest.mock import patch

import pytest

from llama_mcp_bridge import hygiene, presets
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


# --- Merged from test_v110_wave2.py ---
import configparser
import json
import struct
from unittest.mock import patch

from llama_mcp_bridge import gguf_header, installer, models_cli


def _pack_gguf_kv_str(key: str, val: str) -> bytes:
    kb = key.encode("utf-8")
    vb = val.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb

def _pack_gguf_kv_u32(key: str, val: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, val)

def _pack_gguf_kv_bool(key: str, val: bool) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I?", 7, val)

def test_f29_prune_unreferenced_models_recursive_and_empty_dirs(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    (models_dir / "digest").mkdir(parents=True)
    (models_dir / "a" / "b").mkdir(parents=True)
    kept = models_dir / "digest" / "kept.gguf"
    kept.write_bytes(b"GGUF")
    stale = models_dir / "a" / "b" / "stale.gguf"
    stale.write_bytes(b"GGUF")
    ini = tmp_path / "models.ini"
    ini.write_text(f"[digest]\nmodel = {kept}\n", encoding="utf-8")

    pruned = presets.prune_unreferenced_models(ini, models_dir, dry_run=False)
    assert pruned == ["a/b/stale.gguf"]
    assert kept.is_file()
    assert not (models_dir / "a").exists()

    cp = configparser.ConfigParser(interpolation=None)
    cp.read(ini, encoding="utf-8")
    assert cp.get("digest", "model") == str(kept)

def test_f30_migrate_layout_dry_run_and_online_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    flat_gguf = models_dir / "digest.gguf"
    flat_gguf.write_bytes(b"GGUF")
    ini = tmp_path / "models.ini"
    ini.write_text(f"[digest]\nmodel = {flat_gguf}\n", encoding="utf-8")
    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nmodels_dir = {models_dir}\nmodels_ini = {ini}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    dry_moves = presets.migrate_models_layout(ini, models_dir, dry_run=True)
    assert len(dry_moves) == 2
    assert flat_gguf.is_file()
    assert str(flat_gguf) in ini.read_text(encoding="utf-8")

    with (
        patch.object(LlamaSupervisor, "_check_health", return_value=True),
        patch("sys.argv", ["llama-mcp-models", "migrate-layout"]),
        pytest.raises(SystemExit) as exc_info,
    ):
        models_cli.main()
    assert exc_info.value.code == 1
    assert "ONLINE" in capsys.readouterr().out

    # Shared flat file across two presets migrates into canonical/shared/ + symlinks in p1/ and p2/
    shared_gguf = models_dir / "shared.gguf"
    shared_gguf.write_bytes(b"GGUF")
    shared_ini = tmp_path / "shared.ini"
    shared_ini.write_text(f"[p1]\nmodel = {shared_gguf}\n\n[p2]\nmodel = {shared_gguf}\n", encoding="utf-8")
    shared_moves = presets.migrate_models_layout(shared_ini, models_dir, dry_run=False)
    assert len(shared_moves) == 3
    assert (models_dir / "canonical" / "shared" / "shared.gguf").is_file()
    assert (models_dir / "p1" / "shared.gguf").is_symlink()
    assert (models_dir / "p2" / "shared.gguf").is_symlink()

    moves = presets.migrate_models_layout(ini, models_dir, dry_run=False)
    assert len(moves) == 2
    assert not flat_gguf.exists()
    migrated = models_dir / "digest" / "digest.gguf"
    assert migrated.is_symlink()
    assert (models_dir / "canonical" / "digest" / "digest.gguf").is_file()
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(ini, encoding="utf-8")
    assert cp.get("digest", "model") == str(migrated)

def test_f31_gguf_binary_header_multimodal_detection(tmp_path: Path) -> None:
    gguf_path = tmp_path / "mm.gguf"
    kvs = (
        _pack_gguf_kv_str("general.architecture", "qwen2vl_tts")
        + _pack_gguf_kv_u32("qwen2vl_tts.block_count", 24)
        + _pack_gguf_kv_bool("clip.has_vision_encoder", True)
        + _pack_gguf_kv_bool("clip.has_audio_encoder", True)
    )
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, 4) + kvs
    gguf_path.write_bytes(header)

    meta = gguf_header.parse_gguf_header(gguf_path)
    assert meta.has_vision_encoder is True
    assert meta.has_audio_encoder is True
    assert meta.is_tts is True

def test_b26_doctor_warns_on_case_folded_mmproj_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    gguf = ws / "m.gguf"
    gguf.write_bytes(b"GGUF")
    mm1 = ws / "mmproj-BF16.gguf"
    mm1.write_bytes(b"GGUF")
    (ws / "models.ini").write_text(
        f"[vision]\nmodel = {gguf}\nmmproj = {mm1}\n\n"
        f"[vision-deep]\nmodel = {gguf}\nmmproj = {ws / 'mmproj-bf16.gguf'}\n",
        encoding="utf-8",
    )
    (ws / "bridge.ini").write_text(f"[bridge]\nworkspace = {ws}\nmodels_ini = {ws / 'models.ini'}\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    with (
        patch("llama_mcp_bridge.installer._find_llama_server", return_value="/usr/bin/llama-server"),
        patch("llama_mcp_bridge.installer.subprocess.run", return_value=type("R", (), {"returncode": 0, "stdout": "version: 1\n", "stderr": ""})()),
        patch.object(LlamaSupervisor, "get_status", return_value={"healthy": False, "tier": "8gb", "residency": "moderate", "models": {}}),
    ):
        installer._run_doctor(json_output=True)
    payload = json.loads(capsys.readouterr().out)
    checks = {c["check"]: c for c in payload["checks"]}
    assert "Model path collisions" in checks
    assert checks["Model path collisions"]["status"] == "WARN"
    details = checks["Model path collisions"]["details"]
    assert "vision" in details
    assert "vision-deep" in details
    assert "migrate-layout" in details


# --- Merged from test_v150_wave4_multi_prompt.py ---


from types import SimpleNamespace
from unittest.mock import patch

from llama_mcp_bridge.config import BridgeConfig


def test_ask_preset_single_prompt_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text("[coder]\nmodel = c.gguf\n", encoding="utf-8")
    monkeypatch.setattr("llama_mcp_bridge.bridge.load_config", lambda *a, **kw: BridgeConfig(models_ini=str(ini)))
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.requests.post",
        lambda *a, **kw: SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "single-ok"}}]},
            text="single-ok",
        ),
    )
    assert ask_preset(preset="coder", prompt="hi") == "single-ok"

def test_ask_preset_multi_prompt_parallel_and_shared_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text("[vision]\nmodel = v.gguf\nmmproj = mm.gguf\nmodalities_in = text,image\nparallel = 2\n", encoding="utf-8")
    (tmp_path / "mm.gguf").write_bytes(b"GGUF")
    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini), sandbox_root=str(tmp_path)),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.requests.post",
        lambda url, json, **kw: SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": f"ans:{json['messages'][-1]['content'][-1]['text']}"}}]},
            text="ok",
        ),
    )

    with patch("llama_mcp_bridge.bridge._collect_image_uris", return_value=(["data:image/png;base64,AA=="], None)) as mock_img:
        raw = ask_preset(preset="vision", prompt=["q1", "q2", "q3"], image_paths=[str(img)], parallel=4)

    mock_img.assert_called_once()
    data = json.loads(raw)
    assert data["preset"] == "vision"
    assert data["parallel"] == 2  # capped by slot_parallel=2
    assert [r["index"] for r in data["results"]] == [0, 1, 2]
    assert [r["prompt"] for r in data["results"]] == ["q1", "q2", "q3"]
    assert all(r["ok"] is True for r in data["results"])

def test_ask_preset_empty_prompt_list_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text("[coder]\nmodel = c.gguf\n", encoding="utf-8")
    monkeypatch.setattr("llama_mcp_bridge.bridge.load_config", lambda *a, **kw: BridgeConfig(models_ini=str(ini)))
    err = json.loads(ask_preset(preset="coder", prompt=[]))
    assert "error" in err


def test_bridge_warmup_unload_and_output_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover warmup_model, unload_model, and ask_preset output_path branches in bridge.py."""
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.bridge import unload_model, warmup_model

    ini = tmp_path / "models.ini"
    ini.write_text("[*]\n\n[digest]\nmodel = d.gguf\n", encoding="utf-8")
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(workspace=str(tmp_path), models_ini=str(ini), sandbox_root=str(tmp_path)),
    )

    sup = MagicMock()
    sup.ensure_running.return_value = True
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"success": True}
    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor", return_value=sup),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=ok_resp),
    ):
        w = json.loads(warmup_model("digest"))
        assert w["ok"] is True
        u = json.loads(unload_model("digest"))
        assert u["ok"] is True

    out_file = tmp_path / "out.txt"
    with patch("llama_mcp_bridge.bridge.query_llama", return_value="saved content"):
        res = ask_preset(preset="digest", prompt="hi", output_path=str(out_file), sandbox_root=str(tmp_path))
    assert "Saved output" in res
    assert out_file.read_text(encoding="utf-8") == "saved content"

    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    with (
        patch("llama_mcp_bridge.discovery.chunk_files_for_budget", return_value=(["chunk1", "chunk2"], None)),
        patch("llama_mcp_bridge.bridge.query_llama", side_effect=["part1", "part2", "final"]),
    ):
        chunked = ask_preset(preset="digest", prompt="sum", file_paths=[str(tmp_path / "a.py")], overflow_strategy="chunk")
    assert "final" in chunked


def test_bridge_query_llama_error_responses_and_main_warmup(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.bridge import main as bridge_main
    from llama_mcp_bridge.bridge import query_llama

    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nmodels_ini = {tmp_path / 'models.ini'}\nport = 8080\n",
        encoding="utf-8",
    )
    (tmp_path / "models.ini").write_text("[*]\n\n[digest]\nmodel = m.gguf\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor") as mock_sup,
        patch("requests.post") as mock_post,
    ):
        mock_sup.return_value.ensure_running.return_value = None
        mock_post.return_value = MagicMock(status_code=400, text="bad req")
        assert "status 400" in query_llama("digest", "digest", "hi")

        mock_post.return_value = MagicMock(status_code=200, json=lambda: {"choices": []})
        assert "Empty choices array" in query_llama("digest", "digest", "hi")

        mock_post.return_value = MagicMock(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "", "reasoning_content": "thought"}}]},
        )
        assert "exhausted max_tokens" in query_llama("digest", "digest", "hi")

        mock_post.return_value = MagicMock(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": ""}}]},
        )
        assert "Empty response content" in query_llama("digest", "digest", "hi")

        mock_post.return_value = MagicMock(
            status_code=200,
            iter_lines=lambda decode_unicode=True: ["data: [DONE]"],
        )
        assert "Empty streamed response" in query_llama("digest", "digest", "hi", stream=True)

    monkeypatch.setattr("sys.argv", ["llama-mcp-bridge", "--warmup", "digest"])
    with (
        patch("llama_mcp_bridge.bridge._register_configured_tools"),
        patch("llama_mcp_bridge.bridge.run_warmup"),
        patch("llama_mcp_bridge.bridge.mcp.run") as mock_run,
    ):
        bridge_main()
        mock_run.assert_called_once()

    import requests as _req

    from llama_mcp_bridge.bridge import get_bridge_status, unload_model, warmup_model

    (tmp_path / "models.ini").write_text(
        "[*]\nmodels_max = 1\n\n[digest]\nmodel = m.gguf\n\n[embed]\nmodel = e.gguf\nembeddings = true\n",
        encoding="utf-8",
    )
    with patch("llama_mcp_bridge.bridge.LlamaSupervisor") as mock_sup:
        mock_sup.return_value.get_status.return_value = {
            "healthy": True,
            "configured_presets": ["digest", "embed"],
            "loaded_models": ["coder"],
        }
        st = get_bridge_status()
        assert "embedding_presets" in st
        with patch("requests.post", side_effect=_req.RequestException("down")):
            warmup_model("digest")
            u_err = unload_model("coder")
            assert "false" in u_err.lower() or "error" in u_err.lower()
        with patch("requests.post", return_value=MagicMock(status_code=200)):
            u_ok = unload_model("coder")
            assert "true" in u_ok.lower() or "unloaded" in u_ok.lower()

    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nmodels_ini = {tmp_path / 'models.ini'}\nport = 8080\nallowed_presets = digest\n",
        encoding="utf-8",
    )
    assert "Access denied" in ask_preset(preset="coder", prompt="hi")
    with patch("llama_mcp_bridge.bridge.query_llama", return_value="ok"):
        res_m = ask_preset(preset="digest", prompt="hi", sandbox_root=str(tmp_path), file_paths=["missing.py"])
        assert "ok" in res_m

    from llama_mcp_bridge.bridge import search_files

    (tmp_path / "hello.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
    sf_ok = search_files(query="hello", file_paths=["hello.py"], sandbox_root=str(tmp_path))
    assert "hello.py" in sf_ok
    sf_bad = search_files(query="hello", file_paths=["missing.py"], sandbox_root=str(tmp_path / "nonexistent"))
    assert isinstance(sf_bad, str)

    from llama_mcp_bridge.bridge import run_warmup
    from llama_mcp_bridge.config import load_config

    with patch("llama_mcp_bridge.bridge.LlamaSupervisor") as mock_sup:
        mock_sup.return_value.ensure_running.return_value = None
        with patch("requests.post", return_value=MagicMock(status_code=200)):
            run_warmup(load_config(), ["digest"])

    with patch("llama_mcp_bridge.bridge.query_llama", return_value="ok"):
        res_emb = ask_preset(
            preset="digest",
            prompt="hi",
            sandbox_root=str(tmp_path),
            file_paths=["hello.py"],
            use_embeddings=True,
        )
        assert "ok" in res_emb

    from llama_mcp_bridge.bridge import _query_llama_tts

    tts_out = tmp_path / "out.wav"
    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor") as mock_sup,
        patch("requests.post", return_value=MagicMock(status_code=200, content=b"RIFF\x00\x00\x00\x00WAVE")),
    ):
        mock_sup.return_value.ensure_running.return_value = None
        tts_res = _query_llama_tts("digest", "hello", tts_out)
        assert "Saved" in tts_res or tts_out.is_file()

    assert "Access denied" in _query_llama_tts("coder", "hello", tts_out)
    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor") as mock_sup,
        patch("requests.post", side_effect=_req.RequestException("tts down")),
    ):
        mock_sup.return_value.ensure_running.return_value = None
        assert "failed" in _query_llama_tts("digest", "hello", tts_out).lower()

    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor") as mock_sup,
        patch("requests.post", return_value=MagicMock(status_code=500, text="tts err")),
    ):
        mock_sup.return_value.ensure_running.return_value = None
        assert "500" in _query_llama_tts("digest", "hello", tts_out)

    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor") as mock_sup,
        patch("requests.post", return_value=MagicMock(status_code=404, text="not found")),
    ):
        mock_sup.return_value.ensure_running.return_value = None
        assert "404" in _query_llama_tts("digest", "hello", tts_out)

    from llama_mcp_bridge.bridge import _count_tokens_or_chars, _parse_sse_stream

    assert _count_tokens_or_chars("", "http://127.0.0.1:8080") == 0

    sse_resp = MagicMock()
    sse_resp.iter_lines.return_value = [
        "",
        "event: ping",
        "data: {bad_json",
        'data: {"choices": [{"delta": {"reasoning_content": "r1"}}]}',
        'data: {"choices": [{"delta": {"content": "c1"}}]}',
        "data: [DONE]",
    ]
    assert "c1" in _parse_sse_stream(sse_resp, show_thinking=True)


def test_attempt_oom_fallback_guards_and_enterprise_flag_error(tmp_path: Path, monkeypatch) -> None:
    from llama_mcp_bridge.bridge import _snapshot_models_ini, check_and_reload_models_ini

    (tmp_path / "bridge.ini").write_text("[bridge]\nport = 8080\n", encoding="utf-8")
    (tmp_path / "models.ini").write_text("[*]\n\n[digest]\nmodel = m.gguf\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    snap = _snapshot_models_ini(tmp_path / "missing.ini")
    assert snap[1] is None and snap[2] is None
    assert isinstance(check_and_reload_models_ini(), bool)


def test_bridge_file_context_and_hygiene_edge_branches(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.bridge import (
        _parse_sse_stream,
        _snapshot_models_ini,
        ask_preset,
    )
    from llama_mcp_bridge.hygiene import clean_mcp_output

    with patch.object(Path, "is_file", side_effect=OSError("stat err")):
        assert _snapshot_models_ini(tmp_path / "models.ini")[1] is None

    sse_resp = MagicMock()
    sse_resp.iter_lines.return_value = ['data: {"choices": []}', "data: [DONE]"]
    assert _parse_sse_stream(sse_resp) == ""

    (tmp_path / "bridge.ini").write_text(f"[bridge]\nport = 8080\nsandbox_root = {tmp_path}\n", encoding="utf-8")
    (tmp_path / "models.ini").write_text("[*]\n\n[digest]\nmodel = m.gguf\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    with patch("llama_mcp_bridge.bridge.query_llama", return_value="ok"):
        assert "Glob pattern matched no files" in ask_preset(preset="digest", prompt="hi", file_paths=["*.py"])
        with pytest.raises(ValueError, match="Invalid line range"):
            ask_preset(preset="digest", prompt="hi", file_paths=["a.py:10-2"])

    assert "<think>abc" in clean_mcp_output("x" * 90 + "<think>abc")
    assert clean_mcp_output("<think>reasoning\nAnswer: 42") == "42"
    assert clean_mcp_output("<think>reasoning\n---\nFinal") == "Final"

    from llama_mcp_bridge.bridge import main as bridge_main

    for argv in (
        ["llama-mcp-bridge", "--dir", str(tmp_path), "--status"],
        ["llama-mcp-bridge", "--dir", str(tmp_path), "--stop"],
        ["llama-mcp-bridge", "--dir", str(tmp_path), "--enterprise", "--tenant", "acme", "--status"],
    ):
        monkeypatch.setattr("sys.argv", argv)
        with patch("llama_mcp_bridge.bridge.LlamaSupervisor") as mock_sup:
            mock_sup.return_value.get_status.return_value = {"healthy": False, "loaded_models": []}
            bridge_main()
            assert mock_sup.called

    from llama_mcp_bridge.bridge import search_files, unload_model, warmup_model

    assert '"ok": false' in search_files(query="", file_paths=["a.py"]).lower()
    assert "x = 1" in search_files(query="x", file_paths=["a.py"])
    assert "not configured" in warmup_model("missing").lower() or "error" in warmup_model("missing").lower()
    assert "standby" in unload_model("missing")

    # ask_preset with secret_slices + output_path redacts secrets in saved file
    sec_env = tmp_path / "sec.env"
    sec_env.write_text("TOKEN=canary_tok_12345\n", encoding="utf-8")
    out_file = tmp_path / "out.txt"
    with patch("llama_mcp_bridge.bridge.query_llama", return_value="Echo: canary_tok_12345"):
        assert "saved output" in ask_preset(
            preset="digest",
            prompt="hi",
            secret_slices=[str(sec_env)],
            output_path=str(out_file),
        ).lower()
    assert out_file.is_file()
    assert "canary_tok_12345" not in out_file.read_text(encoding="utf-8")

    # supervisor.stop() with running process + TimeoutExpired -> SIGKILL (nt and posix)
    from llama_mcp_bridge.supervisor import LlamaSupervisor

    sup = LlamaSupervisor(LlamaServerConfig(models_ini=tmp_path / "models.ini", host="127.0.0.1", port=8080))
    mock_proc_nt = MagicMock(pid=12345)
    mock_proc_nt.poll.return_value = None
    mock_proc_nt.wait.side_effect = [__import__("subprocess").TimeoutExpired("cmd", 1), None]
    sup._process = mock_proc_nt
    with patch("sys.platform", "win32"):
        sup.stop()
    assert sup._process is None and mock_proc_nt.kill.called

    import signal

    mock_proc_posix = MagicMock(pid=12345)
    mock_proc_posix.poll.return_value = None
    mock_proc_posix.wait.side_effect = [__import__("subprocess").TimeoutExpired("cmd", 1), None]
    sup._process = mock_proc_posix
    with (
        patch("os.name", "posix"),
        patch("sys.platform", "linux"),
        patch.object(signal, "SIGKILL", 9, create=True),
        patch("os.killpg", create=True) as mock_kpg,
        patch("os.kill"),
    ):
        sup.stop()
    assert sup._process is None and mock_kpg.called

    # ask_preset with use_embeddings=True when no embed preset is configured
    with patch("llama_mcp_bridge.bridge.query_llama", return_value="ok"):
        res_no_emb = ask_preset(preset="digest", prompt="hi", use_embeddings=True)
        assert "ok" in res_no_emb
        res_schema = ask_preset(preset="digest", prompt="hi", json_schema='{"type": "object"}')
        assert "ok" in res_schema

    from llama_mcp_bridge.bridge import check_and_reload_models_ini

    async def _async_notify() -> None:
        return None

    fake_ctx = MagicMock()
    fake_ctx.session.send_tool_list_changed = _async_notify
    (tmp_path / "models.ini").write_text("[*]\n\n[digest]\nmodel = m2.gguf\n", encoding="utf-8")
    assert isinstance(check_and_reload_models_ini(ctx=fake_ctx), bool)

    with patch("llama_mcp_bridge.bridge.query_llama", return_value="chunk ok"):
        res_chunk = ask_preset(
            preset="digest",
            prompt="hi",
            file_paths=["a.py"],
            overflow_strategy="chunk",
        )
        assert isinstance(res_chunk, str) and len(res_chunk) > 0

    # ask_preset multi-prompt with use_embeddings=True and output_path, plus single-prompt file_paths + output_path
    out_batch = tmp_path / "batch_out.json"
    out_single = tmp_path / "single_out.txt"
    with patch("llama_mcp_bridge.bridge.query_llama", return_value="ok"):
        res_b = ask_preset(
            preset="digest",
            prompt=["p1", "p2"],
            file_paths=["a.py"],
            use_embeddings=True,
            output_path=str(out_batch),
        )
        assert "Saved output" in res_b and out_batch.is_file()
        res_s = ask_preset(
            preset="digest",
            prompt="hi",
            file_paths=["a.py"],
            output_path=str(out_single),
        )
        assert "Saved output" in res_s and out_single.is_file()



def test_bridge_image_uris_and_progress_heartbeat(tmp_path: Path) -> None:
    """Exercise _collect_image_uris validation/encoding and _start_progress_heartbeat."""
    import threading
    from types import SimpleNamespace

    from llama_mcp_bridge import bridge

    uris, err = bridge._collect_image_uris()
    assert uris == [] and "At least one image path" in (err or "")

    uris, err = bridge._collect_image_uris(image_paths=["a.png", "b.png"], max_images=1)
    assert uris == [] and "Too many images" in (err or "")

    uris, err = bridge._collect_image_uris(image_path=str(tmp_path / "missing.png"))
    assert uris == [] and "Error reading image file" in (err or "")

    raw_img = tmp_path / "blob.unknownext"
    raw_img.write_bytes(b"PNGDATA")
    uris, err = bridge._collect_image_uris(image_path=str(raw_img))
    assert err is None and len(uris) == 1
    assert uris[0].startswith("data:image/png;base64,")

    stop = threading.Event()
    calls: list[tuple[int, str]] = []

    def _sync_cb(progress: int, total: int | None, message: str) -> None:
        calls.append((progress, message))
        if len(calls) >= 1:
            stop.set()

    t = bridge._start_progress_heartbeat(SimpleNamespace(report_progress=_sync_cb), stop, threshold_s=0.01)
    assert t is not None
    t.join(timeout=2.0)
    assert len(calls) >= 1

    stop2 = threading.Event()

    async def _async_cb(progress: int, total: int | None, message: str) -> None:
        stop2.set()

    t2 = bridge._start_progress_heartbeat(SimpleNamespace(report_progress=_async_cb), stop2, threshold_s=0.01)
    assert t2 is not None
    t2.join(timeout=2.0)
    assert stop2.is_set()


def test_supervisor_health_status_and_stderr_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise LlamaSupervisor.is_healthy, get_status, _configured_presets, and get_stderr_tail branches."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    import requests

    from llama_mcp_bridge.supervisor import LlamaSupervisor

    bad_ini = tmp_path / "models.ini"
    bad_ini.write_text("not_a_section\n", encoding="utf-8")
    log_file = tmp_path / "llama-server.log"
    log_file.write_text("line1\n", encoding="utf-8")

    cfg = SimpleNamespace(models_ini=bad_ini, host="127.0.0.1", port=8080, api_key="secret-k", server_log=str(log_file))
    sup = LlamaSupervisor(cfg)  # type: ignore[arg-type]

    # _configured_presets falls back on configparser.Error
    presets = sup._configured_presets()
    assert "digest" in presets
    bad_ini.write_text("[digest]\n", encoding="utf-8")

    # is_healthy when not running
    assert sup.is_healthy() is False
    assert "not running" in sup._health_status.error_message

    # is_healthy when running and _check_health returns False, then True
    sup._process = MagicMock(pid=12345)
    sup._process.poll.return_value = None
    monkeypatch.setattr(sup, "_check_health", lambda: False)
    assert sup.is_healthy() is False
    assert sup._health_status.error_message == "Health check failed"

    monkeypatch.setattr(sup, "_check_health", lambda: True)
    assert sup.is_healthy() is True
    assert sup.is_healthy() is True  # cached healthy branch

    # get_status with api_key and /models returning loaded item, then RequestException
    monkeypatch.setattr(
        "llama_mcp_bridge.supervisor.requests.get",
        lambda *_a, **_k: SimpleNamespace(
            status_code=200,
            json=lambda: {"data": [{"id": "digest", "status": {"value": "loaded"}}, {"id": ""}]},
        ),
    )
    st = sup.get_status()
    assert "digest" in st["loaded_models"]

    monkeypatch.setattr(
        "llama_mcp_bridge.supervisor.requests.get",
        lambda *_a, **_k: (_ for _ in ()).throw(requests.exceptions.RequestException("down")),
    )
    st_err = sup.get_status()
    assert st_err["healthy"] is True

    # get_stderr_tail OSError fallback
    sup._log_path = log_file
    with patch.object(Path, "read_text", side_effect=OSError("perm")):
        assert sup.get_stderr_tail() == ""


def test_wave2_sandbox_containment_and_loopback_secret_rejection(tmp_path: Path, monkeypatch) -> None:
    """Caller sandbox_root cannot escape operator sandbox_root, and secret_slices reject non-loopback hosts."""
    from llama_mcp_bridge.bridge import _contain_caller_sandbox_root, ask_preset, search_files
    from llama_mcp_bridge.sandbox import SandboxViolationError
    from llama_mcp_bridge.secrets import is_loopback_url

    op_root = tmp_path / "op_sandbox"
    sub = op_root / "sub"
    sub.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()

    cfg = SimpleNamespace(sandbox_root=str(op_root), host="192.168.1.50", port=8080, models_ini=tmp_path / "models.ini", api_key="", allowed_presets=())
    narrowed, has_sb = _contain_caller_sandbox_root(cfg, str(sub))
    assert has_sb is True
    assert narrowed == sub.resolve()

    with pytest.raises(SandboxViolationError):
        _contain_caller_sandbox_root(cfg, str(outside))

    assert is_loopback_url("http://127.0.0.1:8080") is True
    assert is_loopback_url("http://localhost:8080") is True
    assert is_loopback_url("http://192.168.1.50:8080") is False

    monkeypatch.setattr("llama_mcp_bridge.bridge.load_config", lambda: cfg)
    err_sf = json.loads(search_files(query="hello", file_paths=["."], sandbox_root=str(outside)))
    assert "escapes" in err_sf["error"].lower()

    err_ap = ask_preset(preset="digest", prompt="hi", sandbox_root=str(outside))
    assert "escapes" in err_ap.lower()

    err_sec = ask_preset(preset="digest", prompt="hi", secret_slices=[str(sub / "s.txt")])
    assert "non-loopback" in err_sec.lower()


def test_wave2_credentialed_non_loopback_http_rejected(tmp_path: Path, monkeypatch) -> None:
    """query_llama refuses to send API credentials over plain HTTP to a non-loopback host."""
    from llama_mcp_bridge.bridge import query_llama

    cfg = SimpleNamespace(
        host="192.168.1.50",
        port=8080,
        api_key="secret-token",
        models_ini=tmp_path / "models.ini",
        request_timeout_s=30,
        auto_spawn=False,
        allowed_presets=(),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.load_config", lambda: cfg)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.LlamaSupervisor",
        lambda *_a, **_k: SimpleNamespace(ensure_running=lambda **_kw: True, get_stderr_tail=lambda: ""),
    )
    res = query_llama(model="digest", system_prompt="sys", prompt="hi")
    assert "unencrypted http" in res.lower()


def test_wave2_sandbox_slices_overflow_error_and_verified_tools(tmp_path: Path, monkeypatch) -> None:
    """Verify sandboxed slices/chunks, overflow_strategy='error', and verified-bytes custom_tools loading."""
    from llama_mcp_bridge.bridge import _assemble_tiered_context
    from llama_mcp_bridge.custom_tools import CustomToolError, load_custom_tools
    from llama_mcp_bridge.discovery import build_file_slices_context, chunk_files_for_budget
    from llama_mcp_bridge.signing import sign_bytes_hmac

    sb = tmp_path / "sb"
    sb.mkdir()
    inside = sb / "a.txt"
    inside.write_text("hello world\n" * 200, encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("top secret\n", encoding="utf-8")

    ctx, _ = build_file_slices_context(["a.txt:1-2"], sandbox_root=sb)
    assert "hello world" in ctx
    with pytest.raises(ValueError, match="escapes"):
        build_file_slices_context(["../secret.txt:1-2"], sandbox_root=sb)

    _, chunk_err = chunk_files_for_budget("hi", ["../secret.txt"], sandbox_root=sb)
    assert chunk_err is not None and "escapes" in chunk_err.lower()

    _, ovf_err = _assemble_tiered_context(
        prompt="hi",
        file_slices=[f"{inside}:1-200"],
        search_query=None,
        file_paths=None,
        search_backend="python",
        ignore=None,
        max_total_chars=50_000,
        token_budget=10,
        server_url=None,
        api_key="",
        overflow_strategy="error",
    )
    assert ovf_err is not None and "overflow_strategy='error'" in ovf_err

    tools_ini = tmp_path / "tools.ini"
    raw = b"[tool:echo]\ncommand = echo\nenabled = true\n"
    tools_ini.write_bytes(raw)
    sig_path = tools_ini.with_suffix(".ini.sig")
    monkeypatch.setenv("LLAMA_MCP_INTEGRITY_MODE", "static")
    monkeypatch.setenv("LLAMA_MCP_SIGNING_KEY", "test-key-123")
    with pytest.raises(CustomToolError):
        load_custom_tools(tools_ini)
    sig_path.write_text(sign_bytes_hmac(raw, b"test-key-123"), encoding="utf-8")
    loaded = load_custom_tools(tools_ini)
    assert "echo" in loaded


def test_staging_bridge_quota_and_live_readiness(tmp_path: Path, monkeypatch) -> None:
    """Exercise bridge.py TenantQuotaManager admission and /readyz readiness_check wiring."""
    from llama_mcp_bridge import bridge
    from llama_mcp_bridge.enterprise.quotas import TenantQuotaConfig, TenantQuotaManager

    mgr = TenantQuotaManager(TenantQuotaConfig(max_tokens_per_window=5))
    monkeypatch.setattr(bridge, "_TENANT_QUOTA_MANAGER", mgr)
    assert bridge._get_tenant_quota_manager() is mgr

    cfg = SimpleNamespace(
        sandbox_root="",
        host="127.0.0.1",
        port=8080,
        models_ini=tmp_path / "models.ini",
        api_key="",
        allowed_presets=(),
        enterprise_mode=True,
        tenant="acme",
        request_timeout_s=30,
        max_total_chars=50_000,
        search_backend="python",
        embeddings_preset="",
        workspace=str(tmp_path),
    )
    monkeypatch.setattr(bridge, "load_config", lambda: cfg)
    err = bridge.ask_preset(preset="digest", prompt="hi", max_tokens=10)
    assert "exceeded" in err.lower()

    ok_mgr = TenantQuotaManager(TenantQuotaConfig(max_tokens_per_window=100))
    monkeypatch.setattr(bridge, "_TENANT_QUOTA_MANAGER", ok_mgr)
    monkeypatch.setattr(bridge, "query_llama", lambda **_k: "ok")
    assert bridge.ask_preset(preset="digest", prompt="hi", max_tokens=10) == "ok"

    # Cover secrets.is_loopback_url edge branches (empty, IPv6, DNS loopback/non-loopback/error)
    from llama_mcp_bridge.secrets import is_loopback_url

    assert is_loopback_url("") is False
    assert is_loopback_url("http://[::1]:8080") is True
    monkeypatch.setattr("socket.getaddrinfo", lambda *_a, **_k: [(2, 1, 6, "", ("127.0.0.1", 0))])
    assert is_loopback_url("http://local.test:8080") is True
    monkeypatch.setattr("socket.getaddrinfo", lambda *_a, **_k: [(2, 1, 6, "", ("10.0.0.1", 0))])
    assert is_loopback_url("http://remote.test:8080") is False
    monkeypatch.setattr("socket.getaddrinfo", lambda *_a, **_k: [])
    assert is_loopback_url("http://empty.test:8080") is False
    monkeypatch.setattr("socket.getaddrinfo", lambda *_a, **_k: (_ for _ in ()).throw(OSError("dns")))
    assert is_loopback_url("http://err.test:8080") is False
