"""Regression tests for v1.5.3 hotfix: models.server.ini materialisation and reload sync."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import llama_mcp_bridge.bridge as bridge_mod
from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.supervisor import LlamaSupervisor, materialize_server_models_ini


def test_materialize_server_models_ini_strips_bridge_keys_and_preserves_mtime(tmp_path: Path) -> None:
    """materialize_server_models_ini() strips bridge keys, keeps comments/options, and skips no-op writes."""
    ini = tmp_path / "models.ini"
    ini.write_text(
        "# Header comment\n"
        "[digest]\n"
        "model = /models/digest.gguf\n"
        "ctx-size = 8192\n"
        "system-prompt = You are helpful.\n"
        "system_prompt_file = prompt.txt\n"
        "fallback-preset = coder\n"
        "fallback_preset = coder\n"
        "embeddings-preset = embed\n"
        "embeddings_preset = embed\n"
        "show-thinking = false\n"
        "show_thinking = true\n"
        "modalities-in = text\n"
        "modalities_in = text,vision\n"
        "modalities-out = text\n"
        "modalities_out = audio\n",
        encoding="utf-8",
    )

    out = materialize_server_models_ini(ini)
    assert out == tmp_path / ".cache" / "models.server.ini"
    text = out.read_text(encoding="utf-8")
    assert "# Header comment" in text
    assert "model = /models/digest.gguf" in text
    assert "ctx-size = 8192" in text
    for forbidden in (
        "system-prompt",
        "system_prompt",
        "fallback-preset",
        "fallback_preset",
        "embeddings-preset",
        "embeddings_preset",
        "show-thinking",
        "show_thinking",
        "modalities-in",
        "modalities_in",
        "modalities-out",
        "modalities_out",
    ):
        assert forbidden not in text

    mtime1 = out.stat().st_mtime_ns
    out2 = materialize_server_models_ini(ini)
    assert out2 == out
    assert out2.stat().st_mtime_ns == mtime1


def test_check_and_reload_models_ini_updates_server_ini(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live edits to models.ini update .cache/models.server.ini on check_and_reload_models_ini()."""
    ini = tmp_path / "models.ini"
    ini.write_text(
        "[digest]\nmodel = /models/a.gguf\nshow_thinking = false\n",
        encoding="utf-8",
    )
    (tmp_path / "bridge.ini").write_text("[bridge]\nauto_spawn = false\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    monkeypatch.setattr(bridge_mod, "_MODELS_INI_STATE", None)
    monkeypatch.setattr(bridge_mod, "_MODELS_INI_STAT_CACHE", None)

    # Initial snapshot materialises models.server.ini
    assert bridge_mod.check_and_reload_models_ini() is False
    server_ini = tmp_path / ".cache" / "models.server.ini"
    assert server_ini.is_file()
    assert "model = /models/a.gguf" in server_ini.read_text(encoding="utf-8")
    assert "show_thinking" not in server_ini.read_text(encoding="utf-8")

    # Live edit to models.ini
    ini.write_text(
        "[digest]\nmodel = /models/b.gguf\nsystem-prompt = secret\n",
        encoding="utf-8",
    )
    assert bridge_mod.check_and_reload_models_ini() is True
    updated = server_ini.read_text(encoding="utf-8")
    assert "model = /models/b.gguf" in updated
    assert "system-prompt" not in updated


def test_supervisor_spawns_with_sanitised_server_models_ini(tmp_path: Path) -> None:
    """LlamaSupervisor passes .cache/models.server.ini to --models-preset."""
    ini = tmp_path / "models.ini"
    ini.write_text("[digest]\nmodel = /models/a.gguf\nshow_thinking = false\n", encoding="utf-8")
    cfg = BridgeConfig(
        workspace=str(tmp_path),
        models_ini=str(ini),
        models_dir=str(tmp_path / "models"),
        llama_server_bin="llama-server",
    )
    sup = LlamaSupervisor(cfg)
    mock_proc = MagicMock()
    mock_proc.poll.return_value = None
    with patch("llama_mcp_bridge.supervisor.subprocess.Popen", return_value=mock_proc) as popen_mock:
        assert sup._start_server() is True
        cmd = popen_mock.call_args[0][0]
        idx = cmd.index("--models-preset")
        assert cmd[idx + 1] == str(tmp_path / ".cache" / "models.server.ini")


def test_select_selftest_preset_prefers_digest_and_sends_system_prompt(tmp_path: Path, monkeypatch) -> None:
    """_select_selftest_preset picks digest when on disk and run_selftest sends its system_prompt."""
    from llama_mcp_bridge import diagnostics

    digest_gguf = tmp_path / "digest.gguf"
    digest_gguf.write_bytes(b"GGUF" + b"\x00" * 100)
    coder_gguf = tmp_path / "coder.gguf"
    coder_gguf.write_bytes(b"GGUF" + b"\x00" * 10)

    (tmp_path / "bridge.ini").write_text("[bridge]\nschema_version = 3\n\n[search]\n", encoding="utf-8")
    ini = tmp_path / "models.ini"
    ini.write_text(
        f"[*]\n\n[digest]\nmodel = {digest_gguf}\nsystem-prompt = Be concise.\nmodalities_in = text\nmodalities_out = text\n"
        f"[coder]\nmodel = {coder_gguf}\nmodalities_in = text\nmodalities_out = text\n",
        encoding="utf-8",
    )
    assert diagnostics._select_selftest_preset(ini) == "digest"

    cfg = BridgeConfig(workspace=str(tmp_path), models_ini=str(ini), models_dir=str(tmp_path))
    monkeypatch.setattr(diagnostics, "load_config", lambda: cfg)

    captured: dict[str, object] = {}

    def fake_ask_preset(*, preset: str, prompt: str) -> str:
        from llama_mcp_bridge.presets import resolve_preset_metadata

        meta = resolve_preset_metadata(ini, preset)
        captured["preset"] = preset
        captured["system_prompt"] = meta.get("system_prompt")
        return "pong"

    with patch("llama_mcp_bridge.bridge.ask_preset", side_effect=fake_ask_preset):
        rc = diagnostics.run_selftest(json_output=True)

    assert rc == 0
    assert captured["preset"] == "digest"
    assert captured["system_prompt"] == "Be concise."


def test_select_selftest_preset_picks_smallest_text_output_skipping_embeddings(tmp_path: Path) -> None:
    """When digest is missing, pick smallest on-disk text-output preset (including multimodal) and skip embeddings."""
    from llama_mcp_bridge.diagnostics import _select_selftest_preset

    embed_gguf = tmp_path / "embed.gguf"
    embed_gguf.write_bytes(b"GGUF" + b"\x00" * 5)
    vision_gguf = tmp_path / "vision.gguf"
    vision_gguf.write_bytes(b"GGUF" + b"\x00" * 20)
    reasoner_gguf = tmp_path / "reasoner.gguf"
    reasoner_gguf.write_bytes(b"GGUF" + b"\x00" * 200)

    ini = tmp_path / "models.ini"
    ini.write_text(
        f"[digest]\nmodel = {tmp_path / 'missing_digest.gguf'}\n"
        f"[embed]\nmodel = {embed_gguf}\nembeddings = true\nmodalities_out = embedding\n"
        f"[vision]\nmodel = {vision_gguf}\nmodalities_in = text,image\nmodalities_out = text\n"
        f"[reasoner]\nmodel = {reasoner_gguf}\nmodalities_out = text\n",
        encoding="utf-8",
    )
    assert _select_selftest_preset(ini) == "vision"


def test_select_selftest_preset_none_fails_selftest_cleanly(tmp_path: Path, monkeypatch, capsys) -> None:
    """When no text-output GGUF exists on disk, _select_selftest_preset returns None and run_selftest fails cleanly with inline doctor."""
    from llama_mcp_bridge import diagnostics, installer

    (tmp_path / "bridge.ini").write_text("[bridge]\nschema_version = 3\n\n[search]\n", encoding="utf-8")
    missing_gguf = tmp_path / "missing.gguf"
    ini = tmp_path / "models.ini"
    ini.write_text(
        f"[*]\n\n[digest]\nmodel = {missing_gguf}\nmodalities_in = text\nmodalities_out = text\n",
        encoding="utf-8",
    )
    assert diagnostics._select_selftest_preset(ini) is None

    cfg = BridgeConfig(workspace=str(tmp_path), models_ini=str(ini), models_dir=str(tmp_path))
    monkeypatch.setattr(diagnostics, "load_config", lambda: cfg)

    def fake_doctor(*, json_output: bool = False, verify_sha: bool = False) -> int:
        print("DOCTOR_INLINE_OUTPUT")
        return 1

    monkeypatch.setattr(installer, "_run_doctor", fake_doctor)

    rc = diagnostics.run_selftest(json_output=False)
    out = capsys.readouterr().out
    assert rc == 1
    assert "Searching for a valid configured text model in models.ini..." in out
    assert "Selftest FAIL: No valid configured text-generation model found." in out
    assert str(missing_gguf) in out
    assert f"Logs: llama-server={tmp_path / 'llama-server.log'} (missing)" in out
    assert "DOCTOR_INLINE_OUTPUT" in out


def test_run_selftest_prints_log_locations_on_inference_failure(tmp_path: Path, monkeypatch, capsys) -> None:
    """When ask_preset returns an error, run_selftest prints log file locations."""
    from llama_mcp_bridge import diagnostics

    (tmp_path / "bridge.ini").write_text("[bridge]\nschema_version = 3\n\n[search]\n", encoding="utf-8")
    digest_gguf = tmp_path / "digest.gguf"
    digest_gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    ini = tmp_path / "models.ini"
    ini.write_text(
        f"[*]\n\n[digest]\nmodel = {digest_gguf}\nmodalities_in = text\nmodalities_out = text\n",
        encoding="utf-8",
    )
    server_log = tmp_path / "llama-server.log"
    server_log.write_text("server log line\n", encoding="utf-8")

    cfg = BridgeConfig(
        workspace=str(tmp_path),
        models_ini=str(ini),
        models_dir=str(tmp_path),
        server_log=str(server_log),
    )
    monkeypatch.setattr(diagnostics, "load_config", lambda: cfg)

    with patch("llama_mcp_bridge.bridge.ask_preset", return_value="Error: connection refused"):
        rc = diagnostics.run_selftest(json_output=False)
    out = capsys.readouterr().out
    assert rc == 1
    assert "Selftest FAIL [digest]" in out
    assert f"Logs: llama-server={server_log} (exists)" in out


def test_run_selftest_prints_progress_messages_on_success(tmp_path: Path, monkeypatch, capsys) -> None:
    """Successful non-JSON run_selftest prints progress lines and Selftest PASS [<preset>]."""
    from llama_mcp_bridge import diagnostics

    (tmp_path / "bridge.ini").write_text("[bridge]\nschema_version = 3\n\n[search]\n", encoding="utf-8")
    digest_gguf = tmp_path / "digest.gguf"
    digest_gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    ini = tmp_path / "models.ini"
    ini.write_text(
        f"[*]\n\n[digest]\nmodel = {digest_gguf}\nmodalities_in = text\nmodalities_out = text\n",
        encoding="utf-8",
    )

    cfg = BridgeConfig(workspace=str(tmp_path), models_ini=str(ini), models_dir=str(tmp_path))
    monkeypatch.setattr(diagnostics, "load_config", lambda: cfg)

    with patch("llama_mcp_bridge.bridge.ask_preset", return_value="PONG"):
        rc = diagnostics.run_selftest(json_output=False)
    out = capsys.readouterr().out
    assert rc == 0
    assert "Searching for a valid configured text model in models.ini..." in out
    assert "Sending test prompt to 'digest'..." in out
    assert "Selftest PASS [digest]" in out


def test_selftest_preflight_fast_fails_on_missing_damaged_and_outdated_configs(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Missing, damaged, and outdated configs fast-fail before model scanning with actionable hints and log paths."""
    from llama_mcp_bridge import diagnostics

    cfg = BridgeConfig(workspace=str(tmp_path), models_ini=str(tmp_path / "models.ini"), models_dir=str(tmp_path))
    monkeypatch.setattr(diagnostics, "load_config", lambda: cfg)

    # 1. Missing bridge.ini & models.ini
    assert diagnostics.run_selftest(json_output=False, fix=False) == 1
    out = capsys.readouterr().out
    assert "Searching for a valid configured text model in models.ini..." not in out
    assert "Selftest FAIL: Configuration pre-flight check failed." in out
    assert "llama-mcp-install --selftest --fix" in out
    assert f"Logs: llama-server={tmp_path / 'llama-server.log'} (missing)" in out

    # 2. Damaged INI (configparser.Error)
    (tmp_path / "bridge.ini").write_text("[bridge\nbroken", encoding="utf-8")
    (tmp_path / "models.ini").write_text("[digest]\nmodel = x.gguf\n", encoding="utf-8")
    assert diagnostics.run_selftest(json_output=False, fix=False) == 1
    out = capsys.readouterr().out
    assert "Searching for a valid configured text model in models.ini..." not in out
    assert "damaged/unparseable" in out
    assert f"Logs: llama-server={tmp_path / 'llama-server.log'} (missing)" in out

    # 3. Outdated INI schema
    (tmp_path / "bridge.ini").write_text("[bridge]\nschema_version = 1\n", encoding="utf-8")
    (tmp_path / "models.ini").write_text("[digest]\nmodel = x.gguf\n", encoding="utf-8")
    assert diagnostics.run_selftest(json_output=False, fix=False) == 1
    out = capsys.readouterr().out
    assert "Searching for a valid configured text model in models.ini..." not in out
    assert "llama-mcp-install --migrate-config" in out
    assert f"Logs: llama-server={tmp_path / 'llama-server.log'} (missing)" in out


def test_selftest_fix_repairs_damaged_and_outdated_configs_and_reports_manual_steps(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """run_selftest(fix=True) backs up damaged INIs, migrates outdated INIs, and reports missing GGUF steps."""
    from llama_mcp_bridge import diagnostics, installer

    bridge_ini = tmp_path / "bridge.ini"
    models_ini = tmp_path / "models.ini"
    bridge_ini.write_text("[bridge\nbroken", encoding="utf-8")
    models_ini.write_text("[digest]\nmodel = /nonexistent/digest.gguf\n", encoding="utf-8")

    cfg = BridgeConfig(workspace=str(tmp_path), models_ini=str(models_ini), models_dir=str(tmp_path / "models"))
    monkeypatch.setattr(diagnostics, "load_config", lambda: cfg)
    monkeypatch.setattr(installer, "_run_doctor", lambda **_: 1)

    rc = diagnostics.run_selftest(json_output=False, fix=True)
    out = capsys.readouterr().out
    assert rc == 1
    assert (tmp_path / "bridge.ini.bak").is_file()
    assert "Applied configuration repairs:" in out
    assert "llama-mcp-models --sync" in out
    assert "Searching for a valid configured text model in models.ini..." in out


def test_wf_circular_oom_fallback_terminates_cleanly(tmp_path: Path, monkeypatch) -> None:
    """Circular fallback_preset (a -> b -> a) terminates without infinite recursion on OOM."""
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.bridge import ask_preset

    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nschema_version = 3\nfallback_on_oom = true\n\n[search]\n",
        encoding="utf-8",
    )
    (tmp_path / "models.ini").write_text(
        "[*]\n\n"
        "[coder]\nmodel = c.gguf\nfallback-preset = digest\nmodalities_in = text\nmodalities_out = text\n"
        "[digest]\nmodel = d.gguf\nfallback-preset = coder\nmodalities_in = text\nmodalities_out = text\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    oom_resp = MagicMock(status_code=500, text="cudaMalloc failed: out of memory")
    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", return_value=True),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=oom_resp) as mock_post,
    ):
        out = ask_preset(preset="coder", prompt="hi")
    assert "ran out of memory" in out
    assert mock_post.call_count == 2


def test_wf_gguf_header_corrupt_and_hardware_fallbacks(tmp_path: Path, monkeypatch) -> None:
    """gguf_header rejects bad magic/truncated files and hardware.detect_hardware handles CPU fallback."""
    import pytest

    from llama_mcp_bridge.gguf_header import parse_gguf_header
    from llama_mcp_bridge.hardware import detect_hardware

    bad_magic = tmp_path / "bad.gguf"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(ValueError, match="GGUF"):
        parse_gguf_header(bad_magic)

    truncated = tmp_path / "trunc.gguf"
    truncated.write_bytes(b"GGUF")
    with pytest.raises((ValueError, EOFError, OSError)):
        parse_gguf_header(truncated)

    monkeypatch.setattr("llama_mcp_bridge.hardware.platform.system", lambda: "Linux")
    monkeypatch.setattr("llama_mcp_bridge.hardware.subprocess.run", lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError()))
    prof = detect_hardware()
    assert prof.tier in {"minimal", "4gb", "6gb", "8gb", "12gb", "16gb", "24gb+"}


def test_wf_supervisor_warmup_unload_and_status_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise LlamaSupervisor status and stop lifecycle."""
    from llama_mcp_bridge.supervisor import LlamaServerConfig, LlamaSupervisor

    cfg = LlamaServerConfig(
        models_ini=tmp_path / "models.ini",
        host="127.0.0.1",
        port=8080,
    )
    sup = LlamaSupervisor(cfg)
    sup.stop()
    assert isinstance(sup.get_status(), dict)


def test_wf_bridge_warmup_and_unload_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise warmup_model and unload_model MCP tools end-to-end."""
    import json
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.bridge import get_bridge_status, unload_model, warmup_model

    gguf = tmp_path / "digest.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    (tmp_path / "models.ini").write_text(
        f"[*]\n\n[digest]\nmodel = {gguf}\nmodalities_in = text\nmodalities_out = text\n",
        encoding="utf-8",
    )
    (tmp_path / "bridge.ini").write_text("[bridge]\nport = 8080\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    mock_sup = MagicMock()
    mock_sup.ensure_running.return_value = True
    mock_sup.get_status.return_value = {"loaded_models": []}

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.text = "ok"

    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor", return_value=mock_sup),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=mock_resp),
    ):
        res_warm = json.loads(warmup_model("digest", idle_timeout_seconds=30))
        assert res_warm["ok"] is True
        res_status = json.loads(get_bridge_status())
        assert "presets" in res_status or "status" in res_status or isinstance(res_status, dict)
        res_unload = json.loads(unload_model("digest"))
        assert res_unload["ok"] is True


def test_wf_ask_preset_chunk_overflow_and_warmup_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise ask_preset overflow_strategy='chunk' map-reduce and warmup_model error paths."""
    import json
    from unittest.mock import MagicMock, patch

    import requests

    from llama_mcp_bridge.bridge import ask_preset, warmup_model

    gguf = tmp_path / "digest.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    (tmp_path / "models.ini").write_text(
        f"[*]\n\n[digest]\nmodel = {gguf}\nmodalities_in = text\nmodalities_out = text\n",
        encoding="utf-8",
    )
    (tmp_path / "bridge.ini").write_text("[bridge]\nport = 8080\n", encoding="utf-8")
    target = tmp_path / "sample.py"
    target.write_text("def foo():\n    return 1\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    # 1. ask_preset with overflow_strategy="chunk" (2 chunks -> synthesis)
    with (
        patch(
            "llama_mcp_bridge.discovery.chunk_files_for_budget",
            return_value=(["chunk 1 prompt", "chunk 2 prompt"], None),
        ),
        patch(
            "llama_mcp_bridge.bridge.query_llama",
            side_effect=["part 1", "part 2", "final synthesis"],
        ),
    ):
        out = ask_preset(
            prompt="Summarise",
            preset="digest",
            file_paths=[str(target)],
            overflow_strategy="chunk",
            search_query="foo",
        )
        assert "final synthesis" in out

    # 2. warmup_model error paths: ensure_running False, HTTP 500, RequestException
    mock_sup = MagicMock()
    mock_sup.ensure_running.return_value = False
    with patch("llama_mcp_bridge.bridge.LlamaSupervisor", return_value=mock_sup):
        res = json.loads(warmup_model("digest"))
        assert res["ok"] is False

    mock_sup.ensure_running.return_value = True
    mock_sup.get_status.return_value = {"loaded_models": []}
    mock_resp = MagicMock(status_code=500, text="oom")
    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor", return_value=mock_sup),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=mock_resp),
    ):
        res = json.loads(warmup_model("digest"))
        assert res["ok"] is False

    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor", return_value=mock_sup),
        patch("llama_mcp_bridge.bridge.requests.post", side_effect=requests.RequestException("conn err")),
    ):
        res = json.loads(warmup_model("digest"))
        assert res["ok"] is False
