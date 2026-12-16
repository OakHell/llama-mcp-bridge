"""Consolidated domain unit tests."""

from __future__ import annotations

# --- Merged from test_installer.py ---
import json
import platform
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from llama_mcp_bridge.installer import _run_doctor


def test_b24_doctor_warns_when_models_ini_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """B24: _run_doctor must emit WARN (not PASS) for GGUF files when models.ini is missing."""
    (tmp_path / "bridge.ini").write_text("[bridge]\nschema_version = 1\n", encoding="utf-8")
    (tmp_path / "models").mkdir()

    with patch.dict("os.environ", {"LLAMA_MCP_HOME": str(tmp_path)}):
        _run_doctor(json_output=True)

    report = json.loads(capsys.readouterr().out)
    checks = {c["check"]: c for c in report["checks"]}
    assert checks["GGUF files"]["status"] == "WARN"
    assert "Skipped" in checks["GGUF files"]["details"]

def test_t35_doctor_lists_raw_preset_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """T35: Verify _run_doctor() lists raw preset names without the deprecated ask_ prefix (B25)."""
    from unittest.mock import patch

    from llama_mcp_bridge.installer import _run_doctor
    from llama_mcp_bridge.supervisor import LlamaSupervisor

    ws = tmp_path / "ws"
    ws.mkdir()
    gguf = ws / "model.gguf"
    gguf.write_bytes(b"GGUF")
    (ws / "models.ini").write_text(f"[*]\nmodels-max = 1\n\n[digest]\nmodel = {gguf}\n\n[coder-fast]\nmodel = {gguf}\n", encoding="utf-8")
    (ws / "bridge.ini").write_text(f"[bridge]\nworkspace = {ws}\nmodels_ini = {ws / 'models.ini'}\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    with (
        patch("llama_mcp_bridge.installer._find_llama_server", return_value="/usr/bin/llama-server"),
        patch("llama_mcp_bridge.installer.subprocess.run", return_value=type("R", (), {"returncode": 0, "stdout": "version: 1\n", "stderr": ""})()),
        patch.object(LlamaSupervisor, "get_status", return_value={"healthy": False, "tier": "8gb", "residency": "moderate", "models": {}}),
    ):
        _run_doctor(json_output=True)
    payload = json.loads(capsys.readouterr().out)
    checks = {c["check"]: c for c in payload["checks"]}
    details = checks["Preset tools"]["details"]
    assert "digest" in details
    assert "coder-fast" in details
    assert "ask_digest" not in details
    assert "ask_coder_fast" not in details


# --- Merged from test_cross_platform.py ---
import plistlib
import zipfile
from unittest.mock import MagicMock

from llama_mcp_bridge.hardware import _probe_windows_wmi, detect_hardware
from llama_mcp_bridge.installer import (
    _extract_archive,
    _generate_service_file,
    _macos_release_asset,
)


def test_windows_wmi_gpu_probe():
    csv_out = '"Name","AdapterRAM"\n"AMD Radeon RX 7600","8589934592"\n'
    with patch("subprocess.run", return_value=MagicMock(returncode=0, stdout=csv_out)):
        res = _probe_windows_wmi()
    assert res == ("amd", "AMD Radeon RX 7600", 8.0)

def test_windows_zip_extraction(tmp_path: Path):
    archive = tmp_path / "llama.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("llama-server.exe", "binary")

    dest = tmp_path / "out"
    _extract_archive(archive, dest)
    assert (dest / "llama-server.exe").read_text() == "binary"

def test_macos_release_asset_mapping():
    assert _macos_release_asset("arm64") == "macos-arm64"
    assert _macos_release_asset("x86_64") == "macos-x64"

@pytest.mark.skipif(sys.platform != "darwin", reason="macOS-only launchd plist generation")
def test_macos_launchd_plist_valid_xml(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    _generate_service_file(dry_run=True)
    assert "[DRY-RUN] Would write" in capsys.readouterr().out
    _generate_service_file(dry_run=False)

    plist_path = tmp_path / "com.llama-server.plist"
    assert plist_path.exists()
    data = plistlib.loads(plist_path.read_bytes())
    assert data["Label"] == "com.llama-server"
    assert data["WorkingDirectory"] == str(tmp_path)
    assert "--models-preset" in data["ProgramArguments"]
    assert data["RunAtLoad"] is True


@pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine().lower() not in {"arm64", "aarch64"},
    reason="Apple Silicon macOS-only sysctl detection",
)
def test_macos_apple_silicon_sysctl():
    with patch("subprocess.run", return_value=MagicMock(returncode=0, stdout="34359738368\n")):
        profile = detect_hardware()
    assert profile.os_name == "darwin"
    assert profile.gpu_vendor == "apple"
    assert profile.vram_gb == 24.0
    assert profile.tier == "24gb+"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only supervisor Popen flags")
def test_supervisor_windows_popen_and_stop(tmp_path: Path):
    import subprocess

    from llama_mcp_bridge.config import BridgeConfig
    from llama_mcp_bridge.supervisor import LlamaSupervisor

    sup = LlamaSupervisor(BridgeConfig(workspace=str(tmp_path), llama_server_bin="llama-server"))
    mock_proc = MagicMock()
    mock_proc.poll.return_value = None

    with (
        patch("shutil.which", return_value="C:\\bin\\llama-server.exe"),
        patch("llama_mcp_bridge.supervisor.subprocess.Popen", return_value=mock_proc) as mock_popen,
        patch.object(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200, create=True),
        patch.object(subprocess, "DETACHED_PROCESS", 0x00000008, create=True),
    ):
        assert sup._start_server() is True
        cmd = mock_popen.call_args.args[0]
        assert cmd[0].endswith("llama-server.exe")
        kwargs = mock_popen.call_args.kwargs
        assert kwargs["creationflags"] == (0x00000200 | 0x00000008)
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert "start_new_session" not in kwargs
        assert (tmp_path / "llama-server.log").exists()

        assert sup.stop() is True
        mock_proc.terminate.assert_called_once()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only supervisor Popen flags")
def test_supervisor_posix_popen(tmp_path: Path):
    import subprocess

    from llama_mcp_bridge.config import BridgeConfig
    from llama_mcp_bridge.supervisor import LlamaSupervisor

    sup = LlamaSupervisor(BridgeConfig(workspace=str(tmp_path), llama_server_bin="llama-server"))
    mock_proc = MagicMock()
    mock_proc.poll.return_value = None

    with (
        patch("shutil.which", return_value="/usr/bin/llama-server"),
        patch("llama_mcp_bridge.supervisor.subprocess.Popen", return_value=mock_proc) as mock_popen,
    ):
        assert sup._start_server() is True
        cmd = mock_popen.call_args.args[0]
        assert cmd[0] == "llama-server"
        kwargs = mock_popen.call_args.kwargs
        assert kwargs.get("start_new_session") is True
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert (tmp_path / "llama-server.log").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only default config home")
def test_config_home_posix_default_never_mnt_ai(monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.config import get_config_home

    monkeypatch.delenv("LLAMA_MCP_HOME", raising=False)
    monkeypatch.delenv("HOMEDRIVE", raising=False)
    monkeypatch.delenv("HOMEPATH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    home = get_config_home()
    assert home == tmp_path / ".llama-mcp-bridge"
    assert "/mnt/ai" not in str(home)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only LOCALAPPDATA config home")
def test_config_home_windows_localappdata(monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.config import get_config_home

    monkeypatch.delenv("LLAMA_MCP_HOME", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))
    home = get_config_home()
    assert home == tmp_path / "LocalAppData" / "llama-mcp-bridge"


def test_load_config_custom_workspace_and_relative_paths(monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.config import load_config

    cfg_home = tmp_path / "cfg"
    cfg_home.mkdir()
    ws = tmp_path / "my_workspace"
    (cfg_home / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {ws}\nmodels_dir = custom_models\nllama_server_bin = bin/llama-server\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLAMA_MCP_HOME", str(cfg_home))

    cfg = load_config()

    assert cfg.workspace == str(ws)
    assert cfg.models_dir == str(ws / "custom_models")
    assert cfg.models_ini == str(ws / "models.ini")
    expected_bin = ws / "bin" / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    assert cfg.llama_server_bin == str(expected_bin)

def test_bridge_example_ini_parity(monkeypatch, tmp_path: Path):
    import shutil

    from llama_mcp_bridge.config import load_config

    example_ini = Path(__file__).resolve().parents[2] / "examples" / "bridge.example.ini"
    assert example_ini.exists()

    cfg_home = tmp_path / "cfg"
    cfg_home.mkdir()
    shutil.copy(example_ini, cfg_home / "bridge.ini")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(cfg_home))

    cfg = load_config()
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8080
    assert cfg.auto_spawn is True
    assert cfg.health_timeout_s == 30
    assert cfg.request_timeout_s == 90

@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only schtasks service generation")
def test_windows_service_bat_and_schtasks(monkeypatch, tmp_path: Path, capsys):
    from llama_mcp_bridge.installer import _generate_service_file

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    _generate_service_file(dry_run=True)
    assert "[DRY-RUN] Would write" in capsys.readouterr().out
    with patch("llama_mcp_bridge.installer.subprocess.run") as mock_run:
        _generate_service_file(dry_run=False)

    bat_path = tmp_path / "start-llama-server.bat"
    assert bat_path.exists()
    assert "--models-preset" in bat_path.read_text(encoding="utf-8")
    assert mock_run.call_count == 2
    assert mock_run.call_args_list[0].args[0][:2] == ["schtasks", "/Create"]
    assert mock_run.call_args_list[1].args[0][:2] == ["schtasks", "/Run"]


@pytest.mark.skipif(
    not (sys.platform.startswith("linux") or sys.platform.startswith("freebsd")),
    reason="Linux/FreeBSD-only crontab dedup test",
)
def test_non_systemd_linux_and_bsd_crontab_dedup(monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.installer import _generate_service_file

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    srv_bin = tmp_path / "bin" / "llama-server"
    srv_bin.parent.mkdir(parents=True)
    srv_bin.write_bytes(b"#!/bin/sh\n")
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nllama_server_bin = {srv_bin}\n", encoding="utf-8")
    existing_cron = "0 * * * * /usr/bin/backup\n@reboot old # llama-mcp-bridge\n"

    with (
        patch("llama_mcp_bridge.installer.shutil.which", return_value=None),
        patch("llama_mcp_bridge.installer.subprocess.run") as mock_run,
    ):
        mock_run.side_effect = [
            MagicMock(returncode=0, stdout=existing_cron),
            MagicMock(returncode=0),
        ]
        _generate_service_file(dry_run=False)

    written_cron = mock_run.call_args_list[1].kwargs["input"]
    assert written_cron.count("# llama-mcp-bridge") == 1
    assert "/usr/bin/backup" in written_cron

def test_hardware_prerequisite_warning_when_missing(capsys):
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _check_hardware_prerequisites

    profile = SystemProfile("linux", "x86_64", "nvidia", "RTX 3070", 8.0, "sm_86", "ubuntu", "8gb")
    with patch("llama_mcp_bridge.installer.shutil.which", return_value=None):
        missing = _check_hardware_prerequisites(profile, "prebuilt")
    out = capsys.readouterr().out
    assert "nvidia-smi" in out
    assert len(missing) >= 1

def test_auto_install_declined_skips_download(tmp_path: Path):
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _auto_install_llama_server

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "linux", "6gb")
    with (
        patch("llama_mcp_bridge.installer.sys.stdin.isatty", return_value=True),
        patch("builtins.input", return_value="n"),
        patch("llama_mcp_bridge.installer.urllib.request.urlopen") as mock_url,
    ):
        _auto_install_llama_server(profile, "prebuilt", tmp_path, dry_run=False, yes=False)
    mock_url.assert_not_called()
    assert not (tmp_path / "bridge.ini").exists()

def test_auto_install_prebuilt_yes_extracts_and_updates_ini(tmp_path: Path):
    import io
    import json

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _auto_install_llama_server

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("llama-server", "binary")
    zip_bytes = buf.getvalue()

    release_json = json.dumps(
        {"assets": [{"name": "llama-ubuntu-x64.zip", "browser_download_url": "https://example.com/llama.zip"}]}
    ).encode("utf-8")

    resp1 = MagicMock()
    resp1.__enter__.return_value = resp1
    resp1.read.return_value = release_json

    resp2 = MagicMock()
    resp2.__enter__.return_value = resp2
    resp2.read.return_value = zip_bytes

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "linux", "6gb")
    with patch("llama_mcp_bridge.installer.urllib.request.urlopen", side_effect=[resp1, resp2]):
        _auto_install_llama_server(profile, "prebuilt", tmp_path, dry_run=False, yes=True)

    assert (tmp_path / "bin" / "llama-server").exists()
    assert "llama_server_bin = bin/llama-server" in (tmp_path / "bridge.ini").read_text(encoding="utf-8")

def test_tui_wizard_generates_configs(monkeypatch, tmp_path: Path):
    import os

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _run_tui_wizard

    custom_ws = tmp_path / "custom_ws"
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "linux", "6gb")

    with (
        patch("llama_mcp_bridge.installer.detect_hardware", return_value=profile),
        patch("llama_mcp_bridge.installer._find_llama_server", return_value=None),
        patch("llama_mcp_bridge.models_cli.select_presets_interactive", return_value=["digest"]),
        patch(
            "llama_mcp_bridge.installer.Prompt.ask",
            side_effect=[str(custom_ws), str(custom_ws / "models"), "moderate", "skip"],
        ),
        patch("llama_mcp_bridge.installer.Confirm.ask", side_effect=[False, True, False, False, False, False]),
    ):
        _run_tui_wizard()

    assert os.environ["LLAMA_MCP_HOME"] == str(tmp_path)
    assert (custom_ws / "models.ini").exists()
    assert (custom_ws / "bridge.ini").exists()
    assert "models_ini =" in (custom_ws / "bridge.ini").read_text(encoding="utf-8")

def test_download_tier_models_skips_existing(tmp_path: Path):
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _download_tier_models
    from llama_mcp_bridge.presets import get_tier_model_specs

    for spec in get_tier_model_specs("6gb"):
        (tmp_path / spec["filename"]).write_bytes(b"gguf")

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "linux", "6gb")
    with patch("llama_mcp_bridge.installer.urllib.request.urlopen") as mock_url:
        _download_tier_models(profile, tmp_path, dry_run=False)
    mock_url.assert_not_called()

def test_download_tier_models_resumes_part_with_range(tmp_path: Path):
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _download_tier_models
    from llama_mcp_bridge.presets import get_tier_model_specs

    specs = get_tier_model_specs("8gb")
    first = specs[0]["filename"]
    for spec in specs[1:]:
        (tmp_path / spec["filename"]).write_bytes(b"done")
    (tmp_path / f"{first}.part").write_bytes(b"abc")

    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.status = 206
    resp.headers = {"Content-Length": "3"}
    resp.read.side_effect = [b"def", b""]

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "linux", "8gb")
    with (
        patch("llama_mcp_bridge.installer.probe_model_metadata", return_value=(True, 6, None)),
        patch("llama_mcp_bridge.installer.urllib.request.urlopen", return_value=resp) as mock_url,
    ):
        _download_tier_models(profile, tmp_path, dry_run=False)

    req_sent = mock_url.call_args.args[0]
    assert req_sent.headers["Range"] == "bytes=3-"
    assert (tmp_path / first).read_bytes() == b"abcdef"
    assert not (tmp_path / f"{first}.part").exists()

def test_download_tier_models_dry_run_no_network(tmp_path: Path):
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _download_tier_models

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "linux", "6gb")
    with patch("llama_mcp_bridge.installer.urllib.request.urlopen") as mock_url:
        _download_tier_models(profile, tmp_path, dry_run=True)
    mock_url.assert_not_called()

def test_tier_model_registry_matches_generated_models_ini():
    import configparser

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.presets import generate_models_ini, get_tier_model_specs

    for tier in ("6gb", "8gb", "12gb", "16gb", "24gb+"):
        profile = SystemProfile("linux", "x86_64", "nvidia", "GPU", 8.0, "sm_86", "ubuntu", tier)
        ini_str = generate_models_ini(profile, models_dir="/models")
        parser = configparser.ConfigParser()
        parser.read_string(ini_str)

        specs = get_tier_model_specs(tier)
        registry_files = {s["filename"]: s for s in specs}

        for section in parser.sections():
            for key in ("model", "mmproj"):
                if parser.has_option(section, key):
                    basename = Path(parser.get(section, key)).name
                    assert basename in registry_files, f"{basename} missing in {tier} registry"
                    assert registry_files[basename]["url"].startswith("https://huggingface.co/")
                    assert "/resolve/main/" in registry_files[basename]["url"]
                    assert registry_files[basename]["size_gb"] > 0

def test_verify_tier_models_reports_ok_and_suggestions_on_404():
    import json
    import urllib.error

    from llama_mcp_bridge.presets import verify_tier_models

    ok_resp = MagicMock()
    ok_resp.__enter__.return_value = ok_resp
    ok_resp.status = 200
    ok_resp.headers = {"X-Linked-Size": "1048576"}

    search_resp = MagicMock()
    search_resp.__enter__.return_value = search_resp
    search_resp.read.return_value = json.dumps([{"id": "Qwen/Alt-GGUF", "downloads": 100}]).encode("utf-8")

    def fake_urlopen(req, timeout=10.0):
        url = req if isinstance(req, str) else req.full_url
        if "api/models" in url:
            return search_resp
        if "MiniCPM-V-4_6-Q4_K_M" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return ok_resp

    with patch("llama_mcp_bridge.presets.urllib.request.urlopen", side_effect=fake_urlopen):
        results = verify_tier_models("6gb")

    ok_items = [r for r in results if r["ok"]]
    missing_items = [r for r in results if not r["ok"]]
    assert len(ok_items) >= 1
    assert len(missing_items) == 1
    assert missing_items[0]["suggestions"][0]["id"] == "Qwen/Alt-GGUF"

def test_6gb_vision_deep_uses_vlm_model():
    import configparser

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.presets import generate_models_ini

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "linux", "6gb")
    parser = configparser.ConfigParser()
    parser.read_string(generate_models_ini(profile, models_dir="/models"))
    assert parser.get("vision-deep", "model") == "/models/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
    assert parser.get("vision-deep", "mmproj") == "/models/mmproj-F16.gguf"

def test_select_llama_release_asset_scoring():
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _select_llama_release_asset

    assets = [
        {"name": "cudart-llama-bin-win-cuda-cu12.2-x64.zip"},
        {"name": "llama-b4000-bin-win-cpu-x64.zip"},
        {"name": "llama-b4000-bin-win-cuda-cu12.2-x64.zip"},
        {"name": "llama-b4000-bin-win-vulkan-arm64.zip"},
        {"name": "llama-b4000-bin-ubuntu-x64.tar.gz"},
        {"name": "llama-b4000-bin-ubuntu-vulkan-x64.tar.gz"},
    ]

    win_nv = SystemProfile("windows", "x86_64", "nvidia", "RTX 3070", 8.0, "sm_86", "windows", "8gb")
    assert _select_llama_release_asset(assets, win_nv)["name"] == "llama-b4000-bin-win-cuda-cu12.2-x64.zip"

    linux_amd = SystemProfile("linux", "x86_64", "amd", "RX 7600", 8.0, "", "ubuntu", "8gb")
    assert _select_llama_release_asset(assets, linux_amd)["name"] == "llama-b4000-bin-ubuntu-vulkan-x64.tar.gz"

def test_download_tier_models_resumed_progress_totals(tmp_path: Path):
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _download_tier_models
    from llama_mcp_bridge.presets import get_tier_model_specs

    specs = get_tier_model_specs("6gb")
    first = specs[0]["filename"]
    for spec in specs[1:]:
        (tmp_path / spec["filename"]).write_bytes(b"done")
    (tmp_path / f"{first}.part").write_bytes(b"abc")

    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.status = 206
    resp.headers = {"Content-Length": "4"}
    resp.read.side_effect = [b"defg", b""]

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "linux", "6gb")
    with (
        patch("llama_mcp_bridge.installer.probe_model_metadata", return_value=(True, 7, None)),
        patch("llama_mcp_bridge.installer.urllib.request.urlopen", return_value=resp),
        patch("llama_mcp_bridge.installer.Progress") as mock_progress_cls,
    ):
        mock_progress = mock_progress_cls.return_value.__enter__.return_value
        _download_tier_models(profile, tmp_path, dry_run=False)

    mock_progress.add_task.assert_called_once_with(
        f"Downloading {first}", total=7, completed=3
    )

def test_download_sha256_valid_etag_renames(tmp_path: Path, capsys):
    import hashlib

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _download_tier_models
    from llama_mcp_bridge.presets import get_tier_model_specs

    specs = get_tier_model_specs("6gb")
    first = specs[0]["filename"]
    for spec in specs[1:]:
        (tmp_path / spec["filename"]).write_bytes(b"done")

    payload = b"valid-gguf-payload"
    expected = hashlib.sha256(payload).hexdigest().upper()

    head_resp = MagicMock()
    head_resp.__enter__.return_value = head_resp
    head_resp.status = 200
    head_resp.headers = {"X-Linked-Size": str(len(payload)), "X-Linked-ETag": f'"{expected}"'}

    get_resp = MagicMock()
    get_resp.__enter__.return_value = get_resp
    get_resp.status = 200
    get_resp.headers = {"Content-Length": str(len(payload))}
    get_resp.read.side_effect = [payload, b""]

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "linux", "6gb")
    with patch("urllib.request.urlopen", side_effect=[head_resp, get_resp]):
        _download_tier_models(profile, tmp_path, dry_run=False)

    assert (tmp_path / first).read_bytes() == payload
    assert not (tmp_path / f"{first}.part").exists()
    assert "Verified SHA-256:" in capsys.readouterr().out

def test_download_sha256_mismatch_deletes_part_and_raises(tmp_path: Path):
    import pytest

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _download_tier_models
    from llama_mcp_bridge.presets import get_tier_model_specs

    specs = get_tier_model_specs("6gb")
    first = specs[0]["filename"]
    for spec in specs[1:]:
        (tmp_path / spec["filename"]).write_bytes(b"done")

    bad_sha = "0" * 64
    get_resp = MagicMock()
    get_resp.__enter__.return_value = get_resp
    get_resp.status = 200
    get_resp.headers = {"Content-Length": "7"}
    get_resp.read.side_effect = [b"corrupt", b""]

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "linux", "6gb")
    with (
        patch("llama_mcp_bridge.installer.probe_model_metadata", return_value=(True, 7, bad_sha)),
        patch("llama_mcp_bridge.installer.urllib.request.urlopen", return_value=get_resp),
        pytest.raises(RuntimeError, match="SHA-256 mismatch"),
    ):
        _download_tier_models(profile, tmp_path, dry_run=False)

    assert not (tmp_path / first).exists()
    assert not (tmp_path / f"{first}.part").exists()

def test_download_missing_or_non_sha256_etag_completes_gracefully():
    from llama_mcp_bridge.presets import probe_model_metadata

    head_resp = MagicMock()
    head_resp.__enter__.return_value = head_resp
    head_resp.status = 200
    head_resp.headers = {"Content-Length": "123", "X-Linked-ETag": '"weak-etag-not-sha256"'}

    with patch("llama_mcp_bridge.presets.urllib.request.urlopen", return_value=head_resp):
        ok, size, sha = probe_model_metadata("https://huggingface.co/test/model.gguf")

    assert ok is True
    assert size == 123
    assert sha is None

def test_bridge_config_residency_validation(monkeypatch, tmp_path: Path):
    import pytest

    from llama_mcp_bridge.config import load_config

    cfg_home = tmp_path / "cfg"
    cfg_home.mkdir()
    monkeypatch.setenv("LLAMA_MCP_HOME", str(cfg_home))

    (cfg_home / "bridge.ini").write_text("[bridge]\nresidency = SNAPPY\n", encoding="utf-8")
    assert load_config().residency == "snappy"

    (cfg_home / "bridge.ini").write_text("[bridge]\nresidency = invalid_mode\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid residency profile"):
        load_config()

def test_supervisor_get_status_reports_residency():
    from llama_mcp_bridge.config import BridgeConfig
    from llama_mcp_bridge.supervisor import LlamaSupervisor

    sup = LlamaSupervisor(BridgeConfig(residency="stingy"))
    with patch.object(sup, "_check_health", return_value=False):
        status = sup.get_status()
    assert status["residency"] == "stingy"

def test_ps_main_renders_status_table(capsys, monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.installer import ps_main

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    fake_status = {
        "healthy": True,
        "server_url": "http://127.0.0.1:8080",
        "residency": "snappy",
        "tier": "16gb",
        "vram_gb": 16.0,
        "gpu_vendor": "nvidia",
        "models": {"coder": "loaded"},
    }
    with patch("llama_mcp_bridge.installer.LlamaSupervisor.get_status", return_value=fake_status):
        ps_main()

    out = capsys.readouterr().out
    assert "ONLINE" in out
    assert "snappy" in out
    assert "LOADED" in out

def test_run_doctor_passes_and_fails_on_missing_gguf(monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _run_doctor
    from llama_mcp_bridge.presets import generate_models_ini

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nmodels_dir = {models_dir}\n"
        f"models_ini = {tmp_path / 'models.ini'}\n",
        encoding="utf-8",
    )
    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "linux", "6gb")
    ini_text = generate_models_ini(profile, models_dir=str(models_dir))
    (tmp_path / "models.ini").write_text(ini_text, encoding="utf-8")

    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n")
    fake_bin.chmod(0o755)

    with (
        patch("llama_mcp_bridge.installer._find_llama_server", return_value=fake_bin),
        patch(
            "llama_mcp_bridge.installer.subprocess.run",
            side_effect=lambda cmd, **kw: MagicMock(
                returncode=0 if "--version" in cmd else 1,
                stdout="version: 0\n" if "--version" in cmd else "",
                stderr="",
            ),
        ),
        patch("llama_mcp_bridge.installer.LlamaSupervisor.get_status", return_value={"healthy": False, "server_url": "http://127.0.0.1:8080"}),
    ):
        assert _run_doctor() == 1

    import configparser

    cp = configparser.ConfigParser()
    cp.read_string(ini_text)
    for sec in cp.sections():
        for key in ("model", "mmproj"):
            if cp.has_option(sec, key):
                Path(cp.get(sec, key)).write_bytes(b"gguf")

    with (
        patch("llama_mcp_bridge.installer._find_llama_server", return_value=fake_bin),
        patch(
            "llama_mcp_bridge.installer.subprocess.run",
            side_effect=lambda cmd, **kw: MagicMock(
                returncode=0 if "--version" in cmd else 1,
                stdout="version: 0\n" if "--version" in cmd else "",
                stderr="",
            ),
        ),
        patch("llama_mcp_bridge.installer.LlamaSupervisor.get_status", return_value={"healthy": True, "server_url": "http://127.0.0.1:8080"}),
    ):
        assert _run_doctor() == 0

def test_configure_client_prints_json_and_url_without_mutating(capsys, monkeypatch, tmp_path: Path):
    import json

    from llama_mcp_bridge.installer import _configure_client

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    _configure_client("cursor")
    out = capsys.readouterr().out
    assert "https://docs.cursor.com/context/model-context-protocol" in out
    assert json.dumps(str(tmp_path)) in out
    assert "mcpServers" in out

def test_auto_install_prebuilt_falls_back_to_recent_releases(tmp_path: Path):
    import io
    import json
    import tarfile

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _auto_install_llama_server

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("llama-server")
        payload = b"binary"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    tgz_bytes = buf.getvalue()

    latest_json = json.dumps({"assets": [{"name": "nightly-tag.txt"}]}).encode("utf-8")
    releases_json = json.dumps(
        [
            {"draft": True, "assets": [{"name": "llama-b9999-bin-ubuntu-x64.tar.gz"}]},
            {
                "draft": False,
                "assets": [
                    {
                        "name": "llama-b12359-bin-ubuntu-x64.tar.gz",
                        "browser_download_url": "https://example.com/b12359.tar.gz",
                    }
                ],
            },
        ]
    ).encode("utf-8")

    r1 = MagicMock()
    r1.__enter__.return_value = r1
    r1.read.return_value = latest_json

    r2 = MagicMock()
    r2.__enter__.return_value = r2
    r2.read.return_value = releases_json

    r3 = MagicMock()
    r3.__enter__.return_value = r3
    r3.read.return_value = tgz_bytes

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "ubuntu", "6gb")
    with patch("llama_mcp_bridge.installer.urllib.request.urlopen", side_effect=[r1, r2, r3]):
        _auto_install_llama_server(profile, "prebuilt", tmp_path, dry_run=False, yes=True)

    assert (tmp_path / "bin" / "llama-server").read_bytes() == b"binary"

@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux-only crontab uninstall test")
def test_uninstall_yes_removes_bins_and_service_preserves_models_and_ini(monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.installer import _uninstall_bridge

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nworkspace = {tmp_path}\n", encoding="utf-8")
    (tmp_path / "models.ini").write_text("[*]\n", encoding="utf-8")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "test.gguf").write_bytes(b"gguf")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "llama-server").write_text("bin")
    (tmp_path / "llama.cpp").mkdir()
    (tmp_path / "llama.cpp" / "CMakeLists.txt").write_text("cmake")

    existing_cron = "0 * * * * /usr/bin/keep\n@reboot nohup llama-server & # llama-mcp-bridge\n"
    with (
        patch("llama_mcp_bridge.installer.shutil.which", return_value=None),
        patch("llama_mcp_bridge.installer.LlamaSupervisor.stop"),
        patch("llama_mcp_bridge.installer.subprocess.run") as mock_run,
    ):
        mock_run.side_effect = [MagicMock(returncode=0, stdout=existing_cron), MagicMock(returncode=0)]
        _uninstall_bridge(dry_run=False, yes=True)

    assert not (tmp_path / "bin").exists()
    assert not (tmp_path / "llama.cpp").exists()
    assert (tmp_path / "bridge.ini").exists()
    assert (tmp_path / "models.ini").exists()
    assert (tmp_path / "models" / "test.gguf").exists()
    written_cron = mock_run.call_args_list[1].kwargs["input"]
    assert "llama-mcp-bridge" not in written_cron
    assert "/usr/bin/keep" in written_cron

def test_uninstall_dry_run_leaves_everything_untouched(monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.installer import _uninstall_bridge

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "llama-server").write_text("bin")
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nworkspace = {tmp_path}\n", encoding="utf-8")

    with patch("llama_mcp_bridge.installer.subprocess.run") as mock_run:
        _uninstall_bridge(dry_run=True, yes=False)

    mock_run.assert_not_called()
    assert (tmp_path / "bin" / "llama-server").exists()
    assert (tmp_path / "bridge.ini").exists()

def test_download_tier_models_selective_digest_only(tmp_path: Path):
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _download_tier_models

    payload = b"digest-gguf"
    get_resp = MagicMock()
    get_resp.__enter__.return_value = get_resp
    get_resp.status = 200
    get_resp.headers = {"Content-Length": str(len(payload))}
    get_resp.read.side_effect = [payload, b""]

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "linux", "6gb")
    with (
        patch("llama_mcp_bridge.installer.probe_model_metadata", return_value=(True, len(payload), None)),
        patch("llama_mcp_bridge.installer.urllib.request.urlopen", return_value=get_resp) as mock_url,
    ):
        _download_tier_models(profile, tmp_path, dry_run=False, presets=["digest"])

    mock_url.assert_called_once()
    assert (tmp_path / "LFM3-1.7B-Q8_0.gguf").read_bytes() == payload
    assert not (tmp_path / "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf").exists()

def test_download_tier_models_invalid_preset_raises(tmp_path: Path):
    import pytest

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _download_tier_models

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "linux", "6gb")
    with pytest.raises(ValueError, match="Unknown preset"):
        _download_tier_models(profile, tmp_path, dry_run=False, presets=["nonexistent"])

def test_supervisor_unmocked_check_health_with_bridge_config():
    import requests

    from llama_mcp_bridge.config import BridgeConfig
    from llama_mcp_bridge.supervisor import LlamaSupervisor

    cfg = BridgeConfig(host="127.0.0.1", port=59999, request_timeout_s=90)
    sup = LlamaSupervisor(cfg)
    with patch("llama_mcp_bridge.supervisor.requests.get", side_effect=requests.exceptions.ConnectionError("refused")) as mock_get:
        status = sup.get_status()

    assert status["healthy"] is False
    mock_get.assert_called_once()
    assert mock_get.call_args.kwargs["timeout"] == 2.0

def test_auto_install_flattens_nested_dir_and_preserves_symlinks(tmp_path: Path):
    import io
    import json
    import os
    import tarfile

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _auto_install_llama_server

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        bin_info = tarfile.TarInfo("llama-b12728/llama-server")
        bin_bytes = b"#!/bin/sh\n"
        bin_info.size = len(bin_bytes)
        tf.addfile(bin_info, io.BytesIO(bin_bytes))

        lib_info = tarfile.TarInfo("llama-b12728/libllama.so.1.0.0")
        lib_bytes = b"so"
        lib_info.size = len(lib_bytes)
        tf.addfile(lib_info, io.BytesIO(lib_bytes))

        sym_info = tarfile.TarInfo("llama-b12728/libllama.so")
        sym_info.type = tarfile.SYMTYPE
        sym_info.linkname = "libllama.so.1.0.0"
        tf.addfile(sym_info)
    tgz_bytes = buf.getvalue()

    rel_json = json.dumps(
        {
            "assets": [
                {
                    "name": "llama-b12728-bin-ubuntu-x64.tar.gz",
                    "browser_download_url": "https://example.com/b12728.tar.gz",
                }
            ]
        }
    ).encode("utf-8")

    r1 = MagicMock()
    r1.__enter__.return_value = r1
    r1.read.return_value = rel_json

    r2 = MagicMock()
    r2.__enter__.return_value = r2
    r2.read.return_value = tgz_bytes

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "ubuntu", "6gb")
    with patch("llama_mcp_bridge.installer.urllib.request.urlopen", side_effect=[r1, r2]):
        _auto_install_llama_server(profile, "prebuilt", tmp_path, dry_run=False, yes=True)

    target_bin = tmp_path / "bin" / "llama-server"
    assert target_bin.is_file()
    assert os.access(target_bin, os.X_OK)
    assert not (tmp_path / "bin" / "llama-b12728").exists()
    assert (tmp_path / "bin" / "libllama.so").is_symlink()

def test_merge_models_ini_no_duplicate_sections(tmp_path: Path):
    import configparser

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.presets import generate_models_ini, merge_models_ini

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "ubuntu", "6gb")
    models_ini = tmp_path / "models.ini"
    models_ini.write_text(
        generate_models_ini(profile, models_dir=str(tmp_path / "models"), selected_presets=["digest"]),
        encoding="utf-8",
    )

    merged = merge_models_ini(models_ini, profile, "moderate", tmp_path / "models", ["digest", "coder"])
    assert merged.count("[digest]") == 1
    assert merged.count("[coder]") == 1

    cp = configparser.ConfigParser()
    cp.read_string(merged)
    assert cp.sections() == ["*", "digest", "coder"]

def test_remove_models_from_ini_protects_shared_gguf(tmp_path: Path):
    import configparser

    from llama_mcp_bridge.presets import remove_models_from_ini

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    shared_gguf = models_dir / "shared.gguf"
    unshared_gguf = models_dir / "unique.gguf"
    shared_gguf.write_bytes(b"shared")
    unshared_gguf.write_bytes(b"unique")

    models_ini = tmp_path / "models.ini"
    models_ini.write_text(
        "[*]\nmodels-max = 2\n\n"
        "[coder]\nmodel = shared.gguf\n\n"
        "[analyst]\nmodel = shared.gguf\n\n"
        "[digest]\nmodel = unique.gguf\n",
        encoding="utf-8",
    )

    deleted = remove_models_from_ini(models_ini, ["coder", "digest"], models_dir, delete_files=True)
    assert shared_gguf.exists()
    assert not unshared_gguf.exists()
    assert deleted == ["unique.gguf"]

    cp = configparser.ConfigParser()
    cp.read(models_ini, encoding="utf-8")
    assert cp.sections() == ["*", "analyst"]

def test_run_doctor_passes_with_only_selected_presets_on_disk(tmp_path: Path, monkeypatch, capsys):
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _run_doctor
    from llama_mcp_bridge.presets import generate_models_ini, get_tier_model_specs

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    digest_spec = get_tier_model_specs("6gb", presets=["digest"])[0]
    (models_dir / digest_spec["filename"]).write_bytes(b"gguf")

    llama_bin = tmp_path / "bin" / "llama-server"
    llama_bin.parent.mkdir()
    llama_bin.write_bytes(b"#!/bin/sh\n")
    llama_bin.chmod(0o755)

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "ubuntu", "6gb")
    (tmp_path / "models.ini").write_text(
        generate_models_ini(profile, models_dir=str(models_dir), selected_presets=["digest"]),
        encoding="utf-8",
    )
    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nhost = 127.0.0.1\nport = 8080\nllama_server_bin = {llama_bin}\nmodels_dir = {models_dir}\n",
        encoding="utf-8",
    )

    health_resp = MagicMock()
    health_resp.status_code = 200
    with (
        patch("llama_mcp_bridge.installer._find_llama_server", return_value=str(llama_bin)),
        patch(
            "llama_mcp_bridge.installer.subprocess.run",
            side_effect=lambda cmd, **kw: MagicMock(
                returncode=0 if "--version" in cmd else 1,
                stdout="version: 0\n" if "--version" in cmd else "",
                stderr="",
            ),
        ),
        patch("requests.get", return_value=health_resp),
    ):
        _run_doctor()

    out = capsys.readouterr().out
    assert "FAIL" not in out
    assert "All referenced files present in" in out

def test_select_presets_interactive_inline_live_cursor_and_size(capsys):
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.models_cli import select_presets_interactive

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "ubuntu", "6gb")
    with (
        patch("llama_mcp_bridge.models_cli.sys.stdin.isatty", return_value=True),
        patch("llama_mcp_bridge.models_cli._read_key", side_effect=["DOWN", " ", "\r"]),
    ):
        chosen = select_presets_interactive(profile, initial_selected=["digest"])

    assert chosen == ["digest", "coder-fast"]
    out = capsys.readouterr().out
    assert "Size" in out
    assert "> [x]" in out
    assert "  [x]" in out
    assert "  [ ]" in out

@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux-only systemd service activation")
def test_linux_systemd_service_auto_activates(monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.installer import _generate_service_file

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    orig_exists = Path.exists

    def fake_exists(self: Path) -> bool:
        if self.as_posix() == "/run/systemd/system":
            return True
        return orig_exists(self)

    with (
        patch("llama_mcp_bridge.installer.shutil.which", return_value="/usr/bin/systemctl"),
        patch.object(Path, "exists", fake_exists),
        patch("llama_mcp_bridge.installer.subprocess.run") as mock_run,
    ):
        _generate_service_file(dry_run=False)

    assert (tmp_path / ".config" / "systemd" / "user" / "llama-server.service").exists()
    calls = [c.args[0] for c in mock_run.call_args_list]
    assert ["systemctl", "--user", "daemon-reload"] in calls
    assert ["systemctl", "--user", "enable", "--now", "llama-server.service"] in calls

def test_ps_main_filters_configured_presets(capsys, monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.installer import ps_main

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    (tmp_path / "models.ini").write_text("[*]\nmodels-max = 1\n\n[digest]\nmodel = d.gguf\n", encoding="utf-8")
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nmodels_ini = {tmp_path / 'models.ini'}\n", encoding="utf-8")

    with patch("llama_mcp_bridge.supervisor.LlamaSupervisor._check_health", return_value=False):
        ps_main()

    out = capsys.readouterr().out
    assert "digest" in out
    assert "vision-deep" not in out

def test_models_list_includes_mmproj_size_and_filename_and_distinct_6gb_coder(capsys, monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.models_cli import _print_models_list

    monkeypatch.setenv("COLUMNS", "160")

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "ubuntu", "6gb")
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    _print_models_list(profile, tmp_path / "models.ini", models_dir)

    out = capsys.readouterr().out
    assert "1.6 GB" in out
    assert "3.2 GB" in out
    assert "(+ mmproj-model-f16.gguf)" in out
    assert "(+ mmproj-F16.gguf)" in out
    assert "1.1 GB" in out
    assert "2.0 GB" in out

@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux-only systemctl uninstall")
def test_uninstall_silences_systemctl_stderr(monkeypatch, tmp_path: Path):
    import subprocess

    from llama_mcp_bridge.installer import _uninstall_bridge

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    orig_exists = Path.exists

    def fake_exists(self: Path) -> bool:
        if self.as_posix() == "/run/systemd/system":
            return True
        return orig_exists(self)

    with (
        patch("llama_mcp_bridge.installer.shutil.which", return_value="/usr/bin/systemctl"),
        patch.object(Path, "exists", fake_exists),
        patch("llama_mcp_bridge.installer.subprocess.run") as mock_run,
    ):
        _uninstall_bridge(dry_run=False, yes=True)

    disable_calls = [
        c for c in mock_run.call_args_list if c.args[0] == ["systemctl", "--user", "disable", "--now", "llama-server.service"]
    ]
    assert len(disable_calls) == 1
    assert disable_calls[0].kwargs["stdout"] == subprocess.DEVNULL
    assert disable_calls[0].kwargs["stderr"] == subprocess.DEVNULL

def test_select_llama_release_asset_excludes_cudart():
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _select_llama_release_asset

    profile = SystemProfile("windows", "AMD64", "nvidia", "RTX 3070", 8.0, "sm_86", "windows", "8gb")
    assets = [
        {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.com/cudart.zip"},
        {"name": "llama-b1234-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.com/cuda.zip"},
    ]
    selected = _select_llama_release_asset(assets, profile)
    assert selected is not None
    assert selected["name"] == "llama-b1234-bin-win-cuda-12.4-x64.zip"

    only_cudart = [{"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.com/cudart.zip"}]
    assert _select_llama_release_asset(only_cudart, profile) is None

def test_auto_install_windows_nvidia_colocates_cudart_dlls(tmp_path: Path):
    import io
    import json
    import zipfile

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _auto_install_llama_server

    main_buf = io.BytesIO()
    with zipfile.ZipFile(main_buf, "w") as zf:
        zf.writestr("llama-b1234/llama-server.exe", b"MZ")
    cudart_buf = io.BytesIO()
    with zipfile.ZipFile(cudart_buf, "w") as zf:
        zf.writestr("cudart64_12.dll", b"DLL1")
        zf.writestr("cublas64_12.dll", b"DLL2")

    rel_json = json.dumps(
        {
            "assets": [
                {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.com/cudart.zip"},
                {"name": "llama-b1234-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.com/llama.zip"},
            ]
        }
    ).encode("utf-8")

    r_api = MagicMock()
    r_api.__enter__.return_value = r_api
    r_api.read.return_value = rel_json

    r_main = MagicMock()
    r_main.__enter__.return_value = r_main
    r_main.read.return_value = main_buf.getvalue()

    r_cudart = MagicMock()
    r_cudart.__enter__.return_value = r_cudart
    r_cudart.read.return_value = cudart_buf.getvalue()

    profile = SystemProfile("windows", "AMD64", "nvidia", "RTX 3070", 8.0, "sm_86", "windows", "8gb")
    with patch("llama_mcp_bridge.installer.urllib.request.urlopen", side_effect=[r_api, r_main, r_cudart]):
        _auto_install_llama_server(profile, "prebuilt", tmp_path, dry_run=False, yes=True)

    assert (tmp_path / "bin" / "llama-server.exe").is_file()
    assert (tmp_path / "bin" / "cudart64_12.dll").is_file()
    assert (tmp_path / "bin" / "cublas64_12.dll").is_file()

def test_auto_install_macos_preserves_dylib_metallib_and_codesigns(tmp_path: Path):
    import io
    import json
    import tarfile

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _auto_install_llama_server

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for fname, payload in (
            ("build/bin/llama-server", b"MACHO"),
            ("build/bin/libllama.dylib", b"DYLIB"),
            ("build/bin/ggml-metal.metallib", b"METAL"),
        ):
            info = tarfile.TarInfo(fname)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

    rel_json = json.dumps(
        {
            "assets": [
                {"name": "llama-b1234-bin-macos-arm64.tar.gz", "browser_download_url": "https://example.com/macos.tar.gz"}
            ]
        }
    ).encode("utf-8")

    r_api = MagicMock()
    r_api.__enter__.return_value = r_api
    r_api.read.return_value = rel_json

    r_tgz = MagicMock()
    r_tgz.__enter__.return_value = r_tgz
    r_tgz.read.return_value = buf.getvalue()

    profile = SystemProfile("darwin", "arm64", "apple", "Apple M2", 16.0, "", "macos", "16gb")
    with (
        patch("llama_mcp_bridge.installer.urllib.request.urlopen", side_effect=[r_api, r_tgz]),
        patch("llama_mcp_bridge.installer.subprocess.run") as mock_run,
    ):
        _auto_install_llama_server(profile, "prebuilt", tmp_path, dry_run=False, yes=True)

    assert (tmp_path / "bin" / "llama-server").is_file()
    assert (tmp_path / "bin" / "libllama.dylib").is_file()
    assert (tmp_path / "bin" / "ggml-metal.metallib").is_file()
    codesign_calls = [c.args[0] for c in mock_run.call_args_list if c.args[0][0] == "codesign"]
    assert any(c[:5] == ["codesign", "--force", "--deep", "-s", "-"] for c in codesign_calls)

@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only schtasks quoting and headless flags")
def test_windows_schtasks_force_quoted_spaces_and_headless(monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.installer import _generate_service_file

    spaced_ws = tmp_path / "First Last" / "llama-mcp-bridge"
    monkeypatch.setenv("LLAMA_MCP_HOME", str(spaced_ws))
    with patch("llama_mcp_bridge.installer.subprocess.run") as mock_run:
        _generate_service_file(dry_run=False)

    create_cmd = mock_run.call_args_list[0].args[0]
    assert "/F" in create_cmd
    tr_val = create_cmd[create_cmd.index("/TR") + 1]
    assert "conhost.exe --headless" in tr_val
    assert f'"{spaced_ws / "start-llama-server.bat"}"' in tr_val


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS-only launchd bootstrap/bootout")
def test_macos_launchd_plist_env_and_bootstrap_bootout(monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.installer import _generate_service_file, _uninstall_bridge

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    with patch("llama_mcp_bridge.installer.subprocess.run") as mock_run:
        _generate_service_file(dry_run=False)

    plist_path = tmp_path / "com.llama-server.plist"
    data = plistlib.loads(plist_path.read_bytes())
    assert data["WorkingDirectory"] == str(tmp_path)
    assert data["EnvironmentVariables"]["LLAMA_MCP_HOME"] == str(tmp_path)

    cmds = [c.args[0] for c in mock_run.call_args_list]
    assert cmds[0][0:2] == ["launchctl", "bootout"]
    assert cmds[0][2].startswith("gui/")
    assert cmds[1][0:2] == ["launchctl", "bootstrap"]
    assert cmds[1][2].startswith("gui/")

    mock_run.reset_mock()
    with patch("llama_mcp_bridge.installer.subprocess.run") as mock_un_run:
        _uninstall_bridge(dry_run=False, yes=True)

    un_cmds = [c.args[0] for c in mock_un_run.call_args_list]
    assert any(c[:2] == ["launchctl", "bootout"] for c in un_cmds)
    assert not plist_path.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only msvcrt arrow key handling")
def test_windows_msvcrt_two_byte_arrow_keys():
    import types

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.models_cli import select_presets_interactive

    fake_msvcrt = types.SimpleNamespace(
        getch=MagicMock(side_effect=[b"\xe0", b"P", b" ", b"\x00", b"H", b"\r"])
    )
    profile = SystemProfile("windows", "AMD64", "cpu", "CPU", 0.0, "", "windows", "6gb")
    with (
        patch.dict("sys.modules", {"msvcrt": fake_msvcrt}),
        patch("llama_mcp_bridge.models_cli.sys.stdin.isatty", return_value=True),
    ):
        chosen = select_presets_interactive(profile, initial_selected=["digest"])

    assert chosen == ["digest", "coder-fast"]


def test_resolve_bridge_command_and_mcp_snippet(capsys, monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.installer import _configure_client, _resolve_bridge_command

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "/usr/bin")

    if sys.platform != "win32":
        fake_bin = tmp_path / "venv" / "bin" / "llama-mcp-bridge"
        fake_bin.parent.mkdir(parents=True)
        fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

        with patch("llama_mcp_bridge.installer.sys.executable", str(fake_bin.parent / "python")):
            assert _resolve_bridge_command() == str(fake_bin)
        _configure_client("antigravity")
        out = capsys.readouterr().out
        assert "llama-mcp-bridge" in out
        assert "~/.gemini/config/mcp_config.json" in out
    else:
        win_exe = r"C:\Users\First Last\.local\bin\llama-mcp-bridge.exe"
        with (
            patch("llama_mcp_bridge.installer.sys.executable", str(tmp_path / "no_venv" / "python.exe")),
            patch("llama_mcp_bridge.installer.Path.home", return_value=tmp_path / "no_home"),
            patch("llama_mcp_bridge.installer.shutil.which", return_value=win_exe),
        ):
            assert _resolve_bridge_command() == win_exe
            _configure_client("antigravity")
        out = capsys.readouterr().out
        assert "llama-mcp-bridge.exe" in out
        assert "~/.gemini/config/mcp_config.json" in out

def test_auto_install_source_hermetic_scrubs_env_and_static_flags(monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _auto_install_llama_server

    for var, val in (
        ("CFLAGS", "-O0"),
        ("CXXFLAGS", "-O0"),
        ("LDFLAGS", "-Wl,--bad"),
        ("CMAKE_PREFIX_PATH", "/bad/prefix"),
    ):
        monkeypatch.setenv(var, val)

    def fake_run(cmd, check=False, env=None, **_kwargs):
        if "--build" in cmd:
            bdir = Path(cmd[cmd.index("--build") + 1])
            bdir.mkdir(parents=True, exist_ok=True)
            (bdir / "llama-server").write_bytes(b"#!/bin/sh\n")
        return MagicMock(returncode=0)

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "ubuntu", "6gb")
    with (
        patch("llama_mcp_bridge.installer.shutil.which", return_value="/usr/bin/cmake"),
        patch("llama_mcp_bridge.installer.subprocess.run", side_effect=fake_run) as mock_run,
    ):
        _auto_install_llama_server(profile, "source-hermetic", tmp_path, dry_run=False, yes=True)

    cfg_call = mock_run.call_args_list[1]
    assert "-DBUILD_SHARED_LIBS=OFF" in cfg_call.args[0]
    assert "-DLLAMA_CURL=OFF" in cfg_call.args[0]
    assert "-DCMAKE_BUILD_TYPE=Release" in cfg_call.args[0]
    passed_env = cfg_call.kwargs["env"]
    for var in ("CFLAGS", "CXXFLAGS", "LDFLAGS", "CMAKE_PREFIX_PATH"):
        assert var not in passed_env

def test_auto_install_source_system_dynamic_flags_and_copies_shared_libs(monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _auto_install_llama_server

    monkeypatch.setenv("CFLAGS", "-O2")

    def fake_run(cmd, check=False, env=None, **_kwargs):
        if "--build" in cmd:
            bdir = Path(cmd[cmd.index("--build") + 1]) / "bin"
            bdir.mkdir(parents=True, exist_ok=True)
            (bdir / "llama-server").write_bytes(b"#!/bin/sh\n")
            (bdir / "libllama.so").write_bytes(b"SO")
        return MagicMock(returncode=0)

    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "ubuntu", "6gb")
    with (
        patch("llama_mcp_bridge.installer.shutil.which", return_value="/usr/bin/cmake"),
        patch("llama_mcp_bridge.installer.subprocess.run", side_effect=fake_run) as mock_run,
    ):
        _auto_install_llama_server(profile, "source-system", tmp_path, dry_run=False, yes=True)

    cfg_call = mock_run.call_args_list[1]
    assert "-DBUILD_SHARED_LIBS=ON" in cfg_call.args[0]
    assert "-DCMAKE_BUILD_TYPE=Release" in cfg_call.args[0]
    assert cfg_call.kwargs["env"] is None
    assert (tmp_path / "bin" / "llama-server").is_file()
    assert (tmp_path / "bin" / "libllama.so").is_file()

def test_workspace_resolution_precedence_and_registration(monkeypatch, tmp_path: Path):
    import json

    from llama_mcp_bridge.installer import _build_mcp_snippet
    from llama_mcp_bridge.paths import (
        register_global_workspace,
        resolve_workspace,
        unregister_global_workspace,
    )

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    monkeypatch.delenv("LLAMA_MCP_HOME", raising=False)

    reg_ws = tmp_path / "registered_ws"
    env_ws = tmp_path / "env_ws"
    cli_ws = tmp_path / "cli_ws"

    ptr = register_global_workspace(reg_ws)
    assert ptr.is_file()
    assert resolve_workspace() == reg_ws.resolve()

    monkeypatch.setenv("LLAMA_MCP_HOME", str(env_ws))
    assert resolve_workspace() == env_ws
    assert resolve_workspace(explicit_dir=cli_ws) == cli_ws

    monkeypatch.delenv("LLAMA_MCP_HOME", raising=False)
    snippet = json.loads(_build_mcp_snippet(reg_ws))
    assert "env" not in snippet["mcpServers"]["local-ai"]

    assert unregister_global_workspace(only_if_matches=cli_ws) is False
    assert unregister_global_workspace(only_if_matches=reg_ws) is True
    assert not ptr.exists()

def test_resolve_hf_gguf_repo_and_custom_add(capsys, monkeypatch, tmp_path: Path):
    import configparser
    import json

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.models_cli import _handle_custom_add
    from llama_mcp_bridge.presets import resolve_hf_gguf_repo

    api_payload = json.dumps(
        {
            "siblings": [
                {"rfilename": "README.md"},
                {"rfilename": "Qwen3-4B-Q4_K_M.gguf"},
                {"rfilename": "Qwen3-4B-Q8_0.gguf"},
                {"rfilename": "mmproj-F16.gguf"},
            ]
        }
    ).encode("utf-8")
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.read.return_value = api_payload

    with patch("llama_mcp_bridge.presets.urllib.request.urlopen", return_value=resp):
        repo_id, m_file, mm_file = resolve_hf_gguf_repo("unsloth/Qwen3-4B-GGUF:Q4_K_M")

    assert repo_id == "unsloth/Qwen3-4B-GGUF"
    assert m_file == "Qwen3-4B-Q4_K_M.gguf"
    assert mm_file == "mmproj-F16.gguf"

    local_gguf = tmp_path / "src" / "custom-model.gguf"
    local_gguf.parent.mkdir()
    local_gguf.write_bytes(b"GGUF")

    models_ini = tmp_path / "models.ini"
    models_dir = tmp_path / "models"
    profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "ubuntu", "6gb")
    _handle_custom_add("my_custom", None, str(local_gguf), None, profile, "moderate", models_ini, models_dir, dry_run=False)

    out = capsys.readouterr().out
    assert "generic baseline models.ini entry" in out
    assert "Restart active MCP clients" in out

    cp = configparser.ConfigParser()
    cp.read(models_ini, encoding="utf-8")
    assert cp.has_section("my_custom")
    assert cp.get("my_custom", "model") == str(models_dir / "custom-model.gguf")

def test_configure_client_apply_merges_without_clobbering(monkeypatch, tmp_path: Path):
    import json

    from llama_mcp_bridge.installer import _configure_client

    home = tmp_path / "home"
    antigravity_cfg = home / ".gemini" / "config" / "mcp_config.json"
    antigravity_cfg.parent.mkdir(parents=True)
    antigravity_cfg.write_text(json.dumps({"mcpServers": {"other-tool": {"command": "other"}}}), encoding="utf-8")

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path / "ws"))
    with (
        patch("llama_mcp_bridge.installer.Path.home", return_value=home),
        patch("llama_mcp_bridge.installer._resolve_bridge_command", return_value="/abs/bin/llama-mcp-bridge"),
    ):
        _configure_client("antigravity", apply=True)

    merged = json.loads(antigravity_cfg.read_text(encoding="utf-8"))
    assert merged["mcpServers"]["other-tool"] == {"command": "other"}
    assert merged["mcpServers"]["local-ai"]["command"] == "/abs/bin/llama-mcp-bridge"

def test_standby_status_in_ps_and_doctor(capsys, monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.installer import _run_doctor, ps_main

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    (tmp_path / "bridge.ini").write_text("[bridge]\nauto_spawn = true\n", encoding="utf-8")
    (tmp_path / "models.ini").write_text("[*]\nmodels-max = 1\n", encoding="utf-8")
    fake_bin = tmp_path / "bin" / "llama-server"
    fake_bin.parent.mkdir()
    fake_bin.write_bytes(b"#!/bin/sh\n")
    fake_bin.chmod(0o755)

    with (
        patch("llama_mcp_bridge.installer._find_llama_server", return_value=str(fake_bin)),
        patch(
            "llama_mcp_bridge.installer.subprocess.run",
            side_effect=lambda cmd, **kw: MagicMock(
                returncode=0 if "--version" in cmd else 1,
                stdout="version: 0\n" if "--version" in cmd else "",
                stderr="",
            ),
        ),
        patch("llama_mcp_bridge.supervisor.LlamaSupervisor._check_health", return_value=False),
    ):
        ps_main()
        ps_out = capsys.readouterr().out
        assert "STANDBY" in ps_out

        rc = _run_doctor()
        doc_out = capsys.readouterr().out
        assert rc == 0
        assert "Standby" in doc_out

def test_install_service_preserves_existing_models_ini(monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.installer import main as installer_main

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    models_ini = tmp_path / "models.ini"
    original = "[*]\nmodels-max = 1\n\n[digest]\nmodel = /tmp/d.gguf\n"
    models_ini.write_text(original, encoding="utf-8")

    with (
        patch("llama_mcp_bridge.installer._find_llama_server", return_value="/usr/bin/llama-server"),
        patch("llama_mcp_bridge.installer._generate_service_file"),
        patch("sys.argv", ["llama-mcp-install", "--install-service"]),
    ):
        installer_main()

    assert models_ini.read_text(encoding="utf-8") == original

def test_uninstall_removes_local_ai_from_harness_configs(monkeypatch, tmp_path: Path):
    import json

    from llama_mcp_bridge.installer import _uninstall_bridge

    home = tmp_path / "home"
    antigravity_cfg = home / ".gemini" / "config" / "mcp_config.json"
    antigravity_cfg.parent.mkdir(parents=True)
    antigravity_cfg.write_text(
        json.dumps({"mcpServers": {"local-ai": {"command": "llama-mcp-bridge"}, "other": {"command": "x"}}}),
        encoding="utf-8",
    )

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))
    with patch("llama_mcp_bridge.installer.Path.home", return_value=home):
        _uninstall_bridge(dry_run=False, yes=True)

    data = json.loads(antigravity_cfg.read_text(encoding="utf-8"))
    assert "local-ai" not in data["mcpServers"]
    assert data["mcpServers"]["other"] == {"command": "x"}


# --- Merged from test_skill_install.py ---


from llama_mcp_bridge.installer import _install_skill, _resolve_bundled_skill_path


def test_skill_md_exists_with_valid_frontmatter_and_commands():
    repo_skill = Path(__file__).resolve().parents[2] / "skills" / "llama-mcp-setup" / "SKILL.md"
    assert repo_skill.is_file()
    text = repo_skill.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    assert "name: llama-mcp-setup" in text
    assert "description:" in text
    for required in ("--yes", "--doctor", "llama-mcp-ps", "llama-mcp-models add"):
        assert required in text

def test_bundled_skill_resource_lookup():
    path = _resolve_bundled_skill_path()
    assert path.is_file()
    assert path.name == "SKILL.md"

def test_install_skill_targets_and_auto_detection(tmp_path: Path):
    home = tmp_path / "home"
    work = tmp_path / "work"
    home.mkdir()
    work.mkdir()

    # Specific targets
    assert _install_skill("claude", home_dir=home, cwd=work)[0].is_file()
    assert (home / ".claude" / "skills" / "llama-mcp-setup" / "SKILL.md").is_file()

    assert _install_skill("cursor", home_dir=home, cwd=work)[0].is_file()
    assert (home / ".cursor" / "skills" / "llama-mcp-setup" / "SKILL.md").is_file()

    assert _install_skill("gemini", home_dir=home, cwd=work)[0].is_file()
    assert (home / ".gemini" / "skills" / "llama-mcp-setup" / "SKILL.md").is_file()

    assert _install_skill("antigravity", home_dir=home, cwd=work)[0].is_file()
    assert (home / ".gemini" / "config" / "skills" / "llama-mcp-setup" / "SKILL.md").is_file()

    assert _install_skill("workspace", home_dir=home, cwd=work)[0].is_file()
    assert (work / ".agents" / "skills" / "llama-mcp-setup" / "SKILL.md").is_file()

    # Auto-detection with mocked home containing .claude and .cursor only
    home2 = tmp_path / "home2"
    (home2 / ".claude").mkdir(parents=True)
    (home2 / ".cursor").mkdir(parents=True)
    installed = _install_skill("auto", home_dir=home2, cwd=work)
    assert len(installed) == 2
    assert (home2 / ".claude" / "skills" / "llama-mcp-setup" / "SKILL.md").is_file()
    assert (home2 / ".cursor" / "skills" / "llama-mcp-setup" / "SKILL.md").is_file()

    # Auto fallback to workspace when no harness dirs exist
    home3 = tmp_path / "home3"
    home3.mkdir()
    work3 = tmp_path / "work3"
    work3.mkdir()
    fallback = _install_skill("auto", home_dir=home3, cwd=work3)
    assert fallback == [work3 / ".agents" / "skills" / "llama-mcp-setup" / "SKILL.md"]
    assert fallback[0].is_file()

def test_install_skill_cli_flag(tmp_path: Path):
    work = tmp_path / "cli_work"
    work.mkdir()
    with (
        patch("llama_mcp_bridge.installer.Path.cwd", return_value=work),
        patch("sys.argv", ["llama-mcp-install", "--install-skill", "workspace"]),
    ):
        from llama_mcp_bridge.installer import main as installer_main

        installer_main()

    assert (work / ".agents" / "skills" / "llama-mcp-setup" / "SKILL.md").is_file()


# --- Merged from test_v010_features.py ---
import asyncio
import configparser
import io
import os
import sys

from llama_mcp_bridge.bridge import _register_configured_tools, mcp
from llama_mcp_bridge.config import BridgeConfig, load_config
from llama_mcp_bridge.discovery import (
    _build_prompt_with_files,
    _discover_ancestor_gitignores,
    _expand_target_files,
    _walk_dir_pruned,
)
from llama_mcp_bridge.hardware import SystemProfile
from llama_mcp_bridge.hygiene import clean_mcp_output
from llama_mcp_bridge.installer import (
    _cleanup_harness_mcp_configs,
    _persist_server_bin,
    _resolve_harness_config_paths,
    _uninstall_bridge,
    ps_main,
)
from llama_mcp_bridge.installer import (
    main as installer_main,
)
from llama_mcp_bridge.presets import (
    _with_urls,
    merge_custom_preset_ini,
    resolve_hf_gguf_repo,
)
from llama_mcp_bridge.supervisor import LlamaSupervisor


def test_t12_load_config_relative_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws_home = tmp_path / "home"
    ws_home.mkdir()
    (ws_home / "bridge.ini").write_text("[bridge]\nworkspace = ./local\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws_home))

    cfg = load_config()
    expected_ws = ws_home / "local"
    assert Path(cfg.workspace) == expected_ws
    assert Path(cfg.models_dir) == expected_ws / "models"
    assert Path(cfg.models_ini) == expected_ws / "models.ini"

def test_t13_discover_ancestor_gitignores_symlink_loop(tmp_path: Path) -> None:
    a = tmp_path / "a"
    b = a / "b"
    b.mkdir(parents=True)
    (a / ".gitignore").write_text("*.log\n", encoding="utf-8")
    loop = b / "loop_to_a"
    try:
        os.symlink(a, loop, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation not permitted on this platform")

    specs = _discover_ancestor_gitignores(loop)
    assert any(base == a.resolve() for base, _ in specs)

def test_t14_walk_dir_pruned_symlink_loop(tmp_path: Path) -> None:
    root = tmp_path / "root"
    sub = root / "sub"
    sub.mkdir(parents=True)
    (sub / "ok.py").write_text("x = 1\n", encoding="utf-8")
    try:
        os.symlink(root, sub / "back_to_root", target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation not permitted on this platform")

    seen: set[Path] = set()
    candidates: list[tuple[Path, str, bool]] = []
    _walk_dir_pruned(root, set(), set(), True, [], seen, candidates)
    rels = [rel for _, rel, _ in candidates]
    assert any("ok.py" in r for r in rels)

def test_t16_persist_server_bin_preserves_sections_and_case(tmp_path: Path) -> None:
    ini = tmp_path / "bridge.ini"
    ini.write_text(
        "[bridge]\nhost = 127.0.0.1\n\n[CustomSection]\nMixedCaseKey = PreserveMe\n",
        encoding="utf-8",
    )
    _persist_server_bin(tmp_path, "bin/llama-server")
    text = ini.read_text(encoding="utf-8")
    assert "[CustomSection]" in text
    assert "MixedCaseKey = PreserveMe" in text
    assert "llama_server_bin = bin/llama-server" in text

@pytest.mark.parametrize(
    ("ignore", "include", "use_gitignore", "expected_names"),
    [
        (None, None, True, {"keep.py"}),
        (["keep.py"], None, True, set()),
        (["keep.py"], ["keep.py"], True, {"keep.py"}),
        (None, ["ignored.log", "node_modules/pkg.js"], True, {"keep.py", "ignored.log"}),
        (None, None, False, {"keep.py", "ignored.log"}),
    ],
)
def test_t17_expand_target_files_precedence(
    tmp_path: Path,
    ignore: list[str] | None,
    include: list[str] | None,
    use_gitignore: bool,
    expected_names: set[str],
) -> None:
    (tmp_path / ".gitignore").write_text("*.log\n", encoding="utf-8")
    (tmp_path / "keep.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / "ignored.log").write_text("log\n", encoding="utf-8")
    nm = tmp_path / "node_modules"
    nm.mkdir()
    (nm / "pkg.js").write_text("js\n", encoding="utf-8")

    files, err = _expand_target_files(
        [str(tmp_path)],
        ignore=ignore,
        include=include,
        use_gitignore=use_gitignore,
    )
    assert err is None
    assert {f.name for f in files if f.name != ".gitignore"} == expected_names

@pytest.mark.parametrize(
    ("max_chars", "expect_omitted"),
    [
        (500, False),
        (10, True),
    ],
)
def test_t18_build_prompt_with_files_budget_and_order(
    tmp_path: Path, max_chars: int, expect_omitted: bool
) -> None:
    small = tmp_path / "a_small.txt"
    large = tmp_path / "b_large.txt"
    small.write_text("hi", encoding="utf-8")
    large.write_text("x" * 100, encoding="utf-8")

    combined, err = _build_prompt_with_files("do task", [str(large), str(small)], max_total_chars=max_chars)
    assert err is None
    assert combined.index("a_small.txt") < combined.index("b_large.txt")
    if expect_omitted:
        assert "TRUNCATED" in combined or "omitted_budget_exhausted" in combined

@pytest.mark.parametrize(
    ("raw", "must_contain", "must_not_contain"),
    [
        ("<think>secret thought</think>\n```python\n<think>keep</think>\n```", "<think>keep</think>", "secret thought"),
        ("Thinking Process:\n1. Step\n---\n$$\nE = mc^2\n$$\n\nResult: E = mc^2.", "$$", "Thinking Process:"),
        ("<think>unclosed reasoning\nstill thinking", "unclosed thought block", ""),
        ("Answer is `42`.", "`42`", ""),
    ],
)
def test_t19_clean_mcp_output_chaos(raw: str, must_contain: str, must_not_contain: str) -> None:
    out = clean_mcp_output(raw)
    if must_contain:
        assert must_contain in out
    if must_not_contain:
        assert must_not_contain not in out

def test_t21_uninstall_bridge_host_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    (ws / "bin").mkdir(parents=True)
    (ws / "build").mkdir(parents=True)
    (ws / "models").mkdir(parents=True)
    (ws / "bridge.ini").write_text(f"[bridge]\nworkspace = {ws}\n", encoding="utf-8")
    (ws / "models.ini").write_text("[digest]\nmodel = m.gguf\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    if sys.platform == "darwin":
        plist = ws / "com.llama-server.plist"
        plist.write_text("<plist/>", encoding="utf-8")

    with (
        patch("llama_mcp_bridge.service_install.Path.home", return_value=tmp_path),
        patch("llama_mcp_bridge.service_install.LlamaSupervisor.stop"),
        patch(
            "llama_mcp_bridge.service_install.shutil.which",
            return_value="/usr/bin/systemctl" if sys.platform.startswith("linux") else None,
        ),
        patch("llama_mcp_bridge.service_install.subprocess.run") as mock_run,
    ):
        if sys.platform.startswith("linux"):
            with patch.object(Path, "exists", return_value=True):
                _uninstall_bridge(dry_run=False, yes=True)
        else:
            _uninstall_bridge(dry_run=False, yes=True)

    assert not (ws / "bin").exists()
    assert not (ws / "build").exists()
    assert (ws / "bridge.ini").exists()
    assert (ws / "models.ini").exists()
    assert mock_run.called

def test_t22_configure_client_apply_and_mcp_tools_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "bridge.ini").write_text(f"[bridge]\nworkspace = {ws}\n", encoding="utf-8")
    (ws / "models.ini").write_text("[digest]\nmodel = m.gguf\n\n[my_custom]\nmodel = c.gguf\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    with (
        patch("llama_mcp_bridge.client_config.Path.home", return_value=tmp_path),
        patch("sys.argv", ["llama-mcp-install", "--configure-client", "claude-code", "--apply"]),
    ):
        installer_main()

    claude_cfg = json.loads((tmp_path / ".claude.json").read_text(encoding="utf-8"))
    assert "local-ai" in claude_cfg["mcpServers"]

    registered = _register_configured_tools(mcp)
    assert "digest" in registered
    assert "my_custom" in registered

    tools = asyncio.run(mcp.list_tools())
    tool_names = {t.name for t in tools}
    assert tool_names == {"get_bridge_status", "ask_preset", "search_files", "warmup_model", "unload_model"}

@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux-only XDG harness config paths")
def test_m1_m2_m8_cleanup_all_harnesses_and_cline_variants(tmp_path: Path) -> None:
    (tmp_path / ".config" / "Code - Insiders").mkdir(parents=True)
    (tmp_path / ".config" / "VSCodium").mkdir(parents=True)
    cline_paths = _resolve_harness_config_paths("cline", home_dir=tmp_path)
    assert len(cline_paths) == 3

    windsurf_cfg = tmp_path / ".codeium" / "windsurf" / "mcp_config.json"
    windsurf_cfg.parent.mkdir(parents=True)
    windsurf_cfg.write_text(json.dumps({"mcpServers": {"local-ai": {"command": "x"}}}), encoding="utf-8")

    zed_cfg = tmp_path / ".config" / "zed" / "settings.json"
    zed_cfg.parent.mkdir(parents=True)
    zed_cfg.write_text(
        json.dumps({"mcpServers": {"local-ai": {"command": "x"}, "other": {"command": "y"}}}),
        encoding="utf-8",
    )

    with patch("llama_mcp_bridge.client_config.Path.home", return_value=tmp_path):
        updated = _cleanup_harness_mcp_configs(dry_run=False)

    assert windsurf_cfg in updated
    assert zed_cfg in updated
    # M2: empty mcpServers key removed
    assert "mcpServers" not in json.loads(windsurf_cfg.read_text(encoding="utf-8"))
    # Other entries preserved
    zed_data = json.loads(zed_cfg.read_text(encoding="utf-8"))
    assert "local-ai" not in zed_data["mcpServers"]
    assert "other" in zed_data["mcpServers"]

def test_m4_m5_m15_presets_tier_and_url_encoding(tmp_path: Path) -> None:
    prof_16gb = SystemProfile("linux", "x86_64", "nvidia", "RTX 4080", 16.0, "sm_89", "ubuntu", "16gb")
    ini_path = tmp_path / "models.ini"
    merge_custom_preset_ini(ini_path, prof_16gb, "moderate", tmp_path, "custom_one", tmp_path / "m.gguf")
    cp = configparser.ConfigParser()
    cp.read(ini_path, encoding="utf-8")
    assert cp.get("custom_one", "ctx-size") == "16384"
    assert cp.get("custom_one", "n-gpu-layers") == "-1"

    payload = json.dumps({"siblings": [{"rfilename": "model-Q4_K_M.gguf"}, {"rfilename": "model-Q6_K.gguf"}]}).encode()
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.read.return_value = payload
    with patch("llama_mcp_bridge.presets.urllib.request.urlopen", return_value=resp):
        _, chosen, _ = resolve_hf_gguf_repo("org/model", tier="16gb")
    assert chosen == "model-Q6_K.gguf"

    urls = _with_urls([{"repo": "org/repo", "filename": "my model+v1.gguf"}])
    assert urls[0]["url"] == "https://huggingface.co/org/repo/resolve/main/my%20model%2Bv1.gguf"

def test_m17_n4_load_config_mtime_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    ini = ws / "bridge.ini"
    ini.write_text("[bridge]\nport = 8081\nauto_spawn = false\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    cfg1 = load_config()
    assert cfg1.port == 8081
    assert cfg1.auto_spawn is False

    # Mutate returned copy; cache should not be corrupted
    cfg1.port = 9999
    assert load_config().port == 8081

    # Modify file with distinct mtime_ns
    ini.write_text("[bridge]\nport = 8082\nauto_spawn = true\n", encoding="utf-8")
    st = ini.stat()
    os.utime(ini, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    cfg2 = load_config()
    assert cfg2.port == 8082
    assert cfg2.auto_spawn is True

def test_n7_n8_n9_m11_m12_doctor_and_ps_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = tmp_path / "ws"
    models = ws / "models"
    models.mkdir(parents=True)
    gguf = models / "m.gguf"
    gguf.write_bytes(b"GGUF")
    srv = ws / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    srv.write_text("#!/bin/sh\n", encoding="utf-8")
    srv.chmod(0o755)
    (ws / "bridge.ini").write_text(f"[bridge]\nworkspace = {ws}\nllama_server_bin = {srv}\n", encoding="utf-8")
    (ws / "models.ini").write_text(f"[digest]\nmodel = {gguf}\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    with (
        patch("llama_mcp_bridge.installer.subprocess.run", return_value=MagicMock(returncode=0)),
        patch(
            "llama_mcp_bridge.installer.LlamaSupervisor.get_status",
            return_value={"healthy": True, "server_url": "http://127.0.0.1:8080", "tier": "8gb", "residency": "moderate", "models": {"digest": "loaded"}, "configured_presets": ["digest"]},
        ),
    ):
        rc = _run_doctor(json_output=True)
        assert rc == 0
        doc_json = json.loads(capsys.readouterr().out)
        assert doc_json["passed"] is True
        assert doc_json["llama_mcp_home_active"] is True
        assert any(c["check"] == "Preset tools" and c["status"] == "PASS" for c in doc_json["checks"])

        ps_main(json_output=True)
        ps_json = json.loads(capsys.readouterr().out)
        assert ps_json["workspace"] == str(ws)
        assert ps_json["llama_mcp_home_active"] is True
        assert ps_json["presets"]["digest"] == "loaded"

def test_version_server_log_and_verify_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    custom_log = tmp_path / "logs" / "custom.log"
    cfg = BridgeConfig(workspace=str(tmp_path), server_log=str(custom_log))
    sup = LlamaSupervisor(cfg)
    mock_proc = MagicMock(pid=1234, stderr=io.BytesIO(b""))
    with patch("llama_mcp_bridge.supervisor.subprocess.Popen", return_value=mock_proc):
        assert sup._start_server() is True
    assert custom_log.exists()

    with (
        patch("llama_mcp_bridge.installer.verify_tier_models") as mock_verify,
        patch("sys.argv", ["llama-mcp-install", "--verify-models", "--dry-run"]),
    ):
        installer_main()
        mock_verify.assert_not_called()
    assert "[DRY-RUN]" in capsys.readouterr().out

    with patch("sys.argv", ["llama-mcp-install", "--version"]):
        with pytest.raises(SystemExit) as exc:
            installer_main()
        assert exc.value.code == 0
    assert "llama-mcp-install" in capsys.readouterr().out


# --- Merged from test_v011_features.py ---



import struct

import pytest

from llama_mcp_bridge.config_cli import check_ini_file
from llama_mcp_bridge.config_cli import main as config_cli_main
from llama_mcp_bridge.diagnostics import (
    check_for_update,
    diff_config_against_defaults,
    export_merged_config,
    get_model_info,
    run_profile_benchmark,
    run_selftest,
)
from llama_mcp_bridge.models_cli import main as models_cli_main
from llama_mcp_bridge.ollama_import import import_ollama_models
from llama_mcp_bridge.presets import prune_unreferenced_models, verify_tier_models


def _build_synthetic_gguf(path: Path, arch: str = "llama", n_layers: int = 8) -> None:
    """Write a minimal valid GGUF v3 binary header for offline header-parser tests."""
    def _str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kv_pairs = [
        (_str("general.architecture"), struct.pack("<I", 8) + _str(arch)),
        (_str(f"{arch}.block_count"), struct.pack("<II", 4, n_layers)),
        (_str(f"{arch}.context_length"), struct.pack("<II", 4, 8192)),
        (_str(f"{arch}.attention.head_count_kv"), struct.pack("<II", 4, 8)),
        (_str(f"{arch}.attention.key_length"), struct.pack("<II", 4, 128)),
        (_str(f"{arch}.attention.value_length"), struct.pack("<II", 4, 128)),
    ]
    header = struct.pack("<4sIQQ", b"GGUF", 3, 0, len(kv_pairs))
    path.write_bytes(header + b"".join(k + v for k, v in kv_pairs))

def test_f5_import_ollama_symlinks_tunes_and_handles_edge_cases(tmp_path: Path) -> None:
    ollama_dir = tmp_path / "ollama"
    manifests = ollama_dir / "manifests" / "registry.ollama.ai" / "library"
    blobs = ollama_dir / "blobs"
    blobs.mkdir(parents=True)

    # 1. Valid GGUF + mmproj projector
    gguf_blob = blobs / "sha256-aaa111"
    _build_synthetic_gguf(gguf_blob)
    proj_blob = blobs / "sha256-bbb222"
    proj_blob.write_bytes(b"GGUFproj")
    m_valid = manifests / "qwen2.5-coder" / "7b"
    m_valid.parent.mkdir(parents=True)
    m_valid.write_text(
        json.dumps({
            "layers": [
                {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:aaa111"},
                {"mediaType": "application/vnd.ollama.image.projector", "digest": "sha256:bbb222"},
            ]
        }),
        encoding="utf-8",
    )

    # 2. Split multi-blob model (must be rejected)
    m_split = manifests / "split-model" / "latest"
    m_split.parent.mkdir(parents=True)
    m_split.write_text(
        json.dumps({
            "layers": [
                {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:aaa111"},
                {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:ccc333"},
            ]
        }),
        encoding="utf-8",
    )

    # 3. Safetensors-backed Ollama model (Invalid GGUF magic -> warning, no crash)
    st_blob = blobs / "sha256-ddd444"
    st_blob.write_bytes(b"SAFETENSORS_HEADER_BYTES")
    m_safe = manifests / "safe-model" / "v1"
    m_safe.parent.mkdir(parents=True)
    m_safe.write_text(
        json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:ddd444"}]}),
        encoding="utf-8",
    )

    models_dir = tmp_path / "ws" / "models"
    models_ini = tmp_path / "ws" / "models.ini"
    profile = SystemProfile("linux", "x86_64", "nvidia", "RTX 3070", 8.0, "sm_86", "ubuntu", "8gb")

    # Dry-run creates nothing
    dry_report = import_ollama_models(ollama_dir, models_dir, models_ini, profile, dry_run=True)
    assert len(dry_report.imported) == 1
    assert not models_dir.exists()
    assert not models_ini.exists()

    try:
        report = import_ollama_models(ollama_dir, models_dir, models_ini, profile, dry_run=False)
    except RuntimeError as exc:
        if "symlink" in str(exc).lower():
            pytest.skip("Symlink creation not permitted on this platform")
        raise

    assert len(report.imported) == 1
    entry = report.imported[0]
    assert entry.symlink_path.is_symlink()
    assert entry.symlink_path.resolve() == gguf_blob.resolve()
    assert entry.mmproj_symlink is not None and entry.mmproj_symlink.is_symlink()
    assert any("split" in w.lower() for w in report.warnings)
    assert any("safe-model-v1" in w for w in report.warnings)

    cp = configparser.ConfigParser()
    cp.read(models_ini, encoding="utf-8")
    assert cp.has_section(entry.preset_name)
    assert cp.getint(entry.preset_name, "ctx-size") >= 2048

def test_f4_verify_tier_models_ttl_cache(tmp_path: Path) -> None:
    cache_path = tmp_path / ".cache" / "verify_models.json"
    with patch("llama_mcp_bridge.presets.verify_model_url", return_value=(True, 1024)) as mock_verify:
        res1 = verify_tier_models("6gb", cache_path=cache_path, use_cache=True, ttl_seconds=3600)
        assert mock_verify.call_count > 0
        first_calls = mock_verify.call_count

        # Second call within TTL must hit cache (zero additional verify_model_url calls)
        res2 = verify_tier_models("6gb", cache_path=cache_path, use_cache=True, ttl_seconds=3600)
        assert mock_verify.call_count == first_calls
        assert res2 == res1

        # use_cache=False bypasses cache
        verify_tier_models("6gb", cache_path=cache_path, use_cache=False, ttl_seconds=3600)
        assert mock_verify.call_count > first_calls

def test_f3_installer_verify_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    with (
        patch("llama_mcp_bridge.installer.verify_tier_models", return_value=[{"tier": "8gb", "filename": "m.gguf", "ok": True, "size_bytes": 100, "suggestions": []}]) as mock_v,
        patch("llama_mcp_bridge.installer._run_doctor", return_value=0) as mock_d,
        patch("sys.argv", ["llama-mcp-install", "--verify-all", "--tier", "8gb"]),
    ):
        with pytest.raises(SystemExit) as exc:
            installer_main()
        assert exc.value.code == 0
        mock_v.assert_called_once()
        mock_d.assert_called_once()

def test_f9_doctor_verify_sha_detects_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    ws = tmp_path / "ws"
    models = ws / "models"
    models.mkdir(parents=True)
    # Use a known curated filename from TIER_MODEL_REGISTRY
    curated_gguf = models / "LFM3-1.7B-Q8_0.gguf"
    curated_gguf.write_bytes(b"corrupted-content")
    srv = ws / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    srv.write_text("#!/bin/sh\n", encoding="utf-8")
    srv.chmod(0o755)
    (ws / "bridge.ini").write_text(f"[bridge]\nworkspace = {ws}\nllama_server_bin = {srv}\n", encoding="utf-8")
    (ws / "models.ini").write_text(f"[digest]\nmodel = {curated_gguf}\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    with (
        patch("llama_mcp_bridge.installer.subprocess.run", return_value=MagicMock(returncode=0)),
        patch("llama_mcp_bridge.installer.probe_model_metadata", return_value=(True, 17, "0" * 64)),
        patch(
            "llama_mcp_bridge.installer.LlamaSupervisor.get_status",
            return_value={"healthy": True, "server_url": "http://127.0.0.1:8080", "tier": "8gb", "residency": "moderate", "models": {}},
        ),
    ):
        rc = _run_doctor(json_output=True, verify_sha=True)
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    sha_checks = [c for c in out["checks"] if c["check"] == "GGUF SHA-256"]
    assert sha_checks and sha_checks[0]["status"] == "FAIL"

def test_f10_prune_unreferenced_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    models = ws / "models"
    models.mkdir(parents=True)
    kept = models / "kept.gguf"
    orphan = models / "orphan.gguf"
    kept.write_bytes(b"keep")
    orphan.write_bytes(b"drop")
    ini = ws / "models.ini"
    ini.write_text(f"[digest]\nmodel = {kept}\n", encoding="utf-8")
    (ws / "bridge.ini").write_text(f"[bridge]\nworkspace = {ws}\nmodels_dir = {models}\nmodels_ini = {ini}\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    assert prune_unreferenced_models(ini, models, dry_run=True) == ["orphan.gguf"]
    assert orphan.exists()

    with patch("sys.argv", ["llama-mcp-models", "--prune", "--yes"]):
        models_cli_main()
    assert kept.exists()
    assert not orphan.exists()

def test_f8_f11_f16_f19_f21_diagnostics_and_config_introspection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = tmp_path / "models"
    models.mkdir()
    gguf = models / "custom.gguf"
    _build_synthetic_gguf(gguf)
    ini = tmp_path / "models.ini"
    ini.write_text(f"[*]\nparallel = 1\n\n[digest]\nmodel = {gguf}\nctx-size = 4096\n", encoding="utf-8")

    # F8: export & diff
    exported = export_merged_config(ini)
    assert "parallel = 1" in exported
    assert "ctx-size = 4096" in exported
    prof = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "linux", "6gb")
    diff_out = diff_config_against_defaults(ini, prof, str(models), "moderate")
    assert "--- defaults/models.ini" in diff_out

    # F19: get_model_info
    info = get_model_info(ini, "digest")
    assert info["flags"]["parallel"] == "1"
    assert info["gguf"]["architecture"] == "llama"

    # F21: check_for_update
    git_out = "abc123\trefs/tags/v0.10.0\ndef456\trefs/tags/v99.0.0\n"
    with patch("llama_mcp_bridge.diagnostics.subprocess.run", return_value=MagicMock(returncode=0, stdout=git_out, stderr="")):
        cur, latest, has_update = check_for_update()
    assert cur
    assert latest == "v99.0.0"
    assert has_update is True

    # F16: run_selftest
    (tmp_path / "bridge.ini").write_text("[bridge]\nschema_version = 3\n\n[search]\n", encoding="utf-8")
    ini.write_text(
        f"[*]\nparallel = 1\n\n[digest]\nmodel = {gguf}\nctx-size = 4096\nmodalities_in = text\nmodalities_out = text\n",
        encoding="utf-8",
    )
    with (
        patch.dict(os.environ, {"LLAMA_MCP_HOME": str(tmp_path)}),
        patch("llama_mcp_bridge.bridge.ask_preset", return_value="PONG"),
    ):
        assert run_selftest(json_output=True) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True

    with patch("llama_mcp_bridge.bridge.ask_preset", return_value="Error: offline"):
        assert run_selftest(json_output=True) == 1
    assert json.loads(capsys.readouterr().out)["passed"] is False

    # F11: run_profile_benchmark
    cfg = BridgeConfig(workspace=str(tmp_path), models_ini=str(ini), models_dir=str(models))
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"usage": {"completion_tokens": 12}, "choices": [{"message": {"content": "local benchmark ready."}}]}
    with (
        patch("llama_mcp_bridge.diagnostics.detect_hardware", return_value=prof),
        patch("llama_mcp_bridge.diagnostics.LlamaSupervisor.ensure_running", return_value=True),
        patch("llama_mcp_bridge.diagnostics.requests.post", return_value=mock_resp),
    ):
        assert run_profile_benchmark(cfg, json_output=True) == 0
    bench_json = json.loads(capsys.readouterr().out)
    assert bench_json["results"][0]["ok"] is True
    assert bench_json["results"][0]["tokens_per_s"] > 0

def test_f18_config_cli_check(tmp_path: Path) -> None:
    good_bridge = tmp_path / "bridge.ini"
    models_ini = tmp_path / "models.ini"
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    models_ini.write_text(f"[digest]\nmodel = {gguf}\n", encoding="utf-8")
    good_bridge.write_text(f"[bridge]\nresidency = moderate\nport = 8080\nmodels_ini = {models_ini}\n", encoding="utf-8")

    assert check_ini_file(good_bridge) == []
    assert check_ini_file(models_ini) == []

    bad_bridge = tmp_path / "bad_bridge.ini"
    bad_bridge.write_text("[bridge]\nresidency = invalid\nport = 99999\n", encoding="utf-8")
    errs = check_ini_file(bad_bridge, kind="bridge")
    assert len(errs) == 2

    with patch("sys.argv", ["llama-mcp-config", "check", str(good_bridge)]):
        config_cli_main()

@pytest.mark.live_server
def test_t23_live_llama_server_version_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    server_bin = os.environ.get("LLAMA_SERVER_BIN")
    if server_bin:
        res = subprocess.run([server_bin, "--version"], capture_output=True, text=True, timeout=10, check=False)
        assert res.returncode == 0
        return

    ws = tmp_path / "live_sim"
    ws.mkdir()
    dummy_gguf = ws / "m.gguf"
    dummy_gguf.write_bytes(b"GGUF")
    (ws / "models.ini").write_text(
        f"[*]\n\n[digest]\nmodel = {dummy_gguf}\nmodalities_in = text\nmodalities_out = text\n",
        encoding="utf-8",
    )
    (ws / "bridge.ini").write_text(f"[bridge]\nworkspace = {ws}\nschema_version = 3\n\n[search]\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"choices": [{"message": {"content": "pong"}}]}
    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", return_value=True),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=mock_resp),
    ):
        assert run_selftest(json_output=False) == 0

def test_load_config_invalidates_cache_when_mtime_ns_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure sub-tick Windows NTFS overwrites with identical st_mtime_ns still re-parse."""
    from llama_mcp_bridge.config import load_config

    cfg_home = tmp_path / "ntfs_cfg"
    cfg_home.mkdir()
    ini_path = cfg_home / "bridge.ini"
    monkeypatch.setenv("LLAMA_MCP_HOME", str(cfg_home))

    fixed_mtime_ns = 1_700_000_000_000_000_000
    ini_path.write_text("[bridge]\nresidency = snappy\n", encoding="utf-8")
    os.utime(ini_path, ns=(fixed_mtime_ns, fixed_mtime_ns))
    assert load_config().residency == "snappy"

    ini_path.write_text("[bridge]\nresidency = invalid_mode\n", encoding="utf-8")
    os.utime(ini_path, ns=(fixed_mtime_ns, fixed_mtime_ns))
    with pytest.raises(ValueError, match="Invalid residency profile"):
        load_config()


# --- Merged from test_v013_core_hardening.py ---
import errno
import logging
import urllib.error

import pytest
import yaml

from llama_mcp_bridge.config import CURRENT_SCHEMA_VERSION, migrate_bridge_ini
from llama_mcp_bridge.http_resilience import (
    CircuitBreakerOpenError,
    ResilientHttpClient,
    classify_resource_error,
    ensure_disk_space,
)
from llama_mcp_bridge.logging_utils import JsonLogFormatter, configure_logging
from llama_mcp_bridge.model_download import _download_spec_list


def test_e1_json_log_formatter_and_configure_logging() -> None:
    fmt = JsonLogFormatter()
    rec = logging.LogRecord("llama_mcp_bridge.test", logging.WARNING, "test.py", 1, "hello %s", ("world",), None)
    rec.event = "test_event"
    rec.preset = "digest"
    parsed = json.loads(fmt.format(rec))
    assert parsed["level"] == "WARNING"
    assert parsed["event"] == "test_event"
    assert parsed["preset"] == "digest"
    assert parsed["message"] == "hello world"

    configure_logging("INFO", "json")
    try:
        root = logging.getLogger()
        assert len(root.handlers) == 1
        assert isinstance(root.handlers[0].formatter, JsonLogFormatter)
    finally:
        configure_logging("WARNING", "text")

def test_e2_bridge_metrics_cli_alias_defaults_to_9090(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llama_mcp_bridge.bridge import main as bridge_main

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "models.ini").write_text("[digest]\nmodel = m.gguf\n", encoding="utf-8")
    (ws / "bridge.ini").write_text(f"[bridge]\nworkspace = {ws}\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    with (
        patch("llama_mcp_bridge.bridge.start_metrics_server") as mock_srv,
        patch("llama_mcp_bridge.bridge.mcp.run"),
        patch("sys.argv", ["llama-mcp-bridge", "--metrics"]),
    ):
        bridge_main()
    mock_srv.assert_called_once()
    assert mock_srv.call_args.args[0] == 9090

def test_e4_config_schema_version_and_migrate_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    ini = ws / "bridge.ini"
    ini.write_text("[bridge]\nhost = 127.0.0.1\nCustomKey = Keep\n", encoding="utf-8")
    (ws / "models.ini").write_text("[digest]\nmodel = m.gguf\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    # Dry-run does not modify
    changed, msg = migrate_bridge_ini(ini, dry_run=True)
    assert changed is True and "[DRY-RUN]" in msg
    assert not (ws / "bridge.ini.bak").exists()

    # Real migration writes .bak and sets schema_version
    with patch("sys.argv", ["llama-mcp-install", "--migrate-config"]):
        installer_main()
    assert (ws / "bridge.ini.bak").is_file()
    assert f"schema_version = {CURRENT_SCHEMA_VERSION}" in ini.read_text(encoding="utf-8")
    assert "CustomKey = Keep" in ini.read_text(encoding="utf-8")
    assert load_config().schema_version == CURRENT_SCHEMA_VERSION

    # Doctor warns when unversioned
    capsys.readouterr()
    ini.write_text("[bridge]\nhost = 127.0.0.1\n", encoding="utf-8")
    with (
        patch("llama_mcp_bridge.installer._find_llama_server", return_value=None),
        patch("llama_mcp_bridge.installer.LlamaSupervisor.get_status", return_value={"healthy": False, "server_url": "http://127.0.0.1:8080"}),
    ):
        _run_doctor(json_output=True)
    doc = json.loads(capsys.readouterr().out)
    assert any(c["check"] == "Config schema" and c["status"] == "WARN" for c in doc["checks"])

def test_e5_e6_e8_release_workflow_and_stability_policy() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    rel = yaml.safe_load((repo_root / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))
    on_block = rel.get("on") or rel.get(True)
    assert "tags" in on_block["push"]
    steps_text = json.dumps(rel["jobs"]["release"]["steps"])
    assert "cyclonedx1.5" in steps_text
    assert "sigstore" in steps_text
    assert (repo_root / "STABILITY.md").is_file()

def test_e9_http_resilience_retry_and_circuit_breaker() -> None:
    client = ResilientHttpClient(failure_threshold=3, recovery_timeout_s=30.0, max_retries=2, base_delay_s=0.0)
    http_503 = urllib.error.HTTPError("https://example.com", 503, "Service Unavailable", {}, io.BytesIO(b""))  # type: ignore[arg-type]  # -- test/stub passes narrowed or mock argument type
    ok_resp = MagicMock(status=200)

    # Recovers after transient 503s
    with patch("llama_mcp_bridge.http_resilience.urllib.request.urlopen", side_effect=[http_503, http_503, ok_resp]):
        assert client.urlopen("https://example.com") is ok_resp

    # Trips circuit breaker after failure_threshold consecutive failures
    with (
        patch("llama_mcp_bridge.http_resilience.urllib.request.urlopen", side_effect=http_503),
        pytest.raises(urllib.error.HTTPError),
    ):
        client.urlopen("https://example.com")

    with pytest.raises(CircuitBreakerOpenError):
        client.urlopen("https://example.com")

def test_e10_resource_exhaustion_guards(tmp_path: Path) -> None:
    with patch("llama_mcp_bridge.http_resilience.shutil.disk_usage", return_value=MagicMock(free=1024)):
        with pytest.raises(OSError) as exc:
            ensure_disk_space(tmp_path, 1024 * 1024 * 1024, "big.gguf")
        assert exc.value.errno == errno.ENOSPC

    enospc_err = classify_resource_error(OSError(errno.ENOSPC, "No space left"), "download")
    assert enospc_err is not None and "ENOSPC" in str(enospc_err)

    emfile_err = classify_resource_error(OSError(errno.EMFILE, "Too many open files"), "download")
    assert emfile_err is not None and "EMFILE" in str(emfile_err)

    thread_err = classify_resource_error(RuntimeError("can't start new thread"), "verify")
    assert thread_err is not None and "Thread limit" in str(thread_err)

def test_e12_chaos_mid_part_drop_and_server_kill_recovery(tmp_path: Path) -> None:
    # 1. Mid-.part stream drop followed by Range resume
    models_dir = tmp_path / "models"
    spec = [{"filename": "chaos.gguf", "url": "https://example.com/chaos.gguf", "size_gb": 0}]

    r_drop = MagicMock(status=200, headers={"Content-Length": "6"})
    r_drop.__enter__.return_value = r_drop
    r_drop.read.side_effect = [b"abc", ConnectionError("network drop")]

    r_resume = MagicMock(status=206, headers={"Content-Length": "3"})
    r_resume.__enter__.return_value = r_resume
    r_resume.read.side_effect = [b"def", b""]

    with (
        patch("llama_mcp_bridge.installer.probe_model_metadata", return_value=(True, 6, None)),
        patch("llama_mcp_bridge.model_download.DEFAULT_HTTP_CLIENT.max_retries", 0),
        patch("llama_mcp_bridge.http_resilience.urllib.request.urlopen", side_effect=[r_drop]),
        pytest.raises(ConnectionError),
    ):
        _download_spec_list(spec, models_dir)
    assert (models_dir / "chaos.gguf.part").read_bytes() == b"abc"

    with (
        patch("llama_mcp_bridge.installer.probe_model_metadata", return_value=(True, 6, None)),
        patch("llama_mcp_bridge.http_resilience.urllib.request.urlopen", side_effect=[r_resume]),
    ):
        _download_spec_list(spec, models_dir)
    assert (models_dir / "chaos.gguf").read_bytes() == b"abcdef"

    # 2. LlamaSupervisor recovers when process dies (poll() != None)
    sup = LlamaSupervisor()
    dead_proc = MagicMock(poll=MagicMock(return_value=1))
    sup._process = dead_proc
    assert sup._is_process_running() is False


def test_models_cli_non_tty_selector_and_custom_model_hf_and_file_branches(tmp_path: Path, monkeypatch) -> None:
    import struct
    from unittest.mock import patch

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.models_cli import _handle_custom_add, select_presets_interactive
    from llama_mcp_bridge.presets import _VALID_PRESETS, resolve_preset_metadata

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
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with patch("llama_mcp_bridge.models_cli.Prompt.ask", return_value=""):
        assert select_presets_interactive(profile, initial_selected=["digest"]) == ["digest"]
    with patch("llama_mcp_bridge.models_cli.Prompt.ask", return_value="1,coder"):
        chosen = select_presets_interactive(profile)
        assert _VALID_PRESETS[0] in chosen and "coder" in chosen

    models_dir = tmp_path / "models"
    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[*]\nsystem-prompt-file = sp.txt\n", encoding="utf-8")
    (tmp_path / "sp.txt").write_text("Global SP", encoding="utf-8")

    # presets.py: resolve_preset_metadata fallback to global system-prompt-file
    meta = resolve_preset_metadata(models_ini, "unknown_preset")
    assert meta["system_prompt"] == "Global SP"
    assert resolve_preset_metadata(models_ini, "unknown_preset", system_prompt="Override")["system_prompt"] == "Override"

    # _handle_custom_add --hf + dry_run
    with (
        patch("llama_mcp_bridge.models_cli.resolve_hf_gguf_repo", return_value=("org/repo", "m.gguf", "mmproj.gguf")),
        patch("llama_mcp_bridge.models_cli._download_spec_list") as mock_dl,
    ):
        _handle_custom_add(
            models_ini=models_ini,
            models_dir=models_dir,
            profile=profile,
            residency="stingy",
            preset_name="my-hf",
            hf_spec="org/repo",
            file_path=None,
            mmproj_hint=None,
            dry_run=True,
        )
        mock_dl.assert_called_once()

    # _handle_custom_add --file + missing mmproj_hint -> FileNotFoundError
    gguf = tmp_path / "local.gguf"
    gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    with pytest.raises(FileNotFoundError, match="Local mmproj file not found"):
        _handle_custom_add(
            models_ini=models_ini,
            models_dir=models_dir,
            profile=profile,
            residency="stingy",
            preset_name="my-local",
            hf_spec=None,
            file_path=str(gguf),
            mmproj_hint=str(tmp_path / "missing_mmproj.gguf"),
            dry_run=False,
        )

    # _handle_custom_add --file + valid mmproj_hint
    mm = tmp_path / "mmproj.gguf"
    mm.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    _handle_custom_add(
        models_ini=models_ini,
        models_dir=models_dir,
        profile=profile,
        residency="stingy",
        preset_name="my-local",
        hf_spec=None,
        file_path=str(gguf),
        mmproj_hint=str(mm),
        dry_run=False,
    )
    assert (models_dir / "mmproj.gguf").exists()


def test_models_cli_interactive_add_remove_and_no_changes(tmp_path: Path, monkeypatch) -> None:
    import sys
    import types
    from unittest.mock import patch

    from llama_mcp_bridge.models_cli import _read_key, run_multi_gpu_wizard
    from llama_mcp_bridge.models_cli import main as models_main

    if sys.platform != "win32":
        monkeypatch.setattr("sys.stdin.isatty", lambda: True)
        monkeypatch.setitem(
            sys.modules,
            "termios",
            types.SimpleNamespace(tcgetattr=lambda fd: [], tcsetattr=lambda fd, when, old: None, TCSADRAIN=1),
        )
        monkeypatch.setitem(sys.modules, "tty", types.SimpleNamespace(setraw=lambda fd: None))
        with (
            patch("sys.stdin.fileno", return_value=0),
            patch("sys.stdin.read", side_effect=["\x1b", "[A", "q"]),
        ):
            assert _read_key() == "UP"
            assert _read_key() == "q"

    assert run_multi_gpu_wizard([], no_prompt=True) == {}

    class _MockGpu:
        def __init__(self, name: str, vram: int, score: float) -> None:
            self.device_type = "gpu"
            self.backend = "cuda"
            self.device_id = name
            self.vram_total_mb = vram
            self.compute_score = score

    gpus = [_MockGpu("cuda:0", 8192, 1.0), _MockGpu("cuda:1", 16384, 2.0)]
    with patch("builtins.input", return_value="3"):
        assert run_multi_gpu_wizard(gpus, no_prompt=False) != {}
    with patch("builtins.input", return_value="4"):
        assert run_multi_gpu_wizard(gpus, no_prompt=False) == {}

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "bridge.ini").write_text(f"[bridge]\nworkspace = {ws}\nmodels_dir = {ws / 'models'}\n", encoding="utf-8")
    (ws / "models.ini").write_text("[*]\n\n[digest]\nmodel = digest.gguf\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    # 1. Add coder and remove digest
    monkeypatch.setattr("sys.argv", ["llama-mcp-models", "--dir", str(ws), "--yes"])
    with (
        patch("llama_mcp_bridge.models_cli.select_presets_interactive", return_value=["coder"]),
        patch("llama_mcp_bridge.models_cli._download_tier_models"),
        patch("llama_mcp_bridge.models_cli.materialize_server_models_ini"),
    ):
        models_main()

    # 2. No changes
    with (
        patch("llama_mcp_bridge.models_cli.select_presets_interactive", return_value=["coder"]),
    ):
        models_main()


def test_signing_skill_install_and_config_cli_branches(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.config_cli import check_ini_file
    from llama_mcp_bridge.signing import verify_release_signature
    from llama_mcp_bridge.skill_install import _install_skill, _resolve_skill_destinations

    # 1. signing.py: empty sig_url & kind=='sig' with cosign
    archive = tmp_path / "llama.tar.gz"
    archive.write_bytes(b"data")
    res_no_url = verify_release_signature(
        archive,
        [{"name": "llama.tar.gz.sig", "browser_download_url": ""}],
    )
    assert res_no_url.verified is False and res_no_url.method == "none"

    with (
        patch("llama_mcp_bridge.signing.shutil.which", side_effect=lambda b: "/usr/bin/cosign" if b == "cosign" else None),
        patch("llama_mcp_bridge.signing.DEFAULT_HTTP_CLIENT.urlopen") as mock_url,
        patch("llama_mcp_bridge.signing.subprocess.run", return_value=MagicMock(returncode=0, stdout="ok", stderr="")),
    ):
        mock_resp = MagicMock()
        mock_resp.read.return_value = b"sigdata"
        mock_resp.__enter__.return_value = mock_resp
        mock_url.return_value = mock_resp
        res_cosign = verify_release_signature(
            archive,
            [{"name": "llama.tar.gz.sig", "browser_download_url": "https://example.com/a.sig"}],
        )
        assert res_cosign.verified is True and res_cosign.method == "cosign"

    # 2. skill_install.py: auto with .gemini subdirs, custom llama-mcp-setup dir, symlink & overwrite
    (tmp_path / ".gemini" / "config").mkdir(parents=True)
    (tmp_path / ".gemini" / "antigravity").mkdir(parents=True)
    auto_dests = _resolve_skill_destinations("auto", home_dir=tmp_path, cwd=tmp_path)
    assert len(auto_dests) == 3
    assert _resolve_skill_destinations(str(tmp_path / "llama-mcp-setup")) == [tmp_path / "llama-mcp-setup" / "SKILL.md"]
    skill_dir = tmp_path / "custom_skills"
    _install_skill(target=str(skill_dir), symlink=True, home_dir=tmp_path, cwd=tmp_path)
    _install_skill(target=str(skill_dir), symlink=False, home_dir=tmp_path, cwd=tmp_path)
    assert (skill_dir / "llama-mcp-setup" / "SKILL.md").is_file()

    # 3. config_cli.py: syntax error, missing [bridge], non-int port, missing models_ini, empty models.ini, missing model
    bad_ini = tmp_path / "bad.ini"
    bad_ini.write_text("not_a_section\n", encoding="utf-8")
    assert any("INI syntax error" in e for e in check_ini_file(bad_ini))

    br_ini = tmp_path / "bridge.ini"
    br_ini.write_text("[other]\nx = 1\n", encoding="utf-8")
    assert any("Missing required [bridge]" in e for e in check_ini_file(br_ini))

    br_ini.write_text("[bridge]\nport = abc\nmodels_ini = missing.ini\n", encoding="utf-8")
    errs = check_ini_file(br_ini)
    assert any("non-integer port" in e for e in errs)
    assert any("does not exist" in e for e in errs)

    m_ini = tmp_path / "models.ini"
    m_ini.write_text("[*]\n", encoding="utf-8")
    assert any("No preset sections" in e for e in check_ini_file(m_ini))

    m_ini.write_text("[digest]\nctx = 2048\n[coder]\nmodel = /nonexistent/m.gguf\n", encoding="utf-8")
    m_errs = check_ini_file(m_ini)
    assert any("missing required 'model'" in e for e in m_errs)
    assert any("file not found" in e for e in m_errs)


def test_service_install_prerequisites_and_system_bin_branches(tmp_path: Path, monkeypatch, capsys) -> None:
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.service_install import (
        _auto_install_llama_server,
        _check_hardware_prerequisites,
    )

    def _prof(vendor: str) -> SystemProfile:
        return SystemProfile(
            os_name="linux",
            arch="x86_64",
            gpu_vendor=vendor,
            gpu_name=vendor,
            vram_gb=8.0,
            compute_cap="8.9",
            distro_family="ubuntu",
            tier="8gb",
        )

    with (
        patch("llama_mcp_bridge.service_install.shutil.which", return_value=None),
        patch("llama_mcp_bridge.service_install.subprocess.run", return_value=MagicMock(returncode=1)),
    ):
        for v in ("nvidia", "amd", "intel", "apple"):
            _check_hardware_prerequisites(_prof(v), mode="source-hermetic")

    p = _prof("nvidia")
    _auto_install_llama_server(profile=p, workspace=tmp_path, mode="system-bin", dry_run=False, yes=True)
    assert "system-bin" in capsys.readouterr().out or not (tmp_path / "bin" / "llama-server").exists()
    _auto_install_llama_server(profile=p, workspace=tmp_path, mode="prebuilt", dry_run=True, yes=False)
    assert "dry-run" in capsys.readouterr().out.lower()
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    _auto_install_llama_server(profile=p, workspace=tmp_path, mode="prebuilt", yes=False, dry_run=False)
    assert not (tmp_path / "bin" / "llama-server").exists()


def test_diagnostics_and_installer_cli_branches(tmp_path: Path, monkeypatch) -> None:
    import struct
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.diagnostics import check_for_update, export_merged_config, run_selftest
    from llama_mcp_bridge.installer import main as install_main
    from llama_mcp_bridge.installer import ps_main

    # 1. diagnostics.py: check_for_update errors + tag parsing, export_merged_config missing, selftest --fix damaged
    with (
        patch("llama_mcp_bridge.diagnostics.subprocess.run", side_effect=FileNotFoundError("no git")),
        pytest.raises(RuntimeError, match="git ls-remote unavailable"),
    ):
        check_for_update()
    with (
        patch(
            "llama_mcp_bridge.diagnostics.subprocess.run",
            return_value=MagicMock(returncode=1, stdout="", stderr="fatal"),
        ),
        pytest.raises(RuntimeError, match="git ls-remote failed"),
    ):
        check_for_update()
    with patch(
        "llama_mcp_bridge.diagnostics.subprocess.run",
        return_value=MagicMock(returncode=0, stdout="badline\nsha1 refs/tags/v1.0.0^{}\nsha2 refs/tags/v99.0.0\n", stderr=""),
    ):
        _, latest, has_upd = check_for_update()
        assert latest == "v99.0.0" and has_upd is True

    with pytest.raises(FileNotFoundError):
        export_merged_config(tmp_path / "missing.ini")

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "bridge.ini").write_text(f"[bridge]\nworkspace = {ws}\nmodels_ini = {ws / 'models.ini'}\n", encoding="utf-8")
    (ws / "models.ini").write_text("not_a_section\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))
    with patch("shutil.which", return_value="/usr/bin/llama-server"):
        run_selftest(fix=True)
        assert (ws / "models.ini.bak").is_file()

    # 2. installer.py: ps_main with --dir & --json, --model-info (non-json), --import-ollama --dry-run
    monkeypatch.delenv("LLAMA_MCP_HOME", raising=False)
    monkeypatch.setattr("sys.argv", ["llama-mcp-ps", "--dir", str(ws), "--json"])
    with patch("llama_mcp_bridge.installer._ps_render") as mock_ps:
        ps_main(json_output=False)
        mock_ps.assert_called_once_with(json_output=True)

    gguf = ws / "m.gguf"
    key = b"general.architecture"
    val = b"llama"
    k2 = b"llama.block_count"
    gguf.write_bytes(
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
    (ws / "models.ini").write_text(f"[*]\n\n[digest]\nmodel = {gguf}\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["llama-mcp-install", "--dir", str(ws), "--model-info", "digest"])
    install_main()

    empty_ollama = tmp_path / "empty_ollama"
    empty_ollama.mkdir()
    monkeypatch.setattr(
        "sys.argv",
        ["llama-mcp-install", "--dir", str(ws), "--import-ollama", "--ollama-dir", str(empty_ollama), "--dry-run"],
    )
    install_main()

    monkeypatch.setattr("sys.argv", ["llama-mcp-install", "--dir", str(ws), "--export-config"])
    install_main()

    monkeypatch.setattr("sys.argv", ["llama-mcp-install", "--dir", str(ws), "--check-update"])
    with patch("llama_mcp_bridge.installer.check_for_update", return_value=("1.12.0", "v1.12.0", False)):
        install_main()

    monkeypatch.setattr("sys.argv", ["llama-mcp-install", "--dir", str(ws), "--regenerate-config", "--dry-run"])
    install_main()

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    with patch("llama_mcp_bridge.installer._ps_render") as mock_ps:
        ps_main(json_output=True)
        mock_ps.assert_called_once_with(json_output=True)

    monkeypatch.setattr("sys.argv", ["llama-mcp-install", "--dir", str(ws), "--no-prompt", "--dry-run"])
    with (
        patch("llama_mcp_bridge.installer._check_hardware_prerequisites"),
        patch("llama_mcp_bridge.installer._auto_install_llama_server"),
    ):
        install_main()

    monkeypatch.setattr("sys.argv", ["llama-mcp-install", "--dir", str(ws), "--no-prompt", "--register"])
    with (
        patch("llama_mcp_bridge.installer._check_hardware_prerequisites"),
        patch("llama_mcp_bridge.installer._auto_install_llama_server"),
        patch("llama_mcp_bridge.installer.register_global_workspace", return_value=tmp_path / "ptr"),
    ):
        install_main()


def test_wait_with_idle_countdown_windows_and_posix(tmp_path: Path, monkeypatch, capsys) -> None:
    import types
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.config import load_config
    from llama_mcp_bridge.diagnostics import _wait_with_idle_countdown, run_profile_benchmark

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert _wait_with_idle_countdown(0.1) is False

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdin.fileno", lambda: 0, raising=False)

    if sys.platform == "win32":
        # Windows (os.name == "nt") branch with stub msvcrt
        msvcrt_stub = types.SimpleNamespace(kbhit=MagicMock(side_effect=[True]), getch=MagicMock(return_value=b"a"))
        monkeypatch.setitem(sys.modules, "msvcrt", msvcrt_stub)
        with patch("llama_mcp_bridge.diagnostics.time.monotonic", side_effect=[0.0, 0.05]):
            assert _wait_with_idle_countdown(1.0) is True
        msvcrt_stub.getch.assert_called_once()

        msvcrt_timeout = types.SimpleNamespace(kbhit=MagicMock(return_value=False), getch=MagicMock())
        monkeypatch.setitem(sys.modules, "msvcrt", msvcrt_timeout)
        with (
            patch("llama_mcp_bridge.diagnostics.time.monotonic", side_effect=[0.0, 0.05, 2.0]),
            patch("llama_mcp_bridge.diagnostics.time.sleep"),
        ):
            assert _wait_with_idle_countdown(1.0) is False
    else:
        # POSIX (os.name == "posix") branch with stub termios/tty/select
        termios_stub = types.SimpleNamespace(
            TCSADRAIN=1,
            tcgetattr=MagicMock(return_value=[0]),
            tcsetattr=MagicMock(),
        )
        tty_stub = types.SimpleNamespace(setcbreak=MagicMock())
        monkeypatch.setitem(sys.modules, "termios", termios_stub)
        monkeypatch.setitem(sys.modules, "tty", tty_stub)
        with (
            patch("select.select", return_value=([0], [], [])),
            patch("os.read", return_value=b"x") as mock_read,
        ):
            assert _wait_with_idle_countdown(0.5) is True
            mock_read.assert_called_once_with(0, 32)
        with patch("select.select", return_value=([], [], [])):
            assert _wait_with_idle_countdown(0.5) is False

    # run_profile_benchmark missing models.ini & empty filtered presets
    ws = tmp_path / "prof_ws"
    ws.mkdir()
    (ws / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {ws}\nmodels_ini = {ws / 'models.ini'}\n",
        encoding="utf-8",
    )
    cfg = load_config(ws)
    with pytest.raises(FileNotFoundError, match="models.ini not found"):
        run_profile_benchmark(cfg)

    (ws / "models.ini").write_text("[*]\n\n[digest]\nmodel = m.gguf\n", encoding="utf-8")
    assert run_profile_benchmark(cfg, presets_filter=["nonexistent"]) == 1

    prof_resp = MagicMock(status_code=200)
    prof_resp.json.return_value = {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"completion_tokens": 10},
        "timings": {"predicted_per_second": 42.0, "predicted_n": 10},
    }
    with (
        patch("llama_mcp_bridge.diagnostics.LlamaSupervisor") as mock_sup,
        patch("llama_mcp_bridge.diagnostics.requests.post", return_value=prof_resp),
        patch("llama_mcp_bridge.diagnostics._wait_with_idle_countdown", return_value=False),
    ):
        mock_sup.return_value.ensure_running.return_value = True
        assert run_profile_benchmark(cfg, json_output=True, cooldown_s=0.0, quick=True, no_prompt=True) == 0

    import importlib.metadata

    from llama_mcp_bridge.installer import ps_main

    monkeypatch.setattr("sys.argv", ["llama-mcp-ps", "--dir", str(ws), "--json"])
    with (
        patch("llama_mcp_bridge.installer.importlib.metadata.version", side_effect=importlib.metadata.PackageNotFoundError),
        patch("llama_mcp_bridge.installer._ps_render") as mock_ps,
    ):
        ps_main(json_output=False)
        mock_ps.assert_called_once_with(json_output=True)

    from llama_mcp_bridge.installer import main as install_main

    for argv in (
        ["llama-mcp-install", "--dir", str(ws), "--unregister", "--dry-run"],
        ["llama-mcp-install", "--dir", str(ws), "--unregister"],
        ["llama-mcp-install", "--dir", str(ws), "--uninstall", "--dry-run"],
    ):
        monkeypatch.setattr("sys.argv", argv)
        with (
            patch("llama_mcp_bridge.installer.unregister_global_workspace", return_value=False),
            patch("llama_mcp_bridge.installer._uninstall_bridge") as mock_un,
        ):
            install_main()
            if "--uninstall" in argv:
                mock_un.assert_called_once_with(dry_run=True, yes=False, purge=False, json_output=False)

    from llama_mcp_bridge.client_config import _configure_client
    from llama_mcp_bridge.service_install import _uninstall_bridge

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    _uninstall_bridge(dry_run=False, yes=False)
    assert "aborting uninstall" in capsys.readouterr().out.lower()

    with (
        patch("llama_mcp_bridge.service_install.LlamaSupervisor"),
        patch("llama_mcp_bridge.service_install.subprocess.run", return_value=MagicMock(returncode=0, stdout="0 * * * * /bin/x # llama-mcp-bridge\n")) as mock_sub,
    ):
        _uninstall_bridge(dry_run=False, yes=True)
        if sys.platform.startswith("freebsd"):
            assert mock_sub.called

    (ws / "models.ini").write_text("[*]\n\n[embed]\nmodel = missing_embed.gguf\nmodalities_out = embedding\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["llama-mcp-install", "--dir", str(ws), "--doctor", "--json"])
    with pytest.raises(SystemExit):
        install_main()

    from llama_mcp_bridge.config import migrate_bridge_ini

    (ws / "bridge.ini").write_text(
        "[bridge]\nport = bad_int\ntimeout = 12.5\ninclude = *.py\ndefault_ignores = .git,node_modules\nllama_server_bin = llama-server\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLAMA_MCP_API_KEY", "k123")
    cfg2 = load_config(ws)
    assert cfg2.api_key == "k123" and "node_modules" in cfg2.default_ignores

    ok_miss, _ = migrate_bridge_ini(tmp_path / "missing_b.ini")
    assert ok_miss is False
    no_sec = tmp_path / "no_sec.ini"
    no_sec.write_text("[other]\n", encoding="utf-8")
    ok_ns, _ = migrate_bridge_ini(no_sec, dry_run=True)
    assert isinstance(ok_ns, bool)

    bad_cfg = tmp_path / "bad_claude.json"
    bad_cfg.write_text("{invalid json", encoding="utf-8")
    with patch("llama_mcp_bridge.installer._resolve_harness_config_paths", return_value=[bad_cfg]):
        _configure_client("claude-code", apply=True, dry_run=True)
        assert "dry-run" in capsys.readouterr().out.lower()
        _configure_client("claude-code", apply=True, dry_run=False)
        assert "invalid json" in capsys.readouterr().out.lower()

    from llama_mcp_bridge.installer import _free_disk_gb

    with patch("llama_mcp_bridge.installer.shutil.disk_usage", side_effect=OSError("disk err")):
        assert _free_disk_gb(ws) is None



def test_diagnostics_profile_non_json_and_error_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise run_profile_benchmark non-JSON output, empty presets, and error fallback."""
    from llama_mcp_bridge.config import BridgeConfig
    from llama_mcp_bridge.diagnostics import run_profile_benchmark

    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[digest]\n", encoding="utf-8")
    cfg = BridgeConfig(workspace=tmp_path, models_ini=models_ini)
    monkeypatch.setattr("llama_mcp_bridge.supervisor.LlamaSupervisor.ensure_running", lambda self, **_k: False)
    rc_empty = run_profile_benchmark(cfg, json_output=False)
    assert rc_empty == 1
    out = capsys.readouterr().out
    assert "failed to start" in out or "not running" in out


def test_installer_check_update_export_diff_and_model_info(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise installer.main --check-update, --export-config, --diff-config, and --model-info."""
    from llama_mcp_bridge import installer
    from llama_mcp_bridge.config import BridgeConfig

    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[digest]\nmodel = m.gguf\n", encoding="utf-8")
    cfg = BridgeConfig(workspace=tmp_path, models_ini=models_ini)
    monkeypatch.setattr("llama_mcp_bridge.installer.load_config", lambda: cfg)

    monkeypatch.setattr("llama_mcp_bridge.installer.check_for_update", lambda: ("1.0.0", "2.0.0", True))
    monkeypatch.setattr(sys, "argv", ["llama-mcp-install", "--check-update", "--json"])
    installer.main()
    assert '"update_available": true' in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["llama-mcp-install", "--check-update"])
    installer.main()
    assert "Update available: 1.0.0 -> 2.0.0" in capsys.readouterr().out

    monkeypatch.setattr("llama_mcp_bridge.installer.check_for_update", lambda: ("2.0.0", "2.0.0", False))
    monkeypatch.setattr(sys, "argv", ["llama-mcp-install", "--check-update"])
    installer.main()
    assert "Up to date (2.0.0)." in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["llama-mcp-install", "--export-config"])
    installer.main()
    assert "[digest]" in capsys.readouterr().out

    monkeypatch.setattr("llama_mcp_bridge.installer.diff_config_against_defaults", lambda *a, **k: "")
    monkeypatch.setattr(sys, "argv", ["llama-mcp-install", "--diff-config"])
    installer.main()
    assert "No differences" in capsys.readouterr().out

    monkeypatch.setattr("llama_mcp_bridge.installer.get_model_info", lambda *a, **k: {"preset": "digest", "flags": {"ctx": "8192"}, "gguf": {}})
    monkeypatch.setattr(sys, "argv", ["llama-mcp-install", "--model-info", "digest", "--json"])
    installer.main()
    assert '"preset": "digest"' in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["llama-mcp-install", "--model-info", "digest"])
    installer.main()
    assert "digest" in capsys.readouterr().out


def test_diagnostics_profile_http_errors_and_fallback_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise run_profile_benchmark HTTP 500s, RequestException, and missing completion_tokens fallback."""
    from types import SimpleNamespace

    import requests

    from llama_mcp_bridge.config import BridgeConfig
    from llama_mcp_bridge.diagnostics import run_profile_benchmark

    models_ini = tmp_path / "models.ini"
    models_ini.write_text(
        "[p_txt]\nmodalities_in = text\nmodalities_out = text\n"
        "[p_img]\nmodalities_in = text\nmodalities_out = image\n"
        "[p_aud]\nmodalities_in = text\nmodalities_out = audio\n",
        encoding="utf-8",
    )
    cfg = BridgeConfig(workspace=tmp_path, models_ini=models_ini)
    monkeypatch.setattr(
        "llama_mcp_bridge.diagnostics.LlamaSupervisor",
        lambda _c: SimpleNamespace(ensure_running=lambda: True),
    )

    call_n = {"n": 0}

    def _fake_post(_url: str, **_kw: object) -> SimpleNamespace:
        call_n["n"] += 1
        if call_n["n"] == 1:
            return SimpleNamespace(status_code=500, content=b"err")
        if call_n["n"] == 2:
            return SimpleNamespace(
                status_code=200,
                json=lambda: {"choices": [{"message": {"content": "one two three"}}]},
            )
        if call_n["n"] in (3, 4):
            return SimpleNamespace(status_code=503, content=b"err")
        raise requests.RequestException("boom")

    monkeypatch.setattr("llama_mcp_bridge.diagnostics.requests.post", _fake_post)
    rc = run_profile_benchmark(cfg, json_output=True, cooldown_s=0.0, quick=True, no_prompt=True)
    assert rc == 0


def test_metrics_server_healthz_404_and_bind_oserror(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise metrics.py /healthz, 404, and ThreadingHTTPServer OSError bind failure."""
    import urllib.error
    import urllib.request

    from llama_mcp_bridge import metrics

    monkeypatch.setattr(
        metrics,
        "ThreadingHTTPServer",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("addr in use")),
    )
    assert metrics.start_metrics_server(host="127.0.0.1", port=0) is None

    monkeypatch.undo()
    srv = metrics.start_metrics_server(host="127.0.0.1", port=0)
    assert srv is not None
    try:
        port = srv.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
            assert resp.status == 200
            assert b"ok" in resp.read()
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/unknown", timeout=2)
        assert exc_info.value.code == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_model_download_probe_fail_and_unknown_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise model_download.download_models_for_tier when probe fails (with HF alternatives) and when size is unknown."""
    from llama_mcp_bridge import model_download

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    specs = [
        {"preset": "digest", "filename": "missing-q4.gguf", "url": "https://example.com/missing.gguf", "size_gb": 0},
    ]
    monkeypatch.setattr("llama_mcp_bridge.installer.probe_model_metadata", lambda _u: (False, None, None))
    monkeypatch.setattr("llama_mcp_bridge.installer.search_hf_gguf_models", lambda _s, limit=3: [{"id": "alt/repo"}])
    res = model_download._download_spec_list(specs, models_dir)
    assert res is None
    out = capsys.readouterr().out
    assert "Suggested HF GGUF alternatives: alt/repo" in out


def test_client_config_unregister_dry_run_and_invalid_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise _cleanup_harness_mcp_configs skipping invalid JSON, non-dict JSON, missing local-ai, and dry_run."""
    from llama_mcp_bridge.client_config import _cleanup_harness_mcp_configs

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    cfg_dir = tmp_path / ".gemini" / "antigravity"
    cfg_dir.mkdir(parents=True)
    mcp_cfg = cfg_dir / "mcp_config.json"
    mcp_cfg.write_text("{bad json", encoding="utf-8")
    assert _cleanup_harness_mcp_configs(dry_run=True) == []

    mcp_cfg.write_text("[]", encoding="utf-8")
    assert _cleanup_harness_mcp_configs(dry_run=True) == []

    mcp_cfg.write_text('{"mcpServers": {"other": {}}}', encoding="utf-8")
    assert _cleanup_harness_mcp_configs(dry_run=True) == []

    mcp_cfg.write_text('{"mcpServers": {"local-ai": {"command": "x"}}}', encoding="utf-8")
    updated = _cleanup_harness_mcp_configs(dry_run=True)
    assert mcp_cfg in updated
    assert "[DRY-RUN] Would remove 'local-ai'" in capsys.readouterr().out


def test_diagnostics_profile_ram_spill_and_aligned_bars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise run_profile_benchmark aligned shared-scale bars, RAM-spill summary, and tuning prompt."""
    from types import SimpleNamespace

    from llama_mcp_bridge.config import BridgeConfig
    from llama_mcp_bridge.diagnostics import run_profile_benchmark

    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[coder-long]\nmodalities_in = text\nmodalities_out = text\n", encoding="utf-8")
    cfg = BridgeConfig(workspace=tmp_path, models_ini=models_ini)
    monkeypatch.setattr(
        "llama_mcp_bridge.diagnostics.LlamaSupervisor",
        lambda _c: SimpleNamespace(ensure_running=lambda: True),
    )

    call_n = {"n": 0}

    def _fake_post(_url: str, **_kw: object) -> SimpleNamespace:
        call_n["n"] += 1
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "usage": {"completion_tokens": 2},
                "timings": {"predicted_per_second": 40.0},
            },
        )

    # Force cold_load_s > 15s on pass 0 to trigger [RAM-SPILL]
    ticks = iter([0.0, 16.0, 20.0, 20.5, 21.0, 21.5])
    monkeypatch.setattr("llama_mcp_bridge.diagnostics.requests.post", _fake_post)
    monkeypatch.setattr("llama_mcp_bridge.diagnostics.time.perf_counter", lambda: next(ticks, 22.0))
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda _p="": "y")

    rc = run_profile_benchmark(cfg, json_output=False, cooldown_s=0.0, quick=True, no_prompt=False)
    assert rc == 0
    out = capsys.readouterr().out
    assert "[RAM-SPILL]" in out
    assert "System-RAM spill diagnostic summary:" in out
    assert models_ini.with_suffix(".ini.bak").is_file()


def test_uninstall_dry_run_and_purge_tiers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify --uninstall --dry-run, default safe tier, and --purge --yes."""
    from types import SimpleNamespace

    from llama_mcp_bridge.service_install import _uninstall_bridge

    ws = tmp_path / "ws"
    home = tmp_path / "home"
    models_dir = ws / "models"
    canon = models_dir / "canonical" / "qwen"
    canon.mkdir(parents=True)
    (canon / "model.gguf").write_bytes(b"gguf" * 10)
    (models_dir / "partial.gguf.part").write_bytes(b"part")
    (ws / "bin").mkdir(parents=True)
    (ws / "bin" / "llama-server").write_text("bin", encoding="utf-8")
    (ws / "bridge.ini").write_text("[bridge]\n", encoding="utf-8")
    (ws / "models.ini").write_text("[digest]\n", encoding="utf-8")
    (ws / "tools.ini").write_text("[custom_tools]\n", encoding="utf-8")
    (ws / "telemetry.json").write_text("{}", encoding="utf-8")
    (ws / "bridge.pid").write_text("1234", encoding="utf-8")
    (ws / "audit_chain.jsonl").write_text("{}\n", encoding="utf-8")
    (ws / "tenants" / "t1").mkdir(parents=True)

    desktop = home / ".local" / "share" / "applications" / "llama-mcp-gui.desktop"
    desktop.parent.mkdir(parents=True)
    desktop.write_text("[Desktop Entry]\n", encoding="utf-8")
    skill_md = home / ".claude" / "skills" / "llama-mcp-setup" / "SKILL.md"
    skill_md.parent.mkdir(parents=True)
    skill_md.write_text("# skill\n", encoding="utf-8")

    cfg = SimpleNamespace(workspace=str(ws), models_dir=str(models_dir), models_ini=str(ws / "models.ini"))
    monkeypatch.setattr("llama_mcp_bridge.service_install.load_config", lambda: cfg)
    monkeypatch.setattr("llama_mcp_bridge.service_install.LlamaSupervisor.stop", lambda _self: None)
    monkeypatch.setattr("llama_mcp_bridge.service_install.unregister_global_workspace", lambda **_kw: False)
    monkeypatch.setattr("llama_mcp_bridge.service_install._cleanup_harness_mcp_configs", lambda dry_run=False: [])
    monkeypatch.setattr("llama_mcp_bridge.service_install.shutil.which", lambda _cmd: None)
    monkeypatch.setattr(
        "llama_mcp_bridge.service_install.subprocess.run",
        lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout=""),
    )

    dry = _uninstall_bridge(
        dry_run=True,
        yes=False,
        purge=False,
        json_output=True,
        platform_override="linux",
        home_override=home,
        env_override={},
    )
    assert dry["dry_run"] is True
    assert dry["reclaimed_bytes"] > 0
    assert desktop.exists()
    assert (ws / "bin" / "llama-server").exists()
    capsys.readouterr()

    safe = _uninstall_bridge(
        dry_run=False,
        yes=True,
        purge=False,
        json_output=False,
        platform_override="linux",
        home_override=home,
        env_override={},
    )
    assert safe["aborted"] is False
    assert not desktop.exists()
    assert not skill_md.parent.exists()
    assert not (ws / "bin").exists()
    assert not (ws / "telemetry.json").exists()
    assert not (models_dir / "partial.gguf.part").exists()
    assert (canon / "model.gguf").exists()
    assert (ws / "bridge.ini").exists()
    assert (ws / "audit_chain.jsonl").exists()

    purged = _uninstall_bridge(
        dry_run=False,
        yes=True,
        purge=True,
        json_output=False,
        platform_override="linux",
        home_override=home,
        env_override={},
    )
    assert purged["purge"] is True
    assert not (ws / "bridge.ini").exists()
    assert not (ws / "audit_chain.jsonl").exists()
    assert not models_dir.exists()


def test_uninstall_cross_platform_launchers_and_services(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify macOS, Windows, and FreeBSD launcher/service cleanup via explicit platform overrides."""
    from types import SimpleNamespace

    from llama_mcp_bridge.service_install import _uninstall_bridge

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "models").mkdir()
    (ws / "models.ini").write_text("", encoding="utf-8")
    cfg = SimpleNamespace(workspace=str(ws), models_dir=str(ws / "models"), models_ini=str(ws / "models.ini"))
    monkeypatch.setattr("llama_mcp_bridge.service_install.load_config", lambda: cfg)
    monkeypatch.setattr("llama_mcp_bridge.service_install.LlamaSupervisor.stop", lambda _self: None)
    monkeypatch.setattr("llama_mcp_bridge.service_install.unregister_global_workspace", lambda **_kw: False)
    monkeypatch.setattr("llama_mcp_bridge.service_install._cleanup_harness_mcp_configs", lambda dry_run=False: [])
    monkeypatch.setattr("llama_mcp_bridge.service_install.shutil.which", lambda _cmd: None)

    calls: list[tuple[list[str], str | None]] = []

    def _fake_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append((list(cmd), kwargs.get("input")))
        if cmd[:2] == ["crontab", "-l"]:
            return SimpleNamespace(returncode=0, stdout="0 * * * * /usr/bin/true\n@reboot /bin/llama-mcp-bridge # llama-mcp-bridge\n")
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr("llama_mcp_bridge.service_install.subprocess.run", _fake_run)

    # macOS
    mac_home = tmp_path / "mac_home"
    app_dir = mac_home / "Applications" / "llama-mcp-gui.app"
    app_dir.mkdir(parents=True)
    plist = mac_home / "Library" / "LaunchAgents" / "com.oakhell.llama-mcp-bridge.plist"
    plist.parent.mkdir(parents=True)
    plist.write_text("<plist/>", encoding="utf-8")
    _uninstall_bridge(dry_run=False, yes=True, platform_override="darwin", home_override=mac_home, env_override={})
    assert not app_dir.exists()
    assert not plist.exists()
    assert any(c[0][:2] == ["launchctl", "bootout"] for c in calls)

    # Windows
    win_home = tmp_path / "win_home"
    appdata = win_home / "AppData" / "Roaming"
    localappdata = win_home / "AppData" / "Local"
    lnk = appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "llama-mcp-gui.lnk"
    ico = localappdata / "llama-mcp-gui" / "llama-mcp-gui.ico"
    lnk.parent.mkdir(parents=True)
    ico.parent.mkdir(parents=True)
    lnk.write_bytes(b"lnk")
    ico.write_bytes(b"ico")
    bat_file = ws / "start-llama-server.bat"
    bat_file.write_text("@echo off\n", encoding="utf-8")
    _uninstall_bridge(
        dry_run=False,
        yes=True,
        platform_override="win32",
        home_override=win_home,
        env_override={"APPDATA": str(appdata), "LOCALAPPDATA": str(localappdata)},
    )
    assert not lnk.exists()
    assert not ico.exists()
    assert not bat_file.exists()
    assert any(c[0][:4] == ["schtasks", "/Delete", "/TN", "llama-mcp-bridge"] for c in calls)

    # FreeBSD crontab
    bsd_home = tmp_path / "bsd_home"
    bsd_home.mkdir()
    _uninstall_bridge(dry_run=False, yes=True, platform_override="freebsd14", home_override=bsd_home, env_override={})
    assert any(c[0] == ["crontab", "-"] and c[1] == "0 * * * * /usr/bin/true\n" for c in calls)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux-only native systemd uninstall check")
def test_uninstall_linux_systemd_native(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Linux systemd unit removal natively without patching Path.exists."""
    from types import SimpleNamespace

    from llama_mcp_bridge.service_install import _uninstall_bridge

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "models").mkdir()
    (ws / "models.ini").write_text("", encoding="utf-8")
    cfg = SimpleNamespace(workspace=str(ws), models_dir=str(ws / "models"), models_ini=str(ws / "models.ini"))
    monkeypatch.setattr("llama_mcp_bridge.service_install.load_config", lambda: cfg)
    monkeypatch.setattr("llama_mcp_bridge.service_install.LlamaSupervisor.stop", lambda _self: None)
    monkeypatch.setattr("llama_mcp_bridge.service_install.unregister_global_workspace", lambda **_kw: False)
    monkeypatch.setattr("llama_mcp_bridge.service_install._cleanup_harness_mcp_configs", lambda dry_run=False: [])

    calls: list[list[str]] = []
    monkeypatch.setattr(
        "llama_mcp_bridge.service_install.subprocess.run",
        lambda cmd, **_kw: (calls.append(list(cmd)), SimpleNamespace(returncode=0, stdout=""))[1],
    )

    linux_home = tmp_path / "linux_home"
    unit_file = linux_home / ".config" / "systemd" / "user" / "llama-server.service"
    unit_file.parent.mkdir(parents=True)
    unit_file.write_text("[Unit]\n", encoding="utf-8")
    _uninstall_bridge(dry_run=False, yes=True, home_override=linux_home, env_override={})
    if Path("/run/systemd/system").exists():
        assert not unit_file.exists()
        assert any(c[:3] == ["systemctl", "--user", "disable"] for c in calls)
        assert any(c == ["systemctl", "--user", "daemon-reload"] for c in calls)


def test_render_systemd_unit_redacts_and_escapes_cross_platform(tmp_path: Path) -> None:
    """Verify _render_systemd_unit redacts API keys in preview and escapes % and $ cross-platform."""
    from types import SimpleNamespace

    from llama_mcp_bridge.service_install import _render_systemd_unit

    cfg = SimpleNamespace(workspace=str(tmp_path), host="127.0.0.1", port=8080, api_key="s%c$ret")
    preview = _render_systemd_unit(cfg, "/usr/bin/llama-server", tmp_path / "models.ini", redact_api_key=True)
    assert "--api-key <redacted>" in preview
    assert "s%c$ret" not in preview

    real = _render_systemd_unit(cfg, "/usr/bin/llama-server", tmp_path / "models.ini", redact_api_key=False)
    assert "s%%c$$ret" in real

    cfg_no_key = SimpleNamespace(workspace=str(tmp_path), host="127.0.0.1", port=8080, api_key="")
    plain = _render_systemd_unit(cfg_no_key, "/usr/bin/llama-server", tmp_path / "models.ini", redact_api_key=False)
    assert "--api-key" not in plain


def test_installer_verify_all_json_dry_run_service_and_bridge_ini_merge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify --verify-all --json emits one JSON document, --dry-run --install-service previews, and fresh bridge.ini merges."""
    import json as _json

    from llama_mcp_bridge.installer import main as installer_main

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    # 1. --verify-all --json emits valid single JSON including doctor status
    with (
        patch("llama_mcp_bridge.installer.verify_tier_models", return_value=[{"tier": "4gb", "filename": "m.gguf", "ok": True, "size_bytes": 100}]),
        patch("llama_mcp_bridge.installer._run_doctor", return_value=0),
        patch("sys.argv", ["llama-mcp-install", "--verify-all", "--json"]),
    ):
        with pytest.raises(SystemExit) as exc:
            installer_main()
        assert exc.value.code == 0
    parsed = _json.loads(capsys.readouterr().out)
    assert parsed["ok"] is True
    assert "doctor" in parsed

    # 1b. --verify-models --json emits valid JSON
    with (
        patch("llama_mcp_bridge.installer.verify_tier_models", return_value=[{"tier": "4gb", "filename": "m.gguf", "ok": True, "size_bytes": 100}]),
        patch("sys.argv", ["llama-mcp-install", "--verify-models", "--json"]),
    ):
        installer_main()
    parsed_vm = _json.loads(capsys.readouterr().out)
    assert parsed_vm["ok"] is True

    # 2. --dry-run --install-service calls _generate_service_file(True)
    svc_calls: list[bool] = []
    with (
        patch("llama_mcp_bridge.installer._find_llama_server", return_value="/usr/bin/llama-server"),
        patch("llama_mcp_bridge.installer._generate_service_file", side_effect=lambda dry: svc_calls.append(dry)),
        patch("sys.argv", ["llama-mcp-install", "--dry-run", "--install-service"]),
    ):
        installer_main()
    assert svc_calls == [True]

    # 3. _auto_install_llama_server creating bridge.ini still merges setup options
    def _fake_auto_install(_prof, _mode, home_dir: Path, *_a, **_kw) -> None:
        (home_dir / "bridge.ini").write_text("[bridge]\nllama_server_bin = /opt/llama-server\n", encoding="utf-8")

    with (
        patch("llama_mcp_bridge.installer._find_llama_server", return_value=None),
        patch("llama_mcp_bridge.installer._auto_install_llama_server", side_effect=_fake_auto_install),
        patch("sys.argv", ["llama-mcp-install", "--residency", "stingy", "--enterprise", "--yes"]),
    ):
        installer_main()
    b_text = (tmp_path / "bridge.ini").read_text(encoding="utf-8")
    assert "residency = stingy" in b_text
    assert "enterprise_mode = true" in b_text


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux-only systemd unit generation")
def test_generate_service_file_redacts_api_key_on_dry_run_and_escapes_dollar_on_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify _generate_service_file redacts API key in dry-run stdout and escapes $ as $$ in systemd unit."""
    from types import SimpleNamespace

    from llama_mcp_bridge import service_install

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()
    ini = ws / "models.ini"
    ini.write_text("[*]\n", encoding="utf-8")

    cfg = SimpleNamespace(
        workspace=str(ws),
        models_ini=str(ini),
        llama_server_bin="/usr/bin/llama-server",
        host="127.0.0.1",
        port=8080,
        api_key="sec$ret",
    )
    orig_exists = Path.exists

    def _fake_exists(self: Path) -> bool:
        if self == Path("/run/systemd/system"):
            return True
        return orig_exists(self)

    monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
    monkeypatch.setattr(Path, "exists", _fake_exists)
    monkeypatch.setattr("llama_mcp_bridge.service_install.load_config", lambda: cfg)
    monkeypatch.setattr("llama_mcp_bridge.service_install.shutil.which", lambda _n: "/usr/bin/systemctl")
    monkeypatch.setattr(
        "llama_mcp_bridge.service_install._find_llama_server",
        lambda *_a, **_k: Path("/usr/bin/llama-server"),
    )
    monkeypatch.setattr("llama_mcp_bridge.service_install.subprocess.run", lambda *_a, **_k: None)

    service_install._generate_service_file(dry_run=True)
    dry_out = capsys.readouterr().out
    assert "<redacted>" in dry_out
    assert "sec$ret" not in dry_out

    service_install._generate_service_file(dry_run=False)
    unit_text = (fake_home / ".config" / "systemd" / "user" / "llama-server.service").read_text(encoding="utf-8")
    assert "--api-key" in unit_text
    assert "sec$$ret" in unit_text


def test_service_install_archive_flatten_path_size_and_crontab_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover _extract_archive, _find_llama_server, _flatten_extracted_dir, _path_size_bytes, and _strip_crontab_entries."""
    import io
    import tarfile
    import zipfile
    from types import SimpleNamespace

    from llama_mcp_bridge.service_install import (
        _extract_archive,
        _find_llama_server,
        _flatten_extracted_dir,
        _path_size_bytes,
        _strip_crontab_entries,
    )

    dest = tmp_path / "extract_dest"
    dest.mkdir()

    # 1. _extract_archive: zip max_entries exceeded
    z_many = tmp_path / "many.zip"
    with zipfile.ZipFile(z_many, "w") as zf:
        zf.writestr("a.txt", "1")
        zf.writestr("b.txt", "2")
    with pytest.raises(ValueError, match="entry count"):
        _extract_archive(z_many, dest, max_entries=1)

    # 2. _extract_archive: zip symlink escaping dest_dir
    z_sym = tmp_path / "sym.zip"
    with zipfile.ZipFile(z_sym, "w") as zf:
        zi = zipfile.ZipInfo("escape_link")
        zi.external_attr = (0o120777 << 16)
        zf.writestr(zi, "../../etc/passwd")
    with pytest.raises(ValueError, match="Unsafe zip symlink"):
        _extract_archive(z_sym, dest)

    # 3. _extract_archive: tar max_entries and max_bytes exceeded
    t_many = tmp_path / "many.tar.gz"
    with tarfile.open(t_many, "w:gz") as tf:
        for name, data in (("a.txt", b"12345"), ("b.txt", b"67890")):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    with pytest.raises(ValueError, match="entry count"):
        _extract_archive(t_many, dest, max_entries=1)
    with pytest.raises(ValueError, match="uncompressed size"):
        _extract_archive(t_many, dest, max_bytes=4)

    # 4. _extract_archive: unsupported archive format
    bad_arch = tmp_path / "archive.rar"
    bad_arch.write_bytes(b"rar")
    with pytest.raises(ValueError, match="Unsupported archive format"):
        _extract_archive(bad_arch, dest)

    # 5. _find_llama_server: returns workspace/bin/<exe> when configured_bin is empty
    ws = tmp_path / "ws_bin"
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    local_bin = ws / "bin" / exe_name
    local_bin.parent.mkdir(parents=True)
    local_bin.write_bytes(b"bin")
    assert _find_llama_server(ws, "") == local_bin

    # 6. _flatten_extracted_dir: replaces pre-existing destination file and directory
    flat_root = tmp_path / "flat"
    nested = flat_root / "inner"
    (nested / "sub").mkdir(parents=True)
    (nested / "sub" / "new.txt").write_text("new", encoding="utf-8")
    (nested / "item.txt").write_text("fresh", encoding="utf-8")
    (nested / "target.bin").write_bytes(b"bin")
    # Pre-existing directory and file at flat_root
    (flat_root / "sub").mkdir()
    (flat_root / "sub" / "old.txt").write_text("old", encoding="utf-8")
    (flat_root / "item.txt").write_text("stale", encoding="utf-8")
    _flatten_extracted_dir(flat_root, "target.bin")
    assert (flat_root / "item.txt").read_text(encoding="utf-8") == "fresh"
    assert (flat_root / "sub" / "new.txt").is_file()

    # 7. _path_size_bytes: missing path and lstat OSError on file & dir entry
    assert _path_size_bytes(tmp_path / "does_not_exist") == 0
    f_stat = tmp_path / "f_stat.txt"
    f_stat.write_text("hello", encoding="utf-8")
    with (
        patch.object(Path, "is_symlink", return_value=False),
        patch.object(Path, "is_file", return_value=True),
        patch.object(Path, "lstat", side_effect=OSError("stat err")),
    ):
        assert _path_size_bytes(f_stat) == 0
    with (
        patch.object(Path, "is_symlink", return_value=False),
        patch.object(Path, "is_file", return_value=False),
        patch.object(Path, "is_dir", return_value=True),
        patch.object(Path, "lstat", side_effect=OSError("stat err")),
    ):
        assert _path_size_bytes(tmp_path) == 0

    # 8. _strip_crontab_entries: no bridge entries and sole entry -> crontab -r
    cron_calls: list[list[str]] = []

    def _fake_cron_none(cmd: list[str], **_kw: object) -> SimpleNamespace:
        cron_calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="0 * * * * /usr/bin/true\n")

    monkeypatch.setattr("llama_mcp_bridge.service_install.subprocess.run", _fake_cron_none)
    assert _strip_crontab_entries(dry_run=False) == []

    def _fake_cron_sole(cmd: list[str], **_kw: object) -> SimpleNamespace:
        cron_calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="@reboot /bin/x # llama-mcp-bridge\n")

    monkeypatch.setattr("llama_mcp_bridge.service_install.subprocess.run", _fake_cron_sole)
    assert _strip_crontab_entries(dry_run=False) == ["crontab:@reboot"]
    assert ["crontab", "-r"] in cron_calls


def test_uninstall_bridge_json_confirm_stop_error_and_gui_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cover _collect_transient_paths logs/, --json abort/complete, Confirm.ask cancel, stop OSError, and GUI cleanup."""
    from types import SimpleNamespace

    from llama_mcp_bridge.service_install import _uninstall_bridge

    ws = tmp_path / "ws_un"
    (ws / "models").mkdir(parents=True)
    (ws / "logs").mkdir(parents=True)
    (ws / "logs" / "app.log").write_text("log", encoding="utf-8")
    (ws / "models.ini").write_text("", encoding="utf-8")
    cfg = SimpleNamespace(workspace=str(ws), models_dir=str(ws / "models"), models_ini=str(ws / "models.ini"))

    monkeypatch.setattr("llama_mcp_bridge.service_install.load_config", lambda: cfg)
    monkeypatch.setattr("llama_mcp_bridge.service_install.unregister_global_workspace", lambda **_kw: False)
    monkeypatch.setattr("llama_mcp_bridge.service_install._cleanup_harness_mcp_configs", lambda dry_run=False: [])
    monkeypatch.setattr("llama_mcp_bridge.service_install.remove_installed_skills", lambda **_kw: [])

    # 1. Non-TTY with json_output=True -> aborted JSON
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    res_nontty = _uninstall_bridge(dry_run=False, yes=False, json_output=True, home_override=tmp_path)
    assert res_nontty["aborted"] is True
    assert json.loads(capsys.readouterr().out)["aborted"] is True
    assert any(p.endswith("app.log") for p in res_nontty["removed_paths"])

    # 2. Interactive TTY Confirm.ask=False (both text and json_output=True)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    with patch("llama_mcp_bridge.service_install.Confirm.ask", return_value=False):
        res_cancel_txt = _uninstall_bridge(dry_run=False, yes=False, json_output=False, home_override=tmp_path)
        assert res_cancel_txt["aborted"] is True
        assert "Uninstall cancelled." in capsys.readouterr().out

        res_cancel_json = _uninstall_bridge(dry_run=False, yes=False, json_output=True, home_override=tmp_path)
        assert res_cancel_json["aborted"] is True
        assert json.loads(capsys.readouterr().out)["aborted"] is True

    # 3. yes=True with stop() raising OSError, llama-mcp-gui present, and json_output=True
    sub_calls: list[list[str]] = []
    monkeypatch.setattr(
        "llama_mcp_bridge.service_install.LlamaSupervisor.stop",
        lambda _self: (_ for _ in ()).throw(OSError("stop failed")),
    )
    monkeypatch.setattr(
        "llama_mcp_bridge.service_install.shutil.which",
        lambda cmd: "/usr/bin/llama-mcp-gui" if cmd == "llama-mcp-gui" else None,
    )
    monkeypatch.setattr(
        "llama_mcp_bridge.service_install.subprocess.run",
        lambda cmd, **_kw: (sub_calls.append(list(cmd)), SimpleNamespace(returncode=0, stdout=""))[1],
    )
    res_done = _uninstall_bridge(dry_run=False, yes=True, json_output=True, home_override=tmp_path)
    assert res_done["aborted"] is False
    assert json.loads(capsys.readouterr().out)["aborted"] is False
    assert ["llama-mcp-gui", "--uninstall-desktop"] in sub_calls
