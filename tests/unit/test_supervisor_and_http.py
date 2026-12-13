"""Consolidated domain unit tests."""

from __future__ import annotations

# --- Merged from test_supervisor_spawn_args.py ---
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.presets import resolve_residency_settings
from llama_mcp_bridge.supervisor import LlamaSupervisor, create_supervisor


@pytest.mark.parametrize(
    ("tier", "residency"),
    [
        ("8gb", "stingy"),
        ("8gb", "moderate"),
        ("16gb", "moderate"),
        ("16gb", "snappy"),
        ("24gb+", "snappy"),
    ],
)
def test_start_server_passes_host_port_models_and_residency(
    tmp_path: Path,
    tier: str,
    residency: str,
) -> None:
    """_start_server() must forward --host, --port, --models-preset, --models-dir, and tier+residency."""
    expected_sleep, expected_max = resolve_residency_settings(tier, residency)
    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[*]\n", encoding="utf-8")
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    cfg = BridgeConfig(
        workspace=str(tmp_path),
        host="127.0.0.1",
        port=8099,
        models_ini=str(models_ini),
        models_dir=str(models_dir),
        residency=residency,
        llama_server_bin="llama-server",
    )
    sup = LlamaSupervisor(cfg)
    mock_proc = MagicMock(pid=12345)
    with (
        patch("llama_mcp_bridge.hardware.detect_hardware", return_value=SimpleNamespace(tier=tier)),
        patch("llama_mcp_bridge.supervisor.subprocess.Popen", return_value=mock_proc) as popen,
    ):
        assert sup._start_server() is True

    cmd = popen.call_args.args[0]
    assert "--host" in cmd and cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert "--port" in cmd and cmd[cmd.index("--port") + 1] == "8099"
    assert "--models-preset" in cmd and cmd[cmd.index("--models-preset") + 1] == str(
        tmp_path / ".cache" / "models.server.ini"
    )
    assert "--models-dir" in cmd and cmd[cmd.index("--models-dir") + 1] == str(models_dir)
    assert "--models-max" in cmd and cmd[cmd.index("--models-max") + 1] == str(expected_max)
    assert "--sleep-idle-seconds" in cmd and cmd[cmd.index("--sleep-idle-seconds") + 1] == str(expected_sleep)

def test_create_supervisor_forwards_models_and_residency(tmp_path: Path) -> None:
    """create_supervisor() must forward models_ini, models_dir, and residency to _start_server()."""
    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[*]\n", encoding="utf-8")
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    sup = create_supervisor(
        host="127.0.0.1",
        port=8081,
        models_ini=str(models_ini),
        models_dir=str(models_dir),
        residency="snappy",
    )
    mock_proc = MagicMock(pid=54321)
    with (
        patch.dict("os.environ", {"LLAMA_MCP_HOME": str(tmp_path)}),
        patch("llama_mcp_bridge.hardware.detect_hardware", return_value=SimpleNamespace(tier="24gb+")),
        patch("llama_mcp_bridge.supervisor.subprocess.Popen", return_value=mock_proc) as popen,
    ):
        assert sup._start_server() is True

    cmd = popen.call_args.args[0]
    assert "--models-preset" in cmd
    assert "--models-dir" in cmd
    assert "--models-max" in cmd and cmd[cmd.index("--models-max") + 1] == "3"

def test_start_server_omits_nonexistent_models_paths(tmp_path: Path) -> None:
    """Non-existent models_ini / models_dir paths must be omitted cleanly."""
    cfg = BridgeConfig(
        workspace=str(tmp_path),
        models_ini=str(tmp_path / "missing.ini"),
        models_dir=str(tmp_path / "missing_dir"),
        residency="moderate",
    )
    sup = LlamaSupervisor(cfg)
    mock_proc = MagicMock(pid=999)
    with (
        patch("llama_mcp_bridge.hardware.detect_hardware", return_value=SimpleNamespace(tier="8gb")),
        patch("llama_mcp_bridge.supervisor.subprocess.Popen", return_value=mock_proc) as popen,
    ):
        assert sup._start_server() is True

    cmd = popen.call_args.args[0]
    assert "--models-preset" not in cmd
    assert "--models-dir" not in cmd
    assert "--host" in cmd
    assert "--port" in cmd

def test_bridge_ini_arbitrary_models_max_and_sleep_idle_overrides(tmp_path: Path) -> None:
    """bridge.ini models_max and sleep_idle_seconds must override residency defaults."""
    from llama_mcp_bridge.config import _CONFIG_CACHE, load_config

    _CONFIG_CACHE.clear()
    (tmp_path / "bridge.ini").write_text(
        "[bridge]\nresidency = stingy\nmodels_max = 5\nsleep_idle_seconds = 1800\n",
        encoding="utf-8",
    )
    cfg = load_config(tmp_path)
    assert cfg.models_max == 5
    assert cfg.sleep_idle_seconds == 1800

    sup = LlamaSupervisor(cfg)
    mock_proc = MagicMock(pid=777)
    with (
        patch("llama_mcp_bridge.hardware.detect_hardware", return_value=SimpleNamespace(tier="8gb")),
        patch("llama_mcp_bridge.supervisor.subprocess.Popen", return_value=mock_proc) as popen,
    ):
        assert sup._start_server() is True

    cmd = popen.call_args.args[0]
    assert cmd[cmd.index("--models-max") + 1] == "5"
    assert cmd[cmd.index("--sleep-idle-seconds") + 1] == "1800"

def test_fresh_bridge_ini_writes_llama_server_bin_schema_and_commented_defaults(
    tmp_path: Path,
) -> None:
    """B23: Fresh bridge.ini generation writes llama_server_bin, schema_version=1, and commented defaults."""
    from llama_mcp_bridge.config import CURRENT_SCHEMA_VERSION, load_config
    from llama_mcp_bridge.installer import _run_tui_wizard

    bin_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    bin_path = tmp_path / "bin" / bin_name
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    bin_path.write_text("#!/bin/sh\n", encoding="utf-8")
    (tmp_path / "models").mkdir(exist_ok=True)

    profile = SimpleNamespace(
        os_name="linux",
        arch="x86_64",
        gpu_vendor="nvidia",
        backend="cuda",
        vram_gb=8.0,
        ram_gb=32.0,
        tier="8gb",
        recommended_mode="system-bin",
    )
    with (
        patch.dict("os.environ", {"LLAMA_MCP_HOME": str(tmp_path)}),
        patch("llama_mcp_bridge.installer.detect_hardware", return_value=profile),
        patch("llama_mcp_bridge.installer._find_llama_server", return_value=str(bin_path)),
        patch("llama_mcp_bridge.models_cli.select_presets_interactive", return_value=["digest"]),
        patch("llama_mcp_bridge.installer.Prompt.ask", side_effect=[str(tmp_path), str(tmp_path / "models"), "moderate"]),
        patch("llama_mcp_bridge.installer.Confirm.ask", side_effect=lambda q, **kw: "Proceed" in q),
    ):
        _run_tui_wizard()

    ini_text = (tmp_path / "bridge.ini").read_text(encoding="utf-8")
    assert f"schema_version = {CURRENT_SCHEMA_VERSION}" in ini_text
    assert f"llama_server_bin = {bin_path}" in ini_text
    for key in ("# host = 127.0.0.1", "# port = 8080", "# auto_spawn = true", "# models_max = 0"):
        assert key in ini_text
    cfg = load_config(tmp_path)
    assert cfg.schema_version == CURRENT_SCHEMA_VERSION
    assert cfg.llama_server_bin == str(bin_path)

def test_b18_ensure_running_releases_lock_during_poll_and_b19_metal_oom(tmp_path: Path) -> None:
    """B18: ensure_running() must not hold _lock during _poll_until_healthy(); B19: bare metal is not OOM."""
    from llama_mcp_bridge.supervisor import classify_inference_error

    cfg = BridgeConfig(workspace=str(tmp_path), auto_spawn=True)
    sup = LlamaSupervisor(cfg)

    lock_held_during_poll = []

    def _fake_poll() -> bool:
        acquired = sup._lock.acquire(blocking=False)
        lock_held_during_poll.append(not acquired)
        if acquired:
            sup._lock.release()
        return True

    with (
        patch.object(sup, "_check_health", return_value=False),
        patch.object(sup, "_ensure_process_exists", return_value=True),
        patch.object(sup, "_poll_until_healthy", side_effect=_fake_poll),
    ):
        assert sup.ensure_running() is True

    assert lock_held_during_poll == [False]

    profile = SimpleNamespace(tier="8gb")
    is_oom_shader, _ = classify_inference_error(
        RuntimeError("500"), "ggml_metal: shader compilation failed", "coder", profile, "moderate"
    )
    assert is_oom_shader is False
    is_oom_real, _ = classify_inference_error(
        RuntimeError("500"), "metal: out of memory", "coder", profile, "moderate"
    )
    assert is_oom_real is True

def test_b20_check_and_reload_models_ini_stat_cache(tmp_path: Path) -> None:
    """B20: check_and_reload_models_ini() caches by (st_mtime_ns, st_size) under _TOOL_REG_LOCK."""
    from llama_mcp_bridge import bridge
    from llama_mcp_bridge.config import _CONFIG_CACHE

    _CONFIG_CACHE.clear()
    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[*]\n[digest]\nmodel = a.gguf\n", encoding="utf-8")
    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nmodels_ini = {models_ini}\n", encoding="utf-8"
    )
    bridge._MODELS_INI_STATE = None
    bridge._MODELS_INI_STAT_CACHE = None

    with patch.dict("os.environ", {"LLAMA_MCP_HOME": str(tmp_path)}):
        assert bridge.check_and_reload_models_ini() is False
        assert bridge.check_and_reload_models_ini() is False
        assert bridge._MODELS_INI_STAT_CACHE is not None


# --- Merged from test_lifecycle.py ---

from llama_mcp_bridge import bridge
from llama_mcp_bridge.supervisor import ModelLeaseTracker


def test_f27_lease_tracker_cap_eviction_extend_and_release() -> None:
    """F27: ModelLeaseTracker enforces models_max, evicts oldest unleased, extends warm, and releases."""
    tracker = ModelLeaseTracker()
    evicted: list[str] = []

    def _unload(name: str) -> bool:
        evicted.append(name)
        return True

    # Acquire slot 1 with 0s lease (immediately expired/unleased)
    ok, _ = tracker.acquire_or_extend(
        "digest", models_max=1, idle_timeout_s=0, loaded_models=set(), unload_fn=_unload
    )
    assert ok is True

    # Extend warm model without reload
    ok2, msg2 = tracker.acquire_or_extend(
        "digest", models_max=1, idle_timeout_s=60, loaded_models={"digest"}, unload_fn=_unload
    )
    assert ok2 is True and "Extended lease" in msg2

    # Active unexpired lease blocks eviction
    ok3, msg3 = tracker.acquire_or_extend(
        "coder", models_max=1, idle_timeout_s=60, loaded_models={"digest"}, unload_fn=_unload
    )
    assert ok3 is False and "unexpired leases" in msg3

    # Release cancels lease, allowing eviction if still in loaded_models
    tracker.release("digest")
    ok4, _ = tracker.acquire_or_extend(
        "coder", models_max=1, idle_timeout_s=60, loaded_models={"digest"}, unload_fn=_unload
    )
    assert ok4 is True and evicted == ["digest"]

def test_f27_lifecycle_mcp_tools_have_annotations() -> None:
    """F27: warmup_model and unload_model expose ToolAnnotations and Field descriptions."""
    import asyncio
    import importlib

    importlib.reload(bridge)
    tools = asyncio.run(bridge.mcp.list_tools())
    by_name = {t.name: t for t in tools}
    for name in ("warmup_model", "unload_model"):
        assert name in by_name
        ann = by_name[name].annotations
        assert ann is not None
        assert ann.idempotent_hint is True
        assert ann.open_world_hint is False

def test_f27_lifecycle_tools_preserved_across_register_configured_tools(tmp_path: Path) -> None:
    """warmup_model and unload_model must remain in local_provider._components after tool refresh."""
    from unittest.mock import patch

    from llama_mcp_bridge.config import _CONFIG_CACHE

    _CONFIG_CACHE.clear()
    (tmp_path / "bridge.ini").write_text("[bridge]\nschema_version = 1\n", encoding="utf-8")
    with patch.dict("os.environ", {"LLAMA_MCP_HOME": str(tmp_path)}):
        bridge._register_configured_tools()

    components = bridge.mcp.local_provider._components
    assert any(k.startswith("tool:warmup_model") for k in components)
    assert any(k.startswith("tool:unload_model") for k in components)


# --- Merged from test_v160_http_resilience.py ---

import requests

from llama_mcp_bridge.http_resilience import (
    build_auth_headers,
    post_json_with_error_classification,
)
from llama_mcp_bridge.supervisor import classify_inference_error


def test_build_auth_headers_variants_and_immutability() -> None:
    """build_auth_headers handles None, empty, non-empty api_key, and extra without mutating caller dict."""
    assert build_auth_headers(None) == {}
    assert build_auth_headers("") == {}
    assert build_auth_headers("secret-123") == {"Authorization": "Bearer secret-123"}

    extra = {"Content-Type": "application/json"}
    merged = build_auth_headers("secret-123", extra=extra)
    assert merged == {
        "Content-Type": "application/json",
        "Authorization": "Bearer secret-123",
    }
    assert extra == {"Content-Type": "application/json"}

def test_post_json_with_error_classification_oom_timeout_and_connection() -> None:
    """post_json_with_error_classification routes transport errors through classify_inference_error."""
    profile = SimpleNamespace(tier="8gb")

    # 1. Timeout
    def raise_timeout(*args, **kwargs):
        raise requests.exceptions.ReadTimeout("timed out")

    resp, err = post_json_with_error_classification(
        "http://127.0.0.1:8080/v1/chat/completions",
        {"model": "digest"},
        classifier=lambda exc: classify_inference_error(exc, "", "digest", profile, "stingy"),
        post_fn=raise_timeout,
    )
    assert resp is None
    assert err is not None
    is_oom, diag = err
    assert is_oom is False
    assert "timed out" in diag.lower() or "timeout" in diag.lower()

    # 2. Connection error with OOM stderr tail
    def raise_conn(*args, **kwargs):
        raise requests.exceptions.ConnectionError("connection reset")

    resp2, err2 = post_json_with_error_classification(
        "http://127.0.0.1:8080/v1/chat/completions",
        {"model": "coder"},
        classifier=lambda exc: classify_inference_error(exc, "CUDA out of memory", "coder", profile, "stingy"),
        post_fn=raise_conn,
    )
    assert resp2 is None
    assert err2 is not None
    assert err2[0] is True


# --- Merged from test_v012_features.py ---
import asyncio
import threading
import urllib.request

import pytest

from llama_mcp_bridge.bridge import (
    _register_configured_tools,
    _start_progress_heartbeat,
    ask_preset,
    check_and_reload_models_ini,
    mcp,
    query_llama,
    run_warmup,
)
from llama_mcp_bridge.config import load_config
from llama_mcp_bridge.metrics import BridgeMetrics, start_metrics_server
from llama_mcp_bridge.paths import (
    list_named_workspaces,
    read_named_workspace,
    register_named_workspace,
    resolve_workspace,
)
from llama_mcp_bridge.signing import verify_release_signature


def _setup_workspace(tmp_path: Path, bridge_extra: str = "", models_extra: str = "") -> Path:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    (ws / "models.ini").write_text(
        "[*]\nparallel = 2\n\n[digest]\nmodel = m.gguf\n\n[coder]\nmodel = c.gguf\n" + models_extra,
        encoding="utf-8",
    )
    (ws / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {ws}\nmodels_ini = {ws / 'models.ini'}\n" + bridge_extra,
        encoding="utf-8",
    )
    return ws

def test_f1_streaming_sse_assembly_and_hygiene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _setup_workspace(tmp_path)
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    sse_lines = [
        "event: ping",
        "data: {not-valid-json}",
        'data: {"choices": [{"delta": {"content": "<think>plan</think>"}}]}',
        'data: {"choices": [{"delta": {"content": "Hello "}}]}',
        'data: {"choices": [{"delta": {"content": "stream!"}}]}',
        "data: [DONE]",
    ]
    mock_resp = MagicMock(status_code=200)
    mock_resp.iter_lines.return_value = iter(sse_lines)

    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", return_value=True),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=mock_resp) as mock_post,
    ):
        out = ask_preset(preset="digest", prompt="say hi", stream=True)

    assert out == "Hello stream!"
    assert mock_post.call_args.kwargs["json"]["stream"] is True
    assert mock_post.call_args.kwargs["stream"] is True

    # HTTP 500 during streaming still classifies OOM/error cleanly
    err_resp = MagicMock(status_code=500, text="server error")
    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", return_value=True),
        patch("llama_mcp_bridge.bridge.LlamaSupervisor.get_stderr_tail", return_value="cudaMalloc failed: out of memory"),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=err_resp),
    ):
        err_out = ask_preset(preset="digest", prompt="say hi", stream=True)
    assert "out of memory" in err_out.lower() or "oom" in err_out.lower()

def test_f2_hot_reload_models_ini_emits_list_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _setup_workspace(tmp_path)
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))
    _register_configured_tools(mcp)

    # Modify models.ini to add a new custom preset
    (ws / "models.ini").write_text(
        "[*]\nparallel = 1\n\n[digest]\nmodel = m.gguf\n\n[extra_tool]\nmodel = e.gguf\n",
        encoding="utf-8",
    )
    mock_session = MagicMock()
    mock_session.send_tool_list_changed = MagicMock(return_value=None)
    mock_ctx = MagicMock(session=mock_session)

    reloaded = check_and_reload_models_ini(ctx=mock_ctx, target_mcp=mcp)
    assert reloaded is True
    mock_session.send_tool_list_changed.assert_called_once()
    tools = asyncio.run(mcp.list_tools())
    assert {t.name for t in tools} == {
        "get_bridge_status",
        "ask_preset",
                "search_files",
        "warmup_model",
        "unload_model",
    }

def test_f7_progress_heartbeat_emits_after_threshold() -> None:
    calls: list[dict[str, object]] = []

    def _report(progress: float, total: float | None = None, message: str = "") -> None:
        calls.append({"progress": progress, "total": total, "message": message})

    ctx = MagicMock(report_progress=_report)
    stop_event = threading.Event()
    t = _start_progress_heartbeat(ctx, stop_event, threshold_s=0.01)
    assert t is not None
    t.join(timeout=0.5)
    stop_event.set()
    assert len(calls) >= 1
    assert calls[0]["progress"] == 10
    assert "Local inference running" in str(calls[0]["message"])

def test_f12_api_key_spawn_and_bearer_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _setup_workspace(tmp_path, bridge_extra="api_key = secret-token-123\n")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    cfg = load_config()
    assert cfg.api_key == "secret-token-123"

    sup = LlamaSupervisor(cfg)
    mock_proc = MagicMock(pid=999, stderr=None)
    with patch("llama_mcp_bridge.supervisor.subprocess.Popen", return_value=mock_proc) as mock_popen:
        assert sup._start_server() is True
    cmd = mock_popen.call_args.args[0]
    assert "--api-key" in cmd
    assert "secret-token-123" in cmd

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"choices": [{"message": {"content": "authed"}}]}
    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", return_value=True),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=mock_resp) as mock_post,
    ):
        out = query_llama("digest", "", "hi")
    assert out == "authed"
    assert mock_post.call_args.kwargs["headers"] == {"Authorization": "Bearer secret-token-123"}

def test_f13_metrics_prometheus_scrape_endpoint() -> None:
    metrics = BridgeMetrics()
    metrics.record_request("digest", "ok", 0.42)
    metrics.record_model_load("digest")
    metrics.record_oom("coder")

    srv = start_metrics_server(0, metrics=metrics, host="127.0.0.1")
    port = srv.server_address[1]
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=3) as resp:
            body = resp.read().decode("utf-8")
        assert 'llama_mcp_requests_total{preset="digest",status="ok"} 1' in body
        assert 'llama_mcp_model_loads_total{preset="digest"} 1' in body
        assert 'llama_mcp_oom_events_total{preset="coder"} 1' in body
    finally:
        srv.shutdown()
        srv.server_close()

def test_f14_allowed_presets_filtering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _setup_workspace(tmp_path, bridge_extra="allowed_presets = digest\n")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    registered = _register_configured_tools(mcp)
    assert registered == ["digest"]
    assert "ask_coder" not in registered

    denied = ask_preset("coder", "hello")
    assert "Access denied" in denied

def test_f15_named_workspace_registration_and_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    ws_work = tmp_path / "work_ai"
    ws_work.mkdir()
    monkeypatch.delenv("LLAMA_MCP_HOME", raising=False)
    monkeypatch.delenv("LLAMA_MCP_WORKSPACE", raising=False)

    with patch("llama_mcp_bridge.paths.Path.home", return_value=fake_home):
        register_named_workspace("work", ws_work, platform_name="linux")
        assert read_named_workspace("work", platform_name="linux") == ws_work.resolve()
        assert list_named_workspaces(platform_name="linux") == {"work": ws_work.resolve()}
        assert resolve_workspace(platform_name="linux", workspace_name="work") == ws_work.resolve()
        assert resolve_workspace(platform_name="linux", workspace_name="nonexistent") == fake_home / ".llama-mcp-bridge"

def test_f17_run_warmup_preloads_presets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _setup_workspace(tmp_path, bridge_extra="warmup_presets = digest,coder\n")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))
    cfg = load_config()

    mock_resp = MagicMock(status_code=200)
    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", return_value=True),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=mock_resp) as mock_post,
    ):
        warmed = run_warmup(cfg)
    assert warmed == ["digest", "coder"]
    assert mock_post.call_count == 2
    assert mock_post.call_args.kwargs["json"]["max_tokens"] == 1

def test_f20_verify_release_signature_paths(tmp_path: Path) -> None:
    archive = tmp_path / "llama-bin.tar.gz"
    archive.write_bytes(b"archive-bytes")
    assets = [{"name": "llama-bin.tar.gz.sig", "browser_download_url": "https://example.com/a.sig"}]

    # Disabled
    res_skip = verify_release_signature(archive, assets, verify_signatures=False)
    assert res_skip.method == "skipped"

    # Missing upstream signature asset -> warning, verified=False
    res_none = verify_release_signature(archive, [], verify_signatures=True)
    assert res_none.verified is False and res_none.method == "none"

    # Missing cosign/gpg binary -> warning, verified=False
    with patch("llama_mcp_bridge.signing.shutil.which", return_value=None):
        res_tool = verify_release_signature(archive, assets, verify_signatures=True)
    assert res_tool.verified is False and res_tool.method == "missing-tool"

    # Valid signature via gpg
    mock_dl = MagicMock()
    mock_dl.__enter__.return_value = mock_dl
    mock_dl.read.return_value = b"sigdata"
    with (
        patch("llama_mcp_bridge.signing.shutil.which", side_effect=lambda b: "/usr/bin/gpg" if b == "gpg" else None),
        patch("llama_mcp_bridge.signing.urllib.request.urlopen", return_value=mock_dl),
        patch("llama_mcp_bridge.signing.subprocess.run", return_value=MagicMock(returncode=0)),
    ):
        res_ok = verify_release_signature(archive, assets, verify_signatures=True)
    assert res_ok.verified is True and res_ok.method == "gpg"

    # Mismatch raises RuntimeError
    with (
        patch("llama_mcp_bridge.signing.shutil.which", side_effect=lambda b: "/usr/bin/gpg" if b == "gpg" else None),
        patch("llama_mcp_bridge.signing.urllib.request.urlopen", return_value=mock_dl),
        patch("llama_mcp_bridge.signing.subprocess.run", return_value=MagicMock(returncode=1, stderr="BADSIG")),
        pytest.raises(RuntimeError, match="FAILED"),
    ):
        verify_release_signature(archive, assets, verify_signatures=True)

def test_f22_per_call_timeout_s_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _setup_workspace(tmp_path)
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"choices": [{"message": {"content": "fast"}}]}
    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", return_value=True),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=mock_resp) as mock_post,
    ):
        out = ask_preset(preset="digest", prompt="hi", timeout_s=12.5)
    assert out == "fast"
    assert mock_post.call_args.kwargs["timeout"] == 12.5

    # timeout_s=0 falls back to preset default (90.0)
    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", return_value=True),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=mock_resp) as mock_post2,
    ):
        ask_preset(preset="digest", prompt="hi", timeout_s=0)
    assert mock_post2.call_args.kwargs["timeout"] == 90.0


# --- Merged from test_v090_hardening.py ---
import io
import json
import tarfile
import zipfile

import pytest


def test_t1_select_llama_release_asset_amd_rocm():
    from llama_mcp_bridge.hardware import SystemProfile
    from llama_mcp_bridge.installer import _select_llama_release_asset

    amd = SystemProfile("linux", "x86_64", "amd", "RX 7900", 24.0, "", "ubuntu", "24gb+")
    assets = [
        {"name": "llama-b1-bin-ubuntu-vulkan-x64.tar.gz", "browser_download_url": "https://x/v.tgz"},
        {"name": "llama-b1-bin-ubuntu-rocm-x64.tar.gz", "browser_download_url": "https://x/r.tgz"},
    ]
    sel = _select_llama_release_asset(assets, amd)
    assert sel is not None
    assert "rocm" in sel["name"]

def test_t2_detect_hardware_bsd():
    from llama_mcp_bridge.hardware import detect_hardware

    with (
        patch("platform.system", return_value="FreeBSD"),
        patch("platform.machine", return_value="amd64"),
        patch("llama_mcp_bridge.hardware._probe_nvidia", return_value=("RTX 3070", 8.0, "sm_86")),
    ):
        prof = detect_hardware()
    assert prof.os_name == "freebsd"
    assert prof.gpu_vendor == "nvidia"
    assert prof.tier == "8gb"

def test_t3_probe_windows_wmi_64bit_registry_over_4gb():
    from llama_mcp_bridge.hardware import _probe_windows_wmi

    sixteen_gb = str(16 * 1024**3)
    with patch(
        "subprocess.run",
        return_value=MagicMock(returncode=0, stdout=f"AMD Radeon RX 7800 XT,{sixteen_gb}\n"),
    ):
        res = _probe_windows_wmi()
    assert res == ("amd", "AMD Radeon RX 7800 XT", 16.0)

def test_t4_t5_t6_m7_extract_archive_security_bounds(tmp_path: Path):
    from llama_mcp_bridge.installer import _extract_archive

    # T4: Zip Slip path traversal
    bad_zip = tmp_path / "slip.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../evil.txt", "pwn")
    with pytest.raises(ValueError, match="traversal"):
        _extract_archive(bad_zip, tmp_path / "out1")

    # T4: Tar path traversal
    bad_tar = tmp_path / "slip.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        info = tarfile.TarInfo("../../evil.txt")
        info.size = 3
        tf.addfile(info, io.BytesIO(b"pwn"))
    with pytest.raises(ValueError, match="traversal"):
        _extract_archive(bad_tar, tmp_path / "out2")

    # T5: Max bytes / max entries
    big_zip = tmp_path / "big.zip"
    with zipfile.ZipFile(big_zip, "w") as zf:
        zf.writestr("a.txt", "1234567890")
    with pytest.raises(ValueError, match="exceeds limit"):
        _extract_archive(big_zip, tmp_path / "out3", max_bytes=5)

    # T6 / M7: Symlink escape
    sym_tar = tmp_path / "sym.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tf:
        s = tarfile.TarInfo("escape")
        s.type = tarfile.SYMTYPE
        s.linkname = "../../etc/passwd"
        tf.addfile(s)
    with pytest.raises(ValueError, match="outside dest_dir"):
        _extract_archive(sym_tar, tmp_path / "out4")

def test_t7_remove_models_from_ini_ignores_traversal_paths(tmp_path: Path):
    from llama_mcp_bridge.presets import remove_models_from_ini

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    outside = tmp_path / "secret.gguf"
    outside.write_bytes(b"keep")
    ini = tmp_path / "models.ini"
    ini.write_text(f"[custom]\nmodel = {outside}\n", encoding="utf-8")

    deleted = remove_models_from_ini(ini, ["custom"], models_dir, delete_files=True)
    assert deleted == []
    assert outside.exists()

def test_t8_register_configured_tools_idempotent(monkeypatch, tmp_path: Path):
    from fastmcp import FastMCP

    from llama_mcp_bridge.bridge import _register_configured_tools, ask_preset, get_bridge_status

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    (tmp_path / "models.ini").write_text("[*]\nmodels-max = 1\n\n[digest]\nmodel = d.gguf\n", encoding="utf-8")
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nmodels_ini = {tmp_path / 'models.ini'}\n", encoding="utf-8")

    srv = FastMCP("t8")
    srv.tool()(get_bridge_status)
    srv.tool()(ask_preset)
    first = _register_configured_tools(target_mcp=srv)
    second = _register_configured_tools(target_mcp=srv)
    assert first == second == ["digest"]

def test_t9_configure_client_apply_handles_list_json(monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.installer import _configure_client

    home = tmp_path / "home"
    cfg = home / ".cursor" / "mcp.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("[]", encoding="utf-8")

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path / "ws"))
    with (
        patch("llama_mcp_bridge.installer.Path.home", return_value=home),
        patch("llama_mcp_bridge.installer._resolve_bridge_command", return_value="/bin/llama-mcp-bridge"),
    ):
        _configure_client("cursor", apply=True)

    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert data["mcpServers"]["local-ai"]["command"] == "/bin/llama-mcp-bridge"

def test_t10_probe_model_metadata_timeout():
    from llama_mcp_bridge.presets import probe_model_metadata

    with patch("llama_mcp_bridge.presets.urllib.request.urlopen", side_effect=TimeoutError("timed out")):
        ok, size, sha = probe_model_metadata("https://huggingface.co/test/m.gguf", timeout=0.1)
    assert (ok, size, sha) == (False, None, None)

def test_t11_find_llama_server_missing_configured_bin(tmp_path: Path):
    from llama_mcp_bridge.installer import _find_llama_server

    with patch("llama_mcp_bridge.installer.shutil.which", return_value=None):
        assert _find_llama_server(tmp_path, str(tmp_path / "missing-bin")) is None

def test_t15_query_llama_missing_models_ini_at_runtime(monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.bridge import query_llama

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nmodels_ini = {tmp_path / 'deleted.ini'}\n", encoding="utf-8")

    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running"),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=ok_resp),
    ):
        assert query_llama("digest", "sys", "hi") == "ok"

def test_t20_m10_run_doctor_auto_spawn_false_and_version_check(capsys, monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.installer import _run_doctor

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    (tmp_path / "bridge.ini").write_text("[bridge]\nauto_spawn = false\n", encoding="utf-8")
    (tmp_path / "models.ini").write_text("[*]\nmodels-max = 1\n", encoding="utf-8")
    fake_bin = tmp_path / "bin" / "llama-server"
    fake_bin.parent.mkdir()
    fake_bin.write_bytes(b"#!/bin/sh\nexit 0\n")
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
        rc = _run_doctor()
    out = capsys.readouterr().out
    assert rc == 0
    assert "WARN" in out
    assert "Standby" not in out

    with (
        patch("llama_mcp_bridge.installer._find_llama_server", return_value=str(fake_bin)),
        patch("llama_mcp_bridge.installer.subprocess.run", side_effect=OSError("bad exe")),
        patch("llama_mcp_bridge.supervisor.LlamaSupervisor._check_health", return_value=False),
    ):
        assert _run_doctor() == 1

def test_s5_crontab_rejects_relative_or_missing_binary(tmp_path: Path):
    from llama_mcp_bridge.installer import _install_reboot_crontab

    with pytest.raises(ValueError, match="existing absolute path"):
        _install_reboot_crontab("llama-server", str(tmp_path / "models.ini"), "127.0.0.1", 8080, dry_run=False)

def test_install_reboot_crontab_dry_run_without_binary(capsys, monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.installer import _generate_service_file

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    with (
        patch("llama_mcp_bridge.installer.sys.platform", "freebsd14"),
        patch("llama_mcp_bridge.installer.shutil.which", return_value=None),
    ):
        _generate_service_file(dry_run=True)
        out = capsys.readouterr().out
        assert "[DRY-RUN] Would install crontab entry:" in out

        with pytest.raises(ValueError, match="existing absolute path"):
            _generate_service_file(dry_run=False)


# --- Merged from test_v108_hardening.py ---

import subprocess

import pytest

from llama_mcp_bridge import client_config, discovery, hardware, hygiene, paths, presets
from llama_mcp_bridge.http_resilience import CircuitBreakerOpenError, ResilientHttpClient
from llama_mcp_bridge.supervisor import LlamaServerConfig


def test_lease_tracker_evicts_multiple_and_rolls_back() -> None:
    tracker = ModelLeaseTracker()
    loaded = {"m1", "m2"}
    unloaded: list[str] = []

    def _unload(name: str) -> bool:
        unloaded.append(name)
        return True

    ok, _ = tracker.acquire_or_extend(
        "m3",
        models_max=1,
        idle_timeout_s=60,
        loaded_models=loaded,
        unload_fn=_unload,
    )
    assert ok is True
    assert unloaded == ["m1", "m2"]
    assert loaded == set()

def test_supervisor_ensure_running_health_first_short_circuit(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = LlamaServerConfig(auto_spawn=False)
    sup = LlamaSupervisor(cfg)
    monkeypatch.setattr(sup, "_check_health", lambda: True)
    assert sup.ensure_running() is True

def test_supervisor_poll_until_healthy_fail_fast_on_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = LlamaServerConfig(max_retries=5, poll_interval_seconds=1.0)
    sup = LlamaSupervisor(cfg)
    sup._process = MagicMock()
    monkeypatch.setattr(sup, "_check_health", lambda: False)
    monkeypatch.setattr(sup, "_is_process_running", lambda: False)
    assert sup._poll_until_healthy() is False
    assert "exited" in sup._health_status.error_message.lower()

def test_clean_mcp_output_respects_include_audit_notice() -> None:
    raw = "<think>" + ("reasoning " * 40) + "</think>\nFinal answer."
    with_notice = hygiene.clean_mcp_output(raw, include_audit_notice=True)
    without_notice = hygiene.clean_mcp_output(raw, include_audit_notice=False)
    assert "[System Notice:" in with_notice
    assert "[System Notice:" not in without_notice
    assert without_notice == "Final answer."

def test_discovery_posix_glob_and_chunk_files(tmp_path: Path) -> None:
    assert discovery._matches_any_pattern("sub\\dir\\file.py", {"sub/dir/*.py"}) is True
    f1 = tmp_path / "a.py"
    f2 = tmp_path / "b.py"
    f1.write_text("x = 1\n" * 100, encoding="utf-8")
    f2.write_text("y = 2\n" * 100, encoding="utf-8")
    chunks, err = discovery.chunk_files_for_budget("summarise", [str(f1), str(f2)], token_budget=150)
    assert err is None
    assert len(chunks) >= 2

def test_hardware_intel_pci_filter_ignores_non_display(monkeypatch: pytest.MonkeyPatch) -> None:
    res = SimpleNamespace(returncode=0, stdout="00:1f.0 ISA bridge [0601]: Intel Corporation [8086:a305]\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: res)
    assert hardware._probe_intel_or_vulkan() is None

def test_client_config_refuses_jsonc_overwrite_and_supports_zed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData" / "Roaming"))
    zed_dir = (
        tmp_path / "AppData" / "Roaming" / "Zed"
        if sys.platform == "win32"
        else tmp_path / ".config" / "zed"
    )
    zed_dir.mkdir(parents=True)
    cfg_file = zed_dir / "settings.json"
    original = "// JSONC comment\n{ invalid json }\n"
    cfg_file.write_text(original, encoding="utf-8")
    client_config._configure_client("zed", apply=True, dry_run=False)
    assert cfg_file.read_text(encoding="utf-8") == original

    cfg_file.write_text("{}\n", encoding="utf-8")
    client_config._configure_client("zed", apply=True, dry_run=False)
    data = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert "context_servers" in data
    assert "local-ai" in data["context_servers"]

def test_circuit_breaker_open_handled_in_presets(monkeypatch: pytest.MonkeyPatch) -> None:
    client = ResilientHttpClient(max_retries=0)
    monkeypatch.setattr(
        presets.DEFAULT_HTTP_CLIENT,
        "urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(CircuitBreakerOpenError("open")),
    )
    assert presets.probe_model_metadata("https://example.com/a.gguf") == (False, None, None)
    assert presets.search_hf_gguf_models("qwen") == []
    assert client is not None

def test_prune_unreferenced_models_cleans_corrupt_and_broken_symlink(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "a.gguf.part.corrupt").write_bytes(b"bad")
    broken = models_dir / "broken.gguf"
    broken.symlink_to(tmp_path / "missing.gguf")
    pruned = presets.prune_unreferenced_models(tmp_path / "models.ini", models_dir, dry_run=False)
    assert "a.gguf.part.corrupt" in pruned
    assert "broken.gguf" in pruned

def test_paths_rejects_traversal_and_special_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    with pytest.raises(ValueError):
        paths.register_named_workspace("..", tmp_path)
    with pytest.raises(ValueError):
        paths.register_named_workspace("bad/name", tmp_path)
    assert paths.read_named_workspace("..") is None


# --- Merged from test_v111_patch.py ---
import configparser

import pytest

from llama_mcp_bridge import models_cli


def test_v111_migrate_layout_moves_shared_to_underscore_shared_and_refuses_online_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    shared_gguf = models_dir / "shared.gguf"
    shared_gguf.write_bytes(b"GGUF")
    solo_gguf = models_dir / "digest.gguf"
    solo_gguf.write_bytes(b"GGUF")
    ini = tmp_path / "models.ini"
    ini.write_text(
        f"[coder]\nmodel = {shared_gguf}\n\n[coder-long]\nmodel = {shared_gguf}\n\n[digest]\nmodel = {solo_gguf}\n",
        encoding="utf-8",
    )
    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nmodels_dir = {models_dir}\nmodels_ini = {ini}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    with (
        patch.object(LlamaSupervisor, "_check_health", return_value=True),
        patch("sys.argv", ["llama-mcp-models", "migrate-layout", "--dry-run"]),
        pytest.raises(SystemExit) as exc_info,
    ):
        models_cli.main()
    assert exc_info.value.code == 1
    assert "ONLINE" in capsys.readouterr().out

    moves = presets.migrate_models_layout(ini, models_dir, dry_run=False)
    assert len(moves) == 5
    assert (models_dir / "canonical" / "shared" / "shared.gguf").is_file()
    assert (models_dir / "canonical" / "digest" / "digest.gguf").is_file()
    assert (models_dir / "coder" / "shared.gguf").is_symlink()
    assert (models_dir / "coder-long" / "shared.gguf").is_symlink()
    assert (models_dir / "digest" / "digest.gguf").is_symlink()
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(ini, encoding="utf-8")
    assert cp.get("coder", "model") == str(models_dir / "coder" / "shared.gguf")
    assert cp.get("coder-long", "model") == str(models_dir / "coder-long" / "shared.gguf")
    assert cp.get("digest", "model") == str(models_dir / "digest" / "digest.gguf")

def test_v111_migrate_layout_symlink_oserror_falls_back_to_hardlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    shared_gguf = models_dir / "shared.gguf"
    shared_gguf.write_bytes(b"GGUF")
    ini = tmp_path / "models.ini"
    ini.write_text(f"[p1]\nmodel = {shared_gguf}\n\n[p2]\nmodel = {shared_gguf}\n", encoding="utf-8")

    def _fail_symlink(*_a: object, **_kw: object) -> None:
        raise OSError("SeCreateSymbolicLinkPrivilege required")

    monkeypatch.setattr(presets.os, "symlink", _fail_symlink)
    moves = presets.migrate_models_layout(ini, models_dir, dry_run=False)
    assert len(moves) == 3
    canon_file = models_dir / "canonical" / "shared" / "shared.gguf"
    p1_file = models_dir / "p1" / "shared.gguf"
    p2_file = models_dir / "p2" / "shared.gguf"
    assert canon_file.is_file()
    assert p1_file.is_file()
    assert p2_file.is_file()
    assert not p2_file.is_symlink()
    assert canon_file.stat().st_ino == p2_file.stat().st_ino

def test_v111_bridge_cli_rejects_unknown_flag_and_supports_stop_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nworkspace = {tmp_path}\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    with (
        patch("sys.argv", ["llama-mcp-bridge", "--unknown-flag"]),
        pytest.raises(SystemExit) as exc_info,
    ):
        bridge.main()
    assert exc_info.value.code == 2

    with (
        patch("sys.argv", ["llama-mcp-bridge", "--stop"]),
        patch.object(LlamaSupervisor, "stop") as mock_stop,
    ):
        bridge.main()
    mock_stop.assert_called_once()
    assert "Stopped managed llama-server" in capsys.readouterr().out

    with (
        patch("sys.argv", ["llama-mcp-bridge", "--status"]),
        patch.object(
            LlamaSupervisor,
            "get_status",
            return_value={"healthy": False, "residency": "moderate", "tier": "8gb"},
        ),
    ):
        bridge.main()
    assert "State: STANDBY" in capsys.readouterr().out

def test_v120_reference_counted_removal_preserves_shared_canonical_until_last(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    shared_gguf = models_dir / "shared.gguf"
    shared_gguf.write_bytes(b"GGUF")
    ini = tmp_path / "models.ini"
    ini.write_text(f"[coder]\nmodel = {shared_gguf}\n\n[coder-long]\nmodel = {shared_gguf}\n", encoding="utf-8")

    presets.migrate_models_layout(ini, models_dir, dry_run=False)
    canon = models_dir / "canonical" / "shared" / "shared.gguf"
    assert canon.is_file()

    # Remove coder -> coder-long still references canonical file
    presets.remove_models_from_ini(ini, ["coder"], models_dir, delete_files=True)
    assert not (models_dir / "coder").exists()
    assert canon.is_file()
    assert (models_dir / "coder-long" / "shared.gguf").is_symlink()

    # Remove coder-long -> zero references left, canonical file and directory deleted
    presets.remove_models_from_ini(ini, ["coder-long"], models_dir, delete_files=True)
    assert not canon.exists()
    assert not (models_dir / "canonical").exists()

def test_v120_supervisor_stop_warns_when_externally_managed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from llama_mcp_bridge.config import BridgeConfig

    sup = LlamaSupervisor(BridgeConfig(workspace=str(tmp_path)))
    with patch.object(sup, "_check_health", return_value=True):
        ok = sup.stop()
    assert ok is False
    assert "externally managed" in capsys.readouterr().out

def test_v120_migrate_v111_layout_with_sibling_symlink(tmp_path: Path) -> None:
    import os

    models_dir = tmp_path / "models"
    (models_dir / "coder").mkdir(parents=True)
    (models_dir / "coder-long").mkdir(parents=True)
    coder_file = models_dir / "coder" / "shared.gguf"
    coder_file.write_bytes(b"GGUF")
    sibling_link = models_dir / "coder-long" / "shared.gguf"
    os.symlink(os.path.relpath(coder_file, sibling_link.parent), sibling_link)

    ini = tmp_path / "models.ini"
    ini.write_text(
        f"[coder]\nmodel = {coder_file}\n\n[coder-long]\nmodel = {sibling_link}\n",
        encoding="utf-8",
    )

    presets.migrate_models_layout(ini, models_dir, dry_run=False)
    canon = models_dir / "canonical" / "shared" / "shared.gguf"
    assert canon.is_file()
    assert (models_dir / "coder" / "shared.gguf").is_symlink()
    assert (models_dir / "coder-long" / "shared.gguf").is_symlink()
    assert (models_dir / "coder" / "shared.gguf").resolve() == canon.resolve()
    assert (models_dir / "coder-long" / "shared.gguf").resolve() == canon.resolve()



def test_model_lease_tracker_eviction_and_release() -> None:
    """Exercise ModelLeaseTracker acquire_or_extend, eviction when full, and release."""
    from llama_mcp_bridge.supervisor import ModelLeaseTracker

    tracker = ModelLeaseTracker()
    ok1, _ = tracker.acquire_or_extend("digest", models_max=1, idle_timeout_s=60, loaded_models=set(), unload_fn=lambda _: True)
    assert ok1 is True

    # Extending existing lease succeeds
    ok2, _ = tracker.acquire_or_extend("digest", models_max=1, idle_timeout_s=120, loaded_models={"digest"}, unload_fn=lambda _: True)
    assert ok2 is True

    # Full with active lease -> fails
    ok3, msg3 = tracker.acquire_or_extend("coder", models_max=1, idle_timeout_s=60, loaded_models={"digest"}, unload_fn=lambda _: True)
    assert ok3 is False
    assert "lease" in msg3.lower() or "slot" in msg3.lower() or "full" in msg3.lower()

    tracker.release("digest")
    # Now unleased loaded model can be evicted
    ok4, _ = tracker.acquire_or_extend("coder", models_max=1, idle_timeout_s=60, loaded_models={"digest"}, unload_fn=lambda _: True)
    assert ok4 is True


def test_supervisor_status_when_stopped_and_missing_binary(tmp_path: Path) -> None:
    """Exercise LlamaSupervisor.get_status() and ensure_running() when binary is missing."""
    from unittest.mock import patch

    from llama_mcp_bridge.supervisor import LlamaServerConfig, LlamaSupervisor

    cfg = LlamaServerConfig(
        models_ini=tmp_path / "models.ini",
        host="127.0.0.1",
        port=18080,
    )
    sup = LlamaSupervisor(cfg)
    status = sup.get_status()
    assert isinstance(status, dict)
    with (
        patch.object(sup, "_check_health", return_value=False),
        patch("llama_mcp_bridge.supervisor.subprocess.Popen", side_effect=FileNotFoundError("no binary")),
    ):
        assert sup.ensure_running() is False


def test_supervisor_start_overrides_oserror_and_stderr_tail(tmp_path: Path) -> None:
    """Cover models_max/sleep_idle_seconds overrides, Popen OSError, and get_stderr_tail branches."""
    from unittest.mock import patch

    from llama_mcp_bridge.config import BridgeConfig
    from llama_mcp_bridge.supervisor import LlamaSupervisor

    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[*]\n\n[digest]\nmodel = /tmp/d.gguf\n", encoding="utf-8")
    cfg = BridgeConfig(
        workspace=str(tmp_path),
        models_ini=str(models_ini),
        llama_server_bin="llama-server",
        host="127.0.0.1",
        port=18081,
        models_max=2,
        sleep_idle_seconds=30,
    )
    sup = LlamaSupervisor(cfg)
    with patch("subprocess.Popen", side_effect=OSError("boom")):
        assert sup.ensure_running() is False
        assert "Failed to start server" in sup._health_status.error_message

    log_file = tmp_path / "llama-server.log"
    log_file.write_text("line1\nline2\n", encoding="utf-8")
    sup._log_path = log_file
    assert "line2" in sup.get_stderr_tail()

    sup._stderr_tail.append("tail_line")
    assert "tail_line" in sup.get_stderr_tail()


def test_supervisor_wait_for_healthy_and_ensure_running_branches(tmp_path: Path) -> None:
    """Cover _wait_for_healthy success/timeout, _ensure_process_exists, and ensure_running branches."""
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.config import BridgeConfig
    from llama_mcp_bridge.supervisor import LlamaSupervisor

    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[*]\n\n[digest]\nmodel = /tmp/d.gguf\n", encoding="utf-8")
    cfg = BridgeConfig(workspace=str(tmp_path), models_ini=str(models_ini), host="127.0.0.1", port=18082, auto_spawn=False)
    sup = LlamaSupervisor(cfg)

    with patch.object(sup, "_check_health", return_value=True):
        assert sup._poll_until_healthy() is True
        assert sup._health_status.is_healthy is True

    sup.config.startup_timeout_seconds = 0.0
    with (
        patch.object(sup, "_check_health", return_value=False),
        patch("llama_mcp_bridge.supervisor.time.sleep"),
    ):
        assert sup._poll_until_healthy() is False
        assert "failed to become healthy" in sup._health_status.error_message

    sup._process = MagicMock(poll=MagicMock(return_value=None))
    assert sup._ensure_process_exists() is True

    sup._health_status.is_healthy = True
    assert sup.ensure_running() is True

    sup._health_status.is_healthy = False
    with patch.object(sup, "_check_health", return_value=False):
        assert sup.ensure_running() is False
        assert "Auto-spawn is disabled" in sup._health_status.error_message

    with patch.object(sup, "stop") as m_stop_ctx:
        with sup as entered:
            assert entered is sup
        m_stop_ctx.assert_called_once()

    with patch.object(sup, "stop") as m_stop_r, patch.object(sup, "ensure_running", return_value=True) as m_ens_r:
        assert sup.restart() is True
        m_stop_r.assert_called_once()
        m_ens_r.assert_called_once()

    import subprocess

    proc = MagicMock(pid=99999)
    proc.poll.return_value = None
    proc.wait.side_effect = [subprocess.TimeoutExpired("llama-server", 10), 0]
    sup._process = proc
    sup._running = True
    with patch("os.killpg", create=True) as m_killpg:
        assert sup.stop() is True
        if sys.platform != "win32":
            assert m_killpg.call_count == 2

    pid_file = tmp_path / "llama-server.pid"
    pid_file.write_text("99999", encoding="utf-8")
    sup._process = None
    with patch("os.kill") as m_kill:
        assert sup.stop() is True
        m_kill.assert_called_once()
        assert not pid_file.exists()


def test_supervisor_stop_refuses_non_llama_cmdline_and_restart_propagates_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify stop() refuses to kill an unrelated PID via /proc cmdline and restart() propagates stop() failure."""
    import os
    from unittest.mock import patch

    from llama_mcp_bridge.config import BridgeConfig
    from llama_mcp_bridge.supervisor import LlamaSupervisor

    cfg = BridgeConfig(workspace=str(tmp_path), models_ini=str(tmp_path / "models.ini"), port=19999)
    sup = LlamaSupervisor(cfg)
    pid_path = tmp_path / "llama-server.pid"
    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    monkeypatch.setattr(sup, "_check_health", lambda: False)
    fake_proc_cmdline = Path(f"/proc/{os.getpid()}/cmdline")
    orig_is_file = Path.is_file
    orig_read_bytes = Path.read_bytes

    def _fake_is_file(self: Path) -> bool:
        if self == fake_proc_cmdline:
            return True
        return orig_is_file(self)

    def _fake_read_bytes(self: Path) -> bytes:
        if self == fake_proc_cmdline:
            return b"/usr/bin/python3\x00pytest\x00"
        return orig_read_bytes(self)

    with (
        patch.object(Path, "is_file", _fake_is_file),
        patch.object(Path, "read_bytes", _fake_read_bytes),
    ):
        assert sup.stop() is False
    assert not pid_path.exists()
    assert sup.get_process_id() is None
    assert sup.get_health_status().is_healthy is False

    # restart() returns False when stop() fails
    monkeypatch.setattr(sup, "stop", lambda: False)
    assert sup.restart() is False


def test_model_lease_tracker_generation_prevents_stale_release() -> None:
    """Verify ModelLeaseTracker.release() ignores stale generations after a concurrent lease extension."""
    from llama_mcp_bridge.supervisor import ModelLeaseTracker

    tracker = ModelLeaseTracker()
    loaded: set[str] = set()
    ok, _ = tracker.acquire_or_extend(
        "digest", models_max=2, idle_timeout_s=60, loaded_models=loaded, unload_fn=lambda _m: True
    )
    assert ok is True
    gen1 = tracker.get_generation("digest")
    loaded.add("digest")

    ok2, _ = tracker.acquire_or_extend(
        "digest", models_max=2, idle_timeout_s=60, loaded_models=loaded, unload_fn=lambda _m: True
    )
    assert ok2 is True
    gen2 = tracker.get_generation("digest")
    assert gen2 > gen1

    # Stale generation release must not drop the fresh lease
    tracker.release("digest", expected_generation=gen1)
    assert "digest" in tracker._leases

    # Matching generation release clears the lease
    tracker.release("digest", expected_generation=gen2)
    assert "digest" not in tracker._leases

    # Atomic acquire_or_extend_with_generation returns the exact generation under lock
    ok3, _, gen3 = tracker.acquire_or_extend_with_generation(
        "digest", models_max=2, idle_timeout_s=60, loaded_models=loaded, unload_fn=lambda _m: True
    )
    assert ok3 is True
    assert gen3 == tracker.get_generation("digest")
    assert gen3 > gen2
