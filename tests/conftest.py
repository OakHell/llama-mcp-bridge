"""Shared pytest fixtures for llama-mcp-bridge."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def workspace_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create an isolated temporary workspace and point LLAMA_MCP_HOME to it."""
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "models").mkdir(exist_ok=True)
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))
    return ws


@pytest.fixture(autouse=True)
def _isolate_host_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate every test from host ~/.llama-mcp-bridge and LLAMA_MCP_* env vars."""
    fake_home = tmp_path / "host_home"
    fake_home.mkdir(parents=True, exist_ok=True)
    fake_ws = tmp_path / "host_ws"
    (fake_ws / "models").mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(fake_home / ".config"))
    monkeypatch.setenv("APPDATA", str(fake_home / "AppData" / "Roaming"))
    monkeypatch.setenv("LLAMA_MCP_HOME", str(fake_ws))

    for var in (
        "LLAMA_MCP_WORKSPACE",
        "LLAMA_MCP_CONFIG",
        "LLAMA_MCP_MODELS_INI",
        "LLAMA_MCP_BRIDGE_INI",
        "LLAMA_MCP_ENTERPRISE",
        "LLAMA_MCP_TENANT",
        "LLAMA_MCP_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def _reset_global_singletons():
    """Reset module-level caches and singletons between tests."""
    yield
    from llama_mcp_bridge import bridge, config, http_resilience

    config._CONFIG_CACHE.clear()
    config.invalidate_models_ini_snapshot()
    http_resilience.DEFAULT_HTTP_CLIENT.reset()
    bridge._CACHED_HARDWARE = None
    bridge._LEASE_TRACKER = None
    bridge._MODELS_INI_STATE = None
    bridge._MODELS_INI_STAT_CACHE = None


@pytest.fixture(autouse=True)
def _block_real_os_signals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail fast if any test calls os.kill or os.killpg without explicit mocking."""
    import os

    def _fail_signal(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Unmocked os.kill/os.killpg in test")

    monkeypatch.setattr(os, "kill", _fail_signal)
    if hasattr(os, "killpg"):
        monkeypatch.setattr(os, "killpg", _fail_signal)
