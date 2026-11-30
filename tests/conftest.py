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
def _reset_global_singletons():
    """Reset module-level caches and singletons between tests."""
    yield
    from llama_mcp_bridge import bridge, config, http_resilience

    config._CONFIG_CACHE.clear()
    http_resilience.DEFAULT_HTTP_CLIENT._state = "closed"
    http_resilience.DEFAULT_HTTP_CLIENT._failures = 0
    bridge._CACHED_HARDWARE = None
    bridge._LEASE_TRACKER = None
    bridge._MODELS_INI_STATE = None
    bridge._MODELS_INI_STAT_CACHE = None
