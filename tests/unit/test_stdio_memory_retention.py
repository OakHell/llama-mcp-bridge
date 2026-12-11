"""Regression tests for bounded memory retention across long-lived stdio MCP sessions."""

from __future__ import annotations

import gc
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_stdio_ask_preset_memory_retention_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """260 large-payload ask_preset calls must retain < 5 MiB net heap growth."""
    from llama_mcp_bridge import bridge, config

    payload_64k = "A" * 65536
    resp_128k = "B" * 131072

    def _fake_post(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": resp_128k}}]},
        )

    monkeypatch.setattr("requests.post", _fake_post)
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda _self: True)

    # Warmup
    for _ in range(5):
        out = bridge.ask_preset(preset="digest", prompt=payload_64k)
        assert resp_128k[:16] in out

    gc.collect()
    tracemalloc.start()
    try:
        snap_before = tracemalloc.take_snapshot()
        for i in range(260):
            out = bridge.ask_preset(preset="digest", prompt=f"{i}:{payload_64k}")
            assert len(out) >= 131072
        gc.collect()
        snap_after = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()

    net_delta_bytes = sum(stat.size_diff for stat in snap_after.compare_to(snap_before, "lineno"))
    assert net_delta_bytes < 5 * 1024 * 1024, f"Retained {net_delta_bytes / (1024 * 1024):.2f} MiB (> 5 MiB)"

    # Verify config caches are bounded
    assert len(config._CONFIG_CACHE) <= 64
    assert len(config._INI_SNAPSHOT_CACHE) <= 64
