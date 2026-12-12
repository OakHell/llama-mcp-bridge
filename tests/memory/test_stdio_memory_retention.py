"""Regression tests for bounded memory retention across long-lived stdio MCP sessions."""

from __future__ import annotations

import gc
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.memory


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


def test_fastmcp_stdio_transport_memory_and_rss_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """260 real FastMCP call_tool dispatches with 128 KiB payloads must bound heap and RSS."""
    import anyio

    from llama_mcp_bridge import bridge

    payload_128k = "A" * 131072
    resp_128k = "B" * 131072

    def _fake_post(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": resp_128k}}]},
        )

    def _vmrss_kb() -> int | None:
        proc_status = Path("/proc/self/status")
        if not proc_status.is_file():
            return None
        for line in proc_status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
        return None

    monkeypatch.setattr("requests.post", _fake_post)
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda _self: True)

    async def _soak() -> tuple[int, int | None, int | None]:
        for _ in range(5):
            await bridge.mcp.call_tool("ask_preset", {"preset": "digest", "prompt": payload_128k})
        gc.collect()
        rss_before = _vmrss_kb()
        tracemalloc.start()
        try:
            snap_before = tracemalloc.take_snapshot()
            for i in range(260):
                await bridge.mcp.call_tool("ask_preset", {"preset": "digest", "prompt": f"{i}:{payload_128k}"})
            gc.collect()
            snap_after = tracemalloc.take_snapshot()
        finally:
            tracemalloc.stop()
        rss_after = _vmrss_kb()
        net_delta = sum(stat.size_diff for stat in snap_after.compare_to(snap_before, "lineno"))
        return net_delta, rss_before, rss_after

    net_delta_bytes, rss_before, rss_after = anyio.run(_soak)
    assert net_delta_bytes < 5 * 1024 * 1024, f"Retained {net_delta_bytes / (1024 * 1024):.2f} MiB (> 5 MiB)"
    if rss_before is not None and rss_after is not None:
        assert (rss_after - rss_before) < 16 * 1024, f"VmRSS grew by {rss_after - rss_before} kB"


def test_inspect_and_embeddings_stdio_memory_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """160 inspect_mode + image + embeddings calls must bound tracemalloc heap and VmRSS."""
    import anyio

    from llama_mcp_bridge import bridge

    img_p = tmp_path / "test.png"
    img_p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"X" * 196608)
    (tmp_path / "a.py").write_text("def foo():\n    return 1\n", encoding="utf-8")
    emb_vec = [0.001] * 1024

    def _fake_post(url: object, *_args: object, **_kwargs: object) -> SimpleNamespace:
        if "/v1/embeddings" in str(url):
            return SimpleNamespace(status_code=200, json=lambda: {"data": [{"embedding": emb_vec}]})
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "FINAL: " + ("R" * 131072)}}]},
        )

    def _vmrss_kb() -> int | None:
        proc_status = Path("/proc/self/status")
        if not proc_status.is_file():
            return None
        for line in proc_status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
        return None

    monkeypatch.setattr("requests.post", _fake_post)
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda _self: True)

    async def _soak() -> tuple[int, int | None, int | None]:
        for _ in range(3):
            await bridge.mcp.call_tool(
                "ask_preset",
                {
                    "preset": "vision",
                    "prompt": "inspect",
                    "image_paths": [str(img_p)],
                    "inspect_mode": True,
                    "sandbox_root": str(tmp_path),
                    "use_embeddings": True,
                },
            )
        gc.collect()
        rss_before = _vmrss_kb()
        tracemalloc.start()
        try:
            snap_before = tracemalloc.take_snapshot()
            for i in range(160):
                await bridge.mcp.call_tool(
                    "ask_preset",
                    {
                        "preset": "vision",
                        "prompt": f"inspect {i}",
                        "image_paths": [str(img_p)],
                        "inspect_mode": True,
                        "sandbox_root": str(tmp_path),
                        "use_embeddings": True,
                    },
                )
            gc.collect()
            snap_after = tracemalloc.take_snapshot()
        finally:
            tracemalloc.stop()
        rss_after = _vmrss_kb()
        net_delta = sum(stat.size_diff for stat in snap_after.compare_to(snap_before, "lineno"))
        return net_delta, rss_before, rss_after

    net_delta_bytes, rss_before, rss_after = anyio.run(_soak)
    assert net_delta_bytes < 5 * 1024 * 1024, f"Retained {net_delta_bytes / (1024 * 1024):.2f} MiB (> 5 MiB)"
    if rss_before is not None and rss_after is not None:
        assert (rss_after - rss_before) < 16 * 1024, f"VmRSS grew by {rss_after - rss_before} kB"
