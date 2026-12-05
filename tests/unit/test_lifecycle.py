"""Tests for residency-aware warmup_model / unload_model lifecycle controls (T33, F27)."""

from __future__ import annotations

from pathlib import Path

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
