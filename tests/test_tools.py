"""Tests for MCP tool schema enrichment, ToolAnnotations, and json_schema (T31, F23, N20)."""

from __future__ import annotations

import asyncio

from llama_mcp_bridge import bridge


def test_f23_mcp_tools_have_readonly_annotations_and_field_descriptions() -> None:
    """F23: Registered MCP tools carry ToolAnnotations and Field parameter descriptions."""
    tools = asyncio.run(bridge.mcp.list_tools())
    by_name = {t.name: t for t in tools}
    assert "get_bridge_status" in by_name
    assert "ask_preset" in by_name
    assert "ask_batch" in by_name

    assert by_name["get_bridge_status"].annotations is not None
    assert by_name["get_bridge_status"].annotations.read_only_hint is True
    for name in ("ask_preset", "ask_batch"):
        ann = by_name[name].annotations
        assert ann is not None
        assert ann.read_only_hint is False

    for name in ("get_bridge_status", "ask_preset", "ask_batch", "warmup_model", "unload_model"):
        props = by_name[name].parameters.get("properties", {})
        for param_name, schema in props.items():
            assert schema.get("description"), f"Missing description on {name}.{param_name}"
        assert ann.open_world_hint is False

    props = by_name["ask_preset"].parameters.get("properties", {})
    assert "description" in props.get("preset", {})
    assert "description" in props.get("json_schema", {})


def test_tdqs_static_tool_docstrings_have_usage_and_behavior() -> None:
    """All 5 static MCP tools must document When to use / Behavior without unexposed ask_<preset> refs."""
    tools = asyncio.run(bridge.mcp.list_tools())
    by_name = {t.name: t for t in tools}
    for name in ("get_bridge_status", "ask_preset", "ask_batch", "warmup_model", "unload_model"):
        desc = by_name[name].description or ""
        assert "When to use:" in desc
        assert "Behavior:" in desc
        assert "ask_<" not in desc
