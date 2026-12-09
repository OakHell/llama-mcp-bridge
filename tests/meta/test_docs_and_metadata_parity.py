"""Documentation and version-parity guardrail tests."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def _project_version() -> str:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def test_version_parity_across_server_json_roadmap_and_wheel_docs() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = str(pyproject["project"]["version"])
    server = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    assert server["version"] == version
    assert server["description"] == pyproject["project"]["description"]
    assert len(server["description"]) <= 100
    assert "7 GGUF models" not in server["description"]
    for pkg in server.get("packages", []):
        if "version" in pkg:
            assert pkg["version"] == version

    roadmap = (ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert f"### `v{version}`" in roadmap
    assert "### `v1.1.0`" not in roadmap

    wheel_doc = (ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    assert "1.1.0" not in wheel_doc
    for match in re.findall(r"llama_mcp_bridge-([0-9]+\.[0-9]+\.[0-9]+)-py3-none-any\.whl", wheel_doc):
        assert match == version

    major_minor = ".".join(version.split(".")[:2])
    security_doc = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert f"`{major_minor}.x`" in security_doc, f"SECURITY.md missing supported version {major_minor}.x"


def test_no_stale_dynamic_per_preset_tool_references_in_docs() -> None:
    doc_paths = [
        ROOT / "README.md",
        ROOT / "ARCHITECTURE.md",
        ROOT / "skills" / "llama-mcp-setup" / "SKILL.md",
        *sorted((ROOT / "docs").glob("*.md")),
    ]
    stale_pattern = re.compile(r"\bask_<(?:name|preset)>\b")
    for path in doc_paths:
        text = path.read_text(encoding="utf-8")
        assert not stale_pattern.search(text), f"Stale per-preset tool reference in {path.name}"


def test_console_scripts_documented_in_docs() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = list(pyproject["project"]["scripts"].keys())
    cli_doc = (ROOT / "docs" / "cli-and-troubleshooting.md").read_text(encoding="utf-8")
    all_docs = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "docs").glob("*.md"))
    for script in scripts:
        assert script in cli_doc, f"Console script {script!r} not documented in docs/cli-and-troubleshooting.md"
        assert script in all_docs, f"Console script {script!r} not documented in docs/"


def test_mcp_tools_and_ask_preset_params_documented() -> None:
    import inspect

    from llama_mcp_bridge.bridge import ask_preset

    tools_doc = (ROOT / "docs" / "tools-and-chat.md").read_text(encoding="utf-8")
    for tool_name in ("get_bridge_status", "ask_preset", "search_files", "warmup_model", "unload_model"):
        assert tool_name in tools_doc, f"MCP tool {tool_name!r} missing from docs/tools-and-chat.md"

    sig = inspect.signature(ask_preset)
    for param_name in sig.parameters:
        if param_name == "ctx":
            continue
        assert param_name in tools_doc, f"ask_preset parameter {param_name!r} missing from docs/tools-and-chat.md"


def test_presets_and_ini_sections_documented() -> None:
    from llama_mcp_bridge.presets import _VALID_PRESETS

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    config_doc = (ROOT / "docs" / "configuration.md").read_text(encoding="utf-8")
    for preset in _VALID_PRESETS:
        assert preset in readme, f"Built-in preset {preset!r} missing from README.md"
    for section in ("[bridge]", "[custom_tools]", "[*]"):
        assert section in config_doc, f"INI section {section!r} missing from docs/configuration.md"
