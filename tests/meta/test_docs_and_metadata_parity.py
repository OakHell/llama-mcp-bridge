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

    wheel_doc = (ROOT / "docs" / "install-wheel.md").read_text(encoding="utf-8")
    assert "1.1.0" not in wheel_doc
    for match in re.findall(r"llama_mcp_bridge-([0-9]+\.[0-9]+\.[0-9]+)-py3-none-any\.whl", wheel_doc):
        assert match == version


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
