"""Unit tests for v1.4.0 Wave 2: keyword search backends (F36), adaptive_window, and schema v3."""

from __future__ import annotations

import configparser
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llama_mcp_bridge.bridge import ask_preset
from llama_mcp_bridge.config import CURRENT_SCHEMA_VERSION, BridgeConfig, migrate_bridge_ini
from llama_mcp_bridge.discovery import (
    detect_search_backend,
    expand_adaptive_window,
    search_keyword_slices,
)
from llama_mcp_bridge.installer import _run_doctor


def test_detect_search_backend_cross_os(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("llama_mcp_bridge.discovery._safe_which", lambda name: f"/bin/{name}" if name == "rg" else None)
    assert detect_search_backend() == "rg"

    monkeypatch.setattr("llama_mcp_bridge.discovery.sys.platform", "win32")
    monkeypatch.setattr(
        "llama_mcp_bridge.discovery._safe_which",
        lambda name: f"C:\\Windows\\{name}.exe" if name == "findstr" else None,
    )
    assert detect_search_backend() == "findstr"

    monkeypatch.setattr("llama_mcp_bridge.discovery.sys.platform", "linux")
    monkeypatch.setattr(
        "llama_mcp_bridge.discovery._safe_which",
        lambda name: f"/usr/bin/{name}" if name == "grep" else None,
    )
    assert detect_search_backend() == "grep"

    monkeypatch.setattr("llama_mcp_bridge.discovery._safe_which", lambda name: None)
    assert detect_search_backend() == "python"


def test_schema_v3_migration_and_doctor_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bridge_ini = tmp_path / "bridge.ini"
    bridge_ini.write_text("[bridge]\nschema_version = 2\n[renderers]\npdf_renderer = none\nsvg_renderer = none\n", encoding="utf-8")

    monkeypatch.setattr("llama_mcp_bridge.discovery._safe_which", lambda name: None)
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    monkeypatch.setattr(
        "llama_mcp_bridge.installer.load_config",
        lambda *a, **kw: BridgeConfig(
            workspace=str(tmp_path),
            models_dir=str(tmp_path / "models"),
            models_ini=str(tmp_path / "models.ini"),
            search_backend="python",
        ),
    )

    _run_doctor(json_output=True)
    doc_out = json.loads(capsys.readouterr().out)
    search_checks = [c for c in doc_out["checks"] if c["check"] == "Search"]
    assert search_checks and search_checks[0]["status"] == "WARN"
    assert "ripgrep" in search_checks[0]["details"]

    changed, msg = migrate_bridge_ini(bridge_ini, dry_run=False)
    assert changed is True
    assert f"v2 -> v{CURRENT_SCHEMA_VERSION}" in msg
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(bridge_ini, encoding="utf-8")
    assert cp.get("bridge", "schema_version") == "3"
    assert cp.get("search", "search_backend") == "python"


def test_expand_adaptive_window_structural_boundaries() -> None:
    py_lines = [
        "@decorator",
        "def target_fn():",
        "    x = 1",
        "    return x",
        "",
        "def other():",
        "    pass",
    ]
    assert expand_adaptive_window(py_lines, 3, min_context=1, max_window=20) == (1, 5)

    md_lines = ["# Title", "intro", "more", "# Next"]
    assert expand_adaptive_window(md_lines, 1, min_context=1, max_window=20) == (1, 3)

    brace_lines = ["function f() {", "  return 1;", "}"]
    assert expand_adaptive_window(brace_lines, 1, min_context=1, max_window=20) == (1, 3)


def test_search_keyword_slices_all_backends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "sample.py"
    f.write_text("def hello():\n    return 'needle'\n", encoding="utf-8")

    # Python backend
    ctx_py, acc_py = search_keyword_slices("needle", [tmp_path], backend="python")
    assert "needle" in ctx_py
    assert str(f.resolve()) in acc_py

    # Mocked rg, findstr, grep
    for b in ("rg", "findstr", "grep"):
        monkeypatch.setattr("llama_mcp_bridge.discovery._safe_which", lambda name, b=b: f"/bin/{b}" if name == b else None)
        monkeypatch.setattr(
            "llama_mcp_bridge.discovery.subprocess.run",
            lambda *a, **kw: SimpleNamespace(returncode=0, stdout=f"{f}:2:    return 'needle'\n", stderr=""),
        )
        ctx_b, _ = search_keyword_slices("needle", [tmp_path], backend=b)
        assert "needle" in ctx_b


def test_ask_preset_search_query_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "mod.py"
    f.write_text("def find_me():\n    return 99\n", encoding="utf-8")

    ini_path = tmp_path / "models.ini"
    cp = configparser.ConfigParser(interpolation=None)
    cp["digest"] = {"model": "/tmp/digest.gguf"}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(
            workspace=str(tmp_path),
            models_ini=str(ini_path),
            search_backend="python",
        ),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)

    captured: list[str] = []

    def _fake_post(url: str, json: dict[str, Any], **kwargs: Any) -> SimpleNamespace:
        if url.endswith("/v1/chat/completions"):
            captured.append(json["messages"][-1]["content"])
            return SimpleNamespace(
                status_code=200,
                json=lambda: {"choices": [{"message": {"content": "found"}}]},
                text="found",
            )
        return SimpleNamespace(status_code=404, json=dict, text="")

    monkeypatch.setattr("llama_mcp_bridge.bridge.requests.post", _fake_post)

    out = ask_preset(preset="digest", prompt="Explain", search_query="find_me")
    assert "found" in out
    assert "def find_me():" in captured[0]


def test_parse_line_hits_windows_drive_letter() -> None:
    from llama_mcp_bridge.discovery import _parse_line_hits

    hits = _parse_line_hits(r"C:\Users\dev\app.py:42:    return 'ok'" + "\n")
    assert hits == [(Path(r"C:\Users\dev\app.py"), 42)]
