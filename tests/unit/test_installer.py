"""Tests for installer.py _run_doctor missing-config WARN (T34, B24)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from llama_mcp_bridge.installer import _run_doctor


def test_b24_doctor_warns_when_models_ini_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """B24: _run_doctor must emit WARN (not PASS) for GGUF files when models.ini is missing."""
    (tmp_path / "bridge.ini").write_text("[bridge]\nschema_version = 1\n", encoding="utf-8")
    (tmp_path / "models").mkdir()

    with patch.dict("os.environ", {"LLAMA_MCP_HOME": str(tmp_path)}):
        _run_doctor(json_output=True)

    report = json.loads(capsys.readouterr().out)
    checks = {c["check"]: c for c in report["checks"]}
    assert checks["GGUF files"]["status"] == "WARN"
    assert "Skipped" in checks["GGUF files"]["details"]


def test_t35_doctor_lists_raw_preset_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """T35: Verify _run_doctor() lists raw preset names without the deprecated ask_ prefix (B25)."""
    from unittest.mock import patch

    from llama_mcp_bridge.installer import _run_doctor
    from llama_mcp_bridge.supervisor import LlamaSupervisor

    ws = tmp_path / "ws"
    ws.mkdir()
    gguf = ws / "model.gguf"
    gguf.write_bytes(b"GGUF")
    (ws / "models.ini").write_text(f"[*]\nmodels-max = 1\n\n[digest]\nmodel = {gguf}\n\n[coder-fast]\nmodel = {gguf}\n", encoding="utf-8")
    (ws / "bridge.ini").write_text(f"[bridge]\nworkspace = {ws}\nmodels_ini = {ws / 'models.ini'}\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(ws))

    with (
        patch("llama_mcp_bridge.installer._find_llama_server", return_value="/usr/bin/llama-server"),
        patch("llama_mcp_bridge.installer.subprocess.run", return_value=type("R", (), {"returncode": 0, "stdout": "version: 1\n", "stderr": ""})()),
        patch.object(LlamaSupervisor, "get_status", return_value={"healthy": False, "tier": "8gb", "residency": "moderate", "models": {}}),
    ):
        _run_doctor(json_output=True)
    payload = json.loads(capsys.readouterr().out)
    checks = {c["check"]: c for c in payload["checks"]}
    details = checks["Preset tools"]["details"]
    assert "digest" in details
    assert "coder-fast" in details
    assert "ask_digest" not in details
    assert "ask_coder_fast" not in details
