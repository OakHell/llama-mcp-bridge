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
