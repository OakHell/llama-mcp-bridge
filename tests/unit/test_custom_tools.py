"""Unit and S13 security tests for sandboxed custom_tools.py runner (F45, S13)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from llama_mcp_bridge.custom_tools import (
    CustomToolError,
    CustomToolRegistry,
    load_custom_tools,
    resolve_sandbox_path,
    sanitize_env,
)


def test_resolve_sandbox_path_blocks_traversal_symlinks_and_secrets(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    ok_file = ws / "src" / "app.py"
    ok_file.parent.mkdir(parents=True)
    ok_file.write_text("print('ok')\n", encoding="utf-8")

    assert resolve_sandbox_path("src/app.py", ws) == ok_file.resolve()

    for bad in ("../outside.txt", "/etc/passwd", "a\x00b", ".env", ".git/hooks/pre-commit", "CON.txt"):
        with pytest.raises(CustomToolError):
            resolve_sandbox_path(bad, ws)

    outside = tmp_path / "secret.txt"
    outside.write_text("SECRET", encoding="utf-8")
    link = ws / "escape_link"
    link.symlink_to(outside)
    with pytest.raises(CustomToolError, match="escapes"):
        resolve_sandbox_path("escape_link", ws)


def test_sanitize_env_strips_secrets() -> None:
    env = sanitize_env(
        {
            "PATH": "/usr/bin",
            "OPENAI_API_KEY": "sk-123",
            "GITHUB_TOKEN": "ghp_abc",
            "AWS_SECRET_ACCESS_KEY": "xyz",
            "MY_PASSWORD": "pw",
        }
    )
    assert env == {"PATH": "/usr/bin"}


def test_custom_tool_registry_three_gates_validation_and_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text(
        """
[tool:linecount]
command = wc
args_template = -l {target}
description = Count lines in a workspace file
schema = {"type": "object", "required": ["target"], "properties": {"target": {"type": "string", "format": "path"}, "mode": {"type": "string", "enum": ["-l", "fast"]}}}
enabled = true
timeout_sec = 5
max_output_bytes = 256
""",
        encoding="utf-8",
    )
    loaded = load_custom_tools(tools_ini)
    assert "linecount" in loaded
    reg = CustomToolRegistry(loaded)

    target = tmp_path / "note.txt"
    target.write_text("a\nb\n", encoding="utf-8")

    # Gate 1: Default-deny unless all 3 gates are True
    with pytest.raises(CustomToolError, match="disabled"):
        reg.execute("linecount", {"target": "note.txt"}, workspace_root=tmp_path, global_enabled=False, runtime_opt_in=True)
    with pytest.raises(CustomToolError, match="disabled"):
        reg.execute("linecount", {"target": "note.txt"}, workspace_root=tmp_path, global_enabled=True, runtime_opt_in=False)

    # Gate 3: Unknown key, flag injection, traversal
    with pytest.raises(CustomToolError, match="Unknown argument"):
        reg.execute("linecount", {"target": "note.txt", "extra": "1"}, workspace_root=tmp_path, global_enabled=True, runtime_opt_in=True)
    with pytest.raises(CustomToolError, match="Flag-like"):
        reg.execute("linecount", {"target": "--help"}, workspace_root=tmp_path, global_enabled=True, runtime_opt_in=True)

    # Gate 2: shell=False execution + output truncation
    mock_proc = MagicMock(returncode=0, stdout="2 " + ("x" * 400), stderr="")
    mock_run = MagicMock(return_value=mock_proc)
    monkeypatch.setattr("subprocess.run", mock_run)

    res = reg.execute("linecount", {"target": "note.txt"}, workspace_root=tmp_path, global_enabled=True, runtime_opt_in=True)
    assert res["exit_code"] == 0
    assert res["truncated"] is True
    assert len(res["output"].encode("utf-8")) <= 256
    assert mock_run.call_args.kwargs["shell"] is False

    # Timeout propagation
    monkeypatch.setattr("subprocess.run", MagicMock(side_effect=subprocess.TimeoutExpired(cmd="wc", timeout=5)))
    with pytest.raises(subprocess.TimeoutExpired):
        reg.execute("linecount", {"target": "note.txt"}, workspace_root=tmp_path, global_enabled=True, runtime_opt_in=True)


def test_tools_example_ini_defaults_disabled_and_audit_event(tmp_path: Path) -> None:
    from llama_mcp_bridge.enterprise.audit import AuditLogger

    example_ini = Path(__file__).resolve().parents[2] / "examples" / "tools.example.ini"
    specs = load_custom_tools(example_ini)
    assert {"pytest_targeted", "ruff_check", "git_status_short"} <= set(specs.keys())
    for spec in specs.values():
        assert spec.enabled is False
    assert specs["pytest_targeted"].allow_write is True
    assert specs["ruff_check"].allow_write is False
    assert specs["git_status_short"].allow_write is False

    logger = AuditLogger(log_path=tmp_path / "audit.jsonl")
    try:
        ev = logger.record_custom_tool(
            tool_name="ruff_check",
            allowed=True,
            exit_code=0,
            duration_ms=12.34,
            workspace=str(tmp_path),
        )
        assert ev["event"] == "custom_tool_exec"
        assert ev["allowed"] is True
        assert ev["exit_code"] == 0
    finally:
        logger.close()


def test_validate_arguments_types_and_load_edge_cases(tmp_path: Path) -> None:
    """Cover integer/number/boolean/string/enum/pattern validation and load_custom_tools edge cases."""
    from llama_mcp_bridge.custom_tools import (
        CustomToolError,
        CustomToolSpec,
        load_custom_tools,
        validate_tool_arguments,
    )

    schema = {
        "properties": {
            "count": {"type": "integer"},
            "ratio": {"type": "number"},
            "flag": {"type": "boolean"},
            "mode": {"type": "string", "enum": ["fast", "safe"], "pattern": r"^[a-z]+$"},
        }
    }
    spec = CustomToolSpec(name="t", command="echo", schema=schema)
    ok = validate_tool_arguments(spec, {"count": 3, "ratio": 1.5, "flag": True, "mode": "fast"}, tmp_path)
    assert ok == {"count": "3", "ratio": "1.5", "flag": "True", "mode": "fast"}

    for bad in (
        {"count": True},
        {"ratio": True},
        {"flag": "yes"},
        {"mode": 123},
        {"mode": "other"},
        {"mode": "fast"},
    ):
        if bad == {"mode": "fast"}:
            spec_pat = CustomToolSpec(name="t", command="echo", schema={"properties": {"mode": {"type": "string", "pattern": r"^[a-z]+$"}}})
            with pytest.raises(CustomToolError, match="pattern"):
                validate_tool_arguments(spec_pat, {"mode": "123"}, tmp_path)
        else:
            with pytest.raises(CustomToolError):
                validate_tool_arguments(spec, bad, tmp_path)

    ini = tmp_path / "tools.ini"
    ini.write_text(
        "[other]\nfoo = bar\n\n[tool:]\ncommand = echo\n\n[tool:nocmd]\nenabled = true\n\n[tool:badschema]\ncommand = echo\nschema = {not json\n",
        encoding="utf-8",
    )
    loaded = load_custom_tools(ini)
    assert list(loaded.keys()) == ["badschema"]
    assert loaded["badschema"].schema == {}
