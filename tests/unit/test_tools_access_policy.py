"""Unit tests for unified tools.ini preset access policy, models.ini migration, and registration gate."""

from __future__ import annotations

import configparser
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.custom_tools import (
    CustomToolError,
    load_custom_tools,
    parse_tools_policy,
    resolve_tools_for_preset,
)
from llama_mcp_bridge.os_auth import write_tools_registration
from llama_mcp_bridge.tools_cli import main as tools_cli_main
from llama_mcp_bridge.tools_cli import migrate_models_ini_tools


def test_tools_policy_safe_by_default_and_explicit_opt_in_resolution(tmp_path: Path) -> None:
    """Verify safe_by_default vs explicit_opt_in resolution for safe and write-capable tools."""
    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text(
        "[policy]\n"
        "preset_access = safe_by_default\n\n"
        "[tool:read_all]\n"
        "command = echo\n"
        "enabled = true\n"
        "allow_write = false\n\n"
        "[tool:read_scoped]\n"
        "command = echo\n"
        "enabled = true\n"
        "allow_write = false\n"
        "allowed_presets = coder\n\n"
        "[tool:write_tool]\n"
        "command = echo\n"
        "enabled = true\n"
        "allow_write = true\n"
        "allowed_presets = coder\n\n"
        "[tool:write_unassigned]\n"
        "command = echo\n"
        "enabled = true\n"
        "allow_write = true\n",
        encoding="utf-8",
    )

    assert parse_tools_policy(tools_ini) == "safe_by_default"
    specs = load_custom_tools(tools_ini, require_policy=True)

    # safe_by_default: digest gets read_all, NOT read_scoped, NOT write_tool, NOT write_unassigned
    digest_safe = resolve_tools_for_preset("digest", specs, preset_access="safe_by_default")
    assert set(digest_safe.keys()) == {"read_all"}

    # safe_by_default: coder gets read_all, read_scoped, write_tool, NOT write_unassigned
    coder_safe = resolve_tools_for_preset("coder", specs, preset_access="safe_by_default")
    assert set(coder_safe.keys()) == {"read_all", "read_scoped", "write_tool"}

    # explicit_opt_in: digest gets nothing, coder gets only explicitly assigned tools
    digest_exp = resolve_tools_for_preset("digest", specs, preset_access="explicit_opt_in")
    assert set(digest_exp.keys()) == set()
    coder_exp = resolve_tools_for_preset("coder", specs, preset_access="explicit_opt_in")
    assert set(coder_exp.keys()) == {"read_scoped", "write_tool"}


def test_tools_policy_rejects_wildcard_and_invalid_policy(tmp_path: Path) -> None:
    """Verify allowed_presets='*' and missing/invalid [policy] preset_access fail validation."""
    wildcard_ini = tmp_path / "wildcard.ini"
    wildcard_ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:bad]\ncommand = echo\nenabled = true\nallowed_presets = coder, *\n",
        encoding="utf-8",
    )
    with pytest.raises(CustomToolError, match="Wildcard"):
        load_custom_tools(wildcard_ini, require_policy=True)

    bad_policy_ini = tmp_path / "bad_policy.ini"
    bad_policy_ini.write_text("[policy]\npreset_access = allow_all\n", encoding="utf-8")
    with pytest.raises(CustomToolError, match="preset_access"):
        parse_tools_policy(bad_policy_ini)

    missing_policy_ini = tmp_path / "missing_policy.ini"
    missing_policy_ini.write_text("[tool:t1]\ncommand = echo\n", encoding="utf-8")
    with pytest.raises(CustomToolError, match="preset_access"):
        load_custom_tools(missing_policy_ini, require_policy=True)


def test_models_ini_legacy_tools_migration_and_runtime_mismatch_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify legacy models.ini tools= migration (cleanup vs --keep-models-tools) and runtime warning."""
    models_ini = tmp_path / "models.ini"
    models_ini.write_text(
        "[*]\n\n[coder]\nmodel = c.gguf\ntools = ruff_check, pytest_targeted\n",
        encoding="utf-8",
    )
    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:ruff_check]\ncommand = ruff\nenabled = true\n\n"
        "[tool:pytest_targeted]\ncommand = pytest\nenabled = true\n",
        encoding="utf-8",
    )

    # Migrate with keep_models_tools=True first
    migrated, modified = migrate_models_ini_tools(models_ini, tools_ini, keep_models_tools=True)
    assert migrated == ["coder"]
    assert modified is True
    m_cp = configparser.ConfigParser(interpolation=None)
    m_cp.read(models_ini, encoding="utf-8")
    assert m_cp.has_option("coder", "tools")

    # Migrate via CLI register (default removes legacy tools= from models.ini)
    monkeypatch.setattr(
        "llama_mcp_bridge.tools_cli.load_config",
        lambda *a, **kw: BridgeConfig(
            workspace=str(tmp_path), models_ini=str(models_ini), enterprise_mode=False
        ),
    )
    with patch("llama_mcp_bridge.tools_cli.verify_human_os_auth", return_value=(True, "ok")):
        rc = tools_cli_main(["register", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["migrated_presets"] == ["coder"]

    m_cp2 = configparser.ConfigParser(interpolation=None)
    m_cp2.read(models_ini, encoding="utf-8")
    assert not m_cp2.has_option("coder", "tools")

    specs = load_custom_tools(tools_ini, require_registration=True, state_dir=tmp_path, require_policy=True)
    assert "coder" in specs["ruff_check"].allowed_presets
    assert "coder" in specs["pytest_targeted"].allowed_presets

    # Runtime mismatch warning when models.ini still has disagreeing legacy tools=
    models_ini.write_text("[*]\n\n[coder]\nmodel = c.gguf\ntools = nonexistent_tool\n", encoding="utf-8")
    warnings: list[str] = []
    resolved = resolve_tools_for_preset(
        "coder", specs, preset_access="explicit_opt_in", models_ini=models_ini, warn_fn=warnings.append
    )
    assert set(resolved.keys()) == {"ruff_check", "pytest_targeted"}
    assert len(warnings) == 1
    assert "ignoring models.ini" in warnings[0]


def test_unregistered_tools_ini_refused_fail_closed(tmp_path: Path) -> None:
    """Verify unregistered tools.ini is refused with actionable llama-mcp-tools register guidance."""
    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text(
        "[policy]\npreset_access = safe_by_default\n\n"
        "[tool:echo]\ncommand = echo\nenabled = true\n",
        encoding="utf-8",
    )

    with pytest.raises(CustomToolError, match="llama-mcp-tools register"):
        load_custom_tools(tools_ini, require_registration=True, state_dir=tmp_path)

    # After registration, loading succeeds
    write_tools_registration(tools_ini, tmp_path)
    loaded = load_custom_tools(tools_ini, require_registration=True, state_dir=tmp_path)
    assert "echo" in loaded


def test_tools_cli_policy_prompt_and_validation_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cover tools_cli missing-policy non-TTY error, interactive TTY prompt, and wildcard rejection."""
    import sys
    from types import SimpleNamespace

    from llama_mcp_bridge.tools_cli import _ensure_tools_policy

    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text("[tool:echo]\ncommand = echo\nenabled = true\n", encoding="utf-8")

    monkeypatch.setattr(
        "llama_mcp_bridge.tools_cli.load_config",
        lambda *a, **kw: BridgeConfig(workspace=str(tmp_path), enterprise_mode=False),
    )

    # Non-TTY without [policy] and without --preset-access -> exit 1
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    assert tools_cli_main(["register", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # Interactive TTY prompt sets [policy] preset_access
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    ok_p, mode_p = _ensure_tools_policy(
        tools_ini, preset_access=None, input_fn=lambda _p: "safe_by_default", output_fn=lambda _m: None
    )
    assert ok_p is True
    assert mode_p == "safe_by_default"

    # Wildcard '*' in allowed_presets fails validation before auth
    tools_ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:bad]\ncommand = echo\nenabled = true\nallowed_presets = *\n",
        encoding="utf-8",
    )
    assert tools_cli_main(["register", "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert "Wildcard" in out["error"]


def test_tools_cli_preserves_unresolved_legacy_entries_and_handles_invalid_ini_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cover unresolved legacy tools= preservation, invalid INI values, static .sig refresh, and rollback."""
    import sys
    from types import SimpleNamespace

    from llama_mcp_bridge.signing import sign_bytes_hmac

    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[*]\n\n[coder]\nmodel = c.gguf\ntools = ruff_check, missing_tool\n", encoding="utf-8")
    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:ruff_check]\ncommand = ruff\nenabled = true\n",
        encoding="utf-8",
    )

    migrated, _ = migrate_models_ini_tools(models_ini, tools_ini, keep_models_tools=False)
    assert migrated == ["coder"]
    m_cp = configparser.ConfigParser(interpolation=None)
    m_cp.read(models_ini, encoding="utf-8")
    assert m_cp.get("coder", "tools") == "missing_tool"

    # Invalid timeout_sec -> structured JSON error (no traceback)
    bad_ini = tmp_path / "bad_timeout.ini"
    bad_ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:t1]\ncommand = echo\ntimeout_sec = abc\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "llama_mcp_bridge.tools_cli.load_config",
        lambda *a, **kw: BridgeConfig(workspace=str(tmp_path), models_ini=str(models_ini), enterprise_mode=False),
    )
    assert tools_cli_main(["register", "--tools-ini", str(bad_ini), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # Static mode without LLAMA_MCP_SIGNING_KEY when policy changes -> error
    monkeypatch.setenv("LLAMA_MCP_INTEGRITY_MODE", "static")
    monkeypatch.delenv("LLAMA_MCP_SIGNING_KEY", raising=False)
    with patch("llama_mcp_bridge.tools_cli.verify_human_os_auth", return_value=(True, "ok")):
        assert tools_cli_main(["register", "--preset-access", "safe_by_default", "--json"]) == 1
    assert "LLAMA_MCP_SIGNING_KEY" in json.loads(capsys.readouterr().out)["error"]

    # Static mode with LLAMA_MCP_SIGNING_KEY refreshes tools.ini.sig
    monkeypatch.setenv("LLAMA_MCP_SIGNING_KEY", "sig-secret-123")
    with patch("llama_mcp_bridge.tools_cli.verify_human_os_auth", return_value=(True, "ok")):
        assert tools_cli_main(["register", "--preset-access", "safe_by_default", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    sig_file = tmp_path / "tools.ini.sig"
    assert sig_file.read_text(encoding="utf-8").strip() == sign_bytes_hmac(
        tools_ini.read_bytes(), b"sig-secret-123"
    )

    # Enablement failure rolls back registration record
    with (
        patch("llama_mcp_bridge.tools_cli.verify_human_os_auth", return_value=(True, "ok")),
        patch("llama_mcp_bridge.tools_cli._enable_custom_tools_in_bridge_ini", side_effect=OSError("disk full")),
    ):
        assert tools_cli_main(["register", "--json"]) == 1
    assert "disk full" in json.loads(capsys.readouterr().out)["error"]
    _ = (sys, SimpleNamespace)
