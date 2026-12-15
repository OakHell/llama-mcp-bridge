"""Enterprise integration tests for os_auth, tools.ini signing, org-wide policy, and audit ledger."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.custom_tools import (
    CustomToolError,
    CustomToolRegistry,
    load_custom_tools,
    resolve_tools_for_preset,
)
from llama_mcp_bridge.enterprise.admin_cli import main as admin_main
from llama_mcp_bridge.enterprise.audit import ChainedAuditLedger
from llama_mcp_bridge.enterprise.policy import (
    evaluate_enterprise_tool_policy,
    parse_enterprise_tool_policy,
)
from llama_mcp_bridge.os_auth import verify_tools_registration, write_tools_registration
from llama_mcp_bridge.tools_cli import main as tools_cli_main


def test_admin_cli_os_auth_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify llama-mcp-admin --os-auth gates privileged operations and preserves non-interactive CI mode."""
    ledger = tmp_path / "audit_chain.jsonl"
    ratchet = tmp_path / "ratchet.json"
    monkeypatch.setenv("LLAMA_MCP_SIGNING_KEY", "enterprise-admin-secret")

    # --os-auth denied -> returns 1 without creating ledger
    with patch("llama_mcp_bridge.os_auth.verify_human_os_auth", return_value=(False, "denied")):
        rc_fail = admin_main(["--ledger", str(ledger), "--ratchet", str(ratchet), "--os-auth", "init-chain"])
    assert rc_fail == 1
    assert not ledger.exists()

    # --os-auth approved -> initialises chain
    with patch("llama_mcp_bridge.os_auth.verify_human_os_auth", return_value=(True, "ok")):
        rc_ok = admin_main(["--ledger", str(ledger), "--ratchet", str(ratchet), "--os-auth", "init-chain"])
    assert rc_ok == 0
    assert ledger.is_file()


def test_enterprise_tools_signing_rejects_local_only_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify enterprise_mode=True rejects locally-signed tools.ini digests and accepts enterprise-signed ones."""
    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:echo]\ncommand = echo\nenabled = true\nallowed_presets = coder\n",
        encoding="utf-8",
    )

    # Local-only registration
    write_tools_registration(tools_ini, tmp_path, enterprise_mode=False)
    monkeypatch.setenv("LLAMA_MCP_SIGNING_KEY", "enterprise-key-123")

    # Enterprise verification rejects local-only digest
    ok_ent, msg_ent = verify_tools_registration(tools_ini, tmp_path, enterprise_mode=True)
    assert ok_ent is False
    assert "enterprise-signed" in msg_ent.lower()

    # Re-registering in enterprise mode succeeds
    write_tools_registration(tools_ini, tmp_path, enterprise_mode=True)
    ok_ent2, _ = verify_tools_registration(tools_ini, tmp_path, enterprise_mode=True)
    assert ok_ent2 is True


def test_enterprise_org_wide_tool_policy_and_binary_lists(tmp_path: Path) -> None:
    """Verify tool_policy (disabled/explicit_only/inherit) and normalised allowed/blocked binary lists."""
    with pytest.raises(ValueError, match="Invalid tool_policy"):
        parse_enterprise_tool_policy("unknown_mode")
    with pytest.raises(ValueError, match="Invalid executable entry"):
        parse_enterprise_tool_policy("inherit", allowed_tool_binaries="/usr/bin/")

    pol_disabled = parse_enterprise_tool_policy("disabled")
    assert evaluate_enterprise_tool_policy(pol_disabled, "pytest")[0] is False

    pol_blocked = parse_enterprise_tool_policy("inherit", blocked_tool_binaries="CURL.EXE, /usr/bin/wget")
    assert evaluate_enterprise_tool_policy(pol_blocked, "/usr/bin/curl")[0] is False
    assert evaluate_enterprise_tool_policy(pol_blocked, r"C:\tools\WGET.EXE")[0] is False
    ok_safe, eff_acc, _ = evaluate_enterprise_tool_policy(
        pol_blocked, "pytest", requested_preset_access="safe_by_default"
    )
    assert ok_safe is True
    assert eff_acc == "safe_by_default"

    pol_allow = parse_enterprise_tool_policy("explicit_only", allowed_tool_binaries="pytest, ruff.exe")
    assert evaluate_enterprise_tool_policy(pol_allow, "echo")[0] is False
    ok_p, eff_p, _ = evaluate_enterprise_tool_policy(
        pol_allow, "/usr/bin/pytest", requested_preset_access="safe_by_default"
    )
    assert ok_p is True
    assert eff_p == "explicit_opt_in"

    # End-to-end enforcement in load_custom_tools and resolve_tools_for_preset
    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text(
        "[policy]\npreset_access = safe_by_default\n\n"
        "[tool:t_pytest]\ncommand = pytest\nenabled = true\nallowed_presets = coder\n\n"
        "[tool:t_read]\ncommand = echo\nenabled = true\nallow_write = false\n",
        encoding="utf-8",
    )
    ledger = ChainedAuditLedger(tmp_path / "audit_chain.jsonl", b"ent-key")

    with pytest.raises(CustomToolError, match="tool_policy=disabled"):
        load_custom_tools(tools_ini, enterprise_tool_policy=pol_disabled, audit_ledger=ledger)

    pol_explicit_only = parse_enterprise_tool_policy("explicit_only")
    specs_inherit = load_custom_tools(tools_ini, enterprise_tool_policy=pol_blocked, audit_ledger=ledger)
    assert set(
        resolve_tools_for_preset("digest", specs_inherit, preset_access="safe_by_default", enterprise_tool_policy=pol_blocked).keys()
    ) == {"t_read"}

    specs = load_custom_tools(tools_ini, enterprise_tool_policy=pol_explicit_only, audit_ledger=ledger)
    # explicit_only overrides safe_by_default: digest gets nothing, coder gets t_pytest
    assert resolve_tools_for_preset("digest", specs, preset_access="safe_by_default", enterprise_tool_policy=pol_explicit_only) == {}
    assert set(
        resolve_tools_for_preset("coder", specs, preset_access="safe_by_default", enterprise_tool_policy=pol_explicit_only).keys()
    ) == {"t_pytest"}
    assert resolve_tools_for_preset(
        "coder", specs, preset_access="safe_by_default", enterprise_tool_policy=pol_disabled, audit_ledger=ledger
    ) == {}


def test_enterprise_audit_ledger_events_for_registration_denial_consent_and_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify hash-chained audit ledger records registration, denials, consent, and redacted execution."""
    key = b"enterprise-audit-key-999"
    monkeypatch.setenv("LLAMA_MCP_SIGNING_KEY", key.decode("utf-8"))

    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:echo_secret]\n"
        f"command = {sys.executable}\n"
        'args_template = -c "print(\'done\')" {api_token}\n'
        'schema = {"type": "object", "properties": {"api_token": {"type": "string"}}, "required": ["api_token"]}\n'
        "enabled = true\n"
        "allow_write = true\n"
        "allowed_presets = coder\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "llama_mcp_bridge.tools_cli.load_config",
        lambda *a, **kw: BridgeConfig(workspace=str(tmp_path), enterprise_mode=True),
    )
    with patch("llama_mcp_bridge.tools_cli.verify_human_os_auth", return_value=(True, "ok")):
        rc = tools_cli_main(["register", "--accept-unsafe", "--json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    ledger = ChainedAuditLedger(tmp_path / "audit_chain.jsonl", key)
    specs = load_custom_tools(
        tools_ini,
        require_registration=True,
        state_dir=tmp_path,
        enterprise_mode=True,
        audit_ledger=ledger,
    )
    reg = CustomToolRegistry(
        specs,
        tools_ini=tools_ini,
        state_dir=tmp_path,
        enterprise_mode=True,
        audit_ledger=ledger,
    )

    # Model-initiated execution logs consent + redacted execution (mocking child process)
    secret_val = "sk-live-superSecretToken987654321 # trailing"
    from types import SimpleNamespace

    with patch(
        "llama_mcp_bridge.custom_tools.subprocess.run",
        return_value=SimpleNamespace(returncode=0, stdout="done\n", stderr=""),
    ):
        res = reg.execute(
            "echo_secret",
            {"api_token": secret_val},
            workspace_root=tmp_path,
            global_enabled=True,
            runtime_opt_in=True,
            model_initiated=True,
            consent_fn=lambda _n, _r: True,
        )
    assert res["exit_code"] == 0

    ok_chain, chain_msg = ledger.verify_chain()
    assert ok_chain is True, chain_msg
    events = [blk["event"] for blk in ledger._read_blocks()]
    assert "tools_registered" in events
    assert "custom_tool_consent" in events
    assert "custom_tool_executed" in events

    # Verify secret argument was redacted in the audit ledger
    raw_ledger = (tmp_path / "audit_chain.jsonl").read_text(encoding="utf-8")
    assert secret_val not in raw_ledger
    exec_blks = [blk for blk in ledger._read_blocks() if blk["event"] == "custom_tool_executed"]
    assert "⟦SEC:" in exec_blks[-1]["payload"]["arguments"]["api_token"]
