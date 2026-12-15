"""CLI for registering and verifying custom tools.ini via OS-level human authentication."""

from __future__ import annotations

import argparse
import configparser
import json
import sys
from pathlib import Path
from typing import Any

from llama_mcp_bridge.config import load_config, read_ini_safely, write_ini_atomic
from llama_mcp_bridge.os_auth import (
    verify_human_os_auth,
    verify_tools_registration,
    write_tools_registration,
)


def _enable_custom_tools_in_bridge_ini(bridge_ini: Path) -> None:
    """Set ``[tools] custom_tools_enabled = true`` in *bridge_ini* atomically."""
    if bridge_ini.is_file():
        cp = read_ini_safely(bridge_ini)
    else:
        cp = configparser.ConfigParser(interpolation=None)
    if not cp.has_section("tools"):
        cp.add_section("tools")
    cp.set("tools", "custom_tools_enabled", "true")
    write_ini_atomic(bridge_ini, cp)


def _is_custom_tools_enabled(bridge_ini: Path) -> bool:
    """Return True if ``[tools] custom_tools_enabled`` is truthy in *bridge_ini*."""
    if not bridge_ini.is_file():
        return False
    cp = read_ini_safely(bridge_ini)
    if not cp.has_section("tools"):
        return False
    raw = cp.get("tools", "custom_tools_enabled", fallback="").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _emit_tools_cli_output(payload: dict[str, Any], *, as_json: bool, text: str) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(text)


def _build_tools_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llama-mcp-tools",
        description="Register and verify custom tools.ini using OS-level human authentication.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("register", "Authenticate as a human operator and register tools.ini."),
        ("verify", "Verify tools.ini against its stored HMAC-SHA256 registration digest."),
        ("status", "Show tools.ini registration and bridge.ini custom-tools status."),
    ):
        sp = sub.add_parser(name, help=help_text)
        if name == "register":
            sp.add_argument(
                "--gui-auth",
                action="store_true",
                help="Prefer native GUI authentication prompts (pkexec / osascript / CredUI).",
            )
        sp.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
        sp.add_argument("--tools-ini", type=str, default=None, help="Override path to tools.ini.")
        sp.add_argument("--bridge-ini", type=str, default=None, help="Override path to bridge.ini.")
        sp.add_argument("--state-dir", type=str, default=None, help="Override state directory for registration record.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``llama-mcp-tools`` CLI."""
    parser = _build_tools_cli_parser()
    args = parser.parse_args(argv)

    cfg = load_config()
    workspace = Path(cfg.workspace)
    tools_ini = Path(args.tools_ini).expanduser() if args.tools_ini else (workspace / "tools.ini")
    bridge_ini = Path(args.bridge_ini).expanduser() if args.bridge_ini else (workspace / "bridge.ini")
    state_dir = Path(args.state_dir).expanduser() if args.state_dir else workspace
    enterprise = bool(cfg.enterprise_mode)

    if args.command == "register":
        if not tools_ini.is_file():
            msg = f"tools.ini not found: {tools_ini}"
            _emit_tools_cli_output({"ok": False, "action": "register", "error": msg}, as_json=args.json, text=f"Error: {msg}")
            return 1
        ok_auth, auth_msg = verify_human_os_auth(
            gui_mode=bool(getattr(args, "gui_auth", False)),
            reason=f"Register custom tools in {tools_ini}",
        )
        if not ok_auth:
            _emit_tools_cli_output(
                {"ok": False, "action": "register", "error": auth_msg},
                as_json=args.json,
                text=f"Authorisation failed: {auth_msg}",
            )
            return 1
        try:
            reg_path = write_tools_registration(tools_ini, state_dir, enterprise_mode=enterprise)
        except (OSError, ValueError) as exc:
            _emit_tools_cli_output(
                {"ok": False, "action": "register", "error": str(exc)},
                as_json=args.json,
                text=f"Registration failed: {exc}",
            )
            return 1
        _enable_custom_tools_in_bridge_ini(bridge_ini)
        _emit_tools_cli_output(
            {
                "ok": True,
                "action": "register",
                "auth": auth_msg,
                "tools_ini": str(tools_ini),
                "registration": str(reg_path),
                "bridge_ini": str(bridge_ini),
            },
            as_json=args.json,
            text=f"Registered {tools_ini} ({auth_msg}). Updated {bridge_ini}.",
        )
        return 0

    if args.command == "verify":
        ok_ver, ver_msg = verify_tools_registration(tools_ini, state_dir, enterprise_mode=enterprise)
        _emit_tools_cli_output(
            {
                "ok": ok_ver,
                "action": "verify",
                "message": ver_msg,
                "tools_ini": str(tools_ini),
            },
            as_json=args.json,
            text=ver_msg,
        )
        return 0 if ok_ver else 1

    # status
    ok_ver, ver_msg = verify_tools_registration(tools_ini, state_dir, enterprise_mode=enterprise)
    enabled = _is_custom_tools_enabled(bridge_ini)
    _emit_tools_cli_output(
        {
            "ok": ok_ver,
            "action": "status",
            "registered": ok_ver,
            "message": ver_msg,
            "tools_ini": str(tools_ini),
            "tools_ini_exists": tools_ini.is_file(),
            "custom_tools_enabled": enabled,
            "enterprise_mode": enterprise,
        },
        as_json=args.json,
        text=(
            f"tools.ini: {tools_ini} (exists={tools_ini.is_file()})\n"
            f"registration: {'VERIFIED' if ok_ver else 'UNVERIFIED'} — {ver_msg}\n"
            f"bridge.ini [tools] custom_tools_enabled: {enabled}"
        ),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
