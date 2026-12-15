"""CLI for registering and verifying custom tools.ini via OS-level human authentication."""

from __future__ import annotations

import argparse
import configparser
import json
import sys
from pathlib import Path
from typing import Any

from llama_mcp_bridge.config import load_config, read_ini_safely, write_ini_atomic
from llama_mcp_bridge.custom_tools import (
    VALID_PRESET_ACCESS_MODES,
    CustomToolError,
    classify_tool_capability,
    load_custom_tools,
)
from llama_mcp_bridge.os_auth import (
    verify_human_os_auth,
    verify_tools_registration,
    write_tools_registration,
)


def migrate_models_ini_tools(
    models_ini: Path,
    tools_ini: Path,
    *,
    keep_models_tools: bool = False,
) -> tuple[list[str], bool]:
    """Migrate legacy ``tools = ...`` keys from *models_ini* into *tools_ini* ``allowed_presets``.

    Returns ``(migrated_presets, tools_ini_modified)``.
    """
    if not models_ini.is_file() or not tools_ini.is_file():
        return [], False
    m_cp = read_ini_safely(models_ini)
    t_cp = read_ini_safely(tools_ini)
    migrated_presets: list[str] = []
    tools_modified = False
    models_modified = False

    for sec in m_cp.sections():
        if sec == "*" or not m_cp.has_option(sec, "tools"):
            continue
        raw_tools = m_cp.get(sec, "tools", fallback="").strip()
        tool_names = [t.strip() for t in raw_tools.split(",") if t.strip()]
        for t_name in tool_names:
            t_sec = f"tool:{t_name}"
            if not t_cp.has_section(t_sec):
                continue
            existing_raw = t_cp.get(t_sec, "allowed_presets", fallback="").strip()
            existing = [p.strip() for p in existing_raw.split(",") if p.strip()]
            if sec not in existing:
                existing.append(sec)
                t_cp.set(t_sec, "allowed_presets", ", ".join(existing))
                tools_modified = True
        migrated_presets.append(sec)
        if not keep_models_tools:
            m_cp.remove_option(sec, "tools")
            models_modified = True

    if tools_modified:
        write_ini_atomic(tools_ini, t_cp)
    if models_modified:
        write_ini_atomic(models_ini, m_cp)
    return migrated_presets, tools_modified


def _ensure_tools_policy(
    tools_ini: Path,
    *,
    preset_access: str | None,
    input_fn: Any = input,
    output_fn: Any = print,
) -> tuple[bool, str]:
    """Ensure ``[policy] preset_access`` is present and valid in *tools_ini*."""
    cp = read_ini_safely(tools_ini)
    if preset_access is not None:
        chosen = preset_access.strip().lower()
        if chosen not in VALID_PRESET_ACCESS_MODES:
            return False, f"Invalid --preset-access '{preset_access}'; expected safe_by_default or explicit_opt_in."
        if not cp.has_section("policy"):
            cp.add_section("policy")
        cp.set("policy", "preset_access", chosen)
        write_ini_atomic(tools_ini, cp)
        return True, chosen

    existing = cp.get("policy", "preset_access", fallback="").strip().lower()
    if existing in VALID_PRESET_ACCESS_MODES:
        return True, existing

    if bool(getattr(sys.stdin, "isatty", lambda: False)()):
        output_fn("Select [policy] preset_access mode (safe_by_default / explicit_opt_in):")
        try:
            entered = str(input_fn("preset_access [explicit_opt_in]: ")).strip().lower() or "explicit_opt_in"
        except (EOFError, KeyboardInterrupt):
            return False, "Cancelled [policy] preset_access selection."
        if entered not in VALID_PRESET_ACCESS_MODES:
            return False, f"Invalid preset_access '{entered}'; expected safe_by_default or explicit_opt_in."
        if not cp.has_section("policy"):
            cp.add_section("policy")
        cp.set("policy", "preset_access", entered)
        write_ini_atomic(tools_ini, cp)
        return True, entered

    return (
        False,
        "Missing or invalid [policy] preset_access in tools.ini; pass --preset-access safe_by_default|explicit_opt_in.",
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
            sp.add_argument(
                "--preset-access",
                choices=["safe_by_default", "explicit_opt_in"],
                default=None,
                help="Set [policy] preset_access in tools.ini (safe_by_default or explicit_opt_in).",
            )
            sp.add_argument(
                "--keep-models-tools",
                action="store_true",
                help="Keep legacy tools = ... keys in models.ini after migrating them to tools.ini.",
            )
            sp.add_argument(
                "--accept-unsafe",
                action="store_true",
                help="Explicitly acknowledge unsafe/write-capable tools during non-interactive registration.",
            )
            sp.add_argument("--models-ini", type=str, default=None, help="Override path to models.ini.")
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
        ok_pol, pol_or_err = _ensure_tools_policy(
            tools_ini, preset_access=getattr(args, "preset_access", None)
        )
        if not ok_pol:
            _emit_tools_cli_output(
                {"ok": False, "action": "register", "error": pol_or_err},
                as_json=args.json,
                text=f"Error: {pol_or_err}",
            )
            return 1
        models_ini = (
            Path(args.models_ini).expanduser()
            if getattr(args, "models_ini", None)
            else Path(cfg.models_ini)
        )
        migrated_presets, _ = migrate_models_ini_tools(
            models_ini,
            tools_ini,
            keep_models_tools=bool(getattr(args, "keep_models_tools", False)),
        )
        try:
            loaded_specs = load_custom_tools(tools_ini, require_policy=True, enforce_capability=True)
        except CustomToolError as exc:
            _emit_tools_cli_output(
                {"ok": False, "action": "register", "error": str(exc)},
                as_json=args.json,
                text=f"Validation failed: {exc}",
            )
            return 1
        unsafe_flagged: list[tuple[str, list[str]]] = []
        for t_name, t_spec in sorted(loaded_specs.items()):
            if not t_spec.enabled:
                continue
            is_u, u_reasons = classify_tool_capability(t_spec.command, t_spec.args_template)
            if is_u or t_spec.allow_write:
                unsafe_flagged.append((t_name, u_reasons or ["allow_write = true"]))
        if unsafe_flagged and not getattr(args, "accept_unsafe", False):
            if bool(getattr(sys.stdin, "isatty", lambda: False)()):
                prompt_stream = sys.stderr if args.json else sys.stdout
                print("WARNING: The following enabled tools are classified as unsafe/write-capable:", file=prompt_stream)
                for t_name, u_reasons in unsafe_flagged:
                    print(f"  - {t_name}: {'; '.join(u_reasons)}", file=prompt_stream)
                try:
                    ack = input("Type 'I ACCEPT UNSAFE TOOLS' to continue: ").strip()
                except (EOFError, KeyboardInterrupt):
                    ack = ""
                if ack != "I ACCEPT UNSAFE TOOLS":
                    msg = "Unsafe tool registration aborted: confirmation phrase not accepted."
                    _emit_tools_cli_output(
                        {"ok": False, "action": "register", "error": msg},
                        as_json=args.json,
                        text=msg,
                    )
                    return 1
            else:
                names = ", ".join(n for n, _ in unsafe_flagged)
                msg = (
                    f"Unsafe/write-capable tool(s) detected ({names}); "
                    "pass --accept-unsafe or confirm interactively in a TTY."
                )
                _emit_tools_cli_output(
                    {"ok": False, "action": "register", "error": msg},
                    as_json=args.json,
                    text=f"Error: {msg}",
                )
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
        if enterprise:
            import os

            raw_key = os.environ.get("LLAMA_MCP_SIGNING_KEY", "").strip()
            if raw_key:
                from llama_mcp_bridge.enterprise.audit import ChainedAuditLedger

                ledger = ChainedAuditLedger(state_dir / "audit_chain.jsonl", raw_key.encode("utf-8"))
                ledger.append(
                    "tools_registered",
                    {
                        "tools_ini": str(tools_ini),
                        "preset_access": pol_or_err,
                        "tools": sorted(loaded_specs.keys()),
                        "unsafe_tools": [n for n, _ in unsafe_flagged],
                    },
                )
        _emit_tools_cli_output(
            {
                "ok": True,
                "action": "register",
                "auth": auth_msg,
                "preset_access": pol_or_err,
                "migrated_presets": migrated_presets,
                "tools_ini": str(tools_ini),
                "registration": str(reg_path),
                "bridge_ini": str(bridge_ini),
            },
            as_json=args.json,
            text=f"Registered {tools_ini} ({auth_msg}, preset_access={pol_or_err}). Updated {bridge_ini}.",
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
