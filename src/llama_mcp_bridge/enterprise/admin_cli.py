"""Enterprise administration CLI (llama-mcp-admin) for hash-chained audit ledgers and integrity policy."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from llama_mcp_bridge.config import get_config_home
from llama_mcp_bridge.enterprise.audit import ChainedAuditLedger
from llama_mcp_bridge.enterprise.policy import (
    INTEGRITY_MODES,
    evaluate_integrity_policy,
    normalise_integrity_mode,
)

__all__ = ["main"]


def _resolve_key(key_hex: str | None, *, require_explicit: bool = False) -> bytes:
    raw = (key_hex or os.environ.get("LLAMA_MCP_SIGNING_KEY", "")).strip()
    if raw:
        return raw.encode("utf-8")
    if require_explicit:
        raise ValueError("Explicit signing key required via --key or LLAMA_MCP_SIGNING_KEY.")
    return b"llama-mcp-default-local-signing-key"


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for ``llama-mcp-admin``."""
    parser = argparse.ArgumentParser(
        prog="llama-mcp-admin",
        description="Enterprise administration CLI for audit chain and integrity policy.",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=get_config_home() / "audit_chain.jsonl",
        help="Path to audit_chain.jsonl.",
    )
    parser.add_argument(
        "--ratchet",
        type=Path,
        default=get_config_home() / "integrity_ratchet.json",
        help="Path to signed integrity ratchet anchor.",
    )
    parser.add_argument("--signing-key", type=str, default=None, help="HMAC signing key (or LLAMA_MCP_SIGNING_KEY).")
    parser.add_argument(
        "--break-glass-reset-integrity",
        action="store_true",
        help="Reset a locked/corrupted integrity ratchet anchor (requires TTY confirmation or --recovery-token).",
    )
    parser.add_argument("--recovery-token", type=str, default=None, help="Non-interactive break-glass recovery token.")
    parser.add_argument("--os-auth", action="store_true", help="Require OS-level human authentication before privileged operations.")
    parser.add_argument("--gui-auth", action="store_true", help="Prefer native GUI OS authentication dialog (implies --os-auth).")

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("init-chain", help="Initialise a signed genesis audit_chain.jsonl and head anchor.")
    sub.add_parser("verify-chain", help="Verify chain continuity, payload hashes, signatures, and head anchor.")
    sub.add_parser("audit-rewind", help="Reverse-walk block transactions from head to genesis.")
    set_p = sub.add_parser("set-integrity-mode", help="Verify chain and update integrity_mode + ratchet anchor.")
    set_p.add_argument("mode", choices=list(INTEGRITY_MODES), help="Target integrity mode.")

    args = parser.parse_args(argv)
    is_privileged = args.command in ("init-chain", "set-integrity-mode") or args.break_glass_reset_integrity
    if is_privileged and (args.os_auth or args.gui_auth):
        from llama_mcp_bridge.os_auth import verify_human_os_auth

        ok_os, os_msg = verify_human_os_auth(
            gui_mode=bool(args.gui_auth),
            reason=f"Authorize llama-mcp-admin {args.command or 'break-glass'}",
        )
        if not ok_os:
            print(f"Error: OS authentication failed: {os_msg}", file=sys.stderr)
            return 1
    require_explicit = (
        os.environ.get("LLAMA_MCP_REQUIRE_EXPLICIT_KEY") == "1"
        and is_privileged
    )
    try:
        key = _resolve_key(args.signing_key, require_explicit=require_explicit)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    ledger = ChainedAuditLedger(args.ledger, key)

    if args.break_glass_reset_integrity:
        if args.recovery_token:
            expected_tok = os.environ.get("LLAMA_MCP_RECOVERY_TOKEN", "").strip()
            if expected_tok:
                import hmac

                if not hmac.compare_digest(args.recovery_token.strip(), expected_tok):
                    print("Error: Invalid --recovery-token for break-glass reset.", file=sys.stderr)
                    return 1
        else:
            if not sys.stdin.isatty():
                print("Error: --break-glass-reset-integrity requires an interactive TTY or --recovery-token.", file=sys.stderr)
                return 1
            confirm = input("Type RESET-INTEGRITY to confirm break-glass ratchet reset: ").strip()
            if confirm != "RESET-INTEGRITY":
                print("Aborted.", file=sys.stderr)
                return 1
        marker = args.ratchet.with_suffix(".break_glass_warning")
        marker.write_text("BREAK-GLASS INTEGRITY RESET PERFORMED\n", encoding="utf-8")
        args.ratchet.unlink(missing_ok=True)
        print(f"Ratchet anchor reset; warning marker written to {marker}.")
        return 0

    if args.command == "init-chain":
        if ledger.ledger_path.is_file() and ledger.ledger_path.stat().st_size > 0:
            ok, msg = ledger.verify_chain()
            if not ok:
                print(f"Error: existing chain failed verification: {msg}", file=sys.stderr)
                return 1
            print(f"Chain already initialised and valid at {ledger.ledger_path}.")
            return 0
        blk = ledger.append("genesis", {"version": "1.x"})
        print(f"Initialised genesis block seq={blk['seq']} hash={blk['block_hash'][:12]}.")
        return 0

    if args.command == "verify-chain":
        ok, msg = ledger.verify_chain()
        if not ok:
            print(f"VERIFY FAILED: {msg}", file=sys.stderr)
            return 1
        print(f"VERIFY OK ({msg})")
        return 0

    if args.command == "audit-rewind":
        ok, msg = ledger.verify_chain()
        try:
            blocks = ledger._read_blocks()
        except (OSError, json.JSONDecodeError) as exc:
            print(f"REWIND ALERT: {msg or exc}", file=sys.stderr)
            return 1
        for blk in reversed(blocks):
            if isinstance(blk, dict):
                print(f"seq={blk.get('seq')} event={blk.get('event')} hash={str(blk.get('block_hash', ''))[:12]}")
        if not ok:
            print(f"REWIND ALERT: {msg}", file=sys.stderr)
            return 1
        return 0

    if args.command == "set-integrity-mode":
        ok, msg = ledger.verify_chain()
        if not ok:
            print(f"Refusing mode change: chain verification failed ({msg}).", file=sys.stderr)
            return 1
        from llama_mcp_bridge.enterprise.tenant import advisory_file_lock

        target_mode = normalise_integrity_mode(args.mode)
        ratchet_p = Path(args.ratchet) if args.ratchet else None
        lock_target = (
            ratchet_p.with_name(ratchet_p.name + ".tx.lock")
            if ratchet_p is not None
            else ledger.ledger_path.with_name(ledger.ledger_path.name + ".tx.lock")
        )
        with advisory_file_lock(lock_target):
            prev_ratchet: bytes | None = ratchet_p.read_bytes() if (ratchet_p is not None and ratchet_p.is_file()) else None
            res = evaluate_integrity_policy(
                target_mode,
                ratchet_path=args.ratchet,
                key=key,
                signed_downgrade=True,
                ledger=ledger,
            )
            if res.quarantined or res.effective_mode != target_mode:
                print(
                    f"Error: Integrity mode transition to '{target_mode}' was not applied "
                    f"(effective={res.effective_mode}, quarantined={res.quarantined}: {res.reason}).",
                    file=sys.stderr,
                )
                return 1
            written_ratchet: bytes | None = (
                ratchet_p.read_bytes() if (ratchet_p is not None and ratchet_p.is_file()) else None
            )
            prev_ledger_size = ledger.ledger_path.stat().st_size if ledger.ledger_path.is_file() else 0
            try:
                ledger.append("integrity_mode_transition", {"mode": res.effective_mode})
            except OSError:
                cur_ledger_size = ledger.ledger_path.stat().st_size if ledger.ledger_path.is_file() else 0
                if (
                    cur_ledger_size == prev_ledger_size
                    and ratchet_p is not None
                    and prev_ratchet is not None
                    and ratchet_p.is_file()
                    and ratchet_p.read_bytes() == written_ratchet
                ):
                    ratchet_p.write_bytes(prev_ratchet)
                raise
        print(f"Integrity mode set to {res.effective_mode}.")
        return 0

    parser.print_help()
    return 1
