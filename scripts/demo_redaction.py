#!/usr/bin/env python3
"""Ephemeral, self-explanatory demonstration of S14 secret redaction."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from llama_mcp_bridge.chat_lite import ChatSession
from llama_mcp_bridge.secrets import SecretVault, prepare_secret_request

BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
RESET = "\033[0m"


def _pause(delay: float, mult: float = 1.0) -> None:
    if delay > 0:
        time.sleep(delay * mult)


def _header(title: str) -> None:
    print(f"\n{BOLD}{CYAN}━━━ {title} ━━━{RESET}", flush=True)


def run_demo(live: bool = False, delay: float = 1.3) -> int:
    """Run all three S14 secret-redaction flows inside an ephemeral TemporaryDirectory."""
    canary_key = "canary_demo_key_9f8e7d6c5b4a"
    canary_pass = "canary_pg_pass_42"

    print(f"{BOLD}Llama MCP Bridge — Secret Redaction & Egress Protection{RESET}", flush=True)
    print(f"{DIM}Workspace: ephemeral TemporaryDirectory (auto-deleted on exit){RESET}", flush=True)
    _pause(delay, 0.8)

    with tempfile.TemporaryDirectory(prefix="llama-mcp-redaction-demo-") as tmpdir:
        ws = Path(tmpdir)
        env_file = ws / ".env"
        env_file.write_text(
            f"DEMO_CANARY_API_KEY={canary_key}\nDEMO_DB_PASS={canary_pass}\n",
            encoding="utf-8",
        )

        # ── Step 1: Safe secret_slices (⟦SEC:1⟧, ⟦SEC:2⟧) ────────────────────
        _header("1/3  Safe secret_slices: Local Injection + Egress Redaction")
        print(f"  {DIM}Input (.env lines 1-2):{RESET}")
        print(f"    DEMO_CANARY_API_KEY={YELLOW}{canary_key}{RESET}")
        print(f"    DEMO_DB_PASS={YELLOW}{canary_pass}{RESET}")
        _pause(delay)

        vault1, block1, _, _, _, _ = prepare_secret_request(secret_slices=[f"{env_file}:1-2"])
        try:
            assert "[SECRETS]" in block1
            print(f"  {DIM}Local llama-server sees:{RESET}  [SECRETS] block injected in-memory only")
            raw_model_reply = f"Connected using key={canary_key} and password={canary_pass}."
            redacted_reply = vault1.redact(raw_model_reply)
            print(f"  {DIM}Model raw reply:{RESET}        {RED}{raw_model_reply}{RESET}")
            print(f"  {DIM}MCP caller receives:{RESET}    {GREEN}{redacted_reply}{RESET}")
        finally:
            vault1.clear()
        _pause(delay, 1.4)

        # ── Step 2: Accidental .env in file_paths → Automatic Eviction ───────
        _header("2/3  Accidental .env in file_paths → Eviction & Capability Penalty")
        print(f"  {DIM}Call:{RESET} ask_preset(..., file_paths=['.env'], inspect_mode=True)")
        _pause(delay, 0.8)

        vault2, _, filtered2, eff_inspect2, suspended2, warns2 = prepare_secret_request(
            file_paths=[str(env_file)],
            inspect_mode=True,
        )
        try:
            print(f"  {YELLOW}Evicted from file_paths:{RESET} filtered_file_paths={filtered2}")
            print(
                f"  {YELLOW}Turn penalties applied:{RESET}  "
                f"inspect_mode={eff_inspect2}, custom_tools_suspended={suspended2}"
            )
            if warns2:
                print(f"  {DIM}Warning:{RESET} {warns2[0].splitlines()[0]}")
        finally:
            vault2.clear()
        _pause(delay, 1.4)

        # ── Step 3: llama-mcp-chat /secrets & session.json Scrubbing ─────────
        _header("3/3  llama-mcp-chat /secrets → session.json Disk Scrubbing")
        session = ChatSession.load(ws, "redaction-demo", preset="digest")
        vault3 = SecretVault()
        vault3.register_text(env_file.read_text(encoding="utf-8"))
        session._secret_vault = vault3  # type: ignore[attr-defined]

        if not live:
            mock_sup = MagicMock()
            mock_sup.ensure_running.return_value = True
            ok_resp = MagicMock(status_code=200)
            ok_resp.json.return_value = {
                "choices": [{"message": {"content": f"Config verified for {canary_key}."}}]
            }
            with (
                patch("llama_mcp_bridge.chat_lite.LlamaSupervisor", return_value=mock_sup),
                patch("requests.post", return_value=ok_resp),
            ):
                reply = session.send("Verify .env credentials")
        else:
            reply = session.send("Verify .env credentials")

        if reply.startswith("Error:"):
            print(reply, file=sys.stderr)
            return 1
        saved = json.loads(session.session_path.read_text(encoding="utf-8"))
        last_msg = saved["messages"][-1]["content"]
        assert canary_key not in json.dumps(saved)
        print(f"  {DIM}TUI output:{RESET}             {GREEN}{reply}{RESET}")
        print(f"  {DIM}Saved in session.json:{RESET}  {GREEN}{last_msg}{RESET}")
        _pause(delay, 1.5)

    print(f"\n{GREEN}✓ Temp workspace destroyed; zero secrets written to disk.{RESET}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ephemeral S14 secret-redaction demo.")
    parser.add_argument("--mock", action="store_true", default=True, help="Run offline with mocked inference (default).")
    parser.add_argument("--live", action="store_true", help="Run against a live local llama-server.")
    parser.add_argument("--delay", type=float, default=1.3, help="Seconds to pause between steps (0 to disable).")
    args = parser.parse_args(argv)
    return run_demo(live=bool(args.live), delay=max(0.0, args.delay))


if __name__ == "__main__":
    sys.exit(main())
