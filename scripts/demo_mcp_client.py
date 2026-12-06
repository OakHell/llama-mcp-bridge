#!/usr/bin/env python3
"""Minimal zero-dependency MCP stdio client for local demos."""
from __future__ import annotations

import json
import subprocess
import sys


def _send(proc: subprocess.Popen[str], payload: dict[str, object]) -> dict[str, object]:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("MCP server closed stdout unexpectedly")
        msg = json.loads(line)
        if "id" in msg:
            return msg


def main() -> None:
    tool_name = sys.argv[1] if len(sys.argv) > 1 else "get_bridge_status"
    proc = subprocess.Popen(
        ["uv", "run", "llama-mcp-bridge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        _send(proc, {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "llama-mcp-demo", "version": "1.0.0"},
            },
        })
        assert proc.stdin is not None
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()

        tools = _send(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = [t["name"] for t in tools["result"]["tools"]]  # type: ignore[index]
        print(f"Tools ({len(names)}): {', '.join(names)}\n")

        res = _send(proc, {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": {}},
        })
        raw = res["result"]["content"][0]["text"]  # type: ignore[index]
        data = json.loads(raw)
        compact: dict[str, object] = {}
        for k, v in data.items():
            if v is None:
                continue
            if isinstance(v, dict) and len(v) > 4:
                compact[k] = list(v.keys())
            elif isinstance(v, list) and len(v) > 5:
                compact[k] = v[:5]
            else:
                compact[k] = v
        print(json.dumps(compact, indent=2))
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()