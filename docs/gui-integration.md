# GUI CLI/IPC Integration Guide (`llama-mcp-gui`)

External GUI frontends (such as C++/Dear ImGui wrappers) should integrate with `llama-mcp-bridge` using the machine-readable contract in [gui-integration-schema.json](gui-integration-schema.json).

## 1. Non-Interactive CLI Invocation
- Always pass `--json` and `--no-prompt` (or `--yes`) when invoking `llama-mcp-install`, `llama-mcp-ps`, or `llama-mcp-models`. For configuration validation, invoke `llama-mcp-config check <path>` and consume its exit status and text output.
- For streaming chat sessions, invoke `llama-mcp-chat --ipc` to exchange JSON-lines over stdin/stdout.

## 2. HTTP Health & Telemetry Polling
- Poll `GET /livez` and `GET /readyz` (`200` = ready, `503` = not ready with JSON `reason`).
- Scrape `GET /metrics/prometheus` for `llama_mcp_chain_head_info`, `llama_mcp_integrity_mode`, and per-tenant quota gauges.

## 3. Integrity Policy & `STANDBY` Quarantine
- When `[enterprise] integrity_mode` is `static` or `chained`, `bridge.ini` and `tools.ini` require valid detached `.sig` files before parsing.
- Never overwrite `audit_chain.jsonl` or `integrity_ratchet.json` directly from a GUI; shell out to `llama-mcp-admin` (`verify-chain`, `set-integrity-mode`, or `--break-glass-reset-integrity --recovery-token ...`).
