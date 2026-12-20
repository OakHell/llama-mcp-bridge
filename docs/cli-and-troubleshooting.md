# CLI Reference & Troubleshooting

This guide covers all 8 console scripts defined in `pyproject.toml` and common troubleshooting steps.

## Console Scripts

### `llama-mcp-bridge`
Starts the FastMCP server over stdio.

| Flag | Description |
| :--- | :--- |
| `--enterprise` | Enable `[enterprise]` multi-tenant isolation, audit logging, and integrity checks |
| `--min-integrity-mode {none\|static\|chained}` | External integrity floor (cannot be downgraded by `bridge.ini`) |
| `--log-format {text\|json}` | Select structured JSON or human-readable log output |
| `--metrics` | Expose Prometheus `/metrics` and `/healthz` endpoints |

### `llama-mcp-install`
Installer, diagnostics, and MCP client configurator.

| Category | Flags |
| :--- | :--- |
| **Installation & Service** | `--mode {prebuilt\|source-hermetic\|source-system\|system-bin}`, `--install-service`, `--configure-client <client> --apply`, `--uninstall` |
| **Models & Config** | `--download-models`, `--verify-models`, `--verify-all`, `--tier`, `--residency {stingy\|moderate\|snappy}`, `--migrate-config`, `--regenerate-config`, `--enable-embeddings {default\|lite}`, `--enterprise` |
| **Diagnostics & Info** | `--doctor [--verify-sha]`, `--selftest [--fix]`, `--profile [--cooldown 3.0] [--quick] [--no-prompt]`, `--ps`, `--json`, `--export-config`, `--diff-config`, `--model-info`, `--check-update` |
| **Uninstall** | `--uninstall [--dry-run] [--purge] [--yes\|--no-prompt]` (default safe tier removes services, GUI launchers, MCP configs, skills, and transient state while preserving models, INIs, and `audit_chain.jsonl`; `--purge` wipes everything) |

### `llama-mcp-ps`
Lists running `llama-server` processes, ports, and active workspace status.

### `llama-mcp-models`
Model, device, and speculative draft-model manager.

| Subcommand / Flag | Description |
| :--- | :--- |
| `list \| add \| remove \| migrate-layout \| import` | Manage presets and canonical GGUF storage |
| `--hf REPO[:QUANT]`, `--file PATH`, `--mmproj PATH` | Add Hugging Face or local GGUF models |
| `--tune-mode {conservative\|approximate}` | Auto-size context/KV cache from GGUF headers |
| `--import-ollama`, `--import-lmstudio --lmstudio-dir <dir>`, `--prune-links` | Import external model stores or prune unused symlinks |
| `--configure-devices [--no-prompt]` | Interactive or non-interactive multi-GPU routing wizard |
| `--profile`, `--tune`, `--bench [--preset <name>]` | Profile runtime throughput, tune spillover, or run KV-cache recall benchmarks |
| `--verify-draft <preset>`, `--with-draft`, `--draft-model <path>` | Pair and benchmark speculative draft models |

### `llama-mcp-config`
Validates INI syntax and schema:

```bash
llama-mcp-config check <path> --type {auto|bridge|models}
```

### `llama-mcp-chat`
Stateful CLI and interactive terminal UI.

| Flag | Description |
| :--- | :--- |
| `--session <id>`, `--list`, `--reset`, `--delete <id>` | Manage persistent chat sessions |
| `--preset <name>`, `--workspace <path>`, `--sandbox-root <path>` | Override target preset or workspace containment |
| `--inspect`, `--file <path[:start-end]>` | Enable read-only workspace inspection (use `/inspect on\|off` in chat) and attach file slices |
| `--tools`, `--tool <name>` | Enable scoped `tools.ini` tool-calling for the local model (disabled by default) |
| `--ipc`, `--json` | Run headless JSON-lines IPC mode (for `llama-mcp-gui`) or emit JSON output |

### `llama-mcp-admin`
Enterprise integrity ledger and anti-downgrade ratchet administration.

| Subcommand / Flag | Description |
| :--- | :--- |
| `init-chain` | Initialise a signed genesis `audit_chain.jsonl` and head anchor |
| `verify-chain` | Verify chain continuity, payload hashes, signatures, and head anchor |
| `audit-rewind` | Reverse-walk block transactions from head to genesis to pinpoint tampering |
| `set-integrity-mode <none\|static\|chained>` | Verify chain and update `integrity_mode` + ratchet anchor |
| `--signing-key <key>` | HMAC signing key (or `LLAMA_MCP_SIGNING_KEY`) |
| `--break-glass-reset-integrity` | Emergency ratchet reset (interactive TTY or `--recovery-token <token>`) |
| `--os-auth` / `--gui-auth` | Require OS-level human authentication (`sudo`/`doas`/`pkexec`/Touch ID/CredUI) before privileged operations |
| `--json` | Emit machine-readable JSON output |

### `llama-mcp-tools`
Human-authenticated registration and HMAC-SHA256 verification for custom `tools.ini`.

| Subcommand / Flag | Description |
| :--- | :--- |
| `register [--preset-access <mode>] [--keep-models-tools] [--models-ini <path>] [--accept-unsafe] [--gui-auth] [--json]` | Verify human presence via native OS auth, migrate legacy `models.ini` `tools = ...`, write registration digest, and enable `[tools] custom_tools_enabled = true` |
| `verify [--json]` | Verify `tools.ini` against its stored opaque HMAC-SHA256 registration digest |
| `status [--json]` | Show `tools.ini` registration and `bridge.ini` `[tools]` status |

---

## Troubleshooting & Failure Classification

- **`--doctor` shows `Standby`:** Normal when `auto_spawn = true`; `llama-server` spawns lazily on the first tool call.
- **VRAM OOM or Cold-Swap Timeout:** `http_resilience.py` inspects `server_log` tails to distinguish VRAM OOM from cold-swap or request timeouts. When `fallback_on_oom = true` in `bridge.ini`, OOMs automatically retry on `fallback_preset` (e.g. `digest`); otherwise lower `ctx-size` in `models.ini` or set `residency = stingy`.
- **Chronic `CPU_Mapped` Spillover:** Run `llama-mcp-models --profile` and `llama-mcp-models --tune` after `>= 3` completions, or re-run `llama-mcp-models --configure-devices` on multi-GPU hosts.
- **Windows Missing CUDA DLLs:** Re-run `llama-mcp-install --mode prebuilt -y` to co-locate companion CUDA runtime DLLs.
- **macOS `codesign` / Gatekeeper Block on `llama-server`:** If macOS blocks or kills a downloaded `llama-server` binary, ad-hoc sign it with:
  ```bash
  codesign --force --deep --sign - <path/to/llama-server>
  ```
  (or remove the quarantine attribute with `xattr -d com.apple.quarantine <path/to/llama-server>`).
