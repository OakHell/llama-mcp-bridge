# CLI Reference & Troubleshooting

## Console Scripts (`pyproject.toml`)

1. **`llama-mcp-bridge`** — Starts the FastMCP server (stdio).
2. **`llama-mcp-install`** — Installer, diagnostics, and client configurator:
   - `--mode {prebuilt|source-hermetic|source-system|system-bin}`, `--install-service`, `--configure-client <client> --apply`
   - `--download-models`, `--verify-models`, `--verify-all`, `--tier`, `--residency {stingy|moderate|snappy}`
   - `--migrate-config`, `--regenerate-config`, `--enable-embeddings {default|lite}`, `--enterprise`
   - `--doctor [--verify-sha]`, `--selftest [--fix]`, `--profile [--cooldown 3.0] [--quick] [--no-prompt]`, `--ps`, `--json`
   - `--export-config`, `--diff-config`, `--model-info`, `--check-update`, `--uninstall`
3. **`llama-mcp-ps`** — Lists running `llama-server` processes and ports.
4. **`llama-mcp-models`** — Model & device manager:
   - `list | add | remove | migrate-layout | import`
   - `--hf REPO[:QUANT]`, `--file PATH`, `--mmproj PATH`, `--tune-mode {conservative|approximate}`
   - `--import-ollama`, `--import-lmstudio <dir>`, `--prune-links`
   - `--configure-devices [--no-prompt]`, `--profile`, `--tune`, `--bench [--preset <name>]`, `--verify-draft <preset>`, `--with-draft`, `--draft-model <path>`
5. **`llama-mcp-config check <path> --type {auto|bridge|models}`** — Validates INI syntax and schema.
6. **`llama-mcp-chat`** — Stateful CLI & interactive TUI (`--session`, `--preset`, `--workspace`, `--sandbox-root`, `--inspect {on|off}`, `--file`, `--list`, `--reset`, `--delete`, `--json`).

## Troubleshooting & Failure Classification

- **`--doctor` shows `Standby`:** Normal when `auto_spawn = true`; `llama-server` spawns lazily on the first tool call.
- **VRAM OOM or Cold-Swap Timeout (Failure Classification):** `http_resilience.py` inspects `server_log` tails to distinguish VRAM OOM from cold-swap / request timeouts. When `fallback_on_oom = true` in `bridge.ini`, OOMs automatically retry on `fallback_preset` (e.g. `digest`); otherwise lower `ctx-size` in `models.ini` or set `residency = stingy`.
- **Chronic `CPU_Mapped` Spillover:** Run `llama-mcp-models --profile` and `llama-mcp-models --tune` after `>= 3` completions, or re-run `llama-mcp-models --configure-devices` on multi-GPU hosts.
- **Windows Missing CUDA DLLs:** Re-run `llama-mcp-install --mode prebuilt -y` to co-locate companion CUDA runtime DLLs.
- **macOS `codesign` / Gatekeeper Block on `llama-server`:** If macOS blocks or kills a downloaded `llama-server` binary, ad-hoc sign it with `codesign --force --deep --sign - <path/to/llama-server>` (or remove the quarantine attribute with `xattr -d com.apple.quarantine <path/to/llama-server>`).
