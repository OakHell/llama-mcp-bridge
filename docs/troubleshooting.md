# Troubleshooting

## 1. `--doctor` reports `Standby`
This is normal when `auto_spawn = true` in `bridge.ini`. `llama-server` spawns lazily on the first MCP tool call. Run `llama-mcp-install --selftest` (or `--selftest --fix` to auto-repair/migrate configs) to verify end-to-end auto-spawn; failures print exact `llama-server.log` / audit log paths and inline `--doctor` diagnostics.
Note: `llama-server` receives a runtime-sanitised `.cache/models.server.ini` (with bridge-owned metadata keys stripped), refreshed automatically on `models.ini` live edits and CLI writes.

## 2. Newly added preset not recognised by `ask_preset`
Ensure the `[<name>]` section is present in `models.ini` (and not excluded by `allowed_presets` in `bridge.ini`). `llama-mcp-bridge` hot-reloads `models.ini` automatically, so `ask_preset(preset="<name>", ...)` works immediately without restarting your MCP client.

## 3. VRAM Out-of-Memory (OOM) or cold-swap timeout
- Set `residency = stingy` or `fallback_on_oom = true` in `bridge.ini`.
- Lower `ctx-size` in `models.ini`, or re-run `llama-mcp-models add --tune-mode conservative`.
- See [failure-classification.md](failure-classification.md).

## 4. `Config schema | WARN | unversioned (< 1)`
Run `llama-mcp-install --migrate-config` to add `schema_version = 1` with an atomic `.ini.bak` backup.

## 5. Windows `llama-server.exe` missing CUDA DLLs
Re-run `llama-mcp-install --mode prebuilt -y` so companion CUDA runtime DLLs (`cudart64_*.dll`, `cublas64_*.dll`, `cublasLt64_*.dll`) are co-located alongside `llama-server.exe`.

## 6. macOS Gatekeeper / `codesign` errors
Run `codesign --force --deep -s - <workspace>/bin/llama-server` (or re-run `llama-mcp-install --mode prebuilt -y` to apply ad-hoc signing to extracted Mach-O binaries and `.dylib`/`.metallib` files).

## 7. Chronic `CPU_Mapped` Spillover Alerts
- When `telemetry.json` records `>= 3` completions with partial GPU layer offload or `CPU_Mapped` host RAM spillover, run `llama-mcp-models --profile` to inspect per-preset offload ratios and `llama-mcp-models --tune` for concrete `ngl` / `ctx-size` or multi-GPU routing adjustments (or re-run `llama-mcp-models --configure-devices` on multi-GPU hosts).
