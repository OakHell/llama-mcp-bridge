# Roadmap — `llama-mcp-bridge`

For shipped milestones (`v0.1.0`–`v1.2.1`), see [SHIPPED.md](SHIPPED.md) and [CHANGELOG.md](CHANGELOG.md). For the active issue and feature checklist, see [TRACKER.md](TRACKER.md).

## Current Release

### `v1.5.3` — Runtime `models.server.ini` Materialisation & Synchronous Reload Sync
Added `materialize_server_models_ini()` in `supervisor.py` to strip bridge-owned metadata keys into `.cache/models.server.ini` atomically, updated `LlamaSupervisor` and `service_install.py` to point `--models-preset` at the sanitised file, wired synchronous refresh into `check_and_reload_models_ini()` (`bridge.py`) and `models_cli.py`, and enhanced `--selftest` (`diagnostics.py`, `installer.py --fix`) with pre-flight config validation, on-disk text-output preset fallback, `system-prompt` injection, inline `--doctor` diagnostics, and log path reporting.
- Active `1.x` stability contract ([STABILITY.md](STABILITY.md)) across CLI entrypoints, `--json` schemas, `bridge.ini` `schema_version = 3`, and the static MCP tools (`--enterprise` / `enterprise_mode = true` remains **Pre-1.0 Provisional**).

## Upcoming

- **`v1.6.0` — Planned Cleanup:** Removal of deprecated `ask_batch` and `file_slices` compatibility shims.
- **Field Validation:** Gathering staging/production feedback on `--enterprise` (`E3`, `E7`, `E11`) before graduating it into the `1.x` SemVer contract.
