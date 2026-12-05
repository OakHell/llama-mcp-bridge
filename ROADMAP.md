# Roadmap — `llama-mcp-bridge`

For shipped milestones (`v0.1.0`–`v1.2.1`), see [SHIPPED.md](SHIPPED.md) and [CHANGELOG.md](CHANGELOG.md). For the active issue and feature checklist, see [TRACKER.md](TRACKER.md).

## Current Release

### `v1.6.1` — Legacy `0.8.0` Layout Migration in `--migrate-config`
Restored `migrate_models_layout()` invocation inside `llama-mcp-install --migrate-config` (`installer.py`) to automatically upgrade legacy `0.8.0` flat `models/*.gguf` layouts into `models/canonical/` and per-preset symlinks.

### `v1.6.0` — Data-Oriented Consolidation & `ask_batch` Removal
Removed the deprecated `ask_batch` MCP tool (consolidated into `ask_preset(prompt=[...])`), introduced immutable `mtime_ns`-keyed `IniSnapshot` / `PresetSpec` caching (`config.py`), `HardwareSnapshot` (`hardware.py`), shared atomic writes/symlinks (`paths.py`), shared auth-header/error-classification helpers (`http_resilience.py`), and added AST regression tests for acyclic module-level imports and duplicate-function detection.
- Active `1.x` stability contract ([STABILITY.md](STABILITY.md)) across CLI entrypoints, `--json` schemas, `bridge.ini` `schema_version = 3`, and the 5 static MCP tools (`--enterprise` / `enterprise_mode = true` remains **Pre-1.0 Provisional**).

## Upcoming

- **Field Validation:** Gathering staging/production feedback on `--enterprise` (`E3`, `E7`, `E11`) before graduating it into the `1.x` SemVer contract.
