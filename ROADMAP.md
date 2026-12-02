# Roadmap — `llama-mcp-bridge`

For shipped milestones (`v0.1.0`–`v1.2.1`), see [SHIPPED.md](SHIPPED.md) and [CHANGELOG.md](CHANGELOG.md). For the active issue and feature checklist, see [TRACKER.md](TRACKER.md).

## Current Release

### `v1.5.2` — `sandbox_root` `Path.cwd()` Fallback & XML `<tool_call>` Inspection Hardening
- Active `1.x` stability contract ([STABILITY.md](STABILITY.md)) across CLI entrypoints, `--json` schemas, `bridge.ini` `schema_version = 3`, and the static MCP tools (`--enterprise` / `enterprise_mode = true` remains **Pre-1.0 Provisional**).

## Upcoming

- **`v1.6.0` — Planned Cleanup:** Removal of deprecated `ask_batch` and `file_slices` compatibility shims.
- **Field Validation:** Gathering staging/production feedback on `--enterprise` (`E3`, `E7`, `E11`) before graduating it into the `1.x` SemVer contract.
