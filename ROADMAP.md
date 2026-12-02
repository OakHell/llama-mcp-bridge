# Roadmap — `llama-mcp-bridge`

For shipped milestones (`v0.1.0`–`v1.2.1`), see [SHIPPED.md](SHIPPED.md) and [CHANGELOG.md](CHANGELOG.md). For the active issue and feature checklist, see [TRACKER.md](TRACKER.md).

## Current Release

### `v1.4.3` — Context-Budget Guard, Fast Loopback Fallback & Metadata Parity
- Active `1.x` stability contract ([STABILITY.md](STABILITY.md)) across CLI entrypoints, `--json` schemas, `bridge.ini` `schema_version = 1`, and the 5 static MCP tools (`--enterprise` / `enterprise_mode = true` remains **Pre-1.0 Provisional**).

## Upcoming

- **`v1.5.0` — Config-Driven Presets, Two-Tier Sandbox & Bounded Inspection:** Six-wave release covering config-driven presets, cycle-guarded `fallback-preset`, and `--regenerate-config` (Wave 1); `S11` `sandbox_root`/`policy_root` `.gitignore` containment (`sandbox.py`, Wave 2); unified `file_paths` with inline slicing and implicit semantic search (Wave 3); unified multi-prompt `ask_preset` and `ask_batch` deprecation (Wave 4); `F38` bounded read-only inspection loop (`inspector.py`, Wave 5); and `T40`/`D65` documentation overhaul and release prep (Wave 6).
- **Field Validation:** Gathering staging/production feedback on `--enterprise` (`E3`, `E7`, `E11`) before graduating it into the `1.x` SemVer contract.
