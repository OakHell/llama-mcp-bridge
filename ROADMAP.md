# Roadmap — `llama-mcp-bridge`

For shipped milestones (`v0.1.0`–`v1.2.1`), see [SHIPPED.md](SHIPPED.md) and [CHANGELOG.md](CHANGELOG.md). For the active issue and feature checklist, see [TRACKER.md](TRACKER.md).

## Current Release

### `v1.4.1` — Embedding Presets (`embed` / `embed-lite`), `--enable-embeddings` & `/v1/embeddings` Prefixes
- Active `1.x` stability contract ([STABILITY.md](STABILITY.md)) across CLI entrypoints, `--json` schemas, `bridge.ini` `schema_version = 1`, and the 5 static MCP tools (`--enterprise` / `enterprise_mode = true` remains **Pre-1.0 Provisional**).

## Upcoming

- **`v1.3.0` — Audio, TTS & Ephemeral Multimedia:** `audio_path` / `audio_paths` (`input_audio` content parts) with upfront modality preflight (`F32`), workspace-bounded `output_path` and `/v1/audio/speech` TTS routing (`F33`), ephemeral binary-to-multimedia rendering (`F34`), traversal bounds (`S10`), regression tests (`T37`), and updated guides (`D62`).
- **`v1.4.0` — Targeted Context Slices & Hybrid Search:** `file_slices` `path:line` / `path:start-end` range merging (`F35`), keyword search + structural `adaptive_window` expansion (`F36`), zero-DB hybrid BM25 + optional `/v1/embeddings` RRF semantic search & 3-tier `/tokenize` budgeter (`F37`), tests (`T39`), and docs (`D64`).
- **`v1.5.0` — Bounded Read-Only Tool Loop & Two-Tier Sandbox:** Opt-in `allow_tools = true` / `tools = readonly_fs` / `max_tool_turns = N` inspection loop (`F38`), `sandbox_root` + `policy_root` `.gitignore` containment (`S11`), tests (`T40`), and docs (`D65`).
- **Field Validation:** Gathering staging/production feedback on `--enterprise` (`E3`, `E7`, `E11`) before graduating it into the `1.x` SemVer contract.
