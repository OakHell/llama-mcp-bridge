# Roadmap — `llama-mcp-bridge`

For shipped milestones (`v0.1.0`–`v1.1.0`), see [SHIPPED.md](SHIPPED.md) and [CHANGELOG.md](CHANGELOG.md). For the active issue and feature checklist, see [TRACKER.md](TRACKER.md).

## Current Release

### `v1.1.0` — Transparency, `mmproj` Subfolders & Multimodal Metadata
- Active `1.x` stability contract ([STABILITY.md](STABILITY.md)) across CLI entrypoints, `--json` schemas, `bridge.ini` `schema_version = 1`, and the 5 static MCP tools (`--enterprise` / `enterprise_mode = true` remains **Pre-1.0 Provisional**).

## Upcoming (`v1.2.0`)
- Audio input (`audio_path` / `audio_paths`), workspace-bounded `output_path`, and `/v1/audio/speech` TTS routing (`F32`–`F33`, `S10`, `T37`, `D62`).

## Post-`v1.1.0` Themes (Tracked in [TRACKER.md](TRACKER.md))

- **Audio & Media Routing (`v1.2.0`):** `audio_path` / `audio_paths` (`input_audio` content parts) with upfront modality preflight (`F32`), workspace-bounded `output_path` and `/v1/audio/speech` TTS routing (`F33`), and traversal bounds (`S10`).
- **Verification & Documentation:** Regression tests for audio inputs, TTS routing, and `output_path` security (`T37`), plus updated guides (`D62`).
- **Field Validation:** Gathering staging/production feedback on `--enterprise` (`E3`, `E7`, `E11`) before graduating it into the `1.x` SemVer contract.
