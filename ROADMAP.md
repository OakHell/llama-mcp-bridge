# Roadmap — `llama-mcp-bridge`

For shipped milestones (`v0.1.0`–`v1.2.1`), see [SHIPPED.md](SHIPPED.md) and [CHANGELOG.md](CHANGELOG.md). For the active issue and feature checklist, see [TRACKER.md](TRACKER.md).

## Current Release

### `v1.7.2` — Live TUI Context Meter, Target-Aware `/compress`, & `/autocompact`
Added a persistent live TUI context meter (`ctx: <used> / <ctx_size> (<pct>%) • +<delta> tok last turn`), target-aware `/compress [target]` (supporting raw tokens, `2k`, or `25%` clamped to `75%` of `ctx_size`), and persistent `/autocompact [target|off]` with automatic re-clamping on `/preset` switches in `chat_lite.py`.

### `v1.7.1` — Canonical LM Studio Importer & Multi-Shard/Dangling-Link Hygiene
Added `lmstudio_import.py` (`llama-mcp-models --import-lmstudio [--lmstudio-dir PATH]`) to import LM Studio `<publisher>/<repo>/*.gguf` models into `models/canonical/<slug>/` and `models/<preset>/` without duplicating weights, co-locating multi-shard GGUFs (`*-00001-of-0000N.gguf`) and `mmproj-*.gguf` projectors, and pruning dangling symlinks (`--prune-links`).

### `v1.7.0` — Stateful `chat-lite` & Interactive `llama-mcp-chat` TUI (`F39`–`F41`, `S12`, `T42`, `D66`)
Pure-Python stateful session engine (`chat_lite.py`), 4-stage context shrinking pipeline (`prune_old_tool_outputs` -> `summarize_middle_turns` -> `drop_oldest_turns` -> `hard_truncate_latest`), bounded read-only `inspector.py` integration, and the `llama-mcp-chat` CLI & interactive session-switching TUI (`/sessions`, `/switch`, `/new`, `/preset`, `/inspect`, `/file`, `/history`, `/reset`, `/delete`, `/help`, `/quit`). Keeps the strict 5 static MCP tools (`get_bridge_status`, `ask_preset`, `search_files`, `warmup_model`, `unload_model`).

### `v1.6.1` — Legacy `0.8.0` Layout Migration in `--migrate-config`
Restored `migrate_models_layout()` invocation inside `llama-mcp-install --migrate-config` (`installer.py`) to automatically upgrade legacy `0.8.0` flat `models/*.gguf` layouts into `models/canonical/` and per-preset symlinks.

### `v1.6.0` — Data-Oriented Consolidation & `ask_batch` Removal
Removed the deprecated `ask_batch` MCP tool (consolidated into `ask_preset(prompt=[...])`), introduced immutable `mtime_ns`-keyed `IniSnapshot` / `PresetSpec` caching (`config.py`), `HardwareSnapshot` (`hardware.py`), shared atomic writes/symlinks (`paths.py`), shared auth-header/error-classification helpers (`http_resilience.py`), and added AST regression tests for acyclic module-level imports and duplicate-function detection.
- Active `1.x` stability contract ([STABILITY.md](STABILITY.md)) across CLI entrypoints, `--json` schemas, `bridge.ini` `schema_version = 3`, and the 5 static MCP tools (`--enterprise` / `enterprise_mode = true` remains **Pre-1.0 Provisional**).

## Upcoming

- **`v1.8.0` — Runtime Preset Profiling & Memory Spillover Watchdog (`F42`–`F44`, `T43`, `D67`):**
  `profiler.py` parsing `llama-server` GPU layer offload / `CPU_Mapped` host RAM spillover and `/v1/chat/completions` `timings` telemetry into rolling `telemetry.json` stats, chronic spillover watchdog warnings in `get_bridge_status` / `--doctor` / `AuditLogger`, and `llama-mcp-models --profile` / `--tune` concrete `models.ini` advisor.
- **`v1.9.0` — Sandboxed Arbitrary Local-Model Tooling (`F45`–`F46`, `S13`, `T44`, `D68`):**
  `custom_tools.py` enforcing a strict three-gate default-deny policy (`bridge.ini` `[custom_tools]` `enabled = false` master allowlist -> `models.ini` `custom_tools` intersection narrowing -> mandatory runtime opt-in `enable_custom_tools=True`), `shell=False` execution locked inside `sandbox_root`, timeouts/byte caps, and `hygiene.py` output redaction.
- **`v1.10.0` — Enterprise Control Plane & Multi-Tenant Operations (`E13`–`E16`, `T45`, `D69`):**
  Per-tenant concurrency/token/VRAM quotas (`enterprise/quotas.py`), signed `bridge.ini` + `[custom_tools]` policy verification (`enterprise/policy.py` via `signing.py`), `/metrics/prometheus` fleet exposition, `llama-mcp-admin` CLI, and graduating `--enterprise` from Pre-1.0 Provisional into the `1.x` SemVer contract.
