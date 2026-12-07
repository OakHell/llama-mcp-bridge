# Roadmap — `llama-mcp-bridge`

For shipped milestones (`v0.1.0`–`v1.2.1`), see [SHIPPED.md](SHIPPED.md) and [CHANGELOG.md](CHANGELOG.md). For the active issue and feature checklist, see [TRACKER.md](TRACKER.md).

## Current Release

### `v1.8.0` — Lossless Session Dictionary Interning & Interval Coalescing (`F44b`, `F47`–`F48`, `T46`, `D70`)
Added interactive `/ctx [tokens|reset]` session budget overrides, append-only pre-flight `[DICT]` symbol interning (`⟦F<n>⟧`, `⟦S<n>⟧`, `⟦Q<n>⟧`) with fenced/inline code exclusion and bijective collision safety, revision-keyed slice interval coalescing (`RevisionSliceTracker`), post-compaction `[DICT]` garbage collection, and live TUI toolbar savings indicators (`dict: -N tok`, `compact: -N tok`).
- Active `1.x` stability contract ([STABILITY.md](STABILITY.md)) across CLI entrypoints, `--json` schemas, `bridge.ini` `schema_version = 3`, and the 5 static MCP tools (`--enterprise` / `enterprise_mode = true` remains **Pre-1.0 Provisional**).

## Upcoming
- **`v1.9.0` — Multi-GPU Topology, Setup Wizard, Runtime Profiling & Spillover Watchdog (`F41`–`F44`, `T43`, `D67`):**
  Multi-architecture `DeviceInfo` inventory (`hardware.py` across CUDA, ROCm, SYCL, Metal, Vulkan) with asymmetric multi-GPU detection, `profiler.py` parsing `llama-server` GPU layer offload / `CPU_Mapped` host RAM spillover and `/v1/chat/completions` `timings` telemetry into rolling `telemetry.json` stats, chronic spillover watchdog warnings in `get_bridge_status` / `--doctor` / `AuditLogger`, and `llama-mcp-models --profile` / `--tune` concrete `models.ini` advisor.
- **`v1.10.0` — Sandboxed Arbitrary Local-Model Tooling (`F45`–`F46`, `S13`, `T44`, `D68`):**
  `custom_tools.py` enforcing a strict three-gate default-deny policy (`bridge.ini` `[custom_tools]` `enabled = false` master allowlist -> `models.ini` `custom_tools` intersection narrowing -> mandatory runtime opt-in `enable_custom_tools=True`), `shell=False` execution locked inside `sandbox_root` via canonical `resolve_sandbox_path`, per-tool subcommand/flag allowlists, timeouts/byte caps, and `hygiene.py` output redaction.
- **`v1.11.0` — Enterprise Control Plane & Multi-Tenant Operations (`E13`–`E16`, `T45`, `D69`):**
  Per-tenant concurrency/token/VRAM quotas (`enterprise/quotas.py`), policy-selectable anti-tamper & hash-chained file lifetime verification with anti-downgrade ratchet (`enterprise/policy.py` via `signing.py`), `/metrics/prometheus` fleet exposition with chain-head witness, `llama-mcp-admin` CLI, and graduating `--enterprise` from Pre-1.0 Provisional into the `1.x` SemVer contract.
