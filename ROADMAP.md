# Roadmap — `llama-mcp-bridge`

For shipped milestones (`v0.1.0`–`v1.2.1`), see [SHIPPED.md](SHIPPED.md) and [CHANGELOG.md](CHANGELOG.md). For the active issue and feature checklist, see [TRACKER.md](TRACKER.md).

## Current Release

### `v1.9.0` — Multi-GPU Topology, Setup Wizard, Runtime Profiling & Spillover Watchdog (`F41`–`F44`, `T43`, `D67`)
Added multi-architecture `DeviceInfo` topology discovery (`hardware.py`), interactive & `--no-prompt` multi-GPU setup wizard (`--configure-devices`), per-preset `execution_mode`/`backend`/`device`/`tensor_split` routing with concurrent `MultiServerPool` (`config.py`, `supervisor.py`), and `profiler.py` (`TelemetryStore`, `CPU_Mapped` spillover watchdog with `>= 3` completion hysteresis, `--profile`, `--tune`).
- Active `1.x` stability contract ([STABILITY.md](STABILITY.md)) across CLI entrypoints, `--json` schemas, `bridge.ini` `schema_version = 3`, and the 5 static MCP tools (`--enterprise` / `enterprise_mode = true` remains **Pre-1.0 Provisional**).

## Upcoming
- **`v1.10.0` — Sandboxed Arbitrary Local-Model Tooling (`F45`–`F46`, `S13`, `T44`, `D68`):**
  `custom_tools.py` enforcing a strict three-gate default-deny policy (`bridge.ini` `[custom_tools]` `enabled = false` master allowlist -> `models.ini` `custom_tools` intersection narrowing -> mandatory runtime opt-in `enable_custom_tools=True`), `shell=False` execution locked inside `sandbox_root` via canonical `resolve_sandbox_path`, per-tool subcommand/flag allowlists, timeouts/byte caps, and `hygiene.py` output redaction.
- **`v1.11.0` — Enterprise Control Plane & Multi-Tenant Operations (`E13`–`E16`, `T45`, `D69`):**
  Per-tenant concurrency/token/VRAM quotas (`enterprise/quotas.py`), policy-selectable anti-tamper & hash-chained file lifetime verification with anti-downgrade ratchet (`enterprise/policy.py` via `signing.py`), `/metrics/prometheus` fleet exposition with chain-head witness, `llama-mcp-admin` CLI, and graduating `--enterprise` from Pre-1.0 Provisional into the `1.x` SemVer contract.
