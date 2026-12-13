# Roadmap — `llama-mcp-bridge`

For shipped milestones (`v0.1.0`–`v1.2.1`), see [SHIPPED.md](SHIPPED.md) and [CHANGELOG.md](CHANGELOG.md). For the active issue and feature checklist, see [TRACKER.md](TRACKER.md).

## Current Release

### `v1.14.0` — Enterprise Security Hardening, Lifecycle Atomicity & Hardware Expansion
Hardened verified-bytes policy loading, fail-closed startup quarantine, transactional integrity-ratchet locking, HTTPS credential enforcement, `SecretVault` long-secret/size-limit defences, atomic `ModelLeaseTracker` generation tracking, and NVIDIA Spark / ARM64 / eGPU hardware detection.
- Active `1.x` stability contract ([STABILITY.md](STABILITY.md)) across CLI entrypoints, `--json` schemas, `bridge.ini` `schema_version = 3`, and the 5 static MCP tools (`--enterprise` / `enterprise_mode = true` remains **Pre-1.0 Provisional**).

## Upcoming
- **`v1.10.0` — Sandboxed Arbitrary Local-Model Tooling (`F45`–`F46`, `S13`, `T44`, `D68`):**
  `custom_tools.py` enforcing a strict three-gate default-deny policy (`bridge.ini` `[custom_tools]` `enabled = false` master allowlist -> `models.ini` `custom_tools` intersection narrowing -> mandatory runtime opt-in `enable_custom_tools=True`), `shell=False` execution locked inside `sandbox_root` via canonical `resolve_sandbox_path`, per-tool subcommand/flag allowlists, timeouts/byte caps, and `hygiene.py` output redaction.
- **`v1.11.0` — Enterprise Control Plane & Multi-Tenant Operations (`E13`–`E16`, `T45`, `D69`):**
  Per-tenant concurrency/token/VRAM quotas (`enterprise/quotas.py`), policy-selectable anti-tamper & hash-chained file lifetime verification with anti-downgrade ratchet (`enterprise/policy.py` via `signing.py`), `/metrics/prometheus` fleet exposition with chain-head witness, `llama-mcp-admin` CLI, and graduating `--enterprise` from Pre-1.0 Provisional into the `1.x` SemVer contract.
