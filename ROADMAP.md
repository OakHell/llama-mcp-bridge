# Roadmap — `llama-mcp-bridge`

For shipped milestones (`v0.1.0`–`v1.2.1`), see [SHIPPED.md](SHIPPED.md) and [CHANGELOG.md](CHANGELOG.md). For the active issue and feature checklist, see [TRACKER.md](TRACKER.md).

## Current Release

### `v1.15.4` — Explicit Session Deletion UX, `::` Dict Interning & `mypy 2.5.0`
- Required explicit `--delete <session-id>` on the CLI, added `[y/N]` active-session confirmation and in-memory reset to TUI `/delete <session-id>`, extended `SessionDictInterner` `_IDENT_RE` for `::`-delimited identifiers, and upgraded `mypy` (`2.5.0`).

### `v1.15.3` — Chat Lite Session Hygiene, Dict De-Interning & Dependency Updates
- Deduplicated `inspect_mode` history entries, kept `@file` `<file_slice>` expansions outbound-only, added lossless `deintern_text()` output expansion and broader `dict_interner` candidate matching, persisted `sandbox_root` with resume UX and `/delete` active-session reset, migrated `pyproject.toml` to PEP 639 license metadata, and upgraded `fastmcp` (`4.2.10`) and `ruff` (`0.17.8`).

### `v1.15.2` — CodeQL Dry-Run Redaction Boundary & Release Scan Coverage
- Hardened `_render_systemd_unit` `dry_run` preview formatting so `cfg.api_key` never enters the printed preview renderer, and enabled CodeQL `push` scans on both `dev` and `main`.

### `v1.15.1` — `pare-py` Coverage & Structural Hygiene Migration
- Migrated OS-aware coverage and static structural/hygiene gating to `pare-py` (`pare.toml` group thresholds, `Makefile`, and CI), deduplicated `discovery._parse_line_hits` and `custom_tools.resolve_custom_tool_path`, and documented explicit rationales for all `# type: ignore` / `# noqa` suppressions.

### `v1.15.0` — Custom Tool Governance, OS Human Auth & Native 4-OS Test Architecture
- **Custom Tool Governance & OS Human Authentication (`os_auth.py`, `builtin_tools.py`, `tools_cli.py`):** Standalone OS-level human authentication (`sudo -k -v` / `doas` / `pkexec` / Touch ID / Windows CredUI + `LogonUserW`), `llama-mcp-tools` (`register`, `status`, `verify`) with fail-closed HMAC-SHA256 `tools.ini` registration, unified `[policy] preset_access` (`safe_by_default` / `explicit_opt_in`), `allowed_presets` & `allow_write` enforcement, consolidated built-in grepper/renderer module (`builtin_tools.py`) with shadow blocking, shell/WSL wrapper unwrapping, and model-initiated runtime consent.
- **Enterprise Tool & Admin Governance:** `LLAMA_MCP_SIGNING_KEY`-signed `tools.ini` verification, org-wide `[enterprise] tool_policy` (`inherit` / `explicit_only` / `disabled`), `allowed_tool_binaries` / `blocked_tool_binaries` allow/blocklists, audit-ledger event logging, and `llama-mcp-admin --os-auth` / `--gui-auth`.
- **Native 4-OS Test Suite & Cross-OS Hardware Probing:** Migrated synthetic foreign-OS mocks to native `@pytest.mark.skipif` tests with AST hygiene enforcement, added native Windows (`GlobalMemoryStatusEx`) and BSD (`sysctl -n hw.physmem`) RAM probing, and upgraded OS-aware coverage gating.
- Active `1.x` stability contract ([STABILITY.md](STABILITY.md)) across CLI entrypoints, `--json` schemas, `bridge.ini` `schema_version = 3`, and the 5 static MCP tools (`--enterprise` / `enterprise_mode = true` remains **Pre-1.0 Provisional**).

### `v1.14.0` — Enterprise Security Hardening, Lifecycle Atomicity & Hardware Expansion
Hardened verified-bytes policy loading, fail-closed startup quarantine, transactional integrity-ratchet locking, HTTPS credential enforcement, `SecretVault` long-secret/size-limit defences, atomic `ModelLeaseTracker` generation tracking, and NVIDIA Spark / ARM64 / eGPU hardware detection.

