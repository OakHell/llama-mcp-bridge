# `llama-mcp-bridge` — Complete Feature Reference

A source-verified breakdown of all capabilities across `llama-mcp-bridge`.

---

## 1. Hardware, GGUF Sizing & Multi-GPU Routing
- **GGUF v2/v3 Header Geometry (`gguf_header.py`, `presets.py`):** Inspects GGUF binary headers to compute conservative `ctx-size` and `n-gpu-layers` across **6 attention/SSM architectures**: `MHA`, `GQA`, `SWA`, `Hybrid SSM/Attention`, `DeepSeek MLA`, and `KV-Shared Layers`.
- **Multi-GPU Topology & Routing (`hardware.py`, `models_cli.py`, `supervisor.py`):** Probes NVIDIA (`nvidia-smi`), AMD (`rocm-smi`/sysfs), Intel (`sycl-ls`/sysfs), Apple Silicon (`system_profiler`), and Vulkan (`vulkaninfo --summary`), deduplicating physical cards across native and Vulkan backends. Auto-launches the routing wizard on `>= 2` GPUs (or via `llama-mcp-models --configure-devices [--no-prompt]`) supporting `multi-server`, `combined` (`--tensor-split`), `isolated`, and custom per-preset `backend`/`device` assignment.
- **Spillover Telemetry & Advisor (`profiler.py`, `diagnostics.py`):** Parses `llama-server` stderr GPU offload / `CPU_Mapped` host RAM spillover and `/v1/chat/completions` `timings` into atomic `telemetry.json`. Gates chronic spillover watchdog alerts behind `>= 3` completions (suppressing CPU/iGPU false alarms) and powers `llama-mcp-models --profile` and `--tune`.

## 2. Residency & VRAM Lifecycle
- **Residency Profiles (`config.py`, `supervisor.py`):** `stingy` (`15s` idle sleep, `models_max=1`), `moderate` (`120s`, `models_max=1`), and `snappy` (`600s`, `models_max=2`), with explicit `models_max` and `sleep_idle_seconds` overrides.
- **LRU Eviction & OOM Fallback (`http_resilience.py`, `bridge.py`):** Tracks active model leases, unloads idle models, classifies `server_log` OOM vs. cold-swap timeouts, and retries on `fallback_preset` (e.g. `digest`) when `fallback_on_oom = true`.
- **Live Session Overrides (`chat_lite.py`):** `/ctx <tokens|reset>` adjusts `session.ctx_size` mid-session without editing `models.ini`.

## 3. Cross-Platform Parity & Diagnostics
- **OS & Service Support (`installer.py`, `service_install.py`):**
  - **Linux:** `systemd --user` service.
  - **macOS:** `launchd` (`~/Library/LaunchAgents`) + ad-hoc `codesign` / Gatekeeper guidance.
  - **Windows:** Task Scheduler / background service + companion CUDA runtime DLL co-location.
  - **FreeBSD:** `pkg install llama.cpp`, `--mode system-bin`, and `@reboot` crontab entry.
- **Diagnostics (`diagnostics.py`):** `llama-mcp-install --doctor [--verify-sha]` and `--selftest [--fix]` validate `bridge.ini`/`models.ini`, binaries, GGUF headers, and live server health.

## 4. Canonical Storage & Zero-Copy Imports
- **Canonical Deduplication (`paths.py`, `models_cli.py`):** Stores GGUFs under `models/canonical/<slug>/` with per-preset symlinks (or hardlinks/copies on Windows) under `models/<preset>/`, plus `migrate-layout` and `--prune-links`.
- **Non-Destructive Imports (`ollama_import.py`, `lmstudio_import.py`):** Zero-copy import from Ollama (`--import-ollama`) and LM Studio (`--import-lmstudio`).
- **Verified Downloads (`model_download.py`, `signing.py`):** Resumable `.part` Hugging Face pulls with SHA-256 verification and Sigstore/Cosign release signature checks.

## 5. Configuration & Agent Bootstrapping
- **Plain-Text INIs (`config.py`, `examples/`):** `bridge.ini` (`[bridge]`, `[search]`, `[custom_tools]`), `models.ini` (`[*]`, `[<preset>]`, `[embed]`/`[embed-lite]`), and optional uncurated `tools.ini` (`examples/tools.example.ini`).
- **MCP Client Wiring & Skill (`client_config.py`, `skill_install.py`):** `llama-mcp-install --configure-client <client> --apply` and `--install-skill` for agent self-bootstrapping.

## 6. MCP Context Pipeline, Secret Redaction & Chat TUI
- **5 Static MCP Tools (`bridge.py`):** `get_bridge_status`, `ask_preset` (single/multi-prompt, `file_paths` slices, `search_query`, `use_embeddings`, `image_paths`, `audio_paths`, `render_paths`, `output_path`, `json_schema`, `inspect_mode`, `sandbox_root`, `secret_slices`), `search_files`, `warmup_model`, and `unload_model`.
- **Hygiene & Discovery (`hygiene.py`, `discovery.py`, `sandbox.py`):** Deterministic `<think>` / `reasoning_content` stripping (`show_thinking = false`), `.gitignore`-cascade file brokering, and `S11` `sandbox_root` containment.
- **Agency-Free Defaults, OS Auth & Hardened `tools.ini` (`os_auth.py`, `tools_cli.py`, `builtin_tools.py`, `custom_tools.py`):** Models have zero built-in shell/function-calling. Optional `tools.ini` requires human OS authentication (`llama-mcp-tools register` via `sudo -k -v` / `doas` / `pkexec` / Touch ID / Windows CredUI + `LogonUserW`), HMAC-SHA256 registration digests (ACL-restricted via `icacls` on Windows, rolled back atomically on partial failure), `[tools] custom_tools_enabled = true`, `[policy] preset_access` (`safe_by_default` / `explicit_opt_in`), built-in curated tool/renderer shadow blocking (`builtin_tools.py`), recursive shell/launcher/WSL capability classification (`allow_write = true` + runtime consent for unsafe tools), `shell=False`, stripped secret env vars, and canonical `resolve_sandbox_path()`.
- **Secret Redaction (`secrets.py`, `enterprise/audit.py`):** `secret_slices` reads single-file/line-slice secrets (including out-of-sandbox/symlinked `.env`/`.pem`/`.key`) into an ephemeral `SecretVault` and redacts outputs with `⟦SEC:n⟧`. Secret-bearing `file_paths` trigger automatic eviction, `inspect_mode=False`, `custom_tools` suspension, penalty warnings, and `unsafe_secret_in_file_slice` audit events.
- **Chat TUI (`chat_lite.py`, `dict_interner.py`):** Ephemeral `@file`/`/file` slices, lossless append-only `[DICT]` interning (`⟦F1⟧`/`⟦S1⟧`/`⟦Q1⟧`), `RevisionSliceTracker` interval coalescing, `/ctx`, `/tools`, `/secrets`, and automatic `session.json` secret scrubbing on disk.

- **Aligned Live Profiler & RAM-Spill Tuning (`diagnostics.py`, `profiler.py`):** `llama-mcp-install --profile` streams per-pass progress to stdout (scrollable terminal history) with shared global bar scaling, `llama.cpp` vs `detected` delta%, `[VRAM]` vs `[RAM-SPILL]` status tags, system-RAM spill diagnostic summary, and interactive `models.ini.bak` backup + tuning prompt.
- **Secret Redaction Edge Cases (`secrets.py`, `bridge.py`):** Extracts all pairs from minified single-line JSON, isolates inline comments from URI `@` credentials without dropping commented-out secrets or unspaced `#` in URI passwords, and suppresses multimodal outputs when `secret_slices` are active.

## Enterprise Control Plane (`1.x`-Stable, `--enterprise`)
- **Per-Tenant Isolation & Quotas (`enterprise/tenant.py`, `enterprise/quotas.py`):** Isolates `<workspace>/tenants/<id>` with `0o700` POSIX permissions and cross-platform advisory file locking (`fcntl.flock` / `msvcrt.locking`). `TenantQuotaManager` enforces thread-safe active concurrency slots (exception-safe release), rolling-window token budgets, and per-tenant VRAM ceilings (`QuotaExceededError`).
- **Pre-Parse Signing & Anti-Downgrade Ratchet (`signing.py`, `enterprise/policy.py`):** Supports `[enterprise] integrity_mode = none | static | chained` with TOCTOU-safe pre-parse raw-byte HMAC verification (`read_and_verify_raw_bytes()`). Enforces `effective_mode = max(--min-integrity-mode / LLAMA_MCP_MIN_INTEGRITY_MODE, bridge.ini[integrity_mode], ratchet_hwm)`, failing closed into `STANDBY` quarantine on unauthorised downgrades.
- **Hash-Chained Audit Ledger (`enterprise/audit.py`):** Append-only `audit_chain.jsonl` + signed `.head.json` anchor tracking genesis, `prev_hash` links, payload hashes, and HMAC signatures to detect tampering and tail truncation.
- **`llama-mcp-admin` CLI & Org-Wide Tool Governance (`enterprise/admin_cli.py`, `enterprise/policy.py`):** `init-chain`, `verify-chain`, `audit-rewind`, `set-integrity-mode <none|static|chained>`, `--os-auth` / `--gui-auth`, and `--break-glass-reset-integrity` (TTY confirmation or `--recovery-token`, writing a persistent warning marker). Supports enterprise-signed `tools.ini` digests (`LLAMA_MCP_SIGNING_KEY`), org-wide `[enterprise] tool_policy = inherit | explicit_only | disabled`, normalised `allowed_tool_binaries` / `blocked_tool_binaries`, and signed audit ledger events (`tools_registered`, `tools_policy_denied`, `custom_tool_consent`, `custom_tool_executed`).
- **Fleet Prometheus Witness (`metrics.py`, `enterprise/probes.py`):** `/metrics/prometheus` exposes `llama_mcp_chain_head_info{seq,block_hash}`, `llama_mcp_integrity_mode`, and per-tenant quota gauges alongside `/livez`, `/readyz`, and `systemd` `sd_notify` watchdog probes.
