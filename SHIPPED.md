# Shipped Releases — `llama-mcp-bridge`

For upcoming milestones, see [ROADMAP.md](ROADMAP.md). For the full issue and feature checklist, see [TRACKER.md](TRACKER.md).

### `v1.13.2` — `minimal`/`4gb` Tiers, Scoped Chat Tools, Live TUI Shell & Memory Soak Suite (Shipped)
Added `minimal` (`< 4 GB`) and `4gb` (`4 GB`–`< 6 GB`, `LFM3` & `PrismML`) hardware tiers, `llama-mcp-chat --tools`/`--tool` scoped `tools.ini` model tool-calling, `/tool` slash commands, hardened live TUI shell execution (`!<cmd>`, `/sh <cmd>`), full-package AST import DAG + dynamic import-order meta-tests, bounded config caches + `_trim_process_memory()`, and dedicated `tests/memory/` soak suite (`make test-memory` + CI `memory` runner).

### `v1.13.1` — Tiered Cross-Platform `--uninstall`, `--dry-run` & `--purge` (Shipped)
Upgraded `llama-mcp-install --uninstall` with `--dry-run` (zero side effects + `reclaimed_bytes` / `--json` report), default safe removal of OS desktop launchers (`.desktop`/`.svg` + `update-desktop-database` on Linux/FreeBSD, `.app` on macOS, `.lnk`/`.ico` on Windows), background services (`systemd`, `launchd`, `schtasks`, and `@reboot` crontab stripping), MCP client server entries, installed agent skills (`remove_installed_skills()`), and transient runtime state while preserving `models/canonical/`, config INIs, and `audit_chain.jsonl`, plus `--purge` for full workspace wipe with active audit-ledger warning.

### `v1.13.0` — Enterprise Control Plane, Hardened Secret Egress & GUI Integration Schema (Shipped)
Added per-tenant concurrency, token, and VRAM quotas (`enterprise/quotas.py`), policy-selectable integrity verification (`none | static | chained`) with pre-parse raw-byte signature verification and anti-downgrade ratchet (`enterprise/policy.py`, `signing.py`), `/metrics/prometheus` fleet exposition with chain-head witness (`enterprise/probes.py`, `metrics.py`), and `llama-mcp-admin` CLI (`init-chain`, `verify-chain`, `audit-rewind`, `set-integrity-mode`, `--break-glass-reset-integrity`), graduating `--enterprise` to `1.x` SemVer stability (`STABILITY.md`). Hardened secret extraction and smuggling detection in `secrets.py` (minified JSON multi-pair scanning, inline comment splitting, NFKC/zero-width normalization, PEM framing filtering), added `docs/gui-integration-schema.json` and `docs/gui-integration.md`, and upgraded CI/coverage enforcement (`95%` enterprise floor, `100%` on `audit.py` and `policy.py`).

### `v1.12.1` — Multimodal Secret-Egress Suppression & Cross-Platform Hardening (Shipped)
Disabled multimodal outputs (`output_audio`, `audio_output_path`, `output_image`, `image_output_path`, `render_paths`) whenever `secret_slices` are active or secrets are detected in `file_paths`, added `sys.version_info >= (3, 12)` PEP 706 `filter="tar"` to `tarfile.extractall()` to silence Python 3.14 deprecation warnings, and hardened cross-platform process-group signaling and `enterprise/probes.py` tests.

### `v1.12.0` — Stateful Slice Integrity, TUI `/folder`, Multi-GPU Tiering, 5-Pass Profiling/Benchmarks, `draft-model` & `--ipc` (Shipped)
Added 5-pass modality-permutative `--profile` with cold-load isolation and thermal cool-down (`B27`), multi-GPU `effective_preset_tier` resolution (`F47`), BLAKE2b `[STALE]`/`[BROKEN]` slice lifecycle (`F48`), TUI `/folder` expansion (`F49`), canonical/BYO `draft-model` pairing & `--verify-draft` (`F50`), pre-work `--bench` KV-cache/recall suite (`F51`), headless `--ipc` JSON-lines + SSE `on_token` streaming (`F52`), and OS-aware 85/90 coverage enforcement.

### `v1.11.0` — Transparent Deterministic Secret Redaction (`[SECRETS]`) (Shipped)
Added `secrets.py` (`SecretVault`, `prepare_secret_request`) for single-file, non-traversing `secret_slices` inspection (including out-of-sandbox and symlinked `.env`/`.pem`/`.key` files), deterministic `⟦SEC:n⟧` egress redaction with dictionary-free structural collision guards, automatic `file_paths` secret eviction penalties (forcing `inspect_mode=False`, suspending `custom_tools`, emitting penalty warnings, and logging `unsafe_secret_in_file_slice` in `AuditLogger`), and `llama-mcp-chat` `/secrets` + `session.json` disk scrubbing.

### `v1.10.0` — Sandboxed Arbitrary Local-Model Tooling (Shipped)
Added `custom_tools.py` with three-gate `S13` opt-in (`[custom_tools] enabled`, per-tool `enabled`, and explicit runtime opt-in), `shell=False` execution, stripped secret env vars, canonical `resolve_sandbox_path()` containment, flag-injection blocking, `examples/tools.example.ini` (optional uncurated `tools.ini`), `metrics.py` / `AuditLogger` instrumentation, and `llama-mcp-chat` `/tools`.

### `v1.9.0` — Multi-GPU Topology, Setup Wizard, Runtime Profiling & Spillover Watchdog (Shipped)
Added heterogeneous multi-GPU device discovery (`hardware.py`), interactive and `--no-prompt` multi-GPU routing wizard (`--configure-devices`), per-preset `execution_mode = isolated | combined | multi-server` backend routing (`supervisor.py`), runtime stderr offload/`timings` telemetry (`profiler.py`), chronic `CPU_Mapped` spillover watchdog alerts, and `llama-mcp-models --profile` / `--tune` recommendations.

### `v1.7.0` — Stateful `chat-lite` & Interactive `llama-mcp-chat` TUI (Shipped)
Added pure-Python stateful session engine (`chat_lite.py`), 4-stage context shrinking pipeline, `session_id` traversal/symlink guards, `hygiene.py` redaction, bounded read-only `inspector.py` integration, and the `llama-mcp-chat` CLI & interactive session-switching TUI while preserving the strict 5-tool MCP surface.

### `v1.6.1` — Legacy `0.8.0` Layout Migration in `--migrate-config` (Shipped)
Restored `migrate_models_layout()` invocation inside `llama-mcp-install --migrate-config` (`installer.py`) to automatically upgrade legacy `0.8.0` flat `models/*.gguf` layouts into `models/canonical/` and per-preset symlinks.

### `v1.6.0` — Data-Oriented Consolidation & `ask_batch` Removal (Shipped)
Removed the deprecated `ask_batch` MCP tool (consolidated into `ask_preset(prompt=[...])`), introduced immutable `mtime_ns`-keyed `IniSnapshot` / `PresetSpec` caching (`config.py`), `HardwareSnapshot` (`hardware.py`), shared atomic writes/symlinks (`paths.py`), shared auth-header/error-classification helpers (`http_resilience.py`), and added AST regression tests for acyclic module-level imports and duplicate-function detection.

### `v1.5.3` — Runtime `models.server.ini` Materialisation & Synchronous Reload Sync (Shipped)
Added `materialize_server_models_ini()` in `supervisor.py` to strip bridge-only metadata keys into `.cache/models.server.ini` atomically, updated `LlamaSupervisor` and `service_install.py` to point `--models-preset` at the sanitised file, and wired synchronous refresh into `check_and_reload_models_ini()` (`bridge.py`) and `models_cli.py`. Enhanced `--selftest` (`diagnostics.py`, `installer.py --fix`) with pre-flight `bridge.ini`/`models.ini` validation, `--selftest --fix` auto-repair, on-disk text-output preset selection (preferring `digest`, injecting `system-prompt`), inline `--doctor` diagnostics, and log path reporting.

### `v1.5.2` — `sandbox_root` `Path.cwd()` Fallback & XML `<tool_call>` Inspection Hardening (Shipped)
Prevented `load_config()` from defaulting `config.sandbox_root` to `config.workspace`, aligned `ask_batch()` with the `Path.cwd()` fallback, and hardened `inspector.py` to parse `<tool_call><function=...>...</function></tool_call>` XML blocks without leaking raw XML tags.

### `v1.5.1` — Explicit `sandbox_root`, Two-Phase `.gitignore` & Pre-Decode Guards (Shipped)
Decoupled per-call `sandbox_root` from `bridge.ini` `workspace`, restored `Path.cwd()` relative resolution when `sandbox_root` is unset, added two-phase project-anchored `.gitignore` discovery, added configurable `[search] max_file_bytes` with pre-decode binary/size skipping, and expanded Glama/MCP tool schemas and docs.

### `v1.5.0` — Config-Driven Presets, Two-Tier Sandbox & Bounded Inspection (Shipped)
Made `models.ini` the sole source of truth for `system-prompt`, cycle-guarded `fallback-preset`, and cascading `embeddings-preset`, retiring hardcoded per-preset tools and adding `llama-mcp-install --regenerate-config`. Added `S11` `sandbox_root` containment and `policy_root` `.gitignore` layering (`sandbox.py`), unified `file_paths` inline slicing with cross-deduplication and linear-time `extract_implicit_search_query()`, the standalone `search_files` MCP tool, unified multi-prompt `ask_preset` (deprecating `ask_batch`), and `F38` bounded read-only workspace inspection (`inspector.py`).

### `v0.1.0` — Core Router, Hygiene & Cross-Platform Setup
Introduced 9 specialist MCP tools (`ask_digest`, `ask_coder_fast`, `ask_coder`, `ask_coder_long`, `ask_vision`, `ask_vision_deep`, `ask_reasoner`, `ask_analyst`, `ask_generalist`) routed to `llama-server`, alongside the output hygiene engine (`hygiene.py`) and `.gitignore`-aware file discovery. Added lazy `llama-server` process supervision (`supervisor.py`), cross-platform hardware profiling (`hardware.py`), VRAM-tier `models.ini` generation (`presets.py`), and the installer (`installer.py`) with `--mode` and `--install-service`.

### `v0.2.0` — Telemetry, TUI Wizard & Resumable Starter Packs
Added the `get_bridge_status` MCP tool, `ask_coder_long` context-budget telemetry footer, and the `rich`-powered interactive TUI setup wizard (`llama-mcp-install` / `--tui`). Implemented resumable `.part` GGUF starter-pack downloads with HTTP `Range` support and concurrent Hugging Face URL verification (`--verify-models` / `--tier`) with 404 fallback suggestions.

### `v0.3.0` — Integrity, Residency, Recovery & Diagnostics (Shipped)
Added `X-Linked-ETag` SHA-256 checksum verification for `.part` GGUF downloads, configurable memory residency profiles (`stingy`, `moderate`, `snappy`), and graceful OOM vs. cold-swap timeout classification with opt-in `fallback_on_oom = true` auto-retry on `digest`. Shipped `llama-mcp-ps` / `--ps`, `--doctor`, and `--configure-client` for live diagnostics and zero-mutation harness onboarding.

### `v0.4.0` — Dedicated Model Management (`llama-mcp-models`) & Selective Presets (Shipped)
Added the dedicated `llama-mcp-models` CLI (`models_cli.py`) with an interactive checkbox TUI, scripted `list`/`add`/`remove` subcommands, deduplicated `models.ini` merging, and safe shared-GGUF removal (`remove_models_from_ini()`). Enforced `n-gpu-layers = 0` and `device = none` on CPU-only profiles, flattened nested prebuilt release directories with symlinks intact, added `--uninstall` cleanup, and added multi-release fallback for `llama.cpp` prebuilt assets.

### `v0.5.0` — Phase 1: Cross-Platform Binary Extraction & Runtime Libraries (Shipped)
Rejected `cudart-llama-*.zip` runtime-only archives in `_select_llama_release_asset()` and automatically fetched and co-located companion `cudart` DLLs alongside `llama-server.exe` on Windows NVIDIA setups. Preserved companion `.dylib` and `.metallib` files on macOS and ran ad-hoc `codesign --force --deep -s -` on extracted Mach-O binaries.

### `v0.5.1` — Phase 2: Native Background Service Lifecycles (Windows & macOS) (Shipped)
Hardened Windows Task Scheduler registration with `/F`, quoted `/TR` paths containing spaces, and windowless launch via `conhost.exe --headless`. Migrated macOS `launchd` management from `launchctl load/unload` to `launchctl bootstrap gui/<uid>` / `bootout` with `WorkingDirectory` and `LLAMA_MCP_HOME` environment variables in the `.plist`.

### `v0.5.2` — Phase 3: Windows Interactive TUI & MCP Client Path Resolution (Shipped)
Added Windows `msvcrt.getch()` two-byte arrow prefix handling (`b"\xe0"` / `b"\x00"` + `H`/`P`) in `_read_key()` / `select_presets_interactive()`. Resolved `"command"` in `mcp_config.json` snippets to the full `.exe`/binary path on Windows or when off `PATH`.

### `v0.5.3` — Source Build Divergence & Documentation Sync (Shipped)
Diverged `--mode source-hermetic` (static `-DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF` in a scrubbed environment with `uvx cmake` fallback) from `--mode source-system` (dynamic `-DBUILD_SHARED_LIBS=ON` with host toolchains and shared library copying). Synced `README.md` CLI flags, source build caveats, and Roadmap summary.

### `v0.6.0` — Unconstrained Hugging Face & Local GGUF Models (`llama-mcp-models`) (Shipped)
Added `--hf <owner>/<repo>[:<quant-or-filename>]` and `--file <path/to/model.gguf>` support to `llama-mcp-models add`, dynamic `ask_preset` / `ask_<preset>` MCP tool routing, and global workspace registration (`--register` / `--unregister` active home pointer). Emitted generic baseline tuning notices and MCP client restart reminders when modifying custom `[preset]` sections.

### `v0.7.0` — GGUF Binary Header Heuristics & Auto-Tuning (Shipped)
Implemented zero-dependency GGUF v2/v3 binary header inspection (`gguf_header.py`) supporting GQA, SWA patterns, hybrid SSM state, DeepSeek MLA, and `kv_shared_layers` without reading tensor weights. Wired `--tune-mode conservative|approximate` into `llama-mcp-models add` for VRAM/RAM KV-cache auto-sizing.

### `v0.8.0` — Agent Self-Bootstrap Skill (`SKILL.md`) (Shipped)
Shipped the cross-harness `skills/llama-mcp-setup/SKILL.md` bundle inside the wheel via Hatchling `force-include` with a deterministic bootstrap and black-box diagnostic workflow. Added `llama-mcp-install --install-skill [TARGET]` (`--skill-link` optional) supporting `auto`, `claude`, `antigravity`, `gemini`, `cursor`, `workspace`, and custom paths.

### `v0.8.1` — Dynamic Tool Filtering, Zero-Handholding Bootstrap & GUI `PATH` Resilience (Shipped)
Filtered `tools/list` at startup to expose only configured built-in specialists plus `get_bridge_status`, `ask_preset`, and custom `ask_<preset>` tools, and added `--tool-name` to `llama-mcp-models add`. Resolved full executable paths on POSIX and Windows, added `--configure-client <harness> --apply` (plus `--uninstall` cleanup), preserved existing `models.ini` on `--install-service`, reported `STANDBY (auto-spawn)` in `--doctor`/`llama-mcp-ps`, and hardened `SKILL.md` for POSIX and Windows non-login shells.

### `v0.9.0` — Security, Cross-Platform Parity & README Architecture (Shipped)
Hardened `_extract_archive()` against Zip Slip / Tar path traversal, symlink escapes, and oversized/zip-bomb archives (`S1`, `S2`, `M7`), added 64-bit Windows display-adapter registry VRAM probing (`S3`), enforced absolute-path `@reboot` crontab validation (`S5`, `B6`), and made `--apply` opt-in in `SKILL.md` (`S4`, `D22`–`D24`). Fixed AMD ROCm scoring (`B1`, `B2`), BSD GPU detection (`B3`), `/etc/os-release` distro detection (`B4`), moved `models_dir` rewriting (`B7`), `xcode-select -p` (`B8`), `models.ini`-missing tool fallback (`B9`, `B10`), image OOM fallback notice (`B11`), missing `cmake`/`uvx` error (`B12`), `llama-server --version` doctor check (`M10`), dead-code removal (`N12`), and rewrote `README.md` (`D1`–`D19`).

### `v0.9.0.post1` — FreeBSD CI Caching & `--install-service --dry-run` Fix (Shipped)
Allowed `llama-mcp-install --install-service --dry-run` to print the `@reboot` crontab preview without a pre-installed `llama-server` binary while keeping the strict `ValueError` guard for `dry_run=False`, and enabled `cache-after-prepare: true` on the FreeBSD 15 VM CI job (`T24`).

### `v0.9.0.post2` — FreeBSD 15 CI `python312` + `rust` Package Restoration (Shipped)
Restored the `pkg install -y python312 uv rust py312-*` prebuilt binary block in the `freebsd` CI `prepare:` step alongside `cache-after-prepare: true` so `watchfiles` and runtime dependencies build/install cleanly on FreeBSD 15.

### `v0.10.0` — Modular Architecture, Medium Polish & Community Docs (Shipped)
Split `installer.py` into `service_install.py`, `model_download.py`, `client_config.py`, and `skill_install.py` (`C16`), extracted file discovery into `discovery.py` (`C17`), consolidated image data-URI encoding (`C1`, `M3`, `N5`) and preset definitions (`C18`, `C19`), and added PEP 561 `py.typed` (`C2`), `__all__` exports (`C10`), and CI `mypy` type-checking (`C3`, `C15`). Hardened harness cleanup across all 6 file-based harnesses (`M1`, `M2`, `M8`), added tier-aware custom preset defaults & quant heuristics (`M4`, `M5`, `M15`), mtime-cached `load_config()` (`M17`, `N4`), process-cached hardware error classification (`M16`), `--json` and workspace surfacing on `--doctor` / `--ps` (`M11`, `M12`, `N7`–`N9`), `--version`/`--log-level`/`server_log` (`C4`–`C7`, `C9`), community docs (`SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `ARCHITECTURE.md`, `docs/`, issue/PR templates, `Makefile`, `.pre-commit-config.yaml`), and 25 new tests (`T12`–`T14`, `T16`–`T19`, `T21`–`T22`).

### `v0.11.0` — Ollama Import, Diagnostics & Config Introspection (Shipped)
Added zero-copy Ollama manifest parsing and GGUF/mmproj blob symlinking (`ollama_import.py`, `--import-ollama` / `--ollama-dir`, `F5`) with GGUF header auto-tuning, split-blob rejection, and safetensors warnings. Shipped `--verify-all` (`F3`), 1-hour TTL caching for `--verify-models` (`F4`, `--no-cache`), `--doctor --verify-sha` (`F9`), `llama-mcp-models --prune` (`F10`), `--profile` benchmarking (`F11`), `--selftest` (`F16`), `llama-mcp-config check <path>` (`F18`, `config_cli.py`), `--export-config` / `--diff-config` (`F8`), `--model-info` (`F19`), `--check-update` (`F21`), opt-in `@pytest.mark.live_server` testing (`T23`), and optional FreeBSD `--selftest` CI wiring (`T25`).

### `v0.11.0.post1` — Windows NTFS `load_config()` Cache-Key Fix (Shipped)
Included `bridge.ini` raw file bytes alongside `st_mtime_ns` in `load_config()`'s cache key (`config.py`) so rapid sub-15.6 ms overwrites on Windows NTFS never return stale cached `BridgeConfig` instances, and added a regression test pinning identical `st_mtime_ns` across mutations.

### `v0.12.0` — Streaming, Hot-Reload, Auth, Metrics & Multi-Workspace (Shipped)
Added opt-in SSE streaming (`stream=True`, `F1`), `models.ini` hot-reload with `notifications/tools/list_changed` (`F2`), parallel `ask_batch` tool bounded by `parallel` slots (`F6`), `notifications/progress` heartbeats after 30s (`F7`), `allowed_presets` access control (`F14`), and per-call `timeout_s` overrides (`F22`). Shipped `--api-key` / `LLAMA_MCP_API_KEY` Bearer auth (`F12`), Prometheus `/metrics` & `/healthz` sidecar (`metrics.py`, `F13`), named multi-workspace pointers (`--register-name` / `--workspace-name`, `F15`), `--warmup` preset preloading (`F17`), and `cosign`/`gpg` release signature verification (`signing.py`, `F20`).

### `v0.13.0` — Core Supply Chain, Telemetry & Resilience (Shipped)
Added `.github/workflows/release.yml` with `uv build`, CycloneDX 1.5 SBOM generation (`E5`), and Sigstore signing (`E6`), plus [STABILITY.md](STABILITY.md) (`E8`). Shipped `--log-format json` (`logging_utils.py`, `E1`), `--metrics` CLI alias (`E2`), `schema_version` + `--migrate-config` (`E4`), `ResilientHttpClient` exponential backoff & circuit breaker (`http_resilience.py`, `E9`), pre-flight disk-space & `ENOSPC`/`EMFILE`/thread-limit guards (`E10`), and fault-injection chaos tests (`E12`).

### `v0.14.0` — Opt-In `[enterprise]` Extra (`E3`, `E7`, `E11`)
Added opt-in `[enterprise]` packaging extra (`--enterprise` / `enterprise_mode = true`), rotating JSONL audit logging (`enterprise/audit.py`, `E3`), `/livez` + `/readyz` + `systemd` `sd_notify` watchdog probes (`enterprise/probes.py`, `E7`), and multi-tenant workspace isolation with advisory file locks (`enterprise/tenant.py`, `E11`).
- **`v0.14.0.post2`:** Shortened `AF_UNIX` test socket path under `/tmp` for macOS/FreeBSD 104-byte `sun_path` compatibility.

### `v1.0.0` — Ceremonial Stability Graduation
Locked in the [STABILITY.md](STABILITY.md) `1.x` contract across all 5 CLI entrypoints, `--json` schemas, `bridge.ini` `schema_version`, and core MCP tools (`158 / 158` tracker items shipped; `[enterprise]` remains **Provisional / Unvalidated in Production**).

### `v1.0.2` — Security, Reliability, Download & Documentation Hardening
- **Security (`S6`–`S9`):** Enforced `DEFAULT_IGNORES` over `include` patterns (`discovery.py`), rejected symlinks in `resolve_tenant_workspace` (`enterprise/tenant.py`), escaped `<file>` prompt delimiters (`discovery.py`), and hashed `files_accessed` paths in `AuditLogger` (`enterprise/audit.py`).
- **Reliability & Downloads (`B13`–`B23`, `M21`–`M28`):** Fixed `24gb+` `coder`/`coder-long` spec parity, HEAD `size_bytes` preflight, HTTP `416` `Content-Range` validation, per-chunk retry/resume, `resolve_hf_gguf_repo` error wrapping, non-blocking `ensure_running()` polling, narrowed Metal OOM signatures, `(st_mtime_ns, st_size)`-cached `models.ini` hot-reload, `check_readiness` 503 error handling, Windows 1-byte lock initialization, fresh `bridge.ini` `llama_server_bin` + `schema_version = 1` + commented defaults, literal `[draft]` path resolution, UTF-8 character budget slicing, `"DEFAULT"` preset rejection, `.GGUF`/`.part` pruning, and atomic `verify_tier_models` cache writes.
- **Polish & Docs (`N13`–`N19`, `D31`–`D59`, `T26`–`T30`):** Preserved `.part.corrupt` on SHA-256 mismatch, exported `enterprise` submodules, dynamic `User-Agent`, >20% size-drift warning, streamlined `README.md` with modular `docs/` pages, `Makefile` CI alignment, and expanded regression/invariant tests.

### `v1.0.3` — Documentation Accuracy, Quick Start & Tier Parity
- **Docs & Quick Start:** Added [`docs/index.md`](docs/index.md), dynamic GitHub Release badge, `uv tool update-shell` + unambiguous Quick Start flows, `SKILL.md` pointer, `LLAMA_MCP_HOME` env example, actionable macOS `codesign` & Windows CUDA DLL troubleshooting, and `ROADMAP.md` footer link.
- **Code-Truth Parity:** Fixed `12gb` tier row in `README.md` (`24K / 40K`, `parallel = 1`), fixed `llama-mcp-models add <name> --hf ...` syntax across docs, updated `pyproject.toml` classifier to `Development Status :: 5 - Production/Stable`, and added `README.md` tier-table parity test in `tests/test_presets.py`.

### `v1.0.4` — PyPI Trusted Publishing, Official MCP Registry & 7-Model/9-Preset Clarification
- **PyPI & MCP Registry:** Consolidated PyPI Trusted Publishing into [`.github/workflows/release.yml`](.github/workflows/release.yml) alongside [`server.json`](server.json) for the Official MCP Registry.
- **Docs:** Clarified across [`README.md`](README.md) and [`docs/models.md`](docs/models.md) that the curated starter pack uses **7 GGUF models acting as 9 specialist presets**.

### `v1.1.1` — Shared Tier Migration & Server Lifecycle Flags
- **Layout Migration:** `migrate_models_layout()` now checks `ONLINE` first and migrates shared flat weights into canonical `models/<slug>/` directories with relative symlinks (hardlink/copy fallback on Windows).
- **CLI Lifecycle:** Added `llama-mcp-bridge --stop` and `--status` with strict `parse_args()`.

### `v1.1.0` — Transparency, `mmproj` Subfolders & Multimodal Metadata
- **Transparency & Controls (`F28`):** Added `system_prompt` and `show_thinking` in `models.ini` and `ask_preset` / `ask_batch` (`json_schema` forces `show_thinking = False`), direct `models.ini` pass-through with `WARNING` -> `INFO` log reclassification, and `preset_metadata` in `get_bridge_status()`.
- **Subfolder Layout & Migration (`F29`, `F30`, `B26`):** Isolated new downloads/Ollama imports into `models/<slug>/`, added recursive `prune_unreferenced_models()`, added `llama-mcp-models migrate-layout [--dry-run]`, and added case-folded `mmproj` collision warnings in `_run_doctor()`.
- **Multimodal Import & GGUF Detection (`F31`):** Extracted Ollama `projector`/`system` layers and detected vision/audio/TTS encoders from GGUF headers.

### `v1.0.9` — Supply-Chain Provenance & Doctor Polish
- **PyPI OIDC Attestations (`C24`):** Switched `.github/workflows/release.yml` PyPI publishing to `pypa/gh-action-pypi-publish@release/v1` with `permissions: id-token: write` and `environment: pypi` for automatic PEP 740 provenance attestations.
- **Doctor Preset Formatting (`B25`, `T35`):** Updated `_run_doctor()` to display raw configured preset names without the deprecated `ask_` prefix.

### `v1.0.8` — Core Hardening, 5-Static-Tool Surface & CLI Polish
- **MCP Surface & Runtime:** Enforced the 5-static-tools-only surface (`get_bridge_status`, `ask_preset`, `ask_batch`, `warmup_model`, `unload_model`), wired `/tokenize` and `chunk_files_for_budget()` map-reduce, and fixed `ModelLeaseTracker` eviction and lease rollback.
- **Config, Discovery & Hardware:** Switched all INI readers to `ConfigParser(interpolation=None)`, normalised POSIX globs in `discovery.py`, filtered Intel PCI display classes, sorted Windows WMI GPUs, and protected JSONC configs in `client_config.py`.
