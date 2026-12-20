# Changelog

## [Unreleased]

## [1.15.4] - 2026-12-20
- **Chat Lite & Dict Interner (`chat_lite.py`, `dict_interner.py`):**
  - Changed CLI `--delete` to require an explicit `<session-id>` (`metavar="SESSION_ID"`), failing fast on omitted/invalid values or stray positional prompts instead of guessing a restored per-folder session.
  - Added `[y/N]` warning and confirmation to live TUI `/delete <session-id>` when targeting the active session, unlinking and resetting in-memory state (`messages`, `dict_table`, cached token counts, `sandbox_root`, `pending_inline_refs`) without calling `save()`.
  - Extended `SessionDictInterner` `_IDENT_RE` to match `::`-delimited identifiers (e.g., `rules::coverage`, `hygiene::check_hygiene`) with a 12-char minimum length, and added a 2-turn `dict_table` persistence + de-interning test.
- **Dependencies:**
  - Upgraded `mypy` from `2.4.1` to `2.5.0`.

## [1.15.3] - 2026-12-20
- **Chat Lite & Dict Interner (`chat_lite.py`, `dict_interner.py`):**
  - Removed duplicate `role="tool"` `[inspect_mode]` history entry in `chat_lite.py` so each turn stores a single `assistant` entry.
  - Moved `@file` `<file_slice>` expansion to the outbound-only prompt payload while keeping compact raw `@path` prompts in session history.
  - Added `deintern_text()` in `dict_interner.py` to expand internal `⟦F<n>⟧` / `⟦S<n>⟧` / `⟦Q<n>⟧` markers losslessly on output, and extended `_extract_candidates()` to compress Windows paths, `<file_slice path="...">` paths, `:N-M` spans, and repeated `snake_case`/dotted identifiers.
  - Persisted `sandbox_root` in session metadata, added a resume notice when loading an existing session with messages (skipping preset re-prompt when runnable), and fixed `/delete <current id>` to clear active in-memory session state without recreating the deleted file.
- **Packaging & Dependencies:**
  - Migrated `pyproject.toml` `project.license` to PEP 639 (`license = "MIT"` + `license-files = ["LICENSE"]`).
  - Upgraded `fastmcp` / `fastmcp-slim` (`4.2.7` -> `4.2.10`) and `ruff` (`0.17.6` -> `0.17.8`).

## [1.15.2] - 2026-12-16
- **Security & CI:**
  - Hardened `_render_systemd_unit` `dry_run` redaction boundary via `_format_systemd_unit_text` so `cfg.api_key` never enters the preview renderer (resolving CodeQL `py/clear-text-logging-sensitive-data`).
  - Enabled CodeQL `push` scans on both `dev` and `main`.

## [1.15.1] - 2026-12-16
- **CI, Coverage & Structural Hygiene (`pare-py`):**
  - Migrated coverage and static structural/hygiene gating to `pare-py` (`pare.toml` group thresholds, `Makefile`, and CI) and removed superseded `scripts/check_per_file_coverage.py` and redundant `tests/meta/` AST checks.
  - Removed dead `_parse_line_hits` duplicate from `discovery.py` (consolidating on `builtin_tools.parse_grep_line_hits`) and renamed `custom_tools.resolve_sandbox_path` to `resolve_custom_tool_path` (keeping a compatibility alias) to eliminate duplicate symbol collisions with `sandbox.resolve_sandbox_path`.
  - Documented explicit rationales for all `# type: ignore` / `# noqa` suppressions and `pare` signature-similarity exceptions across `src/` and `tests/`.

## [1.15.0] - 2026-12-15
- **OS-Level Human Auth & `llama-mcp-tools` (`os_auth.py`, `tools_cli.py`):**
  - Added standalone `os_auth.py` supporting macOS Touch ID (`swift` `LAContext`) + `osascript`/`sudo -k -v`, Linux/FreeBSD `pkexec`/`sudo -k -v`/`doas`, Windows CredUI + `CredUnPackAuthenticationBufferW` + `LogonUserW` validation, fail-closed non-TTY headless guards, trusted binary resolution, single-writer HMAC key creation, and Windows `icacls` ACL restriction.
  - Added `llama-mcp-tools` (`register`, `verify`, `status`) with `--preset-access`, `--keep-models-tools`, `--models-ini`, `--accept-unsafe`, `--gui-auth`, staged in-memory migration, detached `.sig` refresh, and atomic rollback on partial failure.
- **Built-In Grepper/Renderer Consolidation & Capability Hardening (`builtin_tools.py`, `custom_tools.py`, `discovery.py`, `chat_lite.py`):**
  - Consolidated `rg`/`findstr`/`grep`/Python search (with bounded Popen capture, `-e`/`--` option termination, and pre-quota ignore filtering) and PDF/SVG renderers (`gswin64c`/`gs`, `-dSAFER`, `magick` vs `System32\convert.exe` guard) into `builtin_tools.py`.
  - Enforced `[policy] preset_access` (`safe_by_default` / `explicit_opt_in`), `allowed_presets` (rejecting `*` and separator-only values), built-in shadow blocking, executable path/case/extension normalisation, transparent launcher (`env`/`busybox`/`nohup`/`nice`/`ionice`/`timeout`/`stdbuf`/`xargs`) and multi-flag Windows `wsl.exe` recursive unwrapping, strict read-only Git subcommand allowlisting, in-memory `CustomToolSpec` + `tools.ini` SHA-256 invalidation, and session-cached runtime consent across `chat_lite.py` and `custom_tools.py`.
- **Enterprise Governance & Audit Logging (`enterprise/admin_cli.py`, `enterprise/policy.py`, `enterprise/audit.py`):**
  - Integrated `--os-auth` / `--gui-auth` into `llama-mcp-admin`, required enterprise-signed `tools.ini` digests (`LLAMA_MCP_SIGNING_KEY`) in `enterprise_mode`, added `[enterprise] tool_policy` / `allowed_tool_binaries` / `blocked_tool_binaries` (enforced across `chat_lite.py` and `custom_tools.py`), held `advisory_file_lock` through `.head.json` updates, and logged `tools_registered`, `tools_policy_denied`, `custom_tool_consent`, and redacted `custom_tool_executed` events.
- **Native 4-OS Test Suite, Cross-OS RAM Probing & Coverage Gating (`hardware.py`, `service_install.py`, `scripts/check_per_file_coverage.py`):**
  - Migrated all synthetic foreign-OS `sys.platform`/`os.name`/`platform.system` test mocks to native `@pytest.mark.skipif` tests across Linux, macOS, Windows, and FreeBSD, enforced by an AST hygiene guard in `tests/meta/test_test_hygiene.py`.
  - Added native Windows (`GlobalMemoryStatusEx`) and BSD (`sysctl -n hw.physmem`) host RAM detection in `hardware._probe_system_ram_gb()`, extracted pure `_render_systemd_unit()` in `service_install.py`, and upgraded `scripts/check_per_file_coverage.py` with OS-guard, ternary, alias, DI-fallback, early-return, and private OS-helper filtering.

## [1.14.0] - 2026-12-13
- **Security & Enterprise Hardening:**
  - Enforced verified-bytes policy loading, fail-closed startup quarantine gate, transactional integrity-ratchet locking, and explicit signing-key requirements for `llama-mcp-admin`.
  - Required HTTPS for credentialed non-loopback requests across inference, tokenization preflight, and readiness probes; hardened systemd unit permissions (`0600`, abort on `chmod` failure) and `%`/`$` escaping.
  - Hardened `SecretVault` long-secret prefix/suffix redaction, attachment size-limit propagation, sandboxed keyword/glob containment, and `bridge.ini` enterprise integrity enforcement in `llama-mcp-chat` (`/tool` and scoped tool loading).
- **Lifecycle, Hardware & CLI Improvements:**
  - Added atomic `ModelLeaseTracker` generation tracking (`acquire_or_extend_with_generation`) and single-revision preset materialisation.
  - Added NVIDIA RTX Spark / DGX Spark (`GB10`) and AMD/Intel GTT/UMA detection, `aarch64` discrete GPU support, Vulkan/SYCL index alignment, and collision-safe LM Studio / Ollama preset naming.
  - Hardened `overflow_strategy="error"` enforcement across tiered, keyword, and batch prompts, plus `--dry-run` and `--prune-links` CLI semantics.

## [1.13.2] - 2026-12-12
- **Added:**
  - `minimal` (`< 4 GB` VRAM / constrained RAM) and `4gb` (`4 GB`–`< 6 GB` VRAM / CPU) hardware tiers in `hardware.py` and `presets.py`, featuring **LFM3** and **PrismML** presets with `residency = stingy`.
  - `llama-mcp-chat` `--tools` / `--tool <name>` CLI flags for scoped `tools.ini` model tool-calling, `/tool [list|on|off|<name> [json]]` slash commands, and live TUI shell execution (`!<cmd>`, `/sh <cmd>`) hardened with `stdin=DEVNULL`, `PAGER=cat`/`GIT_PAGER=cat`, timeout handling, and cross-OS shell selection.
  - Full-package AST import DAG + dynamic `pkgutil.walk_packages` import-order meta-tests (`tests/meta/test_import_dag_and_isolation.py`).
- **Performance & CI:**
  - Bounded `_CONFIG_CACHE` and `_INI_SNAPSHOT_CACHE` (`64` entries), added `_trim_process_memory()` (`gc.collect()` + Linux `malloc_trim(0)`) for large MCP responses, and split memory soak tests into `tests/memory/` (`make test-memory` + dedicated CI `memory` job while `make test` runs `-m "not memory"`).

## [1.13.1] - 2026-12-10
- **Added / Improved (`llama-mcp-install --uninstall`):**
  - Tiered cross-platform uninstallation with `--dry-run` (zero side effects + `reclaimed_bytes` / `--json` report).
  - Default safe removal of OS desktop launchers (`.desktop`/`.svg` + `update-desktop-database` on Linux/FreeBSD, `.app` on macOS, `.lnk`/`.ico` on Windows), background services (`systemd`, `launchd`, `schtasks`, and `@reboot` crontab stripping), MCP client server entries, installed agent skills (`remove_installed_skills()`), and transient runtime state while preserving `models/canonical/`, config INIs, and `audit_chain.jsonl`.
  - Added `--purge` for full workspace wipe with active audit-ledger warning.

## [1.13.0] - 2026-12-10
- **Added (Enterprise Control Plane — `1.x` SemVer Stable):**
  - Per-tenant concurrency, rolling-window token, and VRAM quotas (`TenantQuotaManager`, `QuotaExceededError` in `enterprise/quotas.py`).
  - Policy-selectable anti-tamper modes (`[enterprise] integrity_mode = none | static | chained`), TOCTOU-safe pre-parse raw-byte HMAC verification (`signing.py`, `enterprise/policy.py`), append-only signed hash-chained ledger (`audit_chain.jsonl` + `.head.json` anchor in `enterprise/audit.py`), and external floor (`--min-integrity-mode` / `LLAMA_MCP_MIN_INTEGRITY_MODE`) + high-water-mark ratchet failing closed into `STANDBY` quarantine on unverified downgrades.
  - Fleet Prometheus exposition (`/metrics/prometheus`) emitting `llama_mcp_chain_head_info{seq,block_hash}`, `llama_mcp_integrity_mode`, and per-tenant quota gauges (`metrics.py`, `enterprise/probes.py`).
  - `llama-mcp-admin` CLI (`init-chain`, `verify-chain`, `audit-rewind`, `set-integrity-mode`, `--break-glass-reset-integrity`) and `--enterprise` `1.x` stability graduation (`enterprise/admin_cli.py`, `STABILITY.md`, `docs/enterprise.md`).
  - Machine-readable GUI CLI/IPC integration contract (`docs/gui-integration-schema.json` and `docs/gui-integration.md`).
- **Improved:**
  - `llama-mcp-install --profile`: live streaming progress output, shared global bar scaling across rows, `[VRAM]` vs `[RAM-SPILL]` spillover diagnostics, and interactive `models.ini.bak` backup + preset-tuning prompt (`diagnostics.py`).
  - Aligned `FEATURES.md` with full test-verified feature depth across all 554+ tests.
- **Security:**
  - Deepened `secrets.py` smuggling and egress defences: slice-content inspection during `prepare_secret_request()`, Unicode `NFKC` + zero-width normalisation, provider token-prefix and Shannon-entropy assignment detection, multi-pair minified JSON extraction, inline comment `@` isolation without dropping commented secrets, concatenated PEM block redaction (skipping framing headers and short padding lines), hex/reversed/7-char-3-class/spaced-character egress variants, and cached single-pass regex redaction on `SecretVault`.
- **CI & Testing:**
  - Enforced `>= 95.0%` OS-aware branch coverage across `enterprise/` and `100.0%` branch coverage on `enterprise/audit.py` and `enterprise/policy.py`, normalised Windows backslash paths in `scripts/check_per_file_coverage.py`, and isolated `astral-sh/setup-uv` cache keys across matrix jobs in `.github/workflows/ci.yml`.

## [1.12.1] - 2026-12-09
- **Security:**
  - Disable multimodal outputs (`output_path` / file-write leakage) when `secret_slices` are active or secrets are detected (`109c13d`).
- **Fixes:**
  - Guard `os.killpg` in `LlamaSupervisor` against non-positive PIDs (`<= 0`) to prevent unintended process-group signalling (`20e6f39`).
  - Pass an explicit PEP 706 `filter="tar"` argument to `tarfile.extractall()` in `service_install.py` to preserve shared-library symlinks while eliminating Python 3.14 deprecation warnings (`c072f13`).
- **Testing & CI:**
  - Enforce `>= 85%` per-file and `>= 90%` total OS-aware branch coverage across Linux, macOS, Windows, and FreeBSD (`543` passing tests, `0` warnings).
  - Add deterministic AST test-hygiene meta-suite (`tests/meta/test_test_hygiene.py`) to catch assertion-less tests, tautologies, unguarded `os.name` mutations, and non-portable OS mocks (`1b6e5d2`).
- **Dependencies:**
  - Bump `fastmcp` from `4.2.6` to `4.2.7` (`d18bd4f`).

## [1.12.0] - 2026-12-09
- **Added (`B27`, `F47`–`F52`):**
  - 5-pass modality-permutative `llama-mcp-install --profile` with Pass 1 `cold_load_s` isolation, `timings.predicted_per_second` vs. detected HTTP `tok/s`, `--cooldown`, `--presets`, `--quick`, sparklines/bars, and any-keypress-cancels auto-closing tuner (`B27`).
  - Multi-GPU `compute_effective_rig_tier()` and `resolve_effective_preset_tier()` across `isolated`, `combined`, and `multi-server` topologies (`F47`).
  - Per-snippet BLAKE2b mini-hash `[STALE]`/`[BROKEN]` slice lifecycle (`F48`), TUI `/folder` `.gitignore`-filtered expansion (`F49`), and headless `--ipc` JSON-lines + SSE `on_token` streaming (`F52`).
  - Canonical/BYO `draft-model` pairing, `validate_draft_compatibility()`, and `--verify-draft` (`F50`), plus pre-work `llama-mcp-models --bench` KV-cache/recall benchmark (`F51`).
  - OS-aware 85% per-file / 90% total branch coverage gate (`scripts/check_per_file_coverage.py`).

## [1.11.0] - 2026-12-07

- **Added:** In-memory `SecretVault` and `secret_slices` (`secrets.py`, `hygiene.py`, `bridge.py`, `chat_lite.py` `/secrets`) with out-of-sandbox/symlink single-file read isolation, key-preserving deterministic redaction (`⟦SEC:n⟧`), automatic `file_slices` secret eviction with `inspect_mode`/`custom_tools` suspension penalties, and enterprise `unsafe_secret_in_file_slice` audit flagging.

## [1.10.0] - 2026-12-07

- **Added:** Sandboxed declarative custom tool runner (`custom_tools.py`) with three-gate `S13` default-deny security, `shell=False` argv isolation, secret env stripping, canonical `resolve_sandbox_path()` containment, flag-injection blocking, `AuditLogger.record_custom_tool()`, `/tools` TUI command, and consolidated `examples/` (`examples/bridge.example.ini`, `examples/models.example.ini`, `examples/tools.example.ini`).

## [1.9.0] - 2026-12-07

- **Added:** Multi-GPU & multi-architecture `DeviceInfo` topology discovery (`hardware.py`), interactive & `--no-prompt` multi-GPU setup wizard (`--configure-devices`, `installer.py`, `models_cli.py`), per-preset `execution_mode`/`backend`/`device`/`tensor_split` routing with concurrent `MultiServerPool` (`config.py`, `supervisor.py`), and `profiler.py` (`TelemetryStore`, `CPU_Mapped` spillover watchdog with `>= 3` completion hysteresis, `--profile`, `--tune`).

## [1.8.0] - 2026-12-07

- **Added:** Interactive `/ctx [tokens|reset]` session budget override (`F44b`), append-only pre-flight `[DICT]` symbol interning (`⟦F<n>⟧` file paths, `⟦S<n>⟧` slice spans, `⟦Q<n>⟧` prompt stems) with fenced/inline code exclusion and bijective collision escaping (`F47`), revision-keyed slice interval coalescing (`RevisionSliceTracker`, `F48`), post-compaction `[DICT]` garbage collection, and live TUI toolbar savings indicators (`dict: -N tok`, `compact: -N tok`).

## [1.7.2] - 2026-12-07

- **Added:** Live TUI context meter (`ctx: <used> / <ctx_size> (<pct>%) • +<delta> tok last turn`), target-aware `/compress [target]` (supporting raw tokens, `2k`, or `25%` clamped to `75%` of `ctx_size`), and persistent `/autocompact [target|off]` with automatic re-clamping on `/preset` switches in `chat_lite.py`.

## [1.7.1] - 2026-12-06

- **Added:** `lmstudio_import.py` and `llama-mcp-models --import-lmstudio [--lmstudio-dir PATH]` to discover LM Studio GGUF models (`LMSTUDIO_MODELS_DIR`, `~/.lmstudio/models`, `~/.cache/lm-studio/models`), group multi-shard GGUFs, pair `mmproj-*.gguf` projectors, co-locate into `models/canonical/<slug>/`, and prune dangling symlinks (`--prune-links`).

## [1.7.0] - 2026-12-06

- **Added:** Stateful `chat-lite` session engine (`src/llama_mcp_bridge/chat_lite.py`) with atomic persistence under `<workspace>/sessions/`, `session_id` path-traversal/symlink guards, `hygiene.py` secret/PII redaction, 4-stage context shrinking pipeline, bounded read-only `inspector.py` integration, and the `llama-mcp-chat` CLI & interactive session-switching TUI (`/sessions`, `/switch`, `/new`, `/preset`, `/inspect`, `/file`, `/history`, `/reset`, `/delete`, `/help`, `/quit`).
- **Changed:** Kept the strict 5-tool MCP surface (`get_bridge_status`, `ask_preset`, `search_files`, `warmup_model`, `unload_model`) and raised the two-tier branch coverage gate to `>= 81.0%` total / `>= 75.0%` per-file.

## [1.6.1] - 2026-12-05

- **Fixed:** Wired `migrate_models_layout()` into `llama-mcp-install --migrate-config` (`installer.py`) so legacy `0.8.0` flat `models/*.gguf` layouts are automatically upgraded into `models/canonical/` and per-preset symlinks without re-downloading.

## [1.6.0] - 2026-12-04

- **Removed:** Removed the deprecated `ask_batch` MCP tool (use `ask_preset(prompt=[...])` instead), restoring the strict 5-tool MCP surface (`get_bridge_status`, `ask_preset`, `search_files`, `warmup_model`, `unload_model`).
- **Changed:** Data-Oriented Design (DOD) consolidation across core modules:
  - Added immutable `mtime_ns`-keyed `IniSnapshot` / `PresetSpec` caching, `read_ini_safely()`, `load_ini()`, `write_ini_atomic()`, `parse_schema_version()`, and `_inst_attr()` in `config.py`.
  - Added `atomic_write_bytes()`, `atomic_write_text()`, and `link_or_copy_file()` in `paths.py`.
  - Added `build_auth_headers()` and `post_json_with_error_classification()` in `http_resilience.py`.
  - Added immutable `HardwareSnapshot` and `get_hardware_snapshot()` in `hardware.py`.
  - Consolidated preset preflight, metadata, and CLI workflow helpers in `presets.py`, and deduplicated OOM/error handling in `bridge.py`.
- **Tests:** Added AST regression tests enforcing a strict acyclic module-level import DAG (`test_v160_hardware_cleanup.py`) and zero duplicate/near-duplicate functions (`test_v160_duplicate_functions.py`).

## [1.5.3] - 2026-12-03

- **Fixed:** Added `materialize_server_models_ini()` in `supervisor.py` to strip bridge-owned metadata keys into `.cache/models.server.ini` atomically and skip no-op rewrites, and updated `LlamaSupervisor` and `service_install.py` to pass `--models-preset` to the sanitised file.
- **Fixed:** Updated `check_and_reload_models_ini()` in `bridge.py` and `models_cli.py` to synchronously refresh `.cache/models.server.ini` on initial snapshot, live `models.ini` edits, and CLI preset changes.
- **Added:** Updated `run_selftest()` in `diagnostics.py` (and `--fix` in `installer.py`) with pre-flight `bridge.ini`/`models.ini` validation (fast-failing on missing, damaged, or outdated schemas), `--selftest --fix` auto-repair/migration, on-disk text-output preset selection (preferring `digest`, injecting `system-prompt`, deterministic `"Reply with exactly: PONG"` prompt), inline `--doctor` diagnostics, and `llama-server.log` / audit log path reporting on failure.

## [1.5.2] - 2026-12-03

- **Fixed:** Prevented `load_config()` in `config.py` from defaulting `config.sandbox_root` to `config.workspace` (`LLAMA_MCP_HOME`), allowing `ask_preset()` and `search_files()` to fall back to `Path.cwd()` when `sandbox_root` is omitted.
- **Fixed:** Aligned `ask_batch()` in `bridge.py` with the `Path.cwd()` fallback when `config.sandbox_root` is unset.
- **Fixed:** Hardened `inspector.py` (`_parse_action` and `run_bounded_inspection`) to parse `<tool_call><function=...>...</function></tool_call>` XML blocks and return a corrective observation for malformed `<tool_call>` blocks so raw XML never leaks as final output.

## [1.5.1] - 2026-12-03

- **Fixed:** Decoupled per-call `sandbox_root` from `bridge.ini` `workspace`; when `sandbox_root` is unset, relative read paths resolve against `Path.cwd()` and return explicit `Error:` messages for missing or unreadable paths.
- **Added:** Two-phase project-anchored `.gitignore` discovery (`find_confirmed_project_root()` + `collect_policy_gitignores()`) so stray `.gitignore` files without a confirmed project marker are ignored.
- **Added:** Configurable `[search] max_file_bytes = 1048576` (1 MB default; `<= 0` disables) with pre-decode binary extension, `stat()`, and `4096`-byte `b"\x00"` head-read skipping in `discovery.py` and `inspector.py`.
- **Changed:** Expanded `search_files` and `ask_preset` docstrings and `Field(description=...)` schemas for Glama/MCP clients, plus `SKILL.md` and `docs/tools.md` / `docs/config.md`.

## [1.5.0] - 2026-12-02

- **Added:** `S11` workspace sandbox containment (`sandbox.py`: `sandbox_root`, symlink escape blocking, `include` > `ignore` > `gitignore_paths` > `policy_root` `.gitignore` precedence, and cross-drive Windows `_resolve_effective_sandbox_root()`).
- **Added:** Standalone sandboxed `search_files` MCP tool (`_search_ranked_chunks`) for hybrid BM25 + `/v1/embeddings` RRF search without invoking a generative LLM.
- **Added:** Unified `file_paths` inline slicing (`path:line`, `path:start-end`, `path:10-20,45-60`), per-file range merging, Tier 1/2/3 cross-deduplication, and linear-time `O(n)` `extract_implicit_search_query()`.
- **Added:** Unified multi-prompt `ask_preset(prompt: str | list[str], parallel=...)` with shared media/context preparation and slot-bounded parallel execution.
- **Added:** `F38` opt-in bounded read-only workspace inspection loop (`inspector.py`: `inspect_mode`, `max_inspect_steps`, `read_slice`, `list_dir`, `search_code`, binary/NUL-byte checks, per-observation character cap, and malformed-action recovery).
- **Added:** Config-driven `models.ini` `system-prompt` / `system-prompt-file`, cycle-guarded `fallback-preset`, cascading `embeddings-preset`, and `llama-mcp-install --regenerate-config`.
- **Deprecated:** `ask_batch` (slated for removal in `v1.6.0`; pass `prompt=[...]` to `ask_preset` instead) and `file_slices` (slated for removal in `v1.6.0`; pass inline `path:start-end` in `file_paths` instead).

## [1.4.3] - 2026-12-02

- **Fixed:** Enforced per-preset `ctx-size` budgets and a pre-flight `/tokenize` safety trim in `_assemble_tiered_context()`, routed `file_paths` exclusively through tiered `<file_slice>` assembly to eliminate duplicate whole-file dumps, and deduplicated overlapping Tier 1/2/3 line ranges.
- **Fixed:** Skipped dead `/v1/embeddings` probes when no embedding preset is configured, shortened `/tokenize` and `/v1/embeddings` probe timeouts, and cached unreachable `/tokenize` state per request to eliminate multi-minute Windows loopback timeout stalls.
- **Changed:** Updated package and MCP Registry metadata descriptions in `server.json` and `pyproject.toml` to reflect multimodal, hybrid search, and token-budgeted context capabilities.

## [1.4.1] - 2026-12-02

- **Added:** Guided `embed` (`Qwen/Qwen3-Embedding-0.6B-GGUF`, `pooling = last`) and `embed-lite` (`nomic-ai/nomic-embed-text-v1.5-GGUF`, `pooling = mean`) presets via `llama-mcp-install --enable-embeddings` / `--enable-embeddings=lite`, interactive TUI selection, `[search] embeddings_preset` config routing, and `--doctor` diagnostics.
- **Fixed:** Blocked direct inference calls on embedding-only presets in `ask_preset` and `ask_batch` (excluding them from callable presets in `get_bridge_status`) and added model-aware query instruction formatting for `POST /v1/embeddings`.

## [1.4.0] - 2026-12-02

- **Added:** Targeted `file_slices` (`path:line` / `path:start-end`) line-range parsing, per-file overlapping range merging, and line-numbered `<file_slice>` context assembly across `ask_preset` and `ask_batch` (`F35`).
- **Added:** Cross-OS keyword search (`rg` -> `findstr` on Windows / `grep` on POSIX -> pure-Python fallback) with structural `adaptive_window` expansion (`search_query`) and `bridge.ini` `schema_version = 3` `[search]` persistence (`F36`).
- **Added:** Zero-DB Okapi BM25 + optional `/v1/embeddings` Reciprocal Rank Fusion (RRF) section ranking (`use_embeddings`) and a unified 3-tier `/tokenize` context budgeter (`F37`).
- **Docs & Tests:** Added `v1.4.0` regression suites (`T39`) and documented `file_slices`, hybrid RRF search, `/tokenize` budgeting, and `schema_version = 3` across `README.md`, `docs/tools.md`, `docs/config.md`, and `skills/llama-mcp-setup/SKILL.md` (`D64`).

## [1.3.2] - 2026-12-02

- **Added:** Backfilled `modalities_in` and `modalities_out` in `generate_models_ini()` and `llama-mcp-install --migrate-config` (`migrate_models_ini()`), plus missing-modality `WARN` diagnostics in `--doctor`.
- **Fixed:** Inferred `"image"` modality automatically from configured `mmproj` in `_validate_vision_preset_preflight()` when `modalities_in` is omitted in `models.ini`, and refined MCP tool docstrings/schemas for Glama TDQS.

## [1.3.1] - 2026-12-02

- **Added:** Bumped `bridge.ini` schema to `schema_version = 2` with explicit `[renderers]` (`pdf_renderer`, `svg_renderer`) persistence in `--migrate-config` and missing-section `WARN` checks in `--doctor`.
- **Fixed:** Aligned MCP `ToolAnnotations` (`readOnlyHint=False` on `ask_preset` and `ask_batch`), documented 1-to-1 positional batch alignment and `output_path` disk writes, and clarified `unload_model` in-flight slot eviction for Glama TDQS.

## [1.3.0] - 2026-12-01

- **Added:** Audio input grounding (`audio_path` / `audio_paths`) on `ask_preset` and `ask_batch` with OpenAI-compatible `input_audio` base64 encoding, upfront `modalities_in` + `mmproj` preflight checks, and OOM fallback audio-drop notices (`F32`).
- **Added:** Workspace-bounded `output_path` / `output_paths` artifact writing and TTS audio routing (`POST /v1/audio/speech` with `POST /tts` fallback) for `modalities_out = audio` presets (`F33`), guarded by `resolve_safe_output_path()` symlink and traversal containment (`S10`).
- **Added:** Ephemeral `.pdf` and `.svg` rasterisation (`render_paths`) into temporary PNGs with cross-OS renderer fallback chains (`pdftoppm` / `mutool` / `gs` / `gswin64c` / `magick` and `rsvg-convert` / `inkscape` / `resvg` / `magick`), `[renderers]` capability persistence in `bridge.ini`, status reporting in `--doctor` and `get_bridge_status()`, and native text handling for `.mmd` / `.mermaid` files (`F34`).
- **Docs & CI:** Documented multimodal audio, `output_path`, and ephemeral rendering workflows across `README.md`, `docs/tools.md`, `docs/config.md`, and `skills/llama-mcp-setup/SKILL.md` (`D62`), and added retry resilience to MCP Registry publishing (`C25`).

## [1.2.1] - 2026-12-01

- **Fixed:** `migrate_models_layout()` now checks immediate symlink targets via `os.readlink()` and flattens chained sibling symlinks (such as `models/<peer>/<file>.gguf -> ../<preset>/<file>.gguf`) so they point directly to `../canonical/<stem>/<file>.gguf`.
- **Docs:** Updated `skills/llama-mcp-setup/SKILL.md` and `docs/models.md` to reflect the two-tier `models/canonical/<model-stem>/` + `models/<preset>/` layout for `import-ollama` and `migrate-layout`.

## [1.2.0] - 2026-12-01

- **Added:** Two-tier canonical model storage under `models/canonical/<model-stem-slug>/` with relative symlinks in per-preset `models/<preset>/` directories (falling back to `os.link` hardlinks and `shutil.copy2` on Windows), plus canonical placement for tier downloads.
- **Added:** Split `llama-mcp-models import <model_path> [--mmproj <path>] [--mode {auto,symlink,hardlink,copy,move}] [--name <slug>]` for ingesting local or cross-partition models into `models/canonical/` and `llama-mcp-models add <preset> --canonical <slug>` for wiring multiple presets from a single canonical model.
- **Added:** Two-table `llama-mcp-models list [--no-prompt]` inventory showing explicit `READY`, `MISSING`, `BROKEN LINK`, and `NOT CONFIGURED` preset statuses alongside an independent `Canonical Models (models/canonical/)` table, missing-weight warnings, and guided preset creation for unassigned canonical models.
- **Added:** Cross-process `llama-server.pid` persistence in `LlamaSupervisor` so `llama-mcp-bridge --stop` terminates bridge-spawned instances across CLI invocations and warns clearly when `host:port` is externally managed.
- **Changed:** `migrate_models_layout()` now upgrades flat `models/*.gguf` and `v1.1.1` per-preset symlink layouts idempotently into `models/canonical/` + `models/<preset>/` without prompting, while preserving external paths outside `models_dir`.
- **Changed:** `remove_models_from_ini()` and `prune_unreferenced_models()` perform two-pass reference-counted cleanup—unlinking orphaned preset symlinks first and deleting canonical files only when zero remaining presets reference them, without deleting external symlink targets.
- **Fixed:** `_rewrite_models_ini_dir()` now preserves `<preset>/<filename>` subpaths and external model paths across workspace relocations.

## [1.1.1] - 2026-11-30

- **Fixed:** `migrate_models_layout()` now checks `ONLINE` status first (even with `--dry-run`) and migrates shared flat GGUF/`mmproj` files into canonical per-preset `models/<slug>/` directories with relative symlinks (falling back to hardlink/copy on Windows) in sibling `models/<peer-slug>/` directories.
- **Added:** `llama-mcp-bridge --stop` and `--status` lifecycle flags with strict `argparse` validation (`parse_args()`).

## [1.1.0] - 2026-11-30

- **Added (`F28`):** Configurable `system_prompt`, `show_thinking`, `modalities_in`, and `modalities_out` in `models.ini` (`[*]` and `[preset]`) with per-call overrides on `ask_preset` / `ask_batch` (`json_schema` forces `show_thinking = False`), `preset_metadata` in `get_bridge_status()`, direct `models.ini` pass-through, and targeted `WARNING` -> `INFO` log reclassification for bridge-owned keys.
- **Added (`F29`, `F30`):** Per-model `models/<slug>/` subdirectory layout for new downloads and Ollama imports, recursive `prune_unreferenced_models()` cleanup, and opt-in `llama-mcp-models migrate-layout [--dry-run]`.
- **Added (`F31`):** Ollama `projector` (`mmproj`) and `system` (`system_prompt`) layer extraction, plus GGUF header detection for `clip.has_vision_encoder`, `clip.has_audio_encoder`, and TTS architectures.
- **Fixed (`B26`):** Case-folded `mmproj` and shared-model path collision detection in `_run_doctor()`.

## [1.0.9] - 2026-11-30

- **Changed:** Switched `.github/workflows/release.yml` PyPI publishing to `pypa/gh-action-pypi-publish@release/v1` with OIDC Trusted Publishing (`permissions: id-token: write`, `environment: pypi`) for automatic PEP 740 provenance attestations (`C24`).
- **Fixed:** `_run_doctor()` in `installer.py` now displays raw configured preset names directly instead of prefixing them with `ask_` (`B25`), covered by `T35`.
- **Chore:** Increased `.github/dependabot.yml` `open-pull-requests-limit` to `15` with `minor`/`patch` grouping for `uv` and `github-actions`.

## [1.0.8] - 2026-11-29

- **Fixed:** Enforced the 5-static-tools-only MCP surface (`get_bridge_status`, `ask_preset`, `ask_batch`, `warmup_model`, `unload_model`) without dynamic `ask_<preset>` registration.
- **Fixed:** Hardened `LlamaSupervisor` health-first probing and fail-fast polling, `ModelLeaseTracker` multi-slot eviction, `ConfigParser(interpolation=None)` across all INI readers, `ResilientHttpClient` circuit-breaker handling, and `discovery.py` POSIX glob matching + `chunk_files_for_budget()`.
- **Fixed:** Hardened `hardware.py` PCI display filtering and Windows WMI GPU sorting, `client_config.py` JSONC protection and Zed `context_servers` support, `paths.py` workspace validation, `signing.py` Cosign v2+ verification, `gguf_header.py` tokenizer array skipping, and `ps_main()` `argparse` CLI flags.

## [1.0.1] - 2026-11-27

- **Fixed:** `LlamaSupervisor._start_server()` now passes `--host`, `--port`, `--models-preset`, `--models-dir`, and residency flags (`--models-max`, `--sleep-idle-seconds`) when auto-spawning `llama-server`, preventing `llama-server` from binding the default port `9931` with zero models instead of the configured `bridge.ini` endpoint.
- **Fixed:** `LlamaServerConfig` and `create_supervisor()` now forward `models_ini`, `models_dir`, and `residency` parameters to `_start_server()`.
- **Added:** Optional `models_max` and `sleep_idle_seconds` overrides in `bridge.ini` (`BridgeConfig` / `LlamaServerConfig`) to override tier+residency defaults.
- **Tests:** Added unit tests in `tests/test_supervisor_spawn_args.py` verifying CLI flags across `stingy`, `moderate`, and `snappy` residency profiles.
