# Issue & Feature Tracker — `llama-mcp-bridge`

> **Release Ledger:** Items shipped in `v1.0.0`–`v1.1.0` are summarized in [`SHIPPED.md`](SHIPPED.md) and archived by tracker code in the collapsible sections at the bottom of this file. Open `[ ]` items below represent the active `v1.7.0`–`v1.10.0` code, CI, test, and documentation backlog.

---

## Manual / Human-Only Action Items
- [x] **D43 — Record and embed terminal demos (`README.md`, `assets/demos/*.tape`, D-13):** Recorded reproducible VHS terminal tapes (`chat.tape`, `setup.tape`, `mcp.tape`) with zero-dependency MCP probe (`scripts/demo_mcp_client.py`) and hosted rendered GIFs under the `demo-assets` pre-release.
- [ ] **N18 — Verify `coder-fast` empty reasoning message & `6 GB` CPU `digest` latency (`presets.py`):** Verify `llama.cpp` runtime handling of `reasoning-budget-message = ""` for `coder-fast` and `6 GB` CPU prefill latency for `digest` at `65536` ctx.

---

## Active Backlog (`v1.8.0` – `v1.11.0`)

### `v1.8.0` — Lossless Session Dictionary Interning & Interval Coalescing (Sub-Linear Chat Compression)
- [x] **F44b — Interactive `/ctx <tokens>` session budget override (`chat_lite.py`):**
  - Add `/ctx <tokens>` (and `/ctx reset`) slash command in `llama-mcp-chat` so users can inspect or dynamically tighten/restore `session.ctx_size` mid-session for compaction or VRAM relief without editing `models.ini`.
- [x] **F47 — Append-only session `[DICT]` symbol interner (`chat_lite.py`):**
  - Implement a deterministic, lossless pre-flight serializer over session history that interns repeated file paths (`⟦F1⟧`), slice coordinates (`⟦S1⟧`), and repeated prompt/task stems (`⟦Q1⟧`) into an append-only `[DICT]...[/DICT]` header block while keeping on-disk `session.json` human-readable.
  - Gate symbol promotion behind a strict net-savings threshold (`uses >= 2` and `saved_tokens >= 6`) verified via `/tokenize` so dictionary overhead never increases prompt token count, and preserve append-only symbol IDs across turns to protect `llama.cpp` KV-cache prefix reuse.
  - Strictly bypass fenced code blocks (` ``` `) and inline code spans so source code literals and identifiers are never altered.
  - Guarantee bijective round-trip encoding: skip any symbol ID whose literal (`⟦F<n>⟧` / `⟦S<n>⟧` / `⟦Q<n>⟧`) already exists in prior un-interned text, and escape any post-allocation literal collision in subsequent turns (`\⟦F1⟧`, declared in `[DICT]` header) without mutating earlier KV-cached turns.
- [x] **F48 — Revision-keyed slice interval coalescing & pointer deduplication (`chat_lite.py`, `discovery.py`):**
  - Key slice intervals by `(canonical_path, file_revision_fingerprint)` (`st_mtime_ns` + `st_size` / SHA-256 prefix) so overlapping or adjacent line ranges (e.g., `100-145` + `130-175` -> `100-175`) coalesce only within the same file revision and never merge across mid-session edits.
  - Tag or prune superseded slice pointers when a file's revision fingerprint changes, and surface lossless dictionary savings (`dict_saved_tok`) in the persistent `llama-mcp-chat` TUI context meter alongside active token count and per-turn delta.
- [x] **T46 — Unit & KV-prefix stability tests for `[DICT]` interning, interval coalescing & `/ctx` (`tests/`):**
  - Cover `/ctx <tokens>` / `/ctx reset` session overrides, net-savings break-even gating (`uses < 2` untouched), append-only ID stability across multi-turn sessions, fenced/inline code exclusion (ensuring `⟦F1⟧` never leaks into code snippets), pre- and post-allocation `⟦F1⟧`/`⟦S1⟧`/`⟦Q1⟧` literal collision handling (bijective round-trip + KV-prefix invariance), revision-keyed interval merging vs. post-edit invalidation, and verifiable sub-linear token growth across multi-turn repository traversals.
- [x] **D70 — Document lossless `[DICT]` compression, `/ctx` & sub-linear context growth (`docs/chat-tui.md`, `docs/cli.md`, `README.md`):**
  - Document how `[DICT]` symbol interning (`⟦F1⟧`/`⟦S1⟧`/`⟦Q1⟧`), revision-keyed slice interval coalescing, and `/ctx` combine with Ephemeral Slice Memory to keep multi-turn repository chats verifiably sub-linear.

### `v1.9.0` — Multi-GPU Topology, Setup Wizard, Runtime Profiling & Spillover Watchdog
- [x] **F41 — Multi-GPU & multi-architecture device topology (`hardware.py`):**
  - Upgrade `HardwareSnapshot` from a mono-architecture probe to a multi-device `DeviceInfo` inventory (`device_id`, `name`, `vendor`, `backend` [`cuda` | `vulkan` | `rocm` | `sycl` | `metal` | `cpu`], `device_type` [`discrete` | `integrated` | `cpu`], `vram_total_mb`, `vram_free_mb`, `compute_score`) with runtime re-probing (`refresh()`) for hot-plugged eGPUs or driver changes.
  - Probe NVIDIA (`nvidia-smi`), AMD (`rocm-smi` / sysfs), Intel (`sycl-ls` / DRM sysfs), Apple Silicon (`system_profiler`), and Vulkan (`vulkaninfo --summary`), deduplicating physical cards across native and Vulkan backends while preserving backend capability flags.
  - Detect multi-GPU asymmetry (`has_multi_gpu`, `is_asymmetric_multi_gpu`), e.g. high-VRAM/moderate-compute GPU (16 GB Intel Arc) paired with high-compute/lower-VRAM GPU (8 GB NVIDIA RTX) or dGPU + iGPU.
- [x] **F41b — Interactive & `--no-prompt` multi-GPU setup wizard (`installer.py`, `models_cli.py`):**
  - Trigger automatically during `llama-mcp-install` (and on demand via `llama-mcp-models --configure-devices`) whenever `>= 2` GPUs are detected.
  - Present a hardware topology summary table (device index, vendor/model, backend, total/free VRAM, compute tier) and offer four routing profiles:
    1. **Role-Specialized `multi-server` Routing (Recommended for Asymmetric / Cross-Vendor Rigs):** Pin latency-sensitive presets (`coder`, `coder_fast`) to the high-compute GPU (`CUDA`) and large-context/heavyweight presets (`digest`, `reasoner`, `embed`) to the high-VRAM GPU (`Vulkan` / `SYCL`) on separate concurrent ports.
    2. **Same-Backend Tensor-Split Pooling (`combined`):** Pool VRAM across homogeneous/same-backend GPUs via `--tensor-split` so a single large model spans multiple cards.
    3. **Single-GPU Pinning (`isolated`):** Pin all presets to a chosen primary GPU and leave secondary GPUs free for display/gaming/other workloads.
    4. **Custom Per-Preset Assignment:** Map individual presets to specific `backend` + `device` targets interactively.
  - Under `--no-prompt`, apply deterministic role-specialized assignment for asymmetric multi-GPU setups without blocking.
- [x] **F41c — Per-preset execution modes & multi-server backend routing (`config.py`, `supervisor.py`):**
  - Support per-preset `execution_mode = isolated | combined | multi-server`, `backend`, `device`, and `tensor_split` in `models.ini` and `PresetConfig`.
  - Translate `backend` + `device` into `llama-server` CLI flags and environment isolation (`--device`, `--tensor-split`, `CUDA_VISIBLE_DEVICES`, `GGML_VK_VISIBLE_DEVICES`, `ONEAPI_DEVICE_SELECTOR`), rejecting invalid cross-native-backend tensor splits with actionable guidance.
  - Support concurrent `multi-server` backend pools in `supervisor.py` (distinct local ports, independent health checks, per-device VRAM accounting, and clean shutdown).
- [x] **F42 — Runtime offload/spillover & `timings` telemetry parser (`profiler.py`):**
  - Parse `llama-server` stderr GPU layer offload / `CPU_Mapped` host RAM spillover lines (per-device) and `/v1/chat/completions` `timings` (`prompt_per_second`, `predicted_per_second`, `prompt_n`, `predicted_n`) into bounded, atomically written rolling `telemetry.json` stats (`os.replace`).
- [x] **F43 — Chronic spillover watchdog alerts (`bridge.py`, `diagnostics.py`, `enterprise/audit.py`):**
  - Surface chronic spillover watchdog warnings in `get_bridge_status`, `llama-mcp-doctor` (`--doctor`), and `AuditLogger`.
  - Suppress false alarms on presets intentionally pinned to `cpu` or `integrated` devices (`execution_mode = isolated` with `backend = cpu` or `device_type = integrated`).
  - Gate alerts behind a minimum sample window / rolling-EMA hysteresis (`>= 3` completions) to prevent cold-start or transient VRAM spike false alarms.
- [x] **F44 — Concrete `models.ini` & multi-device tuning advisor (`models_cli.py`, `profiler.py`):**
  - Add `llama-mcp-models --profile` and `--tune` to inspect rolling `telemetry.json` metrics and recommend concrete `models.ini` layer/context adjustments and cross-device preset offloading (e.g., moving `embed`/`digest` to a secondary high-VRAM GPU or iGPU), gated by the `>= 3` completion hysteresis window.
- [x] **T43 — Unit & workflow tests for multi-GPU discovery, setup wizard, `profiler.py` & watchdog (`tests/`):**
  - Cover heterogeneous multi-GPU discovery (`discrete` CUDA + `discrete` Vulkan/SYCL + `integrated`), physical card deduplication, interactive & `--no-prompt` multi-GPU wizard routing, `isolated` / `combined` / `multi-server` supervisor dispatch, stderr offload parsing, `timings` aggregation, `>= 3` completion hysteresis, watchdog false-alarm suppression, and `--profile`/`--tune`.
- [x] **D67 — Document multi-GPU setups, wizard, runtime profiling & watchdog (`docs/cli.md`, `docs/config.md`, `docs/troubleshooting.md`):**
  - Document `--configure-devices`, `execution_mode`/`backend`/`device`/`tensor_split` routing, concurrent `multi-server` pools, `--profile`, `--tune`, and spillover remediation.

### `v1.10.0` — Sandboxed Arbitrary Local-Model Tooling
- [x] **F45 — Three-gate `custom_tools.py` runner (`custom_tools.py`):**
  - Implement `shell=False` tool execution locked inside `sandbox_root` via a single canonical `resolve_sandbox_path` helper (`target.resolve()` containment, shared across `custom_tools.py`, `chat_lite.py` `@ref`, and `discovery.py`), with per-command timeouts and stdout/stderr byte caps.
- [x] **S13 — Default-deny policy, preset intersection narrowing, argument validation & redaction (`custom_tools.py`, `config.py`, `hygiene.py`):**
  - Enforce three-gate opt-in: `bridge.ini` `[custom_tools]` `enabled = false` master allowlist → `models.ini` `custom_tools` intersection narrowing → mandatory runtime `enable_custom_tools=True` parameter.
  - Enforce per-tool subcommand/flag allowlists and argument-level validation (blocking `../`, absolute path arguments, null bytes, Windows device names, and flag injection such as `git -C` or `find -exec` even with `shell=False`), plus `hygiene.py` output redaction.
- [x] **F46 — Custom tool metrics & audit trail integration (`metrics.py`, `enterprise/audit.py`):**
  - Emit structured execution duration, exit code, and byte-cap truncation metrics alongside enterprise audit records for every custom tool invocation.
- [x] **T44 — Unit & security tests for `custom_tools.py` (`tests/`):**
  - Cover default-deny gates, `shell=False` enforcement, canonical `resolve_sandbox_path` containment, timeouts/byte caps, output redaction, and adversarial security tests (null bytes, `..\../`, symlink chains, flag/argument escapes, Windows device names).
- [x] **D68 — Document sandboxed custom tools (`SECURITY.md`, `docs/config.md`, `docs/tools.md`):**
  - Document the three-gate opt-in architecture, allowlist configuration, and threat boundaries.

### `v1.11.0` — Transparent Deterministic Secret Redaction (`[SECRETS]`)
- [x] **S14 — Transparent Deterministic Secret Redaction (`[SECRETS]` / secret slices across `ask_preset`, `chat_lite.py`, `hygiene.py`, `AuditLogger`):**
  - Keep secret slices strictly separate from `[DICT]` file slices, allowing `ask_preset` to inspect symlinked secret files on behalf of an orchestrator so raw secret bytes never enter the orchestrator's context window, and deterministically scrubbing all secret values/slices from outputs and logs.

### `v1.12.0` — Enterprise Control Plane & Multi-Tenant Operations
- [ ] **E13 — Per-tenant concurrency, token & VRAM quotas (`enterprise/quotas.py`):**
  - Enforce per-tenant concurrency, token budget, and VRAM quotas across active devices and `multi-server` backends.
- [ ] **E14 — Policy-selectable anti-tamper, hash-chained file lifetime verification & anti-downgrade ratchet (`enterprise/policy.py`, `signing.py`, `enterprise/audit.py`):**
  - Support `[enterprise] integrity_mode = none | static | chained` with out-of-band floor & anti-downgrade protection:
    - `static`: Verify detached raw-byte cryptographic signatures on `bridge.ini` and `[custom_tools]` policies *before* parsing to prevent TOCTOU races.
    - `chained`: Maintain a signed, append-only block-crypto hash ledger (`audit_chain.jsonl` with genesis/head anchoring) tracking full file lifetimes across config, policy, and canonical model mutations.
    - **Anti-Downgrade Ratchet & External Floor:** Enforce `effective_mode = max(external_floor, bridge.ini[integrity_mode])` via `--min-integrity-mode` / `LLAMA_MCP_MIN_INTEGRITY_MODE` and a signed local high-water-mark anchor (or OS credential store) so editing `bridge.ini` to `integrity_mode = none` fails closed into `STANDBY` quarantine rather than bypassing checks.
- [ ] **E15 — Fleet Prometheus exposition & chain-head witness (`enterprise/probes.py`, `metrics.py`):**
  - Expose `/metrics/prometheus` for fleet-wide observability, including `llama_mcp_chain_head_info` (`seq` + `block_hash` prefix) and `llama_mcp_integrity_mode` as external witnesses against local ledger tail-truncation and unauthorized downgrade attacks.
- [ ] **E16 — `llama-mcp-admin` CLI, transaction rollback, signed downgrade ceremony & `--enterprise` 1.x graduation (`enterprise/admin_cli.py`, `STABILITY.md`):**
  - Add `llama-mcp-admin` CLI with `init-chain`, `verify-chain`, `audit-rewind` (reverse-walking block transactions to pinpoint out-of-band edits, mid-chain rewrites, or tail truncation), `set-integrity-mode <none|static|chained>` (requiring valid chain verification and appending a signed transition block + ratchet update so deliberate operator downgrades are non-brittle), and `--break-glass-reset-integrity` (interactive TTY / offline recovery token reset with persistent startup audit warnings).
  - Graduate `--enterprise` from Pre-1.0 Provisional into the `1.x` SemVer contract.
- [ ] **T45 — Enterprise quota, block-crypto ledger, anti-downgrade, rollback & Prometheus tests (`tests/`):**
  - Cover quota enforcement, `static` vs. `chained` integrity modes, pre-parse raw-byte signature verification failures (TOCTOU prevention), anti-downgrade ratchet & external floor enforcement against `bridge.ini` tampering, signed `set-integrity-mode` transitions and break-glass resets, reverse-walk `audit-rewind` discrepancy detection, tail-truncation detection, `/metrics/prometheus`, and `llama-mcp-admin`.
- [ ] **D69 — Document enterprise control plane (`docs/enterprise.md`, `STABILITY.md`, `README.md`):**
  - Document quotas, `static` vs. `chained` anti-tamper policies, anti-downgrade floors & ratchet recovery, `audit-rewind` forensics, Prometheus metrics, and `1.x` stability guarantees.

---

---

---

## Deferred / Out of Scope
- **Native PDF and Office document parsing:** Delegated to dedicated document MCP servers; multimodal remains scoped to `mmproj` images (and audio in `v1.2.0`).
- **External skill registry publishing:** Keep `SKILL.md` bundled in-repo until `v1.2.0` tool signatures stabilise.

---

## ID Registry & Next Available Codes

| Prefix | Category | Shipped (`v1.0.x`–`v1.6.1`) | Active (`v1.7.0`–`v1.10.0`) | Next Free ID |
| :--- | :--- | :--- | :--- | :--- |
| **B** | Bugs | `B0`–`B26` *(B5 retracted)* | — | **`B27`** |
| **S** | Security | `S1`–`S11` | `S12`–`S13` | **`S14`** |
| **M** | Medium Edge Cases | `M1`–`M28` | — | **`M29`** |
| **N** | Nits & Audits | `N1`–`N20` *(N18 open)* | — | **`N21`** |
| **F** | Features | `F1`–`F38` | `F39`–`F46` | **`F47`** |
| **C** | Chores & CI | `C1`–`C25` *(C22 retracted)* | — | **`C26`** |
| **T** | Testing Gaps | `T0`–`T41` | `T42`–`T45` | **`T46`** |
| **D** | Documentation | `D1`–`D65` *(D43 open)* | `D66`–`D69` | **`D70`** |
| **E** | Enterprise | `E1`–`E12` | `E13`–`E16` | **`E17`** |

---

## Completed Archive (`v1.0.0` – `v1.6.1`)

<details>
<summary><strong>v1.6.0 – v1.6.1 DOD Consolidation, Layout Migration &amp; 3-Tier Test Suite (<code>T41</code>)</strong> — 3 completed</summary>

- [x] **v1.6.1 — Legacy `0.8.0` layout migration (`installer.py`):** Restored `migrate_models_layout()` in `--migrate-config` to upgrade flat `models/*.gguf` layouts into `models/canonical/` + per-preset symlinks.
- [x] **v1.6.1 (`T41`) — 3-tier test suite &amp; branch coverage (`tests/meta/`, `tests/unit/`, `tests/workflows/`, `pyproject.toml`):** Reorganised tests into `meta/`, `unit/`, and `workflows/`, added `pytest-cov`, and enforced 80% branch coverage.
- [x] **v1.6.0 — DOD consolidation &amp; `ask_batch` removal (`config.py`, `paths.py`, `http_resilience.py`, `hardware.py`, `presets.py`, `bridge.py`):** Removed `ask_batch`, added `IniSnapshot`/`PresetSpec`, `HardwareSnapshot`, `atomic_write_bytes`/`link_or_copy_file`, `build_auth_headers`/`post_json_with_error_classification`, and AST DAG/dedup tests.

</details>

<details>
<summary><strong>v1.5.0 – v1.5.3 Config-Driven Presets, Sandbox Containment &amp; Inspection (<code>S11</code>, <code>F38</code>, <code>T40</code>, <code>D65</code>)</strong> — 11 completed</summary>

- [x] **v1.5.3 — Server INI materialisation &amp; `--selftest --fix` (`supervisor.py`, `diagnostics.py`, `installer.py`):** Added `materialize_server_models_ini()` (`.cache/models.server.ini`), `--selftest` pre-flight/auto-repair, and inline `--doctor` diagnostics.
- [x] **v1.5.2 — Sandbox &amp; inspector hardening (`config.py`, `bridge.py`, `inspector.py`):** Prevented `load_config()` from defaulting `sandbox_root` to `workspace` and hardened `<tool_call>` XML parsing in `inspector.py`.
- [x] **v1.5.1 — Two-phase `.gitignore` &amp; `max_file_bytes` (`sandbox.py`, `discovery.py`, `config.py`):** Decoupled `sandbox_root` from `workspace`, added project-anchored `.gitignore` discovery, and added `[search] max_file_bytes`.
- [x] **v1.5.0 (Waves 1–6: `S11`, `F38`, `T40`, `D65`) — Config-driven presets, `search_files`, multi-prompt `ask_preset`, `inspector.py`, and docs:** Removed hardcoded per-preset tools, implemented `sandbox_root` + `.gitignore` containment (`S11`), added `search_files` and `ask_preset(prompt=[...])`, added bounded read-only `inspector.py` (`F38`), and updated all docs (`T40`, `D65`).

</details>

<details>
<summary><strong>v1.2.0 – v1.4.3 Canonical Storage, Multimodal I/O &amp; Hybrid RRF Search (<code>C25</code>, <code>S10</code>, <code>F32</code>–<code>F37</code>, <code>T37</code>–<code>T39</code>, <code>D62</code>–<code>D64</code>)</strong> — 18 completed</summary>

- [x] **v1.4.0 – v1.4.3 (`F35`–`F37`, `T39`, `D64`):** Added targeted `file_slices` range merging, `rg`/`grep`/Python keyword search with `adaptive_window`, hybrid BM25 + `/v1/embeddings` RRF search, unified 3-tier `/tokenize` budgeter, `embed`/`embed-lite` presets, and fast loopback fallback.
- [x] **v1.3.0 – v1.3.2 (`C25`, `S10`, `F32`–`F34`, `T37`, `D62`):** Added `audio_paths` inputs, workspace-bounded `output_path` + `/v1/audio/speech` TTS routing, ephemeral `.pdf`/`.svg` rendering (`[renderers]`), `schema_version = 2`, and `modalities_in`/`modalities_out` migration.
- [x] **v1.2.0 – v1.2.1 (`T38`, `D63`):** Added `models/canonical/` + per-preset symlink storage, `llama-mcp-models`, `llama-server.pid` `--stop`, chained symlink flattening, and `test_docs_parity.py`.

</details>

<details>
<summary><strong>v1.0.6 – v1.0.8 Hardening, Lifecycle &amp; 5-Static-Tool Surface (<code>C23</code>, <code>D60</code>, <code>F23</code>–<code>F27</code>, <code>B24</code>, <code>N20</code>, <code>T31</code>–<code>T34</code>)</strong> — 23 completed</summary>

- [x] **C23 — Configure `main` → `release` branching, rulesets, and automated MCP Registry publishing (`.github/workflows/`):**
  - Keep `main` as the default branch for active development, PRs, and CI (`push` / `pull_request` to `main`).
  - Create a protected `release` branch strictly for shipping versions (promoted from `main` plus minor non-code hotfixes), with GitHub rulesets locking `release` and `v*` against unauthorized pushes.
  - Update `.github/workflows/ci.yml` to trigger only on `main`.
  - Guard `.github/workflows/release.yml` (`v*` tags) with a `git merge-base --is-ancestor "${{ github.sha }}" origin/release` check, set `make_latest: true` on `softprops/action-gh-release@v2`, and chain a `publish-mcp-registry` job (`needs: publish-pypi`) using `mcp-publisher login github-oidc` + `server.json` version sync.
- [x] **D60 — Update `README.md` installation commands to PyPI (`README.md`):** Replace `uvx --from git+https://github.com/OakHell/llama-mcp-bridge ...` examples with PyPI commands (`uvx llama-mcp-bridge` / `uv tool install llama-mcp-bridge`), keeping git-based installation only as an optional dev/nightly footnote.
- [x] **F23 — Enrich MCP tool schemas, docstrings, and `ToolAnnotations` for TDQS `A` (`bridge.py`):**
  - Add explicit `Field(description=...)` metadata to every tool parameter across all MCP tools so `inputSchema` properties are 100% documented.
  - Sharpen tool docstrings to clearly disambiguate when an orchestrator should pick each tool.
  - Attach `ToolAnnotations` (`readOnlyHint`, `idempotentHint`, `openWorldHint`) to every tool.
  - Add typed return schemas (`outputSchema` + `structuredContent`) exposing telemetry (`model`, `residency_status`, `prompt_tokens`, `tokens_per_sec`, `context_remaining`).
- [x] **F24 — Replace static preset weights with GGUF + live residency heuristics (`presets.py`, `bridge.py`):** Derive preset routing scores dynamically from GGUF header metadata (parameter count, `bpw`, KV-cache bytes per token) and live `/models` residency state (`loaded` vs. `unloaded`), weighted by the active profile (`stingy` / `moderate` / `snappy`).
- [x] **F25 — Two-tier workspace file relevance ranking (`discovery.py`, `bridge.py`):**
  - **Tier 1 (Default):** Fast pure-Python lexical/BM25 + path/symbol match scorer (< 5 ms, zero VRAM overhead).
  - **Tier 2 (Optional):** Delegate top-K refinement to `llama-server` (`/v1/reranking` or `/v1/embeddings`) when an embedding/reranker preset is configured.
- [x] **F26 — Exact token preflight (`POST /tokenize`) & `overflow_strategy` (`discovery.py`, `bridge.py`):**
  - Count exact prompt + ranked-file tokens against the selected preset's context window (reserving space for system prompt + `max_tokens`).
  - Support `overflow_strategy: Literal["truncate", "chunk", "error"] = "truncate"`:
    - `truncate` *(default)*: Keep highest-ranked files up to the token ceiling.
    - `chunk`: Bin-pack ranked files along file/line boundaries and run map-reduce synthesis across chunks.
    - `error`: Fail fast and return a per-file token breakdown.
- [x] **F27 — Residency-aware `warmup` / `load` and `unload` lifecycle controls (`bridge.py`, `supervisor.py`):**
  - Enforce the resolved `models_max` concurrency cap (`stingy`: 1, `moderate`: 1–2, `snappy`: 2–3, or `bridge.ini` override) before calling `POST /models/load`.
  - Support optional `idle_timeout_seconds: int | None = None` to override a preset's resolved `sleep_idle_seconds` (`15s` / `120s` / `600s` or `bridge.ini` override) in-memory without mutating `bridge.ini` on disk.
  - Allow calling `warmup` on an already-warm model to extend or reset its idle lease without reloading; evict the oldest non-leased idle model first if `models_max` is reached.
  - Ensure `unload` immediately clears any active lease on that preset and calls `POST /models/unload`.
- [x] **B24 — False-positive `GGUF files: PASS` in `_run_doctor` when `models.ini` is missing or empty (`installer.py`):** When `models.ini` does not exist or defines zero referenced model/mmproj paths, `_run_doctor` vacuously reports `PASS ("All referenced files present")`. Emit `WARN ("Skipped — no models.ini presets to verify")` instead.
- [x] **N20 — Audit `json_schema` structured output support (`bridge.py`, `docs/tools.md`):** Verify whether grammar-constrained `response_format: { type: "json_schema" }` is already exposed and tested on the query tool; wire and document it if incomplete.
- [x] **T31 — Unit tests for MCP `ToolAnnotations` and `outputSchema` (`tests/test_tools.py`):** Verify `tools/list` emits complete parameter descriptions, `ToolAnnotations`, and `structuredContent` telemetry (`F23`).
- [x] **T32 — Unit tests for two-tier file ranking and `overflow_strategy` (`tests/test_discovery.py`):** Cover Tier 1 BM25/symbol ranking (`F25`), `/tokenize` preflight budgeting, and `truncate` / `chunk` / `error` overflow modes (`F26`).
- [x] **T33 — Unit tests for residency-aware `warmup` / `unload` leases (`tests/test_lifecycle.py`):** Cover `models_max` eviction order, per-call `idle_timeout_seconds` lease overrides, warm-model lease extension without reload, and `unload` lease cancellation (`F27`).
- [x] **T34 — Unit test for `_run_doctor` missing `models.ini` GGUF check (`tests/test_installer.py`):** Verify `_run_doctor` reports `WARN` (not `PASS`) for `GGUF files` when `models.ini` is missing or has zero presets (`B24`).
- [x] **v1.0.8 — 5-static-tools-only MCP surface (`bridge.py`):** Removed dynamic `ask_<preset>` MCP tool registration from `_register_configured_tools_unlocked()` so strictly `get_bridge_status`, `ask_preset`, `ask_batch`, `warmup_model`, and `unload_model` are exposed over MCP.
- [x] **v1.0.8 — `ConfigParser(interpolation=None)` everywhere (`config.py`, `bridge.py`, `presets.py`, `supervisor.py`, `installer.py`, `models_cli.py`, `diagnostics.py`):** Disabled `%` interpolation across all INI readers so `%LOCALAPPDATA%` and `%20`-encoded filenames never raise `InterpolationSyntaxError`.
- [x] **v1.0.8 — `LlamaSupervisor` health-first probing, fail-fast polling & lease eviction (`supervisor.py`):** Probed `/health` before auto-spawning, exited `_poll_until_healthy()` immediately when the subprocess exits, converted `ModelLeaseTracker` eviction from `if` to `while` outside `self._lock`, and added `loaded_models` to `get_status()`.
- [x] **v1.0.8 — `discovery.py` POSIX glob normalisation & `chunk_files_for_budget()` (`discovery.py`, `hygiene.py`):** Normalised Windows backslashes to POSIX `/` in `_matches_any_pattern()`, honoured `include_audit_notice` in `clean_mcp_output()`, and wired `chunk_files_for_budget()` map-reduce synthesis in `ask_preset()`.
- [x] **v1.0.8 — `hardware.py` PCI display filtering & Windows WMI GPU sorting (`hardware.py`):** Filtered `lspci -d 8086:` to PCI display classes (`0300`/`0302`/`0380` or `VGA|3D|Display`) and sorted Windows WMI GPUs by `qwMemorySize` descending while ignoring Microsoft Basic / VM adapters.
- [x] **v1.0.8 — `client_config.py` JSONC protection & Zed `context_servers` (`client_config.py`):** Refused to overwrite JSONC / invalid JSON configs during `--apply`, and used `"context_servers"` for Zed across both POSIX and Windows (`%APPDATA%\Zed\settings.json`).
- [x] **v1.0.8 — `paths.py` workspace validation & `OSError` handling (`paths.py`):** Enforced `^[A-Za-z0-9._-]+$` (rejecting `.`/`..`) in `register_named_workspace()` and `read_named_workspace()`, and wrapped pointer I/O with clean `OSError` handling.
- [x] **v1.0.8 — `signing.py` Cosign v2+ keyless verification (`signing.py`):** Used `DEFAULT_HTTP_CLIENT` with `User-Agent` and added Cosign v2+ `--certificate-identity-regexp` / `--certificate-oidc-issuer-regexp` flags.
- [x] **v1.0.8 — `gguf_header.py` tokenizer array skipping (`gguf_header.py`):** Skipped `tokenizer.*` arrays via `_skip_value()` without loading hundreds of thousands of strings into RAM, and handled array-valued `sliding_window` safely.
- [x] **v1.0.8 — `ps_main()` `argparse` CLI flags (`installer.py`):** Replaced raw `sys.argv` checks with `argparse` supporting `--version`, `--dir`, `--workspace-name`, `--log-level`, `--log-format`, and `--json`, falling back to `"No presets configured."`.
- [x] **C24 (`v1.0.9`) — PyPI Trusted Publishing OIDC attestations (`.github/workflows/release.yml`):** Switched PyPI publishing to `pypa/gh-action-pypi-publish@release/v1` with `permissions: id-token: write` and `environment: pypi` for automatic PEP 740 provenance attestations.
- [x] **B25 (`v1.0.9`) — Fix stale `ask_<preset>` prefix in `--doctor` output (`installer.py`):** Display configured preset names directly in `_run_doctor()` instead of prefixing with `ask_`.
- [x] **T35 (`v1.0.9`) — Unit test for `--doctor` preset name formatting (`tests/test_installer.py`):** Verify `_run_doctor()` lists raw preset names without the deprecated `ask_` prefix (`B25`).

</details>

<details>
<summary><strong>Security & Bugs (<code>S1</code>–<code>S9</code>, <code>B0</code>–<code>B23</code>)</strong> — 32 completed</summary>

### Security (`S1`–`S9`)
- [x] **S1 — Archive extraction path-traversal defense (`installer.py`):** `_extract_archive` uses `zipfile.extractall` and `tarfile.extractall`, which will write outside `dest_dir` if an archive contains `../` entries or absolute paths. Validate every archive member's resolved target path stays strictly inside `dest_dir` before extraction.
- [x] **S2 — Archive extraction size and entry-count bounds (`installer.py`):** Enforce configurable ceilings on total extracted bytes (e.g. `2 GiB`) and total file count (e.g. `5,000` entries) inside `_extract_archive` to prevent zip bombs or corrupted release archives from exhausting disk/inodes.
- [x] **S3 — Windows WMI `AdapterRAM` >4 GB overflow (`installer.py`):** `_probe_windows_wmi` reads `Win32_VideoController.AdapterRAM` (`uint32`), which overflows/wraps at 4 GB and misclassifies 8 GB–24 GB AMD/Intel GPUs as `6gb`. Query 64-bit `HardwareInformation.qwMemorySize` from the Windows display adapter registry (`HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\000*`) when `nvidia-smi` is absent, falling back to `AdapterRAM` only if unavailable.
- [x] **S4 — Make `--apply` opt-in in `SKILL.md` (`skills/llama-mcp-setup/SKILL.md`):** Step 3 currently instructs agents to run `--configure-client <harness> --apply` by default. Restate Step 3 so the agent prints the `mcpServers` JSON snippet (`llama-mcp-install --configure-client <harness>`) by default and only runs `--apply` when the user explicitly authorizes modifying their harness config.
- [x] **S5 — Require absolute binary path for `@reboot` crontab (`installer.py`):** `_install_reboot_crontab` currently falls back to bare `"llama-server"` if `cfg.llama_server_bin` is unset. Cron runs with a minimal `PATH`, so a bare binary name can resolve to the wrong binary or fail silently. Refuse to install the `@reboot` cron entry unless `server_bin` resolves to an existing absolute path.
- [x] **S6 — `include` patterns bypass `DEFAULT_IGNORES` (`discovery.py`):** Ensure explicit `include` patterns take precedence over `DEFAULT_IGNORES` as specified by `include > gitignore > ignore > defaults`.
- [x] **S7 — Symlink target `chmod` traversal in `resolve_tenant_workspace` (`enterprise/tenant.py`):** Reject symlinks or symlinked parent components in tenant workspace resolution before calling `chmod`.
- [x] **S8 — Unescaped `</file>` delimiters in `_build_prompt_with_files` (`discovery.py`):** File contents containing literal `</file>` break the `<file path="...">...</file>` prompt framing, and paths containing `<`/`>` are unescaped. Escape `<`/`>` in paths and escape or neutralize closing `</file>` tags inside file content.
- [x] **S9 — Raw `files_accessed` paths logged in `AuditLogger.record` (`enterprise/audit.py`):** `input_text` is hashed to prevent payload leakage, but `files_accessed` stores full filesystem paths verbatim. Hash file paths (or store basenames only) to prevent directory-structure leakage.

### Bugs (`B0`–`B23`)
- [x] **B0 — Pass `--host`, `--port`, `--models-preset`, `--models-dir`, and tier-resolved residency flags on auto-spawn (`supervisor.py`, `config.py` — shipped in `v1.0.1`):** `LlamaSupervisor._start_server()` now forwards `--host`, `--port`, `--models-preset`, `--models-dir`, and tier+residency `--models-max` / `--sleep-idle-seconds` (with `bridge.ini` overrides) to `llama-server`.
- [x] **B1 — Parenthesize `_select_llama_release_asset` operator precedence (`installer.py`):** Explicitly parenthesize `(profile.gpu_vendor == "nvidia" and "cuda" in name) or (profile.gpu_vendor in ("amd", "intel") and "vulkan" in name)` so future scoring additions cannot silently break precedence.
- [x] **B2 — Add AMD ROCm scoring branch (`installer.py`):** Add `rocm` / `hip` token scoring in `_select_llama_release_asset` for `profile.gpu_vendor == "amd"` alongside `vulkan` so AMD users get ROCm prebuilt assets when `llama.cpp` ships them.
- [x] **B3 — Include BSD in GPU detection (`installer.py`):** Update `detect_hardware` from `elif os_name in ("linux", "windows"):` to include `"freebsd"` (and BSD variants where `nvidia-smi` is available) instead of falling through unconditionally to the CPU tier.
- [x] **B4 — Replace `platform.release()` in `_detect_distro_family` (`installer.py`):** `platform.release()` returns the kernel version, not the OS distro. Replace with `platform.freedesktop_os_release()` (falling back to `/etc/os-release`).
- [x] **B6 — Scope `_uninstall_bridge` crontab removal (`installer.py`):** Filter crontab lines strictly by `# llama-mcp-bridge` marker rather than removing any line containing `"llama-server"`, avoiding deletion of unrelated user cron jobs.
- [x] **B7 — Handle moved `models_dir` in `models.ini` (`installer.py`):** When `--models-dir` is passed on an existing workspace (or via `--repair`), rewrite `[preset]` `model` and `mmproj` paths in `models.ini` to match the new `models_dir` so `--doctor` does not fail on stale paths.
- [x] **B8 — Fix macOS Xcode CLT check (`installer.py`):** Replace `shutil.which("xcode-select")` (which always succeeds at `/usr/bin/xcode-select`) in `_check_hardware_prerequisites` with `xcode-select -p` checking exit status `0`.
- [x] **B9 — Safe fallback when `models.ini` is missing (`bridge.py`):** In `_register_configured_tools`, when `models.ini` does not exist, log a warning and register only `get_bridge_status` and `ask_preset` instead of registering all 9 unconfigured built-in tools.
- [x] **B10 — Guard FastMCP internal tool-clearing (`bridge.py`):** Guard `getattr(srv, "local_provider", None)._components` clearing in `_register_configured_tools` with an explicit check and comment so FastMCP internal API changes fail loudly rather than silently duplicating tools.
- [x] **B11 — Explicit image-drop notice on vision OOM fallback (`bridge.py`):** When an image request falls back to text-only `digest` on OOM, update the notice string to explicitly state `"(text-only; images dropped)"`.
- [x] **B12 — Clear error when `cmake` and `uvx` are both missing (`installer.py`):** Raise `RuntimeError("cmake not found; install cmake or uvx, or use --mode prebuilt")` before `subprocess.run` instead of letting `["cmake"]` fail with an opaque `FileNotFoundError`.
- [x] **B13 — 24 GB+ `--presets coder` / `--presets coder-long` download vs. `models.ini` mismatch (`presets.py`):** Align selective preset filtering with `24gb+` model family overrides.
- [x] **B14 — Disk preflight uses stale registry `size_gb` (`model_download.py`):** Prefer HEAD `Content-Length` `size_bytes` returned by `probe_model_metadata`, falling back to `size_gb` only when HEAD size is unavailable.
- [x] **B15 — HTTP 416 treated unconditionally as download complete (`model_download.py`):** Verify `offset == total` from `Content-Range` before finalizing `.part` files on HTTP `416`.
- [x] **B16 — No per-chunk retry/resume inside GGUF download loop (`model_download.py`):** Retry transient socket read failures from the current `.part` byte offset with backoff.
- [x] **B17 — Unhandled HTTP/JSON exceptions in `resolve_hf_gguf_repo` (`presets.py`):** Catch `URLError`, `HTTPError`, `JSONDecodeError`, and `TimeoutError` cleanly like sibling helpers.
- [x] **B18 — `ensure_running()` holds `self._lock` across 30s health polling (`supervisor.py`):** Release `self._lock` after spawning the subprocess and poll `_poll_until_healthy()` outside the lock.
- [x] **B19 — Broad `"metal"` substring in `_OOM_SIGNATURES` (`supervisor.py`):** Narrow to explicit allocation failures (e.g., `"metal: out of memory"`).
- [x] **B20 — Unsynchronized `_MODELS_INI_STATE` and per-call disk reads (`bridge.py`):** Guard snapshot-compare-swap in `check_and_reload_models_ini` with `_TOOL_REG_LOCK` and cache by `(st_mtime_ns, st_size)`.
- [x] **B21 — `check_readiness` does not catch `health_check` exceptions (`enterprise/probes.py`):** Wrap `health_check()` in `try/except` so supervisor or config errors return `(503, {"status": "error", "reason": ...})`.
- [x] **B22 — Windows `msvcrt.locking` on zero-byte lock files (`enterprise/tenant.py`):** Ensure at least 1 byte exists before locking and document/handle retry semantics.
- [x] **B23 — Fresh `bridge.ini` generation omits `llama_server_bin` and commented defaults (`installer.py`):** Always write `llama_server_bin` when a binary is resolved (including `system-bin` and `--tui`), stamp `schema_version = 1`, and include commented defaults aligned with `bridge.example.ini`.

</details>

<details>
<summary><strong>Medium Edge Cases & Nits (<code>M1</code>–<code>M28</code>, <code>N1</code>–<code>N19</code>)</strong> — 46 completed</summary>

### Medium Edge Cases (`M1`–`M28`)
- [x] **M1 — Expand `_cleanup_harness_mcp_configs` to all 7 harnesses (`installer.py`):** Mirror `_resolve_harness_config_paths` so `cline`, `windsurf`, and `zed` are cleaned up on `--uninstall` alongside `antigravity`, `claude-code`, and `cursor`.
- [x] **M2 — Delete empty `mcpServers` object on cleanup (`installer.py`):** Remove the parent `"mcpServers"` key from harness JSON configs when removing `"local-ai"` leaves `"mcpServers": {}` empty.
- [x] **M3 — Consolidate duplicate image data-URI encoders (`bridge.py`):** Merge `_encode_image_data_uri` and `_encode_image_to_data_uri` into a single helper.
- [x] **M4 — Inherit tier defaults in `merge_custom_preset_ini` (`presets.py`):** Populate `ctx-size` and `n-gpu-layers` from the detected hardware tier defaults when adding custom presets instead of hardcoding `8192` / omitting `n-gpu-layers`.
- [x] **M5 — Tier-aware quant heuristic in `resolve_hf_gguf_repo` (`presets.py`):** Select default GGUF quantisation preference using the detected hardware tier rather than always picking `Q4_K_M`.
- [x] **M6 — Document basename stripping in `remove_models_from_ini` (`presets.py`):** Add a docstring/comment clarifying that `.name` restricts file deletion strictly to `models_dir` basenames.
- [x] **M7 — Validate archive symlink targets in `_extract_archive` (`installer.py`):** Reject or bound symlinks inside downloaded archives whose resolved targets point outside `dest_dir` before `_flatten_extracted_dir` moves them.
- [x] **M8 — Detect VS Code Insiders and VSCodium for `cline` (`installer.py`):** Extend `_resolve_harness_config_paths("cline")` to detect `Code - Insiders` and `VSCodium` globalStorage directories in addition to `Code`.
- [x] **M9 — Document/harden `_resolve_bundled_skill_path` fallback (`installer.py`):** Prefer `importlib.resources` and document the `parents[2]` repo-root fallback assumption (or log a debug notice when used).
- [x] **M10 — Validate `llama-server --version` in `_run_doctor` (`installer.py`):** Run `subprocess.run([srv_bin, "--version"], timeout=5)` in `_run_doctor` to verify the binary actually executes rather than only checking file permissions.
- [x] **M11 — Cross-check `models.ini` presets against registered MCP tools in `_run_doctor` (`installer.py`):** Verify every `[preset]` in `models.ini` has a corresponding registered `ask_<preset>` tool.
- [x] **M12 — Check free disk space in `_run_doctor` (`installer.py`):** Check available disk space in `models_dir` before recommending `--download-models`.
- [x] **M13 — Standardize HTTP timeout between `probe_model_metadata` and `verify_model_url` (`presets.py`):** Align `timeout=5` and `timeout=10` to a single consistent constant.
- [x] **M14 — Expose `--max-workers` on `verify_tier_models` (`installer.py`):** Make the `ThreadPoolExecutor(max_workers=8)` worker count configurable via `--max-workers` to avoid Hugging Face rate limits.
- [x] **M15 — URL-encode filenames in Hugging Face URLs (`presets.py`):** Use `urllib.parse.quote` on filenames when constructing `https://huggingface.co/{repo}/resolve/main/{filename}` URLs.
- [x] **M16 — Cache `detect_hardware()` in error classification (`bridge.py`):** Cache the `SystemProfile` instead of spawning hardware probe subprocesses on every inference error.
- [x] **M17 — Mtime-cache `load_config()` (`bridge.py`):** Cache parsed `bridge.ini` / `models.ini` keyed by file `st_mtime` instead of re-reading from disk on every tool call.
- [x] **M18 — Restore `LLAMA_MCP_HOME` env state after TUI wizard (`installer.py`):** Avoid mutating `os.environ["LLAMA_MCP_HOME"]` permanently in-process after `_run_tui_wizard` exits.
- [x] **M19 — Preserve key case in `_persist_server_bin` (`installer.py`):** Use `ConfigParser(default_section=None, interpolation=None)` with `optionxform = str` so mixed-case keys in `bridge.ini` round-trip intact.
- [x] **M20 — Print change summary in `_run_tui_wizard` (`installer.py`):** Log what changed vs. what was preserved when re-running the TUI wizard on an existing workspace.
- [x] **M21 — Paths containing glob metacharacters (`[`, `?`, `*`) fail literal lookup (`discovery.py`):** Check literal existence before calling `glob_mod.has_magic()` in `_expand_target_files`.
- [x] **M22 — Byte-read vs. character-count budget mismatch in `_build_prompt_with_files` (`discovery.py`):** Align read/slice budgeting in Unicode characters so multibyte UTF-8 text cannot exceed `max_total_chars`.
- [x] **M23 — `models.ini` mutations strip comments and blank lines (`presets.py`):** Document or preserve comments across `ConfigParser` mutations (`docs/config.md`).
- [x] **M24 — `merge_custom_preset_ini` allows reserved section name `"DEFAULT"` (`presets.py`):** Reject `"DEFAULT"` (case-insensitive) alongside `""` and `"*"`.
- [x] **M25 — `prune_unreferenced_models` ignores `.part`, `.gguf.tmp`, and uppercase `.GGUF` (`presets.py`):** Extend cleanup matching so crashed downloads and case-insensitive filenames are pruned cleanly.
- [x] **M26 — Non-atomic cache write in `verify_tier_models` (`presets.py`):** Write JSON cache updates to a sibling `.tmp` file and atomically replace via `Path.replace()`.
- [x] **M27 — `llama-mcp-install` omits `schema_version = 1` on fresh `bridge.ini` generation (`installer.py`, `bridge.example.ini`).**
- [x] **M28 — `_stderr_tail` never populated in `LlamaSupervisor` (`supervisor.py`):** Align `README.md` / `docs/failure-classification.md` wording to `"server-log tail"` or capture `stderr` via pipe + tee to log.

### Nits (`N1`–`N19`, excluding open `N18`)
- [x] **N1:** Remove redundant `os.X_OK` check alongside `sys.platform == "win32"` in `_run_doctor` (`installer.py`).
- [x] **N2:** Remove unused `server_url` field from `BridgeConfig` (`bridge.py`) or wire it up.
- [x] **N3:** Remove unused `distro_family` field from `SystemProfile` (`installer.py`) or wire it up.
- [x] **N4:** Derive `int_fields` and `bool_fields` in `load_config` (`bridge.py`) from `BridgeConfig` dataclass field annotations instead of hardcoding field names.
- [x] **N5:** Clean up redundant local `base64` / `mimetypes` imports in `bridge.py` when consolidating image helpers (`M3`).
- [x] **N6:** Add a note to the Windows PowerShell preflight in `skills/llama-mcp-setup/SKILL.md` for environments where `uv tool update-shell` has not yet been run.
- [x] **N7:** Add `--json` machine-parseable output flag to `llama-mcp-install --doctor`.
- [x] **N8:** Add `--json` machine-parseable output flag to `llama-mcp-ps` / `llama-mcp-install --ps`.
- [x] **N9:** Surface the active workspace path and whether `LLAMA_MCP_HOME` is active in `--ps` and `--doctor` output.
- [x] **N10:** Add `[project.urls]` (`Homepage`, `Repository`, `Issues`) to `pyproject.toml`.
- [x] **N11:** Add PyPI `classifiers` to `pyproject.toml`.
- [x] **N12:** Remove dead `_MODEL_LOCK` and unused `import threading` in `bridge.py`.
- [x] **N13:** Rename corrupted `.part` files to `.part.corrupt` (or keep behind a flag) on SHA-256 mismatch in `_download_spec_list` (`model_download.py`) for post-mortem diagnosis.
- [x] **N14:** Export `audit`, `probes`, and `tenant` submodules in `src/llama_mcp_bridge/enterprise/__init__.py` so `llama_mcp_bridge.enterprise.audit` and `from llama_mcp_bridge.enterprise import *` match `__all__`.
- [x] **N15:** Source Hugging Face `User-Agent` version dynamically from `importlib.metadata.version("llama-mcp-bridge")` instead of hardcoded `llama-mcp-bridge/0.1.0`.
- [x] **N16:** Clarify or remove the empty `enterprise = []` optional extra in `pyproject.toml` and document that `--enterprise` is a runtime flag (`README.md`, `docs/enterprise.md`).
- [x] **N17:** Verify `.gitignore` excludes `__pycache__/` and confirm `git ls-files | grep __pycache__` is empty.
- [x] **N19:** Add a `--doctor --verify-models` size-drift warning when HEAD `X-Linked-Size` diverges by >20% from registry `size_gb` (`presets.py`).

</details>

<details>
<summary><strong>Features & Enterprise (<code>F1</code>–<code>F22</code>, <code>E1</code>–<code>E12</code>)</strong> — 34 completed</summary>

### Features (`F1`–`F22`)
- [x] **F1 — Optional streaming support:** Add opt-in streaming in `query_llama` and MCP tool handlers (`"stream": True`).
- [x] **F2 — Hot-reload `models.ini` via `notifications/tools/list_changed`:** Emit MCP tool-list change notifications when `models.ini` updates without requiring a client restart.
- [x] **F3 — `--verify-all` CLI flag:** Combine `--verify-models` and `--doctor` into a single deployment check.
- [x] **F4 — 1-hour TTL cache for Hugging Face URL verification:** Cache `verify_tier_models` results locally for 1 hour to reduce repeated HF API calls.
- [x] **F5 — `--import-ollama` manifest parser & blob symlinker (`ollama_import.py`):** Walk `~/.ollama/models/manifests/**`, parse JSON layers (`application/vnd.ollama.image.model` and `.projector`), **symlink** (never copy) matching `blobs/sha256-<hash>` files into `<workspace>/models/<model>-<tag>.gguf`, run `parse_gguf_header` on each symlinked blob to auto-tune `models.ini`, reject split multi-blob models clearly, and catch `Invalid GGUF magic` on safetensors-backed Ollama models with a warning.
- [x] **F6 — `ask_batch` parallel prompt tool:** Batch N prompts against the same preset when `parallel > 1`.
- [x] **F7 — MCP `notifications/progress` for long inference:** Emit progress notifications during calls exceeding 30 seconds.
- [x] **F8 — `--export-config` and `--diff-config`:** Print effective merged `[*]` + `[preset]` config and diff current `models.ini` against freshly generated tier defaults.
- [x] **F9 — `--doctor --verify-sha`:** Re-verify downloaded GGUF files on disk against Hugging Face `X-Linked-ETag` SHA-256 headers.
- [x] **F10 — `llama-mcp-models --prune`:** Remove unreferenced `.gguf` and `mmproj` files in `models_dir` not claimed by any `[preset]` in `models.ini`.
- [x] **F11 — `--profile` benchmarking mode:** Run a standard prompt suite across configured presets and report tokens/sec, latency, and VRAM usage.
- [x] **F12 — Optional `--api-key` auth for `llama-server`:** Wire `llama-server --api-key` through `bridge.ini` and `Authorization: Bearer` headers.
- [x] **F13 — Prometheus `/metrics` sidecar endpoint:** Expose request counts, latency histograms, model load events, and OOM counts.
- [x] **F14 — Per-preset access control (`allowed_presets`):** Allow restricting callable presets per `bridge.ini` profile.
- [x] **F15 — Named multi-workspace support (`--register-name`):** Support multiple named workspace pointers alongside the default global workspace.
- [x] **F16 — `--selftest` end-to-end inference probe:** Run a live `ask_preset(preset="digest", prompt="ping")` smoke test against `llama-server` and verify a non-empty reply.
- [x] **F17 — `--warmup` preset preloading:** Optionally preload configured presets on bridge/service startup.
- [x] **F18 — `llama-mcp-config check <path>` CLI:** Validate `bridge.ini` and `models.ini` syntax/paths standalone.
- [x] **F19 — `--model-info <preset>` CLI flag:** Display effective merged `llama-server` flags (`[*]` + `[preset]`) for a single preset.
- [x] **F20 — GPG / sigstore signature verification for downloaded `llama-server` binaries.**
- [x] **F21 — `--check-update` via Git tags:** Query `git ls-remote --tags https://github.com/OakHell/llama-mcp-bridge`, parse SemVer tags, and compare against installed `pyproject.toml` version.
- [x] **F22 — Optional per-call `timeout_s` override** on MCP tool invocations.

### Enterprise Positioning (`E1`–`E12`)
- [x] **E1:** Structured JSON logging mode (`--log-format json`).
- [x] **E2:** Prometheus `/metrics` sidecar endpoint (`--metrics`).
- [x] **E3:** Rotating JSONL audit log of tool invocations.
- [x] **E4:** Config schema versioning and `--migrate-config`.
- [x] **E5:** CycloneDX SBOM generation (`uv export`) per release tag.
- [x] **E6:** Sigstore / cosign release artifact signing.
- [x] **E7:** Readiness vs. liveness healthcheck probes (`systemd` `WatchdogSec` / Kubernetes).
- [x] **E8:** Formal SemVer CLI/tool stability policy.
- [x] **E9:** Exponential backoff and circuit breaker for transient GitHub/Hugging Face `5xx` errors.
- [x] **E10:** Explicit resource-exhaustion handling (`EMFILE`, disk-full `ENOSPC`, thread limits).
- [x] **E11:** Multi-user / multi-tenant shared workspace isolation.
- [x] **E12:** Fault-injection chaos suite (network partition, disk full, port conflict, mid-download kill).

</details>

<details>
<summary><strong>Chores, Testing & Docs (<code>C1</code>–<code>C21</code>, <code>T0</code>–<code>T30</code>, <code>D1</code>–<code>D59</code>)</strong> — 110 completed</summary>

### Chores (`C1`–`C21`)
- [x] **C1:** Consolidate `_encode_image_data_uri` and `_encode_image_to_data_uri` (`bridge.py`).
- [x] **C2:** Add `src/llama_mcp_bridge/py.typed` PEP 561 marker.
- [x] **C3:** Add `mypy` (or `pyright`) static type-checking job to `.github/workflows/`.
- [x] **C4:** Add `--version` flag to `llama-mcp-install`, `llama-mcp-models`, and `llama-mcp-bridge`.
- [x] **C5:** Add `--log-level` CLI flag and structured Python `logging` setup.
- [x] **C6:** Make `llama-server.log` path configurable in `bridge.ini` (`server_log`).
- [x] **C7:** Add `--dry-run` support to `--verify-models`.
- [x] **C8:** Standardize on `Path.home()` instead of mixing `os.path.expanduser` across modules.
- [x] **C9:** Protect `_register_configured_tools` with a re-entrant lock for thread safety.
- [x] **C10:** Define explicit `__all__` exports in every module under `src/llama_mcp_bridge/`.
- [x] **C11:** Separate shipped history (`SHIPPED.md`) from forward-looking `ROADMAP.md` without bloating `README.md`.
- [x] **C12:** Add `.pre-commit-config.yaml` configured for `ruff` and `mypy`.
- [x] **C13:** Add `Taskfile.yml` or `Makefile` for common `test`, `lint`, `typecheck`, and `doctor` tasks.
- [x] **C14:** Add `[project.urls]` and `classifiers` to `pyproject.toml`.
- [x] **C15:** Add `mypy` and `types-requests` to `[dependency-groups] dev` in `pyproject.toml`.
- [x] **C16:** Split `installer.py` (~1,500 lines) into focused submodules (`service_install.py`, `model_download.py`, `client_config.py`, `skill_install.py`).
- [x] **C17:** Split file discovery (`_expand_target_files`, gitignore walking) out of `bridge.py` into `discovery.py`.
- [x] **C18:** Consolidate `_PRESET_NAMES` in `installer.py` with `_VALID_PRESETS` in `presets.py`.
- [x] **C19:** Derive `_VALID_PRESETS` directly from `base_config` keys in `generate_models_ini` (`presets.py`).
- [x] **C20:** Add `ARCHITECTURE.md` (or module call-graph diagram in `README.md`).
- [x] **C21:** Add `docs/` deep-dive guides (reasoning-budget stack, GGUF header auto-tuning, stderr failure classifier).

### Testing Gaps (`T0`–`T30`)
- [x] **T0:** Unit tests in `tests/test_supervisor_spawn_args.py` verifying `--host`, `--port`, `--models-preset`, `--models-dir`, and tier+residency `--models-max` / `--sleep-idle-seconds` (`v1.0.1`).
- [x] **T1:** Unit test `_select_llama_release_asset` with AMD ROCm release assets.
- [x] **T2:** Unit test `detect_hardware` on BSD (`sys.platform = "freebsd14"`).
- [x] **T3:** Unit test `_probe_windows_wmi` with >4 GB VRAM (64-bit registry path vs. 32-bit `AdapterRAM` overflow).
- [x] **T4:** Unit test `_extract_archive` path-traversal rejection (Zip Slip and Tar `../` traversal).
- [x] **T5:** Unit test `_extract_archive` zip-bomb / max-bytes and max-entry-count enforcement.
- [x] **T6:** Unit test `_extract_archive` symlink target escape rejection.
- [x] **T7:** Unit test `remove_models_from_ini` with traversal-like preset model paths (`model = /etc/passwd`).
- [x] **T8:** Concurrency test for simultaneous `_register_configured_tools` calls.
- [x] **T9:** Unit test `_configure_client --apply` when target JSON file contains a top-level list instead of a dict.
- [x] **T10:** Unit test `probe_model_metadata` timeout handling.
- [x] **T11:** Unit test `_find_llama_server` when configured `llama_server_bin` path does not exist.
- [x] **T12:** Unit test relative `workspace` path resolution in `bridge.ini` (`workspace = ./local`).
- [x] **T13:** Unit test `_discover_ancestor_gitignores` with directory symlink loops.
- [x] **T14:** Unit test `_walk_dir_pruned` with directory symlink loops.
- [x] **T15:** Unit test `query_llama` when `models.ini` is deleted at runtime.
- [x] **T16:** Unit test `_persist_server_bin` round-trip preservation of existing `bridge.ini` sections and key case.
- [x] **T17:** Property-based tests for `_expand_target_files` precedence (`include > gitignore > ignore > defaults`).
- [x] **T18:** Property-based tests for `_build_prompt_with_files` character budget and smallest-first sorting.
- [x] **T19:** Expand fuzz/chaos tests for `clean_mcp_output` with nested code blocks, LaTeX, and malformed reasoning tags.
- [x] **T20:** Unit test `_run_doctor` with `auto_spawn = false` and server offline (expects `WARN`, not `FAIL` or `Standby`).
- [x] **T21:** Unit test `_uninstall_bridge` across `launchd`, Windows `schtasks`, `systemd`, and `crontab`.
- [x] **T22:** Integration test running `--configure-client --apply` followed by MCP `initialize` and `tools/list`.
- [x] **T23:** Optional end-to-end test against a real `llama-server` binary.
- [x] **T24:** Add real FreeBSD VM CI job (`vmactions/freebsd-vm` on `ubuntu-latest` with `cache-after-prepare: true`) running full `pytest` suite and `llama-mcp-install` dry-runs.
- [x] **T25:** Optional end-to-end `--selftest` on FreeBSD VM against pkg-installed `llama.cpp` (`system-bin` mode).
- [x] **T26:** Add `tests/test_presets.py` with tier × preset invariant.
- [x] **T27:** Expand `tests/test_discovery.py` (`discovery.py`).
- [x] **T28:** Add `tests/test_model_download.py` & `tests/test_enterprise.py` covering `B14`, `B15`, `B16`, `S7`, `B22`, and `B21`.
- [x] **T29:** Audit `service_install.py` coverage & refactor test suite structure (`conftest.py`, subsystem splits).
- [x] **T30:** Verify `Makefile` parity with CI and add `make verify-all` (`--doctor` + `--selftest`).

### Documentation Gaps (`D1`–`D59`, excluding open `D43`)
- [x] **D1:** Add a 3–4 sentence **Design Stance** paragraph in `README.md` right after the intro.
- [x] **D2:** Add an explicit **Tradeoffs & Non-Goals** section in `README.md`.
- [x] **D3:** State in `README.md` that `models.ini` is `llama-server`'s native router-mode preset file.
- [x] **D4:** Distinguish `models.ini` (`llama.cpp`'s preset contract) from `bridge.ini` (the bridge's orchestration contract) in `README.md`.
- [x] **D5:** Document the **Reasoning Management** stack in `README.md` (`reasoning-format = deepseek`, per-role `reasoning-budget` table, deterministic stripping in `hygiene.py`).
- [x] **D6:** Document in `README.md` that `gguf_header.py` parses six attention layouts.
- [x] **D7:** State in `README.md` that specialist tools are **agency-free**.
- [x] **D8:** State in `README.md` that OOM vs. timeout classification is **server-side** from captured `llama-server` output.
- [x] **D9:** Describe `fallback_on_oom` in `README.md` as a structured degradation loop.
- [x] **D10:** Document the **Config-as-Contract / Tinkerability** guarantees in `README.md`.
- [x] **D11:** Document the 3-OS GitHub Actions CI matrix (`ubuntu-latest`, `macos-latest`, `windows-latest`) in `README.md` Development.
- [x] **D12:** State the Python `>=3.11` requirement in `README.md`.
- [x] **D13:** Document `--verify-models` self-healing Hugging Face search suggestions on 404 in `README.md`.
- [x] **D14:** Mention Hugging Face `X-Linked-ETag` SHA-256 checksum verification in `README.md` Model Management.
- [x] **D15:** Document in `README.md` that `ask_preset` and custom `ask_<name>` tools also support `json_schema` grammar constraints.
- [x] **D16:** Add a **Model Family** column to the Specialist Tools table in `README.md`.
- [x] **D17:** Clarify in `README.md` that client reload is only for `tools/list` discoverability, while `ask_preset` can call newly added presets immediately.
- [x] **D18:** Expand custom model auto-tuning description in `README.md`.
- [x] **D19:** Surface `LLAMA_MCP_HOME` as a first-class environment variable option in `README.md` Configuration.
- [x] **D20:** Add a **Contributing** section in `README.md` linking to `CONTRIBUTING.md`.
- [x] **D21:** Add a concise **Troubleshooting / FAQ** section in `README.md`.
- [x] **D22:** Warn in `SKILL.md` that `--apply` modifies the user's harness config and requires explicit user authorization (`S4`).
- [x] **D23:** Mention `--verify-models` in `SKILL.md` black-box troubleshooting.
- [x] **D24:** Clarify in `SKILL.md` that client restart refreshes `tools/list` discoverability while `ask_preset` works immediately.
- [x] **D25:** Create `SHIPPED.md` for shipped history (and `CHANGELOG.md` when breaking SemVer changes occur).
- [x] **D26:** Create `SECURITY.md` with vulnerability reporting scope and process.
- [x] **D27:** Create `CONTRIBUTING.md` (dev environment, `ruff`, `pytest`, PR guidelines).
- [x] **D28:** Create `CODE_OF_CONDUCT.md`.
- [x] **D29:** Create `.github/ISSUE_TEMPLATE/` (bug report, feature request) and `.github/PULL_REQUEST_TEMPLATE.md`.
- [x] **D30:** Create `ARCHITECTURE.md` with module call graph and data-flow diagram.
- [x] **D31:** Rewrite README opening pitch (`README.md`, D-01).
- [x] **D32:** Add first-person origin story section (`README.md`, D-02).
- [x] **D33:** Hoist Quick Start install commands to the first screen (`README.md`, D-03).
- [x] **D34:** Add condensed "Who this is for / not for" section (`README.md`, D-04).
- [x] **D35:** Document the pinned release-wheel / offline install path (`README.md`, `docs/install-wheel.md`, D-05).
- [x] **D36:** Extract 25-row CLI flag table to `docs/cli.md` (`README.md`, `docs/cli.md`, D-06).
- [x] **D37:** Extract full MCP tool tables & reasoning stack to `docs/tools.md` (`README.md`, `docs/tools.md`, D-07).
- [x] **D38:** Extract 15-bullet "Advanced Runtime & Multi-Workspace" section to `docs/advanced.md` (`README.md`, `docs/advanced.md`, D-08).
- [x] **D39:** Restructure Installation into four parallel paths (`README.md`, `docs/install.md`, `docs/install-agent.md`, D-09).
- [x] **D40:** Deduplicate Enterprise warning (`README.md`, `docs/enterprise.md`, D-10).
- [x] **D41:** Add top-of-README status badges (`README.md`, D-11).
- [x] **D42:** Hoist Troubleshooting FAQ and link from Quick Start (`README.md`, `docs/troubleshooting.md`, D-12).
- [x] **D44:** Footnote `24gb+` model family swap in Hardware Tiers table (`README.md`, D-14).
- [x] **D45:** Verify & document `24gb+` `coder-long` 131K VRAM headroom (`README.md`, `presets.py`, D-15, N-18).
- [x] **D46:** Hoist `uvx` zero-install dry-run into Quick Start (`README.md`, D-16).
- [x] **D47:** Promote "Agency-Free Specialist Boundary" to top-level Security Model section (`README.md`, D-17, D-18).
- [x] **D48:** Align version & stability metadata across `README.md`, `STABILITY.md`, and `pyproject.toml` (`README.md`, `pyproject.toml`, D-19, D-20).
- [x] **D49:** Expand `ARCHITECTURE.md` and `docs/` deep dives or soften links (`ARCHITECTURE.md`, `docs/*.md`, D-21, D-22).
- [x] **D50:** Populate or retire `ROADMAP.md` and link `TRACKER.md` + `SHIPPED.md` from `README.md` (`README.md`, `ROADMAP.md`, D-23, D-24).
- [x] **D51:** Document CPU fallback tier (`6gb`) and RAM recommendation (`README.md`, D-25).
- [x] **D52:** Extract Configuration reference (`LLAMA_MCP_HOME`, `bridge.ini`, `models.ini`) to `docs/config.md` (`README.md`, `docs/config.md`).
- [x] **D53:** Extract Model Management reference (6 subsections) to `docs/models.md` (`README.md`, `docs/models.md`).
- [x] **D54:** Extract Service Installation reference (4 bullets) to `docs/services.md` (`README.md`, `docs/services.md`).
- [x] **D55:** Tighten prose style and reduce em-dash/abstraction density (`README.md`, D-26, D-27).
- [x] **D56:** Clarify TUI wizard auto-launch behaviour in Quick Start (`README.md`, D-28).
- [x] **D57:** Extract BSD installation notes to `docs/install-bsd.md` (`README.md`, `docs/install-bsd.md`, D-29).
- [x] **D58:** Replace GitHub-only `[!WARNING]` admonition with portable Markdown blockquote (`README.md`, D-30).
- [x] **D59:** Surface `CONTRIBUTING.md` link and `Python >= 3.11` requirement near top of `README.md` (`README.md`, D-31, D-32).

</details>

<details>
<summary><strong>Retracted / Not-a-Bug Ledger</strong> — 6 items</summary>

- **B5 (Retracted):** `_MODEL_LOCK` in `bridge.py` is never acquired in `query_llama` (dead variable tracked as `N12`); `parallel = N` is not serialized by the bridge.
- **C22 (Retracted):** Project runs under `uv`, which already enforces `requires-python = ">=3.11"`.
- **Windows `os.access(..., os.X_OK)` (Not a bug):** Works on Windows; redundant check tracked as `N1`.
- **`remove_models_from_ini` path traversal (Not a bug):** `.name` strips directories; documentation tracked as `M6`.
- **`_install_reboot_crontab` line filter (Not a bug):** Properly scoped to `# llama-mcp-bridge` (uninstall bug is tracked separately as `B6`).
- **T-001 Orphaned 9B at `24gb+` (Corrected):** Full `--download-models` at `24gb+` still uses the 9B model for `[vision-deep]`; only selective `--presets coder` / `--presets coder-long` breaks (tracked as `B13`).

</details>