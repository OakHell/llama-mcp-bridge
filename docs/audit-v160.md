# `v1.6.0` Architectural Audit (`AUDIT_V160.md`)

Read-only architectural audit of `src/llama_mcp_bridge/` on `main` (389 passing tests), distilled via `digest`, `analyst`, `reasoner`, `generalist`, and `coder-fast` under `residency = stingy`.

---

## 1. Complete Module & Coupling Inventory (Modules > 300 Lines)

| Module | Lines | Primary Responsibilities | Late/Inline Imports & Coupling |
| --- | ---: | --- | --- |
| `src/llama_mcp_bridge/bridge.py` | 2,041 | MCP server (`main`), 5 static MCP tools + deprecated `ask_batch`, inference orchestration (`query_llama`), hot-reload (`check_and_reload_models_ini`), TTS/streaming, OOM fallback | Circularity with `supervisor.py` (`bridge.py:47` ↔ `supervisor.py:88-98`); late inline imports in `bridge.py:1000-1035` (sandbox) and `bridge.py:1076-1155` (`inspect_mode`); module-level singletons (`_LEASE_TRACKER`, `_MODELS_INI_STATE`, `_CACHED_HARDWARE`) |
| `src/llama_mcp_bridge/discovery.py` | 1,556 | Hybrid BM25 + `/v1/embeddings` RRF search, `/tokenize` budgeting, `adaptive_window` expansion, `search_files` | Duplicates `/v1/chat/completions` HTTP calls and `classify_inference_error` invocations |
| `src/llama_mcp_bridge/presets.py` | 1,512 | `models.ini` generation, merging, schema migration (`migrate_models_ini`), layout migration (`migrate_models_layout`), `resolve_preset_metadata()` | Mixes pure metadata/INI transforms with direct disk I/O; `resolve_preset_metadata()` parses `models.ini` from disk per call |
| `src/llama_mcp_bridge/installer.py` | 1,144 | `llama-mcp-install` CLI, wizard, `--doctor`, `--verify-models`, `--selftest`, `--migrate-config`, `--regenerate-config` | Duplicates `ConfigParser` reads and schema-version checks |
| `src/llama_mcp_bridge/supervisor.py` | 791 | `LlamaSupervisor` lifecycle, health polling, `llama-server.log`, `materialize_server_models_ini()` | Dead/unused exports in `__all__` (`supervisor.py:22-37`); duplicates `ConfigParser` reads and `_auth_headers()` |
| `src/llama_mcp_bridge/service_install.py` | 711 | Cross-platform service installation (systemd, launchd, schtasks, cron) & archive extraction (`_extract_archive`) | Reads `bridge.ini` / `models.server.ini` |
| `src/llama_mcp_bridge/models_cli.py` | 680 | `llama-mcp-models` CLI (`add`, `import`, `list`, `prune`, `migrate-layout`, `--import-ollama`) | Duplicates `ConfigParser` reads/writes and `_configured_presets` / `_handle_custom_add` |
| `src/llama_mcp_bridge/diagnostics.py` | 483 | `run_selftest()`, `_check_selftest_configs()`, `run_profile_benchmark()`, `get_model_info()`, `diff_config_against_defaults()` | Duplicates `ConfigParser` reads and schema checks; late-imports `bridge.ask_preset` and `installer._run_doctor` |
| `src/llama_mcp_bridge/hygiene.py` | 442 | `clean_mcp_output()`, `BoundaryDetector`, `BlockProtector`, `InputSafetyGuard` | Self-contained pure text-processing pipeline |
| `src/llama_mcp_bridge/gguf_header.py` | 364 | Binary GGUF header parser for KV-cache auto-tuning | Pure binary parser |
| `src/llama_mcp_bridge/config.py` | 336 | `BridgeConfig`, `load_config()`, `resolve_path()`, `migrate_bridge_ini()` | Duplicates `ConfigParser` reads in `load_config()` (`config.py:145-224`) |

---

## 2. All 5 Confirmed Non-DRY Clusters

### Cluster 1 — `ConfigParser` INI Reads, Writes & Schema Checks
- **Citations:**
  - `config.py:145-224` (`load_config`, key→field mapping, `models.ini` read)
  - `presets.py:444-445` (`regenerate_models_ini`), `presets.py:1225-1231` (`resolve_preset_metadata`), `presets.py:1341-1342` (`migrate_models_layout`)
  - `bridge.py:322-325` (`_try_oom_fallback`), `bridge.py:381-389` (`query_llama`), `bridge.py:565-568, 638-645, 673-678, 896-905`
  - `supervisor.py:355-360, 392-396` (`get_status`)
  - `diagnostics.py:246-266` (`_check_selftest_configs`), `installer.py:418-450, 926-1005`
- **Canonical Target:** `config.py` (immutable `mtime_ns`-keyed `IniSnapshot` / `ConfigSnapshot` cache).

### Cluster 2 — Preset Metadata, Modality Normalisation & Fallback/Embeddings Resolution
- **Citations:**
  - `presets.py:1217-1330` (`resolve_preset_metadata`: `system_prompt`, `fallback_preset`, `embeddings_preset`, `show_thinking`, `modalities_in`/`out`)
  - `presets.py:517-523` (`is_embedding_only_preset`), `presets.py:350-354` (modality defaults)
  - `bridge.py:663-698` (`_resolve_preset_ctx_size`), `bridge.py:988-990, 1598-1605` (`ask_preset` / `ask_batch`)
  - `diagnostics.py:184-219` (`_describe_selftest_missing_cause` modality checks)
- **Canonical Target:** `presets.py` (pure lookup functions operating on `IniSnapshot`).

### Cluster 3 — HTTP Requests, `Authorization: Bearer` Headers, Retry & Error Classification
- **Citations:**
  - `http_resilience.py:124-150` (`ResilientHttpClient.urlopen` retry/circuit-breaker)
  - `presets.py:1023` (`DEFAULT_HTTP_CLIENT.urlopen`)
  - `supervisor.py:235-237` (`_auth_headers`), `supervisor.py:259-262` (health check GET)
  - `bridge.py:435-436, 597-598` (`Authorization: Bearer` headers), `bridge.py:445-475, 507` (`classify_inference_error` call sites)
- **Canonical Target:** `http_resilience.py` (shared `build_auth_headers()` and `classify_inference_error` request wrapper).

### Cluster 4 — Path Resolution, Workspace/Cache `mkdir`, Atomic Writes & Symlinks
- **Citations:**
  - `paths.py:93-107, 141-171` (`register_global_workspace`, `resolve_workspace`)
  - `config.py:225-268` (`resolve_path`)
  - `supervisor.py:751-791` (`materialize_server_models_ini` temp-file + `os.replace`)
  - `bridge.py:619-621` (`tmp_file.write_bytes` + `tmp_file.replace`)
  - `presets.py:1412-1433` (`link_canonical_to_preset`), `ollama_import.py:75-91` (`_create_symlink`), `skill_install.py:27-42, 90-115`
- **Canonical Target:** `paths.py` (shared cross-platform `atomic_write_text` / `atomic_write_bytes` and symlink helpers).

### Cluster 5 — Hardware Detection, Tier Sizing & Residency / `models_max`
- **Citations:**
  - `hardware.py:203-249` (`detect_hardware`, `classify_vram_tier`)
  - `presets.py:43-62` (`RESIDENCY_PROFILES`, `resolve_residency_settings`)
  - `bridge.py:62-68` (`_get_cached_hardware`), `bridge.py:1975-1981` (`resolve_residency_settings`)
  - `supervisor.py:126-158` (`detect_hardware` + `resolve_residency_settings`)
- **Canonical Target:** `hardware.py` + `presets.py` (single `HardwareSnapshot` lookup).

---

## 3. Data-Oriented Design (DOD) Blueprint

```python
from dataclasses import dataclass
from typing import Mapping, Optional


@dataclass(frozen=True)
class PresetSpec:
    modalities_in: tuple[str, ...]
    modalities_out: tuple[str, ...]
    system_prompt: str
    fallback_preset: Optional[str]
    embeddings_preset: Optional[str]
    show_thinking: bool
    ctx_size: int
    model_path: str
    is_embedding_only: bool


@dataclass(frozen=True)
class IniSnapshot:
    path: str
    mtime_ns: int
    size: int
    presets: Mapping[str, PresetSpec]


@dataclass(frozen=True)
class HardwareSnapshot:
    tier: str
    vram_gb: float
    gpu_vendor: str
    residency_idle_s: float
    residency_models_max: int
```

- **Hot-Path Elimination:** Replace per-call `ConfigParser.read()` in `query_llama()`, `resolve_preset_metadata()`, and `_register_configured_tools_unlocked()` with $O(1)$ lookups against `IniSnapshot` keyed by `(path, st_mtime_ns, st_size)`.
- **Dead/Unused Symbols to Prune:** Remove stale entries in `supervisor.py:22-37` (`__all__`) that are not defined in the module, and deduplicate `_configured_presets` / `_handle_custom_add` in `models_cli.py`.
- **Cohesion Guardrail (`generalist`):** Keep helpers inside existing domain modules (`config.py`, `presets.py`, `paths.py`, `http_resilience.py`, `hardware.py`) rather than creating utility-module sprawl.

---

## 4. Dependency-Ordered `v1.6.0` Implementation Milestones

> **Global Invariants:** Preserve all 5 static MCP tools (`get_bridge_status`, `ask_preset`, `search_files`, `warmup_model`, `unload_model`), all CLI entry points, and Windows/Linux `pathlib` + atomic-write semantics. `uv run --offline ruff check . && uv run --offline mypy src && uv run --offline pytest -v` must exit `0` (all 389+ tests passing) after each milestone.

1. **Milestone 2 — Immutable `IniSnapshot` & INI Read Consolidation (Cluster 1 + Cluster 2)**
   - **Target Files:** `config.py` (`IniSnapshot` / `PresetSpec` + `mtime_ns` cache), `presets.py` (pure `resolve_preset_metadata` over `IniSnapshot`), `bridge.py`, `supervisor.py`, `diagnostics.py`, `installer.py`.
   - **Invariants:** `IniSnapshot` is frozen; `mtime_ns` invalidates on file change; no per-call `ConfigParser.read()` in inference hot paths.
   - **Test Targets:** All 389 tests + snapshot immutability and `mtime_ns` cache-invalidation unit tests.
2. **Milestone 3 — Shared Atomic Writes & Path Helpers (Cluster 4)**
   - **Target Files:** `paths.py` (`atomic_write_text`, `atomic_write_bytes`, cross-platform symlink helper), `supervisor.py`, `bridge.py`, `presets.py`, `ollama_import.py`, `skill_install.py`.
   - **Invariants:** Temp-file + `os.replace` atomicity on POSIX and Windows; `pathlib.Path` everywhere.
   - **Test Targets:** All 389 tests + cross-platform atomic-write/symlink tests.
3. **Milestone 4 — Shared HTTP Client, Auth Headers & Error Classification (Cluster 3)**
   - **Target Files:** `http_resilience.py` (`build_auth_headers`, shared `classify_inference_error` wrapper), `bridge.py`, `supervisor.py`, `discovery.py`.
   - **Invariants:** Single `Authorization: Bearer` builder and uniform OOM/timeout classification.
   - **Test Targets:** All 389 tests + OOM/timeout classification and auth-header tests.
4. **Milestone 5 — Hardware Snapshot, Circularity Break & Dead-Export Pruning (Cluster 5 + Coupling)**
   - **Target Files:** `hardware.py` (`HardwareSnapshot`), `supervisor.py` (prune dead `__all__` entries), `bridge.py` (remove `bridge.py` ↔ `supervisor.py` circularity and late inline imports).
   - **Invariants:** Zero import cycles between `bridge.py` and `supervisor.py`; `__all__` matches defined symbols.
   - **Test Targets:** All 389 tests + import-cycle check and `__all__` completeness test.
