# Architecture — `llama-mcp-bridge`

`llama-mcp-bridge` separates **orchestration & MCP exposure** (`bridge.ini` / Python FastMCP server) from **model serving & preset execution** (`models.ini` / `llama-server --models-preset` router mode).

## Module Call Graph

```mermaid
flowchart TD
    subgraph CLI["CLI Entrypoints"]
        INSTALL["installer.py<br/>(llama-mcp-install / llama-mcp-ps)"]
        MODELS["models_cli.py<br/>(llama-mcp-models)"]
        CHAT["chat_lite.py<br/>(llama-mcp-chat TUI/CLI)"]
        CFGCLI["config_cli.py<br/>(llama-mcp-config)"]
        TOOLSCLI["tools_cli.py<br/>(llama-mcp-tools)"]
        BRIDGE["bridge.py<br/>(llama-mcp-bridge)"]
    end

    subgraph InstallerModules["Installer & Diagnostics"]
        SVC["service_install.py<br/>(binary, archive, systemd/launchd/schtasks/crontab)"]
        DL["model_download.py<br/>(.part resume, SHA-256)"]
        CLIENT["client_config.py<br/>(MCP JSON snippets & harness cleanup)"]
        SKILL["skill_install.py<br/>(SKILL.md installation)"]
        OLLAMA["ollama_import.py<br/>(manifest parser & blob symlinker)"]
        DIAG["diagnostics.py<br/>(--profile, --selftest, --export/--diff-config)"]
        SIGN["signing.py<br/>(cosign/gpg & HMAC signing)"]
        OSAUTH["os_auth.py<br/>(OS human auth & tools HMAC)"]
        HTTP["http_resilience.py<br/>(backoff, circuit breaker, ENOSPC/EMFILE)"]
        ENT["enterprise/<br/>(admin_cli.py, audit.py, policy.py, quotas.py, probes.py, tenant.py)"]
        LOG["logging_utils.py<br/>(text & JSON log formatter)"]
    end

    subgraph Core["Core Runtime"]
        CFG["config.py<br/>(BridgeConfig, mtime+bytes cached load_config)"]
        PATHS["paths.py<br/>(workspace, global & named pointers)"]
        HW["hardware.py<br/>(SystemProfile & VRAM tiers)"]
        PRESETS["presets.py<br/>(models.ini generation & HF resolution)"]
        GGUF["gguf_header.py<br/>(GGUF v2/v3 parser & KV math)"]
        DISC["discovery.py<br/>(.gitignore & budget prompt builder)"]
        BUILT["builtin_tools.py<br/>(rg/grep search & PDF/SVG renderers)"]
        SECRETS["secrets.py<br/>(SecretVault & ⟦SEC:n⟧ redaction)"]
        CTOOLS["custom_tools.py<br/>(tools.ini policy, shell/WSL linter)"]
        SUP["supervisor.py<br/>(LlamaSupervisor & stderr classifier)"]
        HYG["hygiene.py<br/>(clean_mcp_output)"]
        MET["metrics.py<br/>(Prometheus /metrics & /healthz sidecar)"]
    end

    INSTALL --> SVC & DL & CLIENT & SKILL & OLLAMA & DIAG
    INSTALL --> CFG & HW & PRESETS & SUP
    MODELS --> CFG & HW & PRESETS & GGUF & DL & OLLAMA
    CFGCLI --> CFG
    OLLAMA --> GGUF & PRESETS & HW
    DIAG --> CFG & GGUF & PRESETS & HW & SUP
    BRIDGE --> CFG & DISC & SUP & HYG & HW & MET & PATHS
    SVC --> CFG & PATHS & SUP & CLIENT & SIGN
    DL --> PRESETS & HW
    CLIENT --> CFG & PATHS
    CFG --> PATHS
    PRESETS --> HW
    GGUF --> HW
```

## Request & Data Flow

1. **Static MCP Surface & Hot-Reload:** `bridge.py` exposes strictly 5 static MCP tools (`get_bridge_status`, `ask_preset`, `search_files`, `warmup_model`, `unload_model`), with preset names passed via `ask_preset(preset=...)` (supporting single or batched `prompt=[...]`) and filtered by `allowed_presets`. Subsequent `models.ini` changes trigger `check_and_reload_models_ini()` under `_TOOL_REG_LOCK` so newly added presets are callable immediately.
2. **Context Assembly & Warmup:** When a tool is called with `file_paths`, `discovery.py` expands files, directories, and globs with `include > (.gitignore + ignore + DEFAULT_IGNORES)` precedence, sorts smallest-first, and truncates cleanly within `max_total_chars`. Optional `--warmup` preloads configured presets asynchronously on startup.
3. **Lazy Supervision & Auth:** `bridge.py` invokes `LlamaSupervisor.ensure_running()`, which checks `/health` and auto-spawns `llama-server --models-preset <models.ini>` (with `--api-key` when configured), streaming output to `llama-server.log` and a bounded stderr tail.
4. **Inference, Streaming & Hygiene:** Requests hit `http://<host>:<port>/v1/chat/completions` with `"stream": false` or `"stream": true` (SSE token accumulation) and per-call `timeout_s`, emitting `notifications/progress` after 30s. Responses pass through `hygiene.py` (`clean_mcp_output`), while `metrics.py` records counters and latency histograms for `GET /metrics`.
5. **Failure Classification & OOM Fallback:** On HTTP 500/503 or transport failure, `supervisor.py` (`classify_inference_error`) inspects the captured `llama-server` `stderr` tail to distinguish VRAM/RAM OOM from timeouts and, when `fallback_on_oom = true`, retries text-only on `digest`.

## Lifecycle & Integration Seams

1. **`llama-server` Auto-Spawn Lifecycle (`supervisor.py`):** When `auto_spawn = true`, `LlamaSupervisor.ensure_running()` spawns `llama-server` under `self._lock` with `--host`, `--port`, `--models-preset`, `--models-dir`, and tier+residency `--models-max` / `--sleep-idle-seconds` (or explicit `bridge.ini` overrides), then releases `self._lock` before polling `/health` so status/stop calls never block.
2. **`models.ini` Hot-Reload (`bridge.py`):** `check_and_reload_models_ini()` caches file state by `(st_mtime_ns, st_size)` under `_TOOL_REG_LOCK` and emits `notifications/tools/list_changed` when presets change; `ask_preset` can also call newly added presets immediately.
3. **`fallback_on_oom` Flow (`bridge.py`):** If `llama-server` returns HTTP 500 with OOM indicators in captured `stderr` and `fallback_on_oom = true`, text requests automatically retry on the lightweight `digest` preset.
4. **Four Integration Seams:**
   - **MCP Host ↔ `bridge.py`:** JSON-RPC over stdio (`fastmcp`).
   - **`bridge.py` ↔ `llama-server`:** Local HTTP (`/v1/chat/completions`, `/health`) on `127.0.0.1`.
   - **`installer.py` / `models_cli.py` ↔ Filesystem:** `bridge.ini`, `models.ini`, and GGUF weights under `LLAMA_MCP_HOME`.
   - **`bridge.py` ↔ `enterprise/`:** Opt-in lazy import gated by `--enterprise` / `enterprise_mode = true`.

5. **Heuristic Preset Routing (`F24` — `presets.py`):** `rank_presets_by_heuristics()` scores candidate presets using GGUF header geometry (`bpw`, `kv_bytes_per_token`, `params_b`) and live `llama-server` residency (`GET /models`) to prefer warm presets under `stingy`/`moderate` residency.


## Data-Oriented Consolidation

- **Immutable `IniSnapshot` (`config.py`):** `get_models_ini_snapshot()` caches parsed `models.ini` sections as frozen `PresetSpec` / `IniSnapshot` dataclasses keyed by `(resolved_path, st_mtime_ns, st_size)`, eliminating per-call `ConfigParser` reads.
- **Shared Atomic I/O (`paths.py`):** `atomic_write_bytes()`, `atomic_write_text()`, and `link_or_copy_file()` provide cross-platform temp-file + `os.replace()` writes and symlink/copy fallbacks.
- **Shared HTTP & Auth (`http_resilience.py`):** `build_auth_headers()` and `post_json_with_error_classification()` centralise Bearer auth and OOM/timeout classification.
- **Hardware Snapshot (`hardware.py`):** `HardwareSnapshot` and `get_hardware_snapshot()` combine hardware tier detection with residency limits.
- **Static Invariants:** Enforced via `tests/meta/test_import_dag_and_isolation.py` (strict acyclic module-level import DAG) and `tests/meta/test_ast_code_quality.py` (AST duplicate-function detection).
