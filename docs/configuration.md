# Configuration Reference (`2-INI Core + Optional tools.ini`)

Configuration files live in `LLAMA_MCP_HOME`:
- **POSIX:** `~/.llama-mcp-bridge`
- **Windows:** `%LOCALAPPDATA%\llama-mcp-bridge`

All INI files are parsed with `ConfigParser(interpolation=None)`.

---

## 1. `bridge.ini` (`examples/bridge.example.ini`)

### `[bridge]` — Core Server & Residency

| Key | Default / Options | Purpose |
| :--- | :--- | :--- |
| `schema_version` | `1` (or `3` with `[search]`) | Config schema version |
| `workspace` | `~/.llama-mcp-bridge` | Default workspace root |
| `models_dir`, `models_ini` | — | Model storage directory and `models.ini` path |
| `llama_server_bin`, `server_log` | — | Path to `llama-server` binary and server log |
| `host`, `port`, `api_key` | `127.0.0.1`, `8080`, `""` | Local `llama-server` bind address and optional key |
| `auto_spawn` | `true` | Lazily start `llama-server` on first tool call |
| `residency` | `stingy \| moderate \| snappy` | VRAM residency profile (`15s`/`120s`/`600s` idle sleep) |
| `models_max`, `sleep_idle_seconds` | — | Explicit overrides for residency caps |
| `fallback_on_oom` | `true` | Automatically retry on `fallback_preset` on VRAM OOM |
| `startup_timeout_seconds`, `health_timeout_s`, `request_timeout_s` | — | Process startup, health check, and request timeouts |
| `max_tokens`, `max_images`, `max_total_chars` | — | Per-request output, image, and context char limits |
| `sandbox_root` | `""` | Optional explicit `S11` sandbox root |
| `[renderers]` `pdf_renderer`, `svg_renderer` | auto-detected | External renderers (`pdftoppm`, `rsvg-convert`, etc.) under `[renderers]` |

### `[bridge]` — Enterprise Keys (`--enterprise`)
`enterprise_mode`, `audit_enabled`, `audit_log`, `audit_max_bytes`, `audit_backups`, `shared_models_dir`, `tenant`, `allowed_presets`, `warmup_presets`, `metrics_port`, `verify_signatures`.

### `[search]` — Hybrid Search & Discovery

| Key | Default / Options | Purpose |
| :--- | :--- | :--- |
| `search_backend` | `rg \| findstr \| grep \| python` | Keyword search backend |
| `embeddings_preset` | `embed` | Internal preset for `/v1/embeddings` |
| `max_file_bytes` | `524288` | Pre-decode file size cap |
| Per-call `use_gitignore`, `include`, `ignore`, `gitignore_paths` | `true` / — | Per-request `ask_preset` / `search_files` ignore and `.gitignore` controls |

### `[tools]` & `[custom_tools]` — Custom Tool Master Gate
- `[tools] custom_tools_enabled = false` (set to `true` by `llama-mcp-tools register` after OS-level human authentication; enforced across both MCP and `llama-mcp-chat` paths) alongside legacy `[custom_tools] enabled = false`.

---

## 2. `models.ini` (`examples/models.example.ini`)

- **`[*]` (Global Defaults):** `n-gpu-layers`, `ctx-size`, `cache-type-k`, `cache-type-v`, `parallel`, `temp`, `embeddings_preset`, `show_thinking`, `custom_tools`.
- **`[<preset>]` (Per-Preset Overrides):**
  - `model`, `mmproj`, `modalities_in`, `modalities_out`, `system_prompt`, `fallback_preset`
  - Multi-GPU routing: `execution_mode = isolated | combined | multi-server`, `backend`, `device`, `tensor_split`
- **`[embed]` / `[embed-lite]`:** Internal embedding presets used by `use_embeddings=True` (cannot be called directly via `ask_preset`).

---

## 3. Optional `tools.ini` (`examples/tools.example.ini`)

`tools.ini` is **optional and uncurated—carrying no "no-damage" guarantee, only damage-minimising containment** via:
1. **Human OS Authentication & Registration (`llama-mcp-tools register`):** Sets `[tools] custom_tools_enabled = true`, writes an HMAC-SHA256 registration digest (ACL-restricted via `icacls` on Windows, rolled back atomically on partial failure), and requires per-tool `enabled = true` + `allowed_presets` policy resolution (`tools.ini` is the sole authority).
2. **Process & path safety:** `shell=False` execution, stripped secret environment variables, built-in curated tool/renderer shadow blocking, recursive shell/launcher/WSL capability classification (`allow_write = true` + runtime consent), and canonical `resolve_sandbox_path()` containment.


## `tools.ini` Access Policy & Registration
- Configure `[policy] preset_access = safe_by_default | explicit_opt_in` and per-tool `allowed_presets = preset_a, preset_b` (wildcard `*` is rejected) in `tools.ini`.
- Run `llama-mcp-tools register` after editing `tools.ini` to verify human presence, migrate any legacy `models.ini` `tools = ...` keys, and write the HMAC-SHA256 registration digest. Unregistered `tools.ini` files are refused fail-closed at runtime.
- In `static` or `chained` integrity mode, `tools.ini` also requires a detached `tools.ini.sig` HMAC signature (`LLAMA_MCP_SIGNING_KEY`); `llama-mcp-tools register` refreshes `tools.ini.sig` automatically when migrating or updating `[policy]`, or operators can re-sign `tools.ini` after manual edits.
- Under `[enterprise]`, `tool_policy` (`inherit | explicit_only | disabled`), `allowed_tool_binaries`, and `blocked_tool_binaries` enforce org-wide custom tool governance.
