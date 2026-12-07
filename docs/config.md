# Configuration (`LLAMA_MCP_HOME`, `bridge.ini` & `models.ini`)

## Workspace Resolution (`LLAMA_MCP_HOME`)

- **POSIX default:** `~/.llama-mcp-bridge`
- **Windows default:** `%LOCALAPPDATA%\llama-mcp-bridge`
- Override via `LLAMA_MCP_HOME=/path`, `--dir /path`, or named workspaces (`--workspace-name <name>`).

## `bridge.ini` (`[bridge]`, `schema_version = 1`)

`bridge.ini` is the bridge's orchestration contract (see [`bridge.example.ini`](../bridge.example.ini)):

```ini
[bridge]
schema_version = 1
host = 127.0.0.1
port = 8080
auto_spawn = true
residency = moderate
models_max = 0
sleep_idle_seconds = -1
fallback_on_oom = false
health_timeout_s = 30
request_timeout_s = 90
log_format = text
```

- **Fresh Install:** `llama-mcp-install` stamps `schema_version = 1`, persists `llama_server_bin` whenever a binary is resolved, and includes commented defaults matching `bridge.example.ini`.
- **Residency Profiles:** `stingy` (`15s` idle, `1` model), `moderate` (`120s` idle, `1`–`2` models), `snappy` (`600s` idle, `2`–`3` models on `12gb+`).
- **Explicit Overrides:** Set `models_max` (`> 0`) or `sleep_idle_seconds` (`>= 0`) in `bridge.ini` to override tier+residency defaults.
- **Schema Migration:** Run `llama-mcp-install --migrate-config` to upgrade unversioned `bridge.ini` files with a `.ini.bak` backup.

## `models.ini`

`models.ini` is passed directly to `llama-server --models-preset` without shadow copies. Bridge-owned keys (`system_prompt`, `show_thinking`, `modalities_in`, `modalities_out`) in `[*]` or `[preset]` are resolved by the bridge, and any unrecognized-key warnings from `llama-server` for those keys are downgraded to `INFO`. Note that `llama-mcp-models add`/`remove` re-serialise `models.ini` via Python's `ConfigParser(interpolation=None)` (which strips inline or standalone `#` comments) and reject reserved section names (`""`, `"*"`, `"DEFAULT"`). Use `llama-mcp-install --export-config` or `--diff-config` to inspect effective merged settings.

## Session Lifecycle Overrides (`warmup_model`)

Passing `idle_timeout_seconds` to `warmup_model` overrides `sleep_idle_seconds` in-memory for the active session without mutating `bridge.ini` on disk.

## Audio & Multimedia Preset Keys (`v1.3.0`)

- `mmproj = ...` automatically enables vision/image input (`image_path` / `render_paths`) without requiring a redundant `modalities_in` key in `models.ini`.
- `modalities_in = text,audio` (with `mmproj = ...`) is required to enable `audio_paths` on `ask_preset`.
- `modalities_out = audio` routes `ask_preset` to `POST /v1/audio/speech` (falling back to `POST /tts`) and writes the resulting audio file to the workspace-bounded `output_path`.
- `[renderers]` in `bridge.ini` (`schema_version = 2`, updated via `llama-mcp-install --migrate-config` alongside `models.ini` `modalities_in` / `modalities_out` backfill) persists `pdf_renderer` (`pdftoppm` -> `mutool` -> `gs` -> `gswin64c` -> `magick` -> `none`) and `svg_renderer` (`rsvg-convert` -> `inkscape` -> `resvg` -> `magick` -> `none`).

## Search Backend (`[search]`, `schema_version = 3`)

- `[search]` in `bridge.ini` (`schema_version = 3`, updated via `llama-mcp-install --migrate-config`) persists `search_backend` (`rg`, `findstr` on Windows, `grep` on POSIX, or `python`).
- `rg` (`ripgrep`) is recommended over native OS search tools (`findstr` on Windows, `grep` on POSIX) for faster `.gitignore`-aware keyword search.
- `sandbox_root`: Optional hard containment ceiling for all file reads, `search_files`, `inspect_mode`, and `output_path` writes. When unset, relative paths resolve against the server working directory and `.gitignore` files are only honoured once a project marker (`.git`, `pyproject.toml`, etc.) is confirmed.
- `max_file_bytes`: Maximum file size in bytes (default `1048576` / 1 MB; `<= 0` disables) scanned during directory traversal and `read_slice`.
- **Config Migration & Hot-Reload:** Run `llama-mcp-install --migrate-config` to backfill missing `system-prompt`, `fallback-preset`, `embeddings-preset`, and `modalities_*` keys non-destructively, or `llama-mcp-install --regenerate-config` to also recalculate GGUF `ctx-size` and `reasoning-budget` in place. Changes to `models.ini` are hot-reloaded automatically by `llama-mcp-bridge` on the next tool call.
- `embeddings_preset` under `[search]` (`embed` for `Qwen3-Embedding-0.6B-Q8_0` or `embed-lite` for `nomic-embed-text-v1.5.Q8_0`) enables `POST /v1/embeddings` semantic RRF ranking when `use_embeddings = True` on `ask_preset` or `search_files`. `[embed]` and `[embed-lite]` are internal embedding-only presets and cannot be called directly.

## Multi-GPU Preset Routing (`models.ini`)

- Presets in `models.ini` support optional `execution_mode = isolated | combined | multi-server`, `backend` (`cuda` | `vulkan` | `rocm` | `sycl` | `metal` | `cpu`), `device` (e.g., `cuda:0`, `sycl:0`), and `tensor_split` (same-backend pooling only).
- `llama-mcp-install` automatically invokes the multi-GPU setup wizard when `>= 2` GPUs are detected (re-run anytime via `llama-mcp-models --configure-devices [--no-prompt]`).

## Configuration Model (`2-INI Core + Optional tools.ini`)

- **2-INI Core:** `bridge.ini` + `models.ini` (see [`examples/bridge.example.ini`](../examples/bridge.example.ini) and [`examples/models.example.ini`](../examples/models.example.ini)) govern curated bridge settings, renderers, search, and model presets.
- **Optional 3rd INI (`tools.ini`):** [`examples/tools.example.ini`](../examples/tools.example.ini) defines user-supplied external CLI tools (`[tool:<name>]`). `tools.ini` is **optional and uncurated—carrying no "no-damage" guarantee, only damage-minimising containment** via the three-gate `S13` opt-in model (`global_enabled`, per-tool `enabled = true`, `runtime_opt_in=True`), `shell=False` argv execution, stripped secret env vars, canonical `resolve_sandbox_path()` containment, flag-injection blocking, and timeout/output limits.
