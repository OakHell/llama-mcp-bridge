---
name: llama-mcp-setup
description: Bootstraps, configures, and troubleshoots llama-mcp-bridge for local LLM inference, llama.cpp server management, GGUF model downloads, MCP server setup, and offloading tasks to local specialist models.
---

# `llama-mcp-setup` — Autonomous Local Model Bootstrap

Follow this deterministic workflow when setting up, wiring, or diagnosing `llama-mcp-bridge` and local GGUF specialist models.

## 1. Preflight & Non-Login Shell PATH Setup

Non-login shells often omit `~/.local/bin` (POSIX) or `%USERPROFILE%\.local\bin` (Windows). Prepend it before checking commands:

- **POSIX (`sh` / `bash` / `zsh`):**
  ```bash
  export PATH="$HOME/.local/bin:$PATH"
  command -v llama-mcp-install || uv tool install llama-mcp-bridge
  ```
- **Windows (PowerShell):**
  ```powershell
  $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
  if (-not (Get-Command llama-mcp-install -ErrorAction SilentlyContinue)) { uv tool install llama-mcp-bridge }
  ```
  > If `uv tool update-shell` has not yet been run on Windows, `%USERPROFILE%\.local\bin` is not in the persistent user `PATH`; the `$env:Path` line above covers the current session (or run `uv tool update-shell` once and reopen the shell).
- Run `llama-mcp-install --doctor` to check whether a workspace is already configured and healthy.

## 2. Autonomous Bootstrap

- **Default workspace** (`~/.llama-mcp-bridge` on POSIX, `%LOCALAPPDATA%\llama-mcp-bridge` on Windows):
  ```bash
  llama-mcp-install --yes --download-models --install-service
  ```
- **Custom directory / secondary drive** (registers globally or under a named profile with `--register-name` so `LLAMA_MCP_HOME` is not needed):
  ```bash
  # POSIX example:
  llama-mcp-install --dir ~/.local/share/llama-mcp-bridge --register --yes --download-models --install-service
  # Named profile + warmup preloading:
  llama-mcp-install --dir /mnt/work-ai --register-name work --warmup digest,coder --yes
  # Windows example:
  llama-mcp-install --dir D:\ai --register --yes --download-models --install-service
  ```
- **Optional `api_key` auth:** Set `api_key = <secret>` in `bridge.ini` (or `LLAMA_MCP_API_KEY`) to pass `--api-key` to `llama-server` and attach `Authorization: Bearer` headers.
- **Single-preset lightweight install** (e.g. CPU-only or minimal footprint):
  ```bash
  llama-mcp-install --presets digest --download-models digest --yes --install-service
  ```

## 3. Verify & Wire MCP Client

1. Run `llama-mcp-install --doctor` (`Server /health: PASS (Standby)` is healthy when `auto_spawn = true`).
2. Print the `"local-ai"` MCP JSON snippet without modifying external files by default:
   ```bash
   llama-mcp-install --configure-client <claude-code|cursor|cline|windsurf|zed|antigravity|other>
   ```
   Only pass `--apply` if the user explicitly authorises modifying their harness config (`~/.gemini/config/mcp_config.json`, `~/.claude.json`, `~/.cursor/mcp.json`, etc.).
3. The bridge exposes **5 static MCP tools** (`get_bridge_status`, `ask_preset`, `search_files`, `warmup_model`, `unload_model`). Newly added `[preset]` sections in `models.ini` are callable immediately via `ask_preset(preset="<name>", ...)` without restarting the MCP client. For interactive local terminal sessions, users can also run `llama-mcp-chat` (`rich`-styled session-switching TUI with `prompt_toolkit` arrow-key/history navigation, hierarchical `/ls`/`/file`/`@` completion popups with `Enter` acceptance, ghost-text hints, per-folder `.tui_state.json` session/preset resume, chained slash commands, `/sessions`, `/list`, `/switch`, `/preset`, `/workspace`, `/inspect`, `/embeddings`, one-level `/ls`, `/find`, exact/fuzzy `/file`, `/unfile` / `/file clear`, inline `@path[:s-e]`, `/compress`, `/clear`, and `NO_COLOR` support).

## 4. Model Management, Transparency & Black-Box Troubleshooting

### Adding, Importing & Migrating Models
- Add curated presets: `llama-mcp-models add <preset>`
- Import existing Ollama GGUF models (including `projector` / `mmproj` and `system` layers) into `models/canonical/<model-stem>/` with `models/<preset>/` symlinks via zero-copy symlinks and GGUF header auto-tuning:
  ```bash
  llama-mcp-models --import-ollama
  llama-mcp-models --import-lmstudio
  ```
- Migrate existing flat `models/*.gguf` or `v1.1.1` layouts into the two-tier `models/canonical/<model-stem>/` + `models/<preset>/` symlink layout (flattening any chained symlinks; refuses while `llama-server` is `ONLINE`):
  ```bash
  llama-mcp-models migrate-layout --dry-run
  llama-mcp-models migrate-layout
  ```
- Add any Hugging Face or local GGUF model with header-based KV-cache auto-tuning:
  ```bash
  llama-mcp-models add my_coder --hf <owner>/<repo>:<quant> --tune-mode conservative
  llama-mcp-models add my_model --file /path/to/model.gguf --tune-mode approximate
  llama-mcp-models import /path/to/model.gguf --mode symlink --name my-model
  llama-mcp-models add my_preset --canonical my-model
  llama-mcp-models list --no-prompt
  ```
- **Per-preset `system_prompt`, `show_thinking` & Modalities:** `models.ini` (`[*]` and `[preset]`) supports `system_prompt`, `show_thinking`, `modalities_in`, and `modalities_out`. `llama-mcp-bridge` sanitises `models.ini` into `.cache/models.server.ini` (stripping bridge-owned metadata keys before passing `--models-preset` to `llama-server`) and refreshes it automatically on live edits and CLI writes. Per-call `system_prompt` and `show_thinking` overrides are available on `ask_preset` (`json_schema` always forces `show_thinking = False`).

### Black-Box Diagnostic Decision Tree
Always run black-box CLI diagnostics before inspecting source code or logs:

1. **`llama-mcp-install --verify-all`** (or `--doctor`) — Checks Hugging Face URLs, `bridge.ini` & `models.ini`, `schema_version` (`--migrate-config` if outdated), `llama-server` binary, GGUF files (`--verify-sha` optional), case-folded `mmproj` path collisions, and `/health` (`Standby` when `auto_spawn = true`). Use `--log-format json` on any CLI for machine-parseable logs.
2. **`llama-mcp-install --selftest`** (or `--selftest --fix`) — Runs pre-flight `bridge.ini`/`models.ini` validation, selects an on-disk text-output preset (preferring `digest`, injecting `system-prompt`), and runs a live smoke test against `llama-server`; failures report exact `llama-server.log` / audit log paths and inline `--doctor` diagnostics.
3. **`llama-mcp-ps`** — Shows `ONLINE` / `STANDBY (auto-spawn)` / `OFFLINE`, active `residency`, VRAM tier, and `LOADED` / `IDLE` presets.
4. **`llama-mcp-install --verify-models`** — Checks Hugging Face starter-pack URLs and suggests live GGUF alternatives on 404.
5. **Common Failures:**
   - *Missing GGUF files*: Run `llama-mcp-models add <preset>` or `llama-mcp-install --download-models`.
   - *`Preset '<name>' is not configured in models.ini`*: Run `llama-mcp-models add <name>`.
   - *VRAM OOM or cold-swap timeout*: Set `residency = stingy` (or explicit `models_max` / `sleep_idle_seconds` overrides) or `fallback_on_oom = true` in `bridge.ini`, or re-run `llama-mcp-models add` with `--tune-mode conservative`.
   - *Multi-GPU routing*: `llama-mcp-install` automatically runs the multi-GPU routing wizard when `>= 2` GPUs are detected (re-run anytime with `llama-mcp-models --configure-devices`).
   - *Chronic `CPU_Mapped` spillover*: Run `llama-mcp-models --profile` and `llama-mcp-models --tune` after `>= 3` completions for concrete `ngl` / `ctx-size` tuning adjustments.

### Audio, TTS & Ephemeral Rendering (`v1.3.0`)
- Use `audio_paths` on `ask_preset` when a preset declares `modalities_in = text,audio` and `mmproj`.
- Use `output_path` (workspace-bounded) to save text or TTS audio (`modalities_out = audio` via `/v1/audio/speech` -> `/tts`).
- Use `render_paths` on `ask_preset` to render `.pdf` or `.svg` files ephemerally to PNGs for `vision` / `vision-deep` via optional cross-OS system tools (`pdftoppm`/`mutool`/`gs`/`gswin64c`/`magick` for PDF; `rsvg-convert`/`inkscape`/`resvg`/`magick` for SVG). Pass `.mmd`/`.mermaid` files via `file_paths` as plain text.

### Targeted Slices, Hybrid Search & `/tokenize` Budgeting (`v1.4.0`)
- Pass inline slices in `file_paths` (`["path/to/file.py:42", "path/to/file.py:10-55"]`) to `ask_preset` to prepend line-numbered `<file_slice>` blocks.
- Use `search_files` for standalone sandboxed hybrid BM25 + `/v1/embeddings` search without invoking a generative LLM.
- Pass `prompt=[...]` (with optional `parallel=N`) to `ask_preset` for slot-bounded parallel execution, and `inspect_mode=True` (`max_inspect_steps=1..6`) for bounded read-only workspace inspection (`read_slice`, `list_dir`, `search_code`) when the target files are not known upfront.
- Relative paths resolve against the server's `cwd` when `sandbox_root` is omitted; pass `sandbox_root="/abs/path/to/project"` when querying another directory, running a shared daemon, or enforcing `S11` containment (e.g., `inspect_mode=True`).
- Run `llama-mcp-install --migrate-config` (non-destructive) or `llama-mcp-install --regenerate-config` (recalculates GGUF `ctx-size` / `reasoning-budget`) to upgrade configs; `models.ini` edits are hot-reloaded automatically on the next tool call.
- Pass `search_query` to `ask_preset` to search via `[search]` `search_backend` (`rg` -> `findstr`/`grep` -> `python`, `schema_version = 3` in `bridge.ini`) with structural `adaptive_window` expansion.
- Pass `use_embeddings = True` on `ask_preset` to fuse `/v1/embeddings` cosine ranks with BM25 via RRF, packed by the 3-tier `/tokenize` budgeter (Tier 1 `file_slices`, Tier 2 `search_query`, Tier 3 hybrid-ranked `file_paths`).
- Run `llama-mcp-install --enable-embeddings` (or `--enable-embeddings=lite`) to add `[embed]` / `[embed-lite]` and set `[search] embeddings_preset` in `bridge.ini`; embedding-only presets are internal to `use_embeddings=True` and cannot be called directly via `ask_preset`.

### Custom Tools & Secret Redaction (`v1.10.0`–`v1.14.0`)
- Optional uncurated [`examples/tools.example.ini`](https://github.com/ak47-dev/llama-mcp-bridge/blob/main/examples/tools.example.ini) (`tools.ini`) supports `shell=False`, stripped secret env vars, canonical workspace containment, and built-in curated tool/renderer shadow blocking (`builtin_tools.py`).
- **Strict Human Intervention Required for Custom Tools (`tools.ini`):**
  - Custom tools **cannot** be enabled or self-authorised by a headless agent. Whenever `tools.ini` exists on disk without a valid registration digest, `llama-mcp-bridge` and `llama-mcp-chat` **fail closed** and refuse to load custom tools.
  - A human operator must configure `[policy] preset_access = safe_by_default | explicit_opt_in` (and per-tool `allowed_presets`, `allow_write = true` for unsafe/write-capable commands; wildcard `*` is rejected) in `tools.ini`, then run `llama-mcp-tools register` (or `--gui-auth` for native `pkexec`/Touch ID/Windows CredUI) to complete OS-level human authentication (`sudo -k -v`, `doas`, `pkexec`, macOS Touch ID, or Windows CredUI + `LogonUserW`).
  - Unsafe/write-capable tools (including shell/WSL/inline-interpreter wrappers) additionally require explicit human acknowledgement during `register` (`--accept-unsafe` / typed `CONFIRM`) and interactive runtime consent when invoked by a model (auto-denied in headless runs).
  - Legacy `models.ini` `tools = ...` keys are migrated into `tools.ini` `allowed_presets` during `llama-mcp-tools register` and ignored at runtime if they disagree with `tools.ini`. Use `llama-mcp-tools status` and `llama-mcp-tools verify` to inspect registration state.
- Pass `secret_slices=["/path/to/.env:1-20"]` on `ask_preset` for single-file non-traversing (out-of-sandbox/symlinked) secret inspection with deterministic `⟦SEC:n⟧` egress redaction. Never pass `.env`/`.pem`/`.key` files in `file_paths` (doing so triggers automatic eviction, disables `inspect_mode` and `custom_tools` for that turn, and logs `unsafe_secret_in_file_slice`).
- In `llama-mcp-chat`, use `/tools`, `/secrets`, and `/ctx`; `session.json` is automatically scrubbed of registered secrets on disk.

## Enterprise Extra (`--enterprise`)
- Opt-in `[enterprise]` mode (`E3` audit log, `E7` `/livez` + `/readyz` + `sd_notify` watchdog, `E11` multi-tenant isolation, `LLAMA_MCP_SIGNING_KEY`-signed `tools.ini` verification, org-wide `tool_policy` / `allowed_tool_binaries` / `blocked_tool_binaries`, and `llama-mcp-admin --os-auth` / `--gui-auth`). Verified in automated tests only; unvalidated in production.
