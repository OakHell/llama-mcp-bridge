# MCP Tools & Chat TUI

## 1. The 5 Static MCP Tools (`bridge.py`)

`llama-mcp-bridge` exposes **exactly five** static MCP tools:

| Tool | Purpose |
| :--- | :--- |
| `get_bridge_status()` | Server health, loaded/sleeping models, VRAM tier, `preset_metadata`, renderers, and chronic spillover warnings |
| `ask_preset(...)` | Unified inference across configured presets (text, vision, audio, JSON schema, parallel prompts, inspection) |
| `search_files(...)` | Standalone sandboxed hybrid BM25 + `/v1/embeddings` search |
| `warmup_model(preset)` | Pre-load a preset into VRAM |
| `unload_model(preset)` | Unload a preset from VRAM |

### Key `ask_preset` Parameters & Capabilities
- **Core:** `preset`, `prompt: str | list[str]` (with `parallel=N`), `system_prompt`, `show_thinking`, `max_tokens`, `timeout_s`, `stream`, `json_schema`, `output_path`.
- **Context & Search:** `file_paths` (supports `path:start-end` slices), `search_query`, `use_embeddings=True` (3-tier `/tokenize` budgeter), `overflow_strategy` (`truncate | chunk | error`), `sandbox_root`, `ignore`, `include`, `use_gitignore`, `gitignore_paths`.
- **Multimodal:** `image_paths`, `audio_paths`, `render_paths` (ephemeral `.pdf`/`.svg` rendering).
- **Inspection & Secrets:** `inspect_mode=True` (`max_inspect_steps=1..6`), `secret_slices` (single-file/line-slice `SecretVault`). Custom `tools.ini` execution is available in `llama-mcp-chat` (`/tool`).

### Reasoning Management (`reasoning-format` & `hygiene.py`)
Thinking-capable presets use `reasoning-format = deepseek` and `reasoning-budget` in `models.ini`. By default (`show_thinking = false`), `hygiene.py` strips `<think>...</think>` blocks and `reasoning_content` from tool outputs. Set `show_thinking = true` (per-preset or per-call) to preserve them.

### Secret Redaction (`S14`, `secret_slices` & `⟦SEC:n⟧`)
- **Explicit `secret_slices`:** Pass `secret_slices=["/path/to/.env:1-20"]` for single-file, non-traversing read access (including out-of-sandbox or symlinked secret files) into an ephemeral `SecretVault`. Values are injected as `[SECRETS]...[/SECRETS]` for local inference only and deterministically redacted from outputs with `⟦SEC:n⟧`.
- **Automatic `file_paths` Eviction:** Passing secret-bearing files in `file_paths` automatically evicts them into `[SECRETS]`, forces `inspect_mode=False`, suspends `custom_tools` for that turn, emits an explicit penalty warning, and logs `unsafe_secret_in_file_slice` in `AuditLogger`.

---

## 2. Stateful Chat TUI (`llama-mcp-chat`)

`llama-mcp-chat` provides a `rich` + `prompt_toolkit` interactive TUI and `--json` / piped CLI backed by `<workspace>/sessions/<session_id>.json` (with `session_id` traversal/symlink guards and 4-stage context shrinking).

### Slash Commands

| Group | Commands |
| :--- | :--- |
| **Sessions** | `/sessions`, `/switch <id>`, `/new [id]`, `/history`, `/clear`, `/reset`, `/delete <id>`, `/quit` |
| **Model & Mode** | `/preset [name]`, `/workspace <path>`, `/inspect <on\|off>`, `/embeddings <on\|off>`, `/ctx <tokens\|reset>` |
| **Files & Tools** | `/ls [path]`, `/find <query>`, `/file <path[:start-end]>`, `/unfile`, `/secrets add <path[:start-end]>`, `/tools [name]` |

### Sub-Linear Context & Disk Scrubbing
- **Lossless `[DICT]` Interning (`dict_interner.py`):** Interns repeated file paths (`⟦F1⟧`), slice spans (`⟦S1⟧`), and prompt stems (`⟦Q1⟧`) into an append-only `[DICT]` header (excluding fenced/inline code) with `RevisionSliceTracker` interval coalescing.
- **`session.json` Scrubbing:** Any secrets registered via `/secrets` (or evicted from `/file`) are automatically scrubbed from `session.json` on disk via `SecretVault.redact(...)`.
- **Headless `--ipc` & `/folder` (`v1.12.0`):** `llama-mcp-chat --ipc` runs a JSON-lines stdin/stdout loop with `on_token` SSE streaming for `llama-mcp-gui`; `/folder <path[:start-end]>` expands `.gitignore`-filtered directories, and `dict_interner.py` tracks `[STALE]`/`[BROKEN]` BLAKE2b slice mini-hashes. Note: `chat_lite.py` reuses `discovery.py`, `dict_interner.py`, `hygiene.py`, `secrets.py`, and `custom_tools.py` directly without importing `bridge.py`.


## Custom Tools Policy (`tools.ini`)
- **`[policy] preset_access`:** Required policy mode in `tools.ini` (`safe_by_default` or `explicit_opt_in`). Under `explicit_opt_in`, a preset only sees tools that explicitly list it in `allowed_presets`. Under `safe_by_default`, presets inherit safe/read-only tools unless restricted by `allowed_presets`, while write-capable tools (`allow_write = true`) still require explicit preset naming.
- **`allowed_presets`:** Comma-separated preset names on each `[tool:<name>]` section (wildcard `*` is forbidden). `tools.ini` is the sole authority; run `llama-mcp-tools register` to migrate legacy `models.ini` `tools = ...` keys and authorise `tools.ini`.
- **Capability Classification, Shadow Blocking & Runtime Consent:** Custom tools cannot shadow built-in MCP tools or curated grepper/renderer binaries (`builtin_tools.py`). Shells, inline code runners, mutating/network/privilege binaries, and Windows `wsl` inner commands are classified as unsafe/write-capable and require `allow_write = true` plus explicit confirmation during `llama-mcp-tools register` (`--accept-unsafe` or typed phrase). Model-initiated unsafe calls require session-cached runtime consent, while direct human `/tool` commands execute without double prompting.
