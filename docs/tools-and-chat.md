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

### Key `ask_preset` Capabilities
- **Context & Search:** `file_paths` (supports `path:start-end` slices), `search_query`, `use_embeddings=True` (3-tier `/tokenize` budgeter), `sandbox_root`.
- **Parallel & Structured:** `prompt: str | list[str]` (with `parallel=N`), `json_schema`, `output_path`.
- **Multimodal:** `image_paths`, `audio_paths`, `render_paths` (ephemeral `.pdf`/`.svg` rendering).
- **Inspection & Tools:** `inspect_mode=True` (`max_inspect_steps=1..6`), `enable_custom_tools=True`.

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
| **Files & Tools** | `/ls [path]`, `/find <query>`, `/file <path[:start-end]>`, `/unfile`, `/secrets <path[:start-end]>`, `/tools [name]` |

### Sub-Linear Context & Disk Scrubbing
- **Lossless `[DICT]` Interning (`dict_interner.py`):** Interns repeated file paths (`⟦F1⟧`), slice spans (`⟦S1⟧`), and prompt stems (`⟦Q1⟧`) into an append-only `[DICT]` header (excluding fenced/inline code) with `RevisionSliceTracker` interval coalescing.
- **`session.json` Scrubbing:** Any secrets registered via `/secrets` (or evicted from `/file`) are automatically scrubbed from `session.json` on disk via `SecretVault.redact(...)`.
