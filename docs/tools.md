# MCP Tools & Reasoning Management

## Specialist Tools

| Tool | Model Family | Reasoning Budget | Role |
| :--- | :--- | :--- | :--- |
| `digest` (`ask_preset`) | Liquid LFM3 | `0` | High-speed structured JSON/fact extraction (supports `json_schema`) |
| `coder-fast` (`ask_preset`) | Qwen 2.5 Coder | `0` | Rapid boilerplate and targeted edits |
| `coder` (`ask_preset`) | Qwen 3.5 | `2048` | Standard code generation and refactoring |
| `coder-long` (`ask_preset`) | Qwen 3.5 | `2048` | Multi-file codebase analysis (16K–128K) |
| `vision` (`ask_preset`) | MiniCPM-V 4.6 | `0` | Fast UI inspection, screenshots, and OCR |
| `vision-deep` (`ask_preset`) | Qwen 3.5 (VLM) | `1024` | Complex visual reasoning and diagrams |
| `reasoner` (`ask_preset`) | IBM Granite 4.2 | `2048` | Mathematical, algorithmic, and logical reasoning |
| `analyst` (`ask_preset`) | Mistral / Ministral 3 | `2048` | Deep technical auditing and edge-case analysis |
| `generalist` (`ask_preset`) | Google Gemma 4 | `1024` | General technical writing and synthesis |

All specialist tools support `stream=True` (opt-in SSE accumulation) and `timeout_s` overrides.

## Dispatcher Tools

| Tool | Role |
| :--- | :--- |
| `ask_preset` | Immediate invocation of any `[preset]` in `models.ini` (supports `system_prompt`, `show_thinking`, `json_schema`, `stream=True`, `timeout_s`). |
| `ask_preset` | Run a single prompt (`prompt="..."`) or slot-bounded parallel batch (`prompt=[...]`, `parallel=N`) against any configured `[preset]` in `models.ini`. |
| `search_files` | Standalone sandboxed hybrid BM25 + `/v1/embeddings` RRF search returning `path:start-end` slices, scores, and snippets without invoking a generative LLM. |
| `search_files` | Standalone sandboxed hybrid BM25 + `/v1/embeddings` RRF search returning `path:start-end` slices. |

`system_prompt` and `show_thinking` resolve in order: per-call argument -> `[preset]` -> `[*]` -> built-in default (`show_thinking = False`). When `json_schema` is provided, `show_thinking` is forced to `False`. `get_bridge_status()` exposes resolved `preset_metadata` (`system_prompt`, `show_thinking`, `modalities_in`, `modalities_out`) per preset.

## Diagnostics / Meta

| Tool | Role |
| :--- | :--- |
| `get_bridge_status` | Read-only JSON health, active VRAM tier, and warm model residency check. |

## Reasoning Management

All presets use `reasoning-format = deepseek` with a shared `reasoning-budget-message` cutoff string so thinking models emit a final answer before hitting token limits, paired with deterministic tag stripping in [`hygiene.py`](../src/llama_mcp_bridge/hygiene.py). See [reasoning-management.md](reasoning-management.md).

## Relevance Ranking & Context Overflow (`overflow_strategy`)

- **Two-Tier File Ranking (`F25`):** `discovery.py` ranks candidate files against the prompt using a fast pure-Python BM25 + path/symbol scorer (tie-breaking smallest-first).
- **Token Preflight & `overflow_strategy` (`F26`):** `count_tokens_preflight` queries `POST /tokenize` (falling back to `len(text) // 4`). `ask_preset` accepts `overflow_strategy`: `"truncate"` (default), `"chunk"`, or `"error"` (fails fast with a per-file token breakdown).

## Model Lifecycle Tools (`warmup_model`, `unload_model`)

- `warmup_model(preset, idle_timeout_seconds=None)`: Enforces `models_max` concurrency, extends warm leases without reloading, evicts the oldest unleased idle model when full, and calls `POST /models/load` (`idle_timeout_seconds` overrides `sleep_idle_seconds` in-memory for the session).
- `unload_model(preset)`: Cancels any active lease for `preset` and calls `POST /models/unload`.

## Audio, TTS & Ephemeral Multimedia (`v1.3.0`)

- **Audio Input (`audio_paths`):** Pass local `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`, or `.webm` files to `ask_preset`. Requires `modalities_in = text,audio` and a configured `mmproj` in `models.ini`.
- **Workspace-Bounded `output_path` & TTS Routing:** Pass `output_path` (validated inside the active workspace) on `ask_preset` to save text outputs or generated TTS audio (`modalities_out = audio` via `POST /v1/audio/speech` with `POST /tts` fallback).
- **Ephemeral Rendering (`render_paths`):** Pass `.pdf` or `.svg` files to `ask_preset` for vision presets (any preset with `mmproj` configured, or explicit `modalities_in = text,image`); temporary PNGs are rendered via optional cross-OS system tools (`pdftoppm`/`mutool`/`gs`/`gswin64c`/`magick` for PDF; `rsvg-convert`/`inkscape`/`resvg`/`magick` for SVG) and deleted immediately after encoding. Pass `.mmd` / `.mermaid` files via `file_paths` as plain text.

## Targeted Slices & Keyword Search (`v1.4.0`)

- **Inline `file_paths` Slicing & `inspect_mode` (`v1.5.0`):** Pass `["path/to/file.py:42", "path/to/file.py:10-55"]` in `file_paths` on `ask_preset` (relative paths resolve against `cwd` when `sandbox_root` is omitted, or strictly inside `sandbox_root` when set) to prepend line-numbered `<file_slice>` blocks with automatic cross-deduplication. Set `inspect_mode=True` (`max_inspect_steps=1..6`, default `4`) when you want the model to iteratively explore via `read_slice`, `list_dir`, and `search_code` within `sandbox_root` (use `search_files` for zero-LLM retrieval, or direct `file_paths` when you already know the exact files). (`file_slices` is deprecated in `v1.5.0`.)
- **`search_query`:** Pass a keyword query to `ask_preset` to search `file_paths` (or the active workspace) using `search_backend` (`rg` -> `findstr`/`grep` -> `python`) with structural `adaptive_window` expansion.
- **`use_embeddings` & 3-Tier `/tokenize` Budgeting:** Set `use_embeddings = True` on `ask_preset` to fuse `/v1/embeddings` cosine ranks with BM25 via Reciprocal Rank Fusion (RRF), falling back to pure BM25 if `/v1/embeddings` is unavailable. Context is packed in 3 priority tiers: Tier 1 (`file_slices`), Tier 2 (`search_query`), and Tier 3 (hybrid-ranked `file_paths` sections).
- **Embedding Presets (`--enable-embeddings` / `--enable-embeddings=lite`):** `[embed]` (`Qwen3-Embedding-0.6B-Q8_0`) and `[embed-lite]` (`nomic-embed-text-v1.5.Q8_0`) are internal to `POST /v1/embeddings` when `use_embeddings = True` and cannot be called directly via `ask_preset`.
- **`secret_slices` & Automatic `file_paths` Secret Eviction (`S14`):** Pass `secret_slices=["/path/to/.env:1-20"]` on `ask_preset` for single-file, non-traversing (out-of-sandbox or symlinked) secret inspection; values are held in an ephemeral `SecretVault`, injected as `[SECRETS]...[/SECRETS]` for local inference only, and deterministically redacted from tool outputs with `⟦SEC:n⟧`. Passing secret-bearing files in `file_paths` automatically evicts them into `[SECRETS]`, forces `inspect_mode=False` and suspends `custom_tools` for that turn, emits an explicit penalty warning, and logs `unsafe_secret_in_file_slice` in `AuditLogger`.


## Stateful Sessions (`llama-mcp-chat`)
- **CLI & Interactive TUI (`llama-mcp-chat`):** Persists multi-turn sessions atomically under `<workspace>/sessions/<session_id>.json` with `session_id` path-traversal/symlink guards, `hygiene.py` output cleaning, 4-stage context shrinking, and optional bounded read-only `inspector.py` exploration.
- **Flags & Slash Commands:** Supports `--session`, `--preset`, `--workspace`, `--sandbox-root`, `--inspect`, `--file`, `--list`, `--reset`, `--delete`, `--json`, and positional/stdin prompts, or an interactive TUI/REPL loop when invoked in a TTY without a prompt (`/sessions`, `/switch`, `/new`, `/preset`, `/inspect`, `/file`, `/history`, `/reset`, `/delete`, `/help`, `/quit`).
