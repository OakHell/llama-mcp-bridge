# Interactive Chat TUI (`llama-mcp-chat`)

![Interactive Chat TUI Demo](https://github.com/OakHell/llama-mcp-bridge/releases/download/demo-assets/chat.gif)

`llama-mcp-chat` provides a stateful, pure-Python local chat session engine (`chat_lite.py`) with atomic persistence under `<workspace>/sessions/<session_id>.json`, `session_id` path-traversal/symlink guards, `hygiene.py` secret/PII redaction, 4-stage context shrinking, and optional bounded read-only workspace inspection (`inspector.py`).

## Launching the TUI

Run `llama-mcp-chat` in an interactive terminal without a positional prompt to enter the session-switching TUI:

```bash
llama-mcp-chat
llama-mcp-chat --session work --preset coder --inspect
```

For one-shot scripting, pass a prompt or pipe via stdin (with optional `--file <path[:start-end]>` and `--json`):

```bash
llama-mcp-chat --session work --file src/app.py:1-80 "Summarise this module"
```

## Slash Commands

| Command | Description |
| :--- | :--- |
| `/sessions`, `/list [id]` | List saved sessions (index, ID, preset, turns, timestamp) and select by number or ID |
| `/switch <session_id>` | Switch to an existing or new session |
| `/new <session_id>` | Create and switch to a new session |
| `/preset [name]` | Show/select or switch the active preset |
| `/workspace <path>` | Switch session storage workspace directory |
| `/inspect [on\|off]` | Toggle bounded read-only workspace inspection (`sandbox_root` defaults to `cwd`) |
| `/embeddings [on\|off]` | Toggle hybrid semantic search in `/inspect` mode |
| `/ls [subpath]` | List one directory level under `sandbox_root` (subdirs `dir/` then files) |
| `/find <query>` | Search workspace file paths |
| `/file [query]` | Fuzzy-match grid (or immediate queue on exact path) to pick `@path[:start-end]` |
| `/unfile [idx\|path]` | Remove queued `@path` attachment(s) (also `/file clear` or `/file -`) |
| `/compress [target]` | Shrink session history to fit context budget (supports raw tokens, `2k`, or `25%`, clamped to `75%` of `ctx_size`) |
| `/autocompact [target\|off]` | Set or disable a persistent post-turn autocompact token ceiling (re-clamped automatically on `/preset`) |
| `/ctx [tokens\|reset]` | Override or restore active session `ctx_size` (within `[512, preset_ctx_size]`) |
| `/clear` | Clear the terminal screen and re-print the status header (keeps session history) |
| `/tools` | List or run enabled `tools.ini` custom tools (requires three-gate `S13` opt-in) |
| `/secrets <path[:start[-end]]>` | Attach a single-file secret slice into the ephemeral `SecretVault` (`⟦SEC:n⟧` redaction) |
| `/ctx` | Inspect current context budget, `[DICT]` interning savings, and token usage |
| `/history` | Show current session messages |
| `/reset` | Clear messages in the current session |
| `/delete <session_id>` | Delete a saved session |
| `/help` | Show available commands |
| `/quit`, `/exit` | Exit the TUI (also `Ctrl+D` / `Ctrl+C`) |

## Preset Resolution, `rich` UI & Chained Commands
- When `--preset` is omitted, `llama-mcp-chat` resolves the saved session's preset, `cfg.default_preset`, or prompts with a `rich` preset table when multiple text-chat presets exist in `models.ini` (exiting non-zero with guidance if none are configured).
- The TUI renders startup headers (including `ctx=<ctx_size>` synced from `models.ini` across startup, `/new`, `/switch`, and `/preset`), `/help`, `/ls`, `/history`, `/sessions`, `/preset`, and `/file` grids with `rich` (`Panel`, `Table`, and `Markdown` assistant replies), naturally respecting `NO_COLOR`, `TERM=dumb`, and TTY detection while keeping `--json` and non-TTY piped output plain.
- Slash commands can be chained on one line (e.g., `/embeddings off /inspect off` or `/switch test /preset coder /inspect on`), and accidental leading slashes (`//ls`) are normalized automatically.
- **Line Editing, History & Live Popups:** Uses `prompt_toolkit` (`PromptSession` + `FileHistory` in `<workspace>/.chat_history`) for `Left`/`Right`/`Home`/`End`/`Up`/`Down` navigation, hierarchical `/ls`, `/file`, and `@` folder navigation (single-level at `/` or empty, fuzzy-matched on non-empty queries), `Enter` completion acceptance (re-triggering on `dir/`), and dim ghost-text argument hints (`Right Arrow` to accept).
- **Per-Folder Resume:** Saves the last active `workspace`, `session_id`, and `preset` per working directory in `<default_workspace>/.tui_state.json` and restores it automatically when reopening `llama-mcp-chat` in the same folder without explicit flags.
- **Slow Context Growth & Live Context Meter:** Queued `@file` / `/file` attachments are **ephemeral per turn**—their contents are injected into the current prompt only and never persisted into session history, keeping context growth slow across long sessions. At pre-flight, `dict_interner.py` applies append-only `[DICT]` symbol interning (`⟦F<n>⟧` file paths, `⟦S<n>⟧` slice spans, `⟦Q<n>⟧` prompt stems; excluding fenced/inline code) and `RevisionSliceTracker` coalesces overlapping/adjacent slices on the same file revision. Any secrets registered via `/secrets` (or evicted from `/file`) are scrubbed from `session.json` on disk via `SecretVault.redact(...)`. The bottom toolbar displays `ctx: <used> / <ctx_size> (<pct>%) • +<delta> tok last turn` (plus `• auto-cap: <target>`, `• dict: -<saved> tok`, and `• compact: -<saved> tok` when active).
