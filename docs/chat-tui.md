# Interactive Chat TUI (`llama-mcp-chat`)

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
| `/sessions` | List saved sessions (index, ID, preset, message count) and select one by number or ID |
| `/switch <session_id>` | Switch to an existing or new session |
| `/new <session_id>` | Create and switch to a new session |
| `/preset [name]` | Show or switch the active preset |
| `/inspect [on\|off]` | Toggle bounded read-only workspace inspection (`sandbox_root` defaults to `cwd`) |
| `/file <path[:start-end]>` | Attach a workspace file slice to the next message |
| `/history` | Show current session messages |
| `/reset` | Clear messages in the current session |
| `/delete <session_id>` | Delete a saved session |
| `/help` | Show available commands |
| `/quit`, `/exit` | Exit the TUI (also `Ctrl+D` / `Ctrl+C`) |
