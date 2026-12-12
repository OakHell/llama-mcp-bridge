# Agent Operating Rules — `llama-mcp-bridge`

## 1. Environment & Tooling
- **Package & Test Runner:** Exclusively use `uv` (`uv run pytest`, `uv run ruff check .`, `uv run mypy src`, `uv sync`). Never instruct the user to create or activate a manual `venv` or use raw `pip`.
- **Python Target:** Python 3.11+ (`src/llama_mcp_bridge/` layout).
- **Language:** Use British/South African English spelling in documentation and comments where applicable (e.g., `initialise`, `serialise`, `behaviour`).

## 2. Hard Safety Boundaries
- **No Unsolicited Model Downloads:** Never download `.gguf` weights or `llama-server` binaries during tests or dry-runs. All unit tests must mock network calls and subprocess probes.
- **Config File Preservation:** Never overwrite an existing user `models.ini` or `bridge.ini` without explicit consent or schema migration logic, and always parse INI files with `ConfigParser(interpolation=None)`.

## 3. MCP Tool Surface & Local Delegation (`local-ai`)
- **5 Static MCP Tools Only:** `llama-mcp-bridge` exposes exactly five static tools: `get_bridge_status`, `ask_preset`, `search_files`, `warmup_model`, and `unload_model`. Never reference unexposed per-preset tool names (`ask_coder`, `ask_digest`, etc.) or removed tools (`ask_batch`) in MCP tool docstrings or schemas.
- **Delegation Scope:** Use `ask_preset` (`digest`, `coder`, `reasoner`, `vision`, `analyst` presets configured in `models.ini`) for bounded single-file checks, structured JSON extraction, or isolated sub-tasks—never for whole-repository audits.

## 4. Verification Standard & Release Workflow
- **Quality Gate:** Run `make check` (`uv run ruff check .`, `uv run mypy src`, `uv run pytest -v`) before every commit.
- **Branch & Tag Discipline:** Commit changes on `main`, fast-forward `release` (`git merge --ff-only main`), and tag annotated releases (`git tag -a vX.Y.Z -m "Release vX.Y.Z"`) only after `make check` passes and versions match across `pyproject.toml`, `server.json`, and `uv.lock`.

## 5. Code Hygiene & Test Integrity
- **No Silent Stubs:** Never leave `TODO`, `pass`, or placeholder functions in `src/llama_mcp_bridge/`.
- **Never Weaken Tests to Force a Pass:** When a test fails, fix the production code in `src/`—never delete assertions, loosen expected values, or strip edge cases from `tests/` just to make `pytest` exit `0`.