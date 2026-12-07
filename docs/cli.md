# CLI Reference

All entrypoints support `--version`, `--log-level {DEBUG,INFO,WARNING,ERROR}`, and `--log-format {text,json}`.

## `llama-mcp-install`

| Flag | Description |
| :--- | :--- |
| `--mode {prebuilt,source-hermetic,source-system,system-bin}` | `llama-server` installation mode (default `prebuilt`). |
| `--residency {stingy,moderate,snappy}` | Memory residency profile (default `moderate`). |
| `--dry-run` | Preview planned actions without writing files or downloading. |
| `-y`, `--yes` | Auto-confirm `llama-server` installation. |
| `--download-models [PRESET ...]` | Download curated GGUF models for the detected tier. |
| `--verify-models` / `--verify-all` | Verify Hugging Face URLs (`--no-cache` bypasses 1h TTL; `--verify-all` also runs `--doctor`). |
| `--doctor` / `--ps` | Run diagnostic checklist or show live server/preset status (supports `--json`, `--verify-sha`). |
| `--profile` / `--selftest [--fix]` | Benchmark presets or run live text-output preset smoke test with pre-flight config validation, log path reporting, and `--fix` auto-repair (supports `--json`). |
| `--configure-client [HARNESS]` | Print MCP client JSON (`--apply` merges into target harness config). |
| `--import-ollama` | Symlink Ollama GGUF blobs into `models.ini` (`--ollama-dir` to override). |
| `--import-lmstudio` | Co-locate LM Studio GGUFs (`--lmstudio-dir` to override) into `canonical/` and `models.ini`. |
| `--prune-links` | Remove broken/dangling symlinks in `models/canonical/` and `models/<preset>/`. |
| `--migrate-config` | Upgrade `bridge.ini` to `schema_version = 1` with `.ini.bak` backup. |
| `--install-service` / `--uninstall` | Install OS autostart service or remove binaries/service while preserving models/INIs. |
| `--install-skill [TARGET]` | Install `SKILL.md` (`--skill-link` to symlink). |
| `--register` / `--register-name NAME` | Register active or named workspace pointer. |
| `--enterprise` | Enable `enterprise_mode = true` in `bridge.ini`. |

## `llama-mcp-bridge`

| Flag | Description |
| :--- | :--- |
| `--dir PATH` / `--workspace-name NAME` | Target explicit or named workspace. |
| `--metrics` / `--metrics-port PORT` | Enable Prometheus `/metrics` + `/healthz` sidecar (`--metrics` defaults to `9090`). |
| `--warmup [PRESETS]` | Preload configured presets asynchronously on startup. |
| `--enterprise` | Enable opt-in `[enterprise]` mode (`/livez`, `/readyz`, `--audit-log`, `--watchdog`, `--tenant`, `--shared-models-dir`). |

## `llama-mcp-models` & `llama-mcp-config`

- `llama-mcp-models list [--no-prompt]`: Display two tables—configured/built-in **Presets** (`READY`, `MISSING`, `BROKEN LINK`, `NOT CONFIGURED`) and **Canonical Models** in `models/canonical/` (highlighting `UNASSIGNED` slugs and offering a guided TTY prompt unless `--no-prompt` is set).
- `llama-mcp-models import <path> [--mmproj <path>] [--mode auto|symlink|hardlink|copy|move] [--name <slug>]`: Ingest a local GGUF (and optional `mmproj`) into `models/canonical/<slug>/` without creating a preset yet.
- `llama-mcp-models add | remove | --prune`: Manage `models.ini` presets (`--hf`, `--file`, `--canonical <slug>`, `--tune-mode`, `--tool-name`).
- `llama-mcp-models --configure-devices [--no-prompt]`: Run the multi-GPU routing wizard (auto-triggered during `llama-mcp-install` when `>= 2` GPUs are detected; supports `multi-server`, `combined` tensor-split, and `isolated` single-GPU pinning).
- `llama-mcp-models --profile` / `--tune`: Inspect per-preset runtime offload & `CPU_Mapped` spillover telemetry (`telemetry.json`) and emit concrete `ngl`/`ctx-size` tuning recommendations (gated by `>= 3` completions).
- `llama-mcp-config check <path>`: Validate `bridge.ini` / `models.ini` syntax and schema.
- `llama-mcp-ps`: Standalone alias for `llama-mcp-install --ps`.

## `Makefile` Targets

- `make test`: `uv run pytest -v`
- `make lint`: `uv run ruff check .`
- `make typecheck`: `uv run mypy src`
- `make doctor`: `uv run llama-mcp-install --doctor`
- `make verify-all`: `uv run llama-mcp-install --verify-all`
- `make check`: `lint`, `typecheck`, and `test`
- `llama-mcp-install --enable-embeddings` / `--enable-embeddings=lite`: Install `[embed]` (`Qwen3-Embedding-0.6B-Q8_0`) or `[embed-lite]` (`nomic-embed-text-v1.5.Q8_0`) into an existing workspace and set `[search] embeddings_preset` in `bridge.ini`.
