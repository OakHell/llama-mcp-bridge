# Llama MCP Bridge

Hardware-aware local LLM MCP bridge powered by `llama.cpp` router mode.

[![Python >=3.11](https://img.shields.io/badge/python-%3E%3D3.11-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/OakHell/llama-mcp-bridge/actions/workflows/ci.yml/badge.svg)](https://github.com/OakHell/llama-mcp-bridge/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/OakHell/llama-mcp-bridge?color=green)](https://github.com/OakHell/llama-mcp-bridge/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Docs](docs/index.md) · [Architecture](ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

**Requires Python >= 3.11.**

![Interactive Chat TUI Demo](https://github.com/OakHell/llama-mcp-bridge/releases/download/demo-assets/chat.gif)
> **Sub-linear context growth across multi-turn full-repo queries.**  
> With `/inspect on`, `/autocompact 4k`, and hybrid BM25 + embeddings active, `llama-mcp-chat` locates `hygiene.py` and `clean_mcp_output` with zero manual `@file` hints, switches presets mid-session (`digest` → `coder`), interns repeated stems via `[DICT]`, and discards raw file payloads after each turn—keeping session usage minimal in the live bottom toolbar instead of blowing past VRAM limits.

<details>
<summary>Demo: Install & Preset Inventory (llama-mcp-models)</summary>

![Install & Preset Inventory Demo](https://github.com/OakHell/llama-mcp-bridge/releases/download/demo-assets/setup.gif)

</details>

<details>
<summary>Demo: MCP Stdio Wire-Protocol Tool Inspection</summary>

![MCP Stdio Wire-Protocol Demo](https://github.com/OakHell/llama-mcp-bridge/releases/download/demo-assets/mcp.gif)

</details>

## What this is

`llama-mcp-bridge` is a cross-platform (Linux, macOS, Windows, FreeBSD) Model Context Protocol (MCP) server that connects MCP clients to a single router-mode `llama-server` process. It is built for Ollama users who've outgrown Ollama's opinionated defaults without wanting to hand-edit `llama-server` flags.

## Why I built this

I started out running local models behind Ollama, and it worked—until I wanted to know *why* a model was spilling into system RAM, or why a coding prompt was eating 30% of its context window on `<think>` tags. Ollama hides those knobs behind opaque modelfiles. Switching to `llama.cpp`'s native router mode and wrapping it in `fastmcp` gave me exact control over KV-cache quantisation, GPU layer offloading, and per-preset context budgets—at the cost of a wall of CLI flags.

So I built `llama-mcp-bridge` to automate the tedious parts while keeping every decision inspectable in plain INI files:

- **Token savings & output hygiene ([`hygiene.py`](src/llama_mcp_bridge/hygiene.py)):** Strips internal reasoning/monologue tags deterministically while preserving fenced code blocks, LaTeX, and structured JSON.
- **`.gitignore`-brokered file context ([`discovery.py`](src/llama_mcp_bridge/discovery.py)):** Expands files, directories, and globs on the host side within `.gitignore` cascades, `include`/`ignore` rules, binary skipping, and smallest-first character budgets.
- **GGUF-header-derived tuning ([`gguf_header.py`](src/llama_mcp_bridge/gguf_header.py)):** Inspects GGUF v2/v3 binary headers directly (MHA/GQA, SWA, hybrid SSM, DeepSeek MLA, KV-shared layers) to size KV caches from actual model geometry.
- **Honest labeling of extras:** Core local inference is `v1.0.0+`-stable; opt-in `[enterprise]` features (`--enterprise`) and background service wrappers are clearly marked as provisional until field-validated.

## Who this is for / not for

**For:**
- Developers who want local specialist models (`digest`, `coder`, `vision`, `reasoner`) wired into Claude Code, Cursor, Cline, Windsurf, Zed, or Antigravity.
- Workstation users on 6 GB–24 GB+ GPUs (or CPU-only fallback) who want deterministic, inspectable `models.ini` tuning.
- Teams wanting zero-copy Ollama & LM Studio GGUF imports (`--import-ollama`, `--import-lmstudio`) without re-downloading weights.

**Not for:**
- Multi-node distributed inference or high-throughput SaaS serving (use vLLM or TGI).
- Agentic tool-calling inside the local model itself (specialists are strictly agency-free).
- Zero-config cloud API proxying.

## Quick Start

Preview what the installer will do without touching disk or network:

```bash
uvx --from llama-mcp-bridge llama-mcp-install --dry-run
```

Install and launch the setup wizard:

```bash
uv tool install llama-mcp-bridge
uv tool update-shell
llama-mcp-install          # interactive TUI setup (choose "download models" inside)
# or non-interactive:
llama-mcp-install -y --download-models
```

For agent self-bootstrap, run `llama-mcp-install --install-skill` (see [docs/installation.md](docs/installation.md) and [SKILL.md](skills/llama-mcp-setup/SKILL.md)). See [docs/installation.md](docs/installation.md) for pinned/offline release wheels.

Verify your setup and wire it into your MCP client:

```bash
llama-mcp-install --doctor      # Standby is normal when auto_spawn = true
llama-mcp-install --selftest        # Live end-to-end text-preset check (pre-flight config + log paths)
llama-mcp-install --selftest --fix  # Auto-repair/migrate missing, damaged, or outdated INIs before selftest
```

Add to your MCP client's `mcpServers` config (then reload/restart the client; see [docs/configuration.md](docs/configuration.md) for `LLAMA_MCP_HOME` details):

```json
{
  "mcpServers": {
    "local-ai": {
      "command": "llama-mcp-bridge",
      "env": {
        "LLAMA_MCP_HOME": "/path/to/workspace"
      }
    }
  }
}
```

Hit an issue? Jump to [Troubleshooting](docs/cli-and-troubleshooting.md).

## Specialist Tools

7 GGUF models act as 9 specialist presets: on `8gb`–`16gb`, `coder`, `coder-long`, and `vision-deep` share `Qwen3.5-9B-UD-Q4_K_XL.gguf` (with `mmproj-BF16.gguf` attached for `vision-deep`), while `24gb+` swaps `coder-fast`, `coder`, and `coder-long` to `Qwen2.5-Coder-14B`.

| Tool | Role | Model Family |
| :--- | :--- | :--- |
| `digest` (`ask_preset`) | High-speed structured JSON/fact extraction | Liquid LFM3 |
| `coder-fast` (`ask_preset`) | Rapid boilerplate and targeted edits | Qwen 2.5 Coder |
| `coder` (`ask_preset`) | Standard code generation and refactoring | Qwen 3.5 |
| `coder-long` (`ask_preset`) | Multi-file codebase analysis (16K–128K) | Qwen 3.5 |
| `vision` (`ask_preset`) | Fast UI inspection, screenshots, and OCR | MiniCPM-V 4.6 |
| `vision-deep` (`ask_preset`) | Complex visual reasoning and diagrams | Qwen 3.5 (VLM) |
| `reasoner` (`ask_preset`) | Mathematical, algorithmic, and logical reasoning | IBM Granite 4.2 |
| `analyst` (`ask_preset`) | Deep technical auditing and edge-case analysis | Mistral / Ministral 3 |
| `generalist` (`ask_preset`) | General technical writing and synthesis | Google Gemma 4 |

See [docs/tools-and-chat.md](docs/tools-and-chat.md) for `ask_preset` (routing to pre-made specialist presets like `digest`, `coder`, `coder-long`, `vision`, `reasoner`, and `analyst`, with single & multi-prompt `prompt=[...]`, inline `file_paths` slices, and `inspect_mode`), `search_files` (standalone hybrid BM25 + `/v1/embeddings` search), `get_bridge_status`, `json_schema` grammar constraints, and the Reasoning Management stack.

## Hardware Tiers

| Tier | Typical Hardware | KV Cache (`K`/`V`) | `coder` / `coder-long` Context | Parallelism |
| :--- | :--- | :--- | :--- | :--- |
| `6gb` | 6 GB GPUs / CPU fallback (`>=16 GB` RAM recommended) | `q4_0` / `q4_0` | 8K / 16K | 1 |
| `8gb` | 8 GB GPUs (e.g. RTX 3070) | `q8_0` / `q8_0` (`q4_0` long) | 16K / 32K | 1 |
| `12gb` | 12 GB GPUs (e.g. RTX 3060/4070) | `q8_0` / `q8_0` | 24K / 40K | 1 |
| `16gb` | 16 GB GPUs (e.g. RTX 4080 / M2 Pro 32GB) | `q8_0` / `q8_0` | 32K / 64K | 2 |
| `24gb+` | 24 GB+ GPUs (e.g. RTX 4090 / M2 Max 64GB) | `q8_0` / `q8_0` | 64K / 128K | 4 |

> **Note:** On `24gb+`, `coder`, `coder-fast`, and `coder-long` swap to `Qwen 2.5-Coder-14B` (`qwen2.5-coder-14b-instruct-q4_k_m.gguf`); `131072` context uses `q4_0` KV cache and can be lowered via `llama-mcp-models` if tight on 24 GB VRAM.

## Common Operations

```bash
llama-mcp-models add my-model --hf owner/repo:Q4_K_M
llama-mcp-models remove my-model
llama-mcp-models --configure-devices        # Multi-GPU routing wizard (auto-run by llama-mcp-install on >=2 GPUs)
llama-mcp-models --profile                  # Per-preset offload & CPU_Mapped spillover telemetry
llama-mcp-models --tune                     # Concrete ngl / ctx-size tuning advice (>=3 completions)
llama-mcp-chat                              # Interactive session-switching TUI (see docs/tools-and-chat.md)
llama-mcp-install --import-ollama   # --ollama-dir to override ~/.ollama/models
llama-mcp-models --import-lmstudio  # --lmstudio-dir to override ~/.lmstudio/models
llama-mcp-install --doctor
llama-mcp-ps
llama-mcp-install --check-update
```

#### Slow Context Growth (`llama-mcp-chat`)
`llama-mcp-chat` keeps context growth slow across long sessions by treating queued `@file` and `/file` slices as **ephemeral per turn**—file contents are injected into the active prompt only and never persisted into session history—and by applying lossless pre-flight `[DICT]` symbol interning (`⟦F<n>⟧`, `⟦S<n>⟧`, `⟦Q<n>⟧`) with revision-keyed slice coalescing. A live bottom-toolbar context meter tracks token usage (`ctx: <used> / <ctx_size> (<pct>%) • +<delta> tok last turn`), with `/ctx [tokens|reset]` for mid-session budget overrides, `/compress [target]` for manual trimming, and optional `/autocompact [target|off]`.

#### Configuration (`examples/` — 2-INI Core + Optional `tools.ini`)
- **2-INI Core:** `bridge.ini` and `models.ini` (see [`examples/bridge.example.ini`](examples/bridge.example.ini) and [`examples/models.example.ini`](examples/models.example.ini)) configure curated bridge settings and model presets.
- **Optional 3rd INI (`tools.ini`):** [`examples/tools.example.ini`](examples/tools.example.ini) defines user-supplied external CLI tools. `tools.ini` is **optional and uncurated—carrying no "no-damage" guarantee, only damage-minimising containment** via the three-gate `S13` opt-in model, `shell=False` execution, stripped secret env vars, and canonical workspace path containment.

See [docs/models-and-hardware.md](docs/models-and-hardware.md) and [docs/cli-and-troubleshooting.md](docs/cli-and-troubleshooting.md) for the full command reference.

## Configuration

The bridge reads `bridge.ini` (`[bridge]` with `schema_version = 1`) and `models.ini` from `LLAMA_MCP_HOME` (defaulting to `~/.llama-mcp-bridge` on POSIX or `%LOCALAPPDATA%\llama-mcp-bridge` on Windows). See [docs/configuration.md](docs/configuration.md) for all keys, residency profiles, and cross-platform path examples.

## Security Model

All specialist models run strictly **agency-free**: they have zero function-calling, subprocess, or network-egress capabilities. File and image context is brokered by the bridge within `.gitignore` cascades, structural `DEFAULT_IGNORES` (`.git`, `.venv`, `node_modules`, `__pycache__`), and character budgets.

- **Secret Redaction (`secret_slices` & `⟦SEC:n⟧`):** `ask_preset(..., secret_slices=[...])` reads single-file or line-slice secrets (including out-of-sandbox or symlinked `.env` / `.pem` / `.key` files) into an ephemeral `SecretVault`, injects `[SECRETS]...[/SECRETS]` for local inference only, and deterministically redacts all secret values/substrings from tool outputs with `⟦SEC:n⟧`. Passing secret-bearing files in `file_paths` automatically evicts them into `[SECRETS]`, forces `inspect_mode=False` and `custom_tools` off for that turn, emits an explicit penalty warning, and logs `unsafe_secret_in_file_slice` in `AuditLogger`.
- **Chat TUI (`llama-mcp-chat`):** Supports `/tools`, `/secrets <path[:start[-end]]>`, and `/ctx` with automatic `session.json` secret scrubbing on disk.

`llama-server` binds to `127.0.0.1` by default, archive extraction enforces Zip Slip / Tar traversal and size bounds, and release downloads support Sigstore/Cosign verification. See [SECURITY.md](SECURITY.md) for the full threat model and supported versions.

## Enterprise & Stability

Core `llama-mcp-bridge` (`v1.0.0+`) is covered by Semantic Versioning in [STABILITY.md](STABILITY.md). Opt-in enterprise capabilities (`--enterprise`, `E3` rotating JSONL audit logs, `E7` `/livez` + `/readyz` + `systemd` watchdog probes, `E11` multi-tenant isolation) are documented in [docs/enterprise.md](docs/enterprise.md).

> **Warning:** `--enterprise` (`E3`, `E7`, `E11`) is verified by automated unit and chaos tests only and has **not yet been field-validated in a live multi-tenant production environment**.

## Troubleshooting FAQ

1. **`--doctor` shows `Standby`:** Normal when `auto_spawn = true`; `llama-server` spawns lazily on the first tool call.
2. **New preset not listed in `get_bridge_status()`:** Call `ask_preset(preset="<name>", ...)` directly or run `llama-mcp-install --doctor`.
3. **VRAM OOM or cold-swap timeout:** Set `residency = stingy` or `fallback_on_oom = true` in `bridge.ini`, or lower `ctx-size` in `models.ini`.
4. **Windows `llama-server.exe` missing DLLs (`cudart64_*.dll`, `cublas64_*.dll`, `cublasLt64_*.dll`):** Re-run `llama-mcp-install --mode prebuilt -y` to co-locate companion CUDA runtime DLLs.
5. **macOS Gatekeeper / `codesign` errors:** Run `codesign --force --deep -s - <workspace>/bin/llama-server` (or re-run `llama-mcp-install --mode prebuilt -y`).

See [docs/cli-and-troubleshooting.md](docs/cli-and-troubleshooting.md) for detailed diagnostics.

## Documentation & License

- [docs/index.md](docs/index.md) · [docs/installation.md](docs/installation.md) · [docs/models-and-hardware.md](docs/models-and-hardware.md) · [docs/configuration.md](docs/configuration.md)
- [docs/tools-and-chat.md](docs/tools-and-chat.md) · [docs/cli-and-troubleshooting.md](docs/cli-and-troubleshooting.md) · [docs/enterprise.md](docs/enterprise.md)
- [ARCHITECTURE.md](ARCHITECTURE.md) · [STABILITY.md](STABILITY.md) · [ROADMAP.md](ROADMAP.md) · [TRACKER.md](TRACKER.md) · [SHIPPED.md](SHIPPED.md) · [SKILL.md](skills/llama-mcp-setup/SKILL.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)

MIT License — see [LICENSE](LICENSE).

<!-- mcp-name: io.github.OakHell/llama-mcp-bridge -->
