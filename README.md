# Llama MCP Bridge

Hardware-aware local LLM MCP bridge powered by `llama.cpp` router mode.

[![Python >=3.11](https://img.shields.io/badge/python-%3E%3D3.11-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/OakHell/llama-mcp-bridge/actions/workflows/ci.yml/badge.svg)](https://github.com/OakHell/llama-mcp-bridge/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/OakHell/llama-mcp-bridge?color=green)](https://github.com/OakHell/llama-mcp-bridge/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Docs](docs/index.md) · [Features](FEATURES.md) · [Architecture](ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

**Requires Python >= 3.11.**

![Interactive Chat TUI Demo](https://github.com/OakHell/llama-mcp-bridge/releases/download/demo-assets/chat.gif)
> **Sub-linear context growth across multi-turn full-repo queries.**  
> With `/inspect on`, `/autocompact 4k`, and hybrid BM25 + embeddings active, `llama-mcp-chat` locates `hygiene.py` and `clean_mcp_output` with zero manual `@file` hints, switches presets mid-session (`digest` → `coder`), interns repeated stems via `[DICT]`, and discards raw file payloads after each turn; keeping session usage minimal in the live bottom toolbar instead of blowing past VRAM limits.

---

## Quick Start

For a full guided install, you can just run the pair of commands:

```bash
uv tool install llama-mcp-bridge
llama-mcp-install # This will run a guided TUI install, help download the models, set up llama.mcp, as well as apply the skill to your agent.

```
---

## Why I Built This

I started out running local models behind Ollama, and it worked, until I wanted to know *why* a model was silently spilling layers into system RAM, why a coding prompt was burning 30% of its context window on `<think>` tags, or why keeping three specialist presets meant duplicating 6 GB GGUF files across disk.

Ollama hides those knobs behind opaque modelfiles. Switching to `llama.cpp`'s native router mode and wrapping it in `fastmcp` gave me exact control over KV-cache quantization, GPU layer offloading, and per-preset context budgets; at the cost of a wall of CLI flags.

So I built `llama-mcp-bridge` to automate the tedious parts while keeping every knob inspectable in plain INI files:

- **Hardware-accurate `llama.cpp` router control ([`gguf_header.py`](src/llama_mcp_bridge/gguf_header.py), [`hardware.py`](src/llama_mcp_bridge/hardware.py), [`presets.py`](src/llama_mcp_bridge/presets.py), [`installer.py`](src/llama_mcp_bridge/installer.py)):**  
  Reads GGUF v2/v3 binary headers directly across 6 architectures (`MHA`, `GQA`, `SWA`, `Hybrid SSM/Attention`, `DeepSeek MLA`, `KV-Shared Layers`) to size `n-gpu-layers` and `ctx-size` from actual model geometry. Maps multi-GPU topologies (`--configure-devices`), deduplicates GGUFs in `models/canonical/<slug>/` with per-preset symlinks and zero-copy Ollama/LM Studio imports, manages idle/LRU residency (`stingy`, `moderate`, `snappy`), and handles cross-platform binaries, CUDA DLLs, and ad-hoc `codesign` via `--doctor` and `--selftest --fix`.

- **Agency-free MCP context, secret redaction & human-gated tooling ([`bridge.py`](src/llama_mcp_bridge/bridge.py), [`builtin_tools.py`](src/llama_mcp_bridge/builtin_tools.py), [`discovery.py`](src/llama_mcp_bridge/discovery.py), [`hygiene.py`](src/llama_mcp_bridge/hygiene.py), [`secrets.py`](src/llama_mcp_bridge/secrets.py), [`os_auth.py`](src/llama_mcp_bridge/os_auth.py), [`tools_cli.py`](src/llama_mcp_bridge/tools_cli.py), [`custom_tools.py`](src/llama_mcp_bridge/custom_tools.py)):**  
  Lets frontier agents offload summarization, coding, vision, and reasoning (`ask_preset`, `search_files`) without losing agency. Brokers files inside `.gitignore` cascades via consolidated `builtin_tools.py` grepper/renderer helpers, deterministically strips `<think>` monologues while preserving code blocks and JSON, isolates `.env`/`.pem`/`.key` credentials in an ephemeral `SecretVault` (`⟦SEC:n⟧` redaction + automatic `file_paths` eviction penalties), keeps local models strictly read-only by default, and gates optional `tools.ini` commands behind OS-level human authentication (`llama-mcp-tools register` via `sudo -k -v` / `doas` / `pkexec` / Touch ID / Windows CredUI + `LogonUserW`), `[policy] preset_access` (`safe_by_default` / `explicit_opt_in`), built-in shadow blocking, shell/WSL unwrapping, and model-initiated runtime consent. In `--enterprise` mode, `tools.ini` requires `LLAMA_MCP_SIGNING_KEY` digests, org-wide `[enterprise] tool_policy` / `allowed_tool_binaries` / `blocked_tool_binaries` governance, and `llama-mcp-admin --os-auth` / `--gui-auth`.

- **Sub-linear local repo exploration TUI ([`chat_lite.py`](src/llama_mcp_bridge/chat_lite.py), [`dict_interner.py`](src/llama_mcp_bridge/dict_interner.py)):**  
  `llama-mcp-chat` treats `@file` and `/file` slices as ephemeral per turn instead of stuffing raw files into chat history, interns repeated paths, line spans, and prompt stems into an append-only `[DICT]` table (`⟦F1⟧`/`⟦S1⟧`/`⟦Q1⟧`), coalesces same-revision slice intervals, and supports `/ctx`, `/secrets` (`session.json` scrubbing), `/tools`, and mid-session preset switching (`digest` → `coder`).

See [FEATURES.md](FEATURES.md) for the complete module-by-module capability breakdown.

## Installation

Preview what the installer will do without touching disk or network:

```bash
uvx --from llama-mcp-bridge llama-mcp-install --dry-run

```

Install, pull models, and wire into your MCP client:

```bash
uv tool install llama-mcp-bridge
llama-mcp-install --mode prebuilt -y --download-models
llama-mcp-install --configure-client cursor --apply   # also supports claude-code, cline, windsurf, zed, antigravity
llama-mcp-install --doctor

```

Or let your coding agent bootstrap itself via `llama-mcp-install --install-skill` (see [docs/installation.md](docs/installation.md) and [SKILL.md](skills/llama-mcp-setup/SKILL.md)).

![Install & Preset Inventory Demo](https://github.com/OakHell/llama-mcp-bridge/releases/download/demo-assets/setup.gif)
> **Hardware-tiered setup and deduplicated preset inventory.**  
> `llama-mcp-install` probes GPU and system RAM tiers, generates inspectable `bridge.ini` and `models.ini` configs, and deduplicates shared GGUF weights across specialist presets via canonical symlinks.

## What It Deliberately Does *Not* Do

* **No autonomous model tool-calling by default:** Specialists have zero shell or network access; even optional `tools.ini` commands require `llama-mcp-tools register` (OS-level human authentication + HMAC-SHA256 digest), `[tools] custom_tools_enabled = true`, per-tool `enabled = true`, `allowed_presets` policy resolution, and runtime opt-in + consent for unsafe/write-capable commands (`shell=False`, built-in tool/renderer shadow blocking).
* **No silent cloud fallback:** Inference stays on local `127.0.0.1` `llama-server` unless you explicitly point it elsewhere.
* **No multi-node cluster orchestration:** Built for 6 GB–24 GB+ single-workstation and multi-GPU local rigs, not distributed data-center serving (use vLLM or TGI for that).
* **No opaque modelfiles or bloated session logs:** Everything lives in plain-text `bridge.ini` / `models.ini`, raw `@file` payloads are never saved to `session.json`, and registered secrets are scrubbed before disk writes.

![Secret Redaction Demo](https://github.com/OakHell/llama-mcp-bridge/releases/download/demo-assets/redaction.gif)
> **In-memory secret injection with deterministic egress and disk redaction.**  
> `secret_slices` isolates `.env` and key material inside an ephemeral `SecretVault` (`⟦SEC:1⟧`, `⟦SEC:2⟧`), accidental `.env` inclusions in `file_paths` trigger automatic eviction and capability penalties, and `llama-mcp-chat` scrubs secrets before writing `session.json`.

---

## Specialist Tools (`models.ini` Provided Presets)

| Preset | Role | Typical Use |
| :--- | :--- | :--- |
| `digest` | Fast extraction & summarisation | Log triage, structured JSON extraction, OOM fallback |
| `coder-fast` | Low-latency code edits | Quick single-file checks and completions |
| `coder` | General software engineering | Multi-hunk edits, refactoring, code review |
| `coder-long` | Long-context code analysis | Multi-file architecture & diff synthesis |
| `vision` | Fast OCR & UI inspection | Screenshots, diagrams, `.pdf`/`.svg` renders |
| `vision-deep` | Deep visual reasoning | Complex charts, multi-image comparison |
| `reasoner` | Step-by-step logic & math | Proofs, invariants, root-cause analysis |
| `analyst` | Thorough technical auditing | Edge-case analysis and specification checks |
| `generalist` | General-purpose local chat | Open-ended local Q&A |

![MCP Bridge Demo](https://github.com/OakHell/llama-mcp-bridge/releases/download/demo-assets/mcp.gif)
> **Standard MCP stdio transport with agency-free specialist tools.**  
> Exposes `ask_preset`, `search_files`, and `get_bridge_status` over JSON-RPC stdio so frontier coding agents can offload local analysis without granting shell or network access to local models.

## Hardware Tiers

| Tier | Typical Hardware | KV Cache (`K`/`V`) | `coder` / `coder-long` Context | Parallelism |
| :--- | :--- | :--- | :--- | :--- |
| `minimal` | `< 4 GB` VRAM / constrained RAM (`residency = stingy`) | `q4_0` / `q4_0` | 2K / 4K | 1 |
| `4gb` | `4 GB`–`< 6 GB` VRAM dGPUs/iGPUs/CPU (`LFM3`, `PrismML`, `residency = stingy`) | `q8_0` / `q8_0` | 4K / 8K | 1 |
| `6gb` | 6 GB GPUs / CPU fallback (`>=16 GB` RAM recommended) | `q4_0` / `q4_0` | 8K / 16K | 1 |
| `8gb` | 8 GB GPUs (e.g. RTX 3070) | `q8_0` / `q8_0` (`q4_0` long) | 16K / 32K | 1 |
| `12gb` | 12 GB GPUs (e.g. RTX 3060/4070) | `q8_0` / `q8_0` | 24K / 40K | 1 |
| `16gb` | 16 GB GPUs (e.g. RTX 4080 / M2 Pro 32GB) | `q8_0` / `q8_0` | 32K / 64K | 2 |
| `24gb+` | 24 GB+ GPUs (e.g. RTX 4090 / M2 Max 64GB) | `q8_0` / `q8_0` | 64K / 128K | 4 |

---

## Key Capabilities

See [FEATURES.md](FEATURES.md) for the complete capability matrix.

- **Hardware-Aware Sizing & Multi-GPU Routing:** GGUF v2/v3 header sizing across 6 attention/SSM architectures (`MHA`, `GQA`, `SWA`, `Hybrid SSM/Attention`, `DeepSeek MLA`, `KV-Shared Layers`), multi-GPU routing (`multi-server`, `combined`, `isolated`), and aligned live profiling (`llama-mcp-install --profile`) with RAM-spill tuning.
- **Model Management & Verification:** Zero-copy Ollama and LM Studio imports, canonical GGUF deduplication, and SHA-256 / Sigstore verified downloads.
- **Output Hygiene & Secret Redaction:** Deterministic `<think>` stripping, `.gitignore`-cascade discovery, `sandbox_root` containment, agency-free defaults with three-gate `tools.ini`, and `SecretVault` slice redaction with smuggling and multimodal egress defences.
- **Chat TUI & GUI Integration:** `llama-mcp-chat` TUI + `--ipc` JSON-lines mode and machine-readable GUI CLI/IPC schema ([docs/gui-integration-schema.json](docs/gui-integration-schema.json), [docs/gui-integration.md](docs/gui-integration.md)).

## Enterprise Control Plane

Enable multi-tenant isolation, quotas, tamper-evident configuration, and fleet observability with `--enterprise` (or `[bridge] enterprise_mode = true`):

- **Multi-Tenant Isolation & Quotas:** Use `--tenant <id>` to isolate `<workspace>/tenants/<id>` (`0o700`) and enforce per-tenant concurrency slots, rolling-window token budgets, and VRAM ceilings.
- **Tamper-Evident Config & Audit Chain:** Configure `[enterprise] integrity_mode = none | static | chained` for TOCTOU-safe pre-parse HMAC verification, append-only `audit_chain.jsonl` + `.head.json` anchoring, and `--min-integrity-mode` / `LLAMA_MCP_MIN_INTEGRITY_MODE` anti-downgrade quarantine.
- **Fleet Observability & Admin CLI:** Poll `/livez`, `/readyz`, and `/metrics/prometheus` (with `llama_mcp_chain_head_info` witness), and manage ledgers with `llama-mcp-admin` (`init-chain`, `verify-chain`, `audit-rewind`, `set-integrity-mode`).

See [docs/enterprise.md](docs/enterprise.md), [STABILITY.md](STABILITY.md), [FEATURES.md](FEATURES.md), and [docs/cli-and-troubleshooting.md](docs/cli-and-troubleshooting.md).

---

## Troubleshooting FAQ

1. **`--doctor` shows `Standby`:** Normal when `auto_spawn = true`; `llama-server` spawns lazily on the first tool call.
2. **New preset not listed in `get_bridge_status()`:** Call `ask_preset(preset="<name>", ...)` directly or run `llama-mcp-install --doctor`.
3. **VRAM OOM or cold-swap timeout:** Set `residency = stingy` or `fallback_on_oom = true` in `bridge.ini`, or lower `ctx-size` in `models.ini`.
4. **Windows `llama-server.exe` missing DLLs:** Re-run `llama-mcp-install --mode prebuilt -y` to co-locate companion CUDA runtime DLLs.
5. **macOS `codesign` / Gatekeeper block:** Ad-hoc sign with `codesign --force --deep --sign - <path/to/llama-server>`.

See [docs/cli-and-troubleshooting.md](docs/cli-and-troubleshooting.md) for detailed diagnostics.

## Documentation & License

- [docs/index.md](docs/index.md) · [docs/installation.md](docs/installation.md) · [docs/models-and-hardware.md](docs/models-and-hardware.md) · [docs/configuration.md](docs/configuration.md)
- [docs/tools-and-chat.md](docs/tools-and-chat.md) · [docs/cli-and-troubleshooting.md](docs/cli-and-troubleshooting.md) · [docs/enterprise.md](docs/enterprise.md) · [docs/gui-integration.md](docs/gui-integration.md)
- [ARCHITECTURE.md](ARCHITECTURE.md) · [STABILITY.md](STABILITY.md) · [ROADMAP.md](ROADMAP.md) · [TRACKER.md](TRACKER.md) · [SHIPPED.md](SHIPPED.md) · [FEATURES.md](FEATURES.md) · [SKILL.md](skills/llama-mcp-setup/SKILL.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)

MIT License: see [LICENSE](LICENSE).

<!-- mcp-name: io.github.OakHell/llama-mcp-bridge -->
