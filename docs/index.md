# `llama-mcp-bridge` Documentation

`llama-mcp-bridge` is a local-first MCP server and stateful chat TUI that brokers bounded context, multimodal rendering, hybrid search, and sandboxed tooling to local `llama-server` (`llama.cpp`) instances.

## Guides

1. **[Installation & Services](installation.md)** — Cross-platform setup (Linux, macOS, Windows, FreeBSD), wheel installation, and `systemd` / `launchd` / `rc.d` / Windows service management.
2. **[Models & Hardware](models-and-hardware.md)** — Canonical `models/canonical/<slug>/` storage, Ollama/LM Studio zero-copy import, multi-GPU topology & `--configure-devices`, GGUF header sizing, and `--profile` / `--tune`.
3. **[Configuration Reference](configuration.md)** — Complete `bridge.ini`, `models.ini`, and optional uncurated `tools.ini` reference verified against `config.py` and `examples/*.ini`.
4. **[MCP Tools & Chat TUI](tools-and-chat.md)** — The 5 static MCP tools (`get_bridge_status`, `ask_preset`, `search_files`, `warmup_model`, `unload_model`), `secret_slices` (`⟦SEC:n⟧`), `file_paths` eviction penalties, `custom_tools`, and `llama-mcp-chat` (`[DICT]`, `/ctx`, `/tools`, `/secrets`).
5. **[CLI & Troubleshooting](cli-and-troubleshooting.md)** — Complete CLI reference (`llama-mcp-bridge`, `llama-mcp-install`, `llama-mcp-ps`, `llama-mcp-models`, `llama-mcp-config`, `llama-mcp-chat`), `--doctor`, `--selftest`, spillover watchdog, and error classification.
6. **[Enterprise Mode](enterprise.md)** — Opt-in `E1`–`E12` enterprise features (`AuditLogger`, `unsafe_secret_in_file_slice`, `/livez`/`/readyz`, multi-tenant isolation) and `v1.13.0` control-plane roadmap preview.
7. **[Complete Feature Reference](../FEATURES.md)** — Exhaustive capability matrix across all subsystems.

## Quickstart

```bash
uv tool install llama-mcp-bridge
llama-mcp-install --mode prebuilt -y
llama-mcp-install --doctor
```
