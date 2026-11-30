# Changelog

## [1.1.1] - 2026-11-30

- **Fixed:** `migrate_models_layout()` now checks `ONLINE` status first (even with `--dry-run`) and migrates shared flat GGUF/`mmproj` files into canonical per-preset `models/<slug>/` directories with relative symlinks (falling back to hardlink/copy on Windows) in sibling `models/<peer-slug>/` directories.
- **Added:** `llama-mcp-bridge --stop` and `--status` lifecycle flags with strict `argparse` validation (`parse_args()`).

## [1.1.0] - 2026-11-30

- **Added (`F28`):** Configurable `system_prompt`, `show_thinking`, `modalities_in`, and `modalities_out` in `models.ini` (`[*]` and `[preset]`) with per-call overrides on `ask_preset` / `ask_batch` (`json_schema` forces `show_thinking = False`), `preset_metadata` in `get_bridge_status()`, direct `models.ini` pass-through, and targeted `WARNING` -> `INFO` log reclassification for bridge-owned keys.
- **Added (`F29`, `F30`):** Per-model `models/<slug>/` subdirectory layout for new downloads and Ollama imports, recursive `prune_unreferenced_models()` cleanup, and opt-in `llama-mcp-models migrate-layout [--dry-run]`.
- **Added (`F31`):** Ollama `projector` (`mmproj`) and `system` (`system_prompt`) layer extraction, plus GGUF header detection for `clip.has_vision_encoder`, `clip.has_audio_encoder`, and TTS architectures.
- **Fixed (`B26`):** Case-folded `mmproj` and shared-model path collision detection in `_run_doctor()`.

## [1.0.9] - 2026-11-30

- **Changed:** Switched `.github/workflows/release.yml` PyPI publishing to `pypa/gh-action-pypi-publish@release/v1` with OIDC Trusted Publishing (`permissions: id-token: write`, `environment: pypi`) for automatic PEP 740 provenance attestations (`C24`).
- **Fixed:** `_run_doctor()` in `installer.py` now displays raw configured preset names directly instead of prefixing them with `ask_` (`B25`), covered by `T35`.
- **Chore:** Increased `.github/dependabot.yml` `open-pull-requests-limit` to `15` with `minor`/`patch` grouping for `uv` and `github-actions`.

## [1.0.8] - 2026-11-29

- **Fixed:** Enforced the 5-static-tools-only MCP surface (`get_bridge_status`, `ask_preset`, `ask_batch`, `warmup_model`, `unload_model`) without dynamic `ask_<preset>` registration.
- **Fixed:** Hardened `LlamaSupervisor` health-first probing and fail-fast polling, `ModelLeaseTracker` multi-slot eviction, `ConfigParser(interpolation=None)` across all INI readers, `ResilientHttpClient` circuit-breaker handling, and `discovery.py` POSIX glob matching + `chunk_files_for_budget()`.
- **Fixed:** Hardened `hardware.py` PCI display filtering and Windows WMI GPU sorting, `client_config.py` JSONC protection and Zed `context_servers` support, `paths.py` workspace validation, `signing.py` Cosign v2+ verification, `gguf_header.py` tokenizer array skipping, and `ps_main()` `argparse` CLI flags.

## [1.0.1] - 2026-11-27

- **Fixed:** `LlamaSupervisor._start_server()` now passes `--host`, `--port`, `--models-preset`, `--models-dir`, and residency flags (`--models-max`, `--sleep-idle-seconds`) when auto-spawning `llama-server`, preventing `llama-server` from binding the default port `9931` with zero models instead of the configured `bridge.ini` endpoint.
- **Fixed:** `LlamaServerConfig` and `create_supervisor()` now forward `models_ini`, `models_dir`, and `residency` parameters to `_start_server()`.
- **Added:** Optional `models_max` and `sleep_idle_seconds` overrides in `bridge.ini` (`BridgeConfig` / `LlamaServerConfig`) to override tier+residency defaults.
- **Tests:** Added unit tests in `tests/test_supervisor_spawn_args.py` verifying CLI flags across `stingy`, `moderate`, and `snappy` residency profiles.
