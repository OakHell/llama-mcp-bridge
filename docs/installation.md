# Installation & Services

## Supported Platforms
- **Linux** (`x86_64`, `aarch64`): CUDA, ROCm, Vulkan, SYCL, CPU; `systemd --user` service.
- **macOS** (`arm64` Apple Silicon): Metal; `launchd` (`~/Library/LaunchAgents`) service.
- **Windows** (`x86_64`): CUDA, Vulkan, CPU; Task Scheduler / Windows service.
- **FreeBSD** (`amd64`): Vulkan / CPU (`llama-mcp-install --mode system-bin` or `source-system`); `rc.d` service.

## Installing from PyPI or Wheel

Using `uv` (recommended):

```bash
uv tool install llama-mcp-bridge
```

Or from a local release wheel:

```bash
uv tool install dist/llama_mcp_bridge-1.11.0-py3-none-any.whl
```

## Running the Installer

```bash
# Prebuilt llama-server binary + hardware-matched models.ini + starter downloads
llama-mcp-install --mode prebuilt -y

# Multi-GPU hosts (>= 2 GPUs) automatically launch the routing wizard;
# pass --no-prompt for deterministic role-specialized multi-server routing.
llama-mcp-install --mode prebuilt --no-prompt -y

# Configure an MCP client (claude-code, cursor, cline, windsurf, zed, antigravity)
llama-mcp-install --configure-client cursor --apply
```

### Build Modes (`--mode`)
- `prebuilt`: Downloads prebuilt `llama-server` release binaries (with Sigstore/Cosign verification unless `--no-verify-signature`).
- `source-hermetic`: Clones and builds `llama.cpp` in an isolated toolchain.
- `source-system`: Builds `llama.cpp` using system compilers/CMake.
- `system-bin`: Uses an existing `llama-server` on `PATH` (default for FreeBSD).

## Background Services (`--install-service`)

```bash
llama-mcp-install --install-service
```

- **Linux:** Installs `~/.config/systemd/user/llama-mcp-bridge.service` (`systemctl --user status llama-mcp-bridge`).
- **macOS:** Installs `~/Library/LaunchAgents/com.llama-mcp-bridge.plist` (`launchctl list`).
- **Windows:** Registers a scheduled task / background service.
- **FreeBSD:** Registers an `@reboot` crontab entry (requiring an absolute `llama_server_bin` path when `--install-service` is run with `dry_run=False`). Install `llama.cpp` via `pkg install llama.cpp` (or build from ports) and run `llama-mcp-install --mode system-bin`.
