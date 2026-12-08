# Models & Hardware

## Canonical Model Storage

All downloaded or imported GGUF files live in `<models_dir>/canonical/<slug>/` with per-preset symlinks (or hardlinks/copies on Windows when symlinks are unavailable) under `<models_dir>/<preset>/`.

```bash
# List configured presets & status
llama-mcp-models list

# Add a preset from Hugging Face or a local GGUF
llama-mcp-models add my_coder --hf Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M --tune-mode conservative
llama-mcp-models add my_model --file /path/to/model.gguf --tune-mode approximate

# Zero-copy import from Ollama or LM Studio
llama-mcp-models import --import-ollama
llama-mcp-models --import-lmstudio ~/.lmstudio/models

# Migrate legacy 0.8.0 flat models/*.gguf layout
llama-mcp-models migrate-layout
```

## Multi-GPU Topology & `--configure-devices`

`hardware.py` probes NVIDIA (`nvidia-smi`), AMD (`rocm-smi` / sysfs), Intel (`sycl-ls` / DRM sysfs), Apple Silicon (`system_profiler`), and Vulkan (`vulkaninfo --summary`), deduplicating physical cards across native and Vulkan backends.

When `>= 2` GPUs are detected, `llama-mcp-install` automatically runs the multi-GPU routing wizard (re-run anytime with `llama-mcp-models --configure-devices [--no-prompt]`):
1. **Role-Specialized `multi-server`:** Pins latency-sensitive presets (`coder`, `coder-fast`) to high-compute GPUs (`cuda`) and large-context presets (`digest`, `reasoner`, `embed`) to high-VRAM GPUs (`vulkan` / `sycl`) on separate concurrent ports.
2. **Same-Backend Tensor-Split (`combined`):** Pools VRAM across homogeneous GPUs via `--tensor-split`.
3. **Single-GPU Pinning (`isolated`):** Pins all presets to a single primary GPU.
4. **Custom Per-Preset Assignment:** Maps individual presets to specific `backend` + `device` targets.

## GGUF Header Auto-Tuning & Runtime Profiling (`--profile` / `--tune`)

`gguf_header.py` inspects GGUF binary headers (architecture, context length, tensor counts, multimodal `mmproj` flags) to compute conservative `ctx-size` and `n-gpu-layers` defaults.

After `>= 3` completions, `profiler.py` records stderr GPU offload / `CPU_Mapped` spillover and `/v1/chat/completions` `timings` into `telemetry.json`:

```bash
llama-mcp-models --profile   # Per-preset offload ratios & CPU_Mapped spillover
llama-mcp-models --tune      # Concrete ngl / ctx-size / device routing recommendations
```
