# Model Management (`llama-mcp-models`)

The curated starter pack uses **7 GGUF models acting as 9 specialist presets**: on `8gb`–`16gb`, `coder`, `coder-long`, and `vision-deep` share `Qwen3.5-9B-UD-Q4_K_XL.gguf` (with `mmproj-BF16.gguf` attached for `vision-deep`), while `24gb+` swaps `coder-fast`, `coder`, and `coder-long` to `Qwen2.5-Coder-14B`.

## Listing & Inspecting Presets

```bash
llama-mcp-models list
llama-mcp-install --model-info coder
```

## Adding Custom Hugging Face or Local GGUF Models

```bash
llama-mcp-models add my-model --hf owner/repo:Q4_K_M --tune-mode conservative
llama-mcp-models add local-model --file /path/to/model.gguf
```

`--tune-mode conservative|approximate` inspects the GGUF v2/v3 header (`gguf_header.py`) to size KV caches and context windows for your detected VRAM/RAM. See [gguf-auto-tuning.md](gguf-auto-tuning.md).

## Zero-Copy Ollama Import & Two-Tier Canonical Layout

Import already-downloaded Ollama GGUF blobs (including `projector` / `mmproj` and `system` layers) into `models/canonical/<model-stem>/` with `models/<preset>/` symlinks without duplicating weights:

```bash
llama-mcp-install --import-ollama
llama-mcp-models --import-lmstudio   # --lmstudio-dir to override ~/.lmstudio/models
llama-mcp-models --prune-links list  # Remove broken/dangling symlinks in models/
```

Pass `--ollama-dir /path/to/ollama/models` to override the default `~/.ollama/models`.

To migrate existing flat `models/*.gguf` or `v1.1.1` layouts into the two-tier `models/canonical/<model-stem>/` + `models/<preset>/` symlink layout (flattening any chained symlinks; refuses while `llama-server` is `ONLINE`):

```bash
llama-mcp-models migrate-layout --dry-run
llama-mcp-models migrate-layout
```

## Removing & Pruning

```bash
llama-mcp-models remove my-model
llama-mcp-models --prune
```

`--prune` removes unreferenced `.gguf` files (case-insensitive, including `.GGUF`) and stale `.part` / `.gguf.tmp` partials (`include_partials=True`) in `models_dir`.

## Downloads & Verifying Curated URLs

```bash
llama-mcp-install --verify-models --no-cache
```

- **Disk-Space Preflight & Resume:** Downloads check free disk space against HEAD `Content-Length` (falling back to registry `size_gb`), validate HTTP `416` `Content-Range` headers before finalizing `.part` files, and retry transient chunk-read errors with exponential backoff.
- **SHA-256 & Size-Drift Checks:** On SHA-256 mismatch, the `.part` file is preserved as `<filename>.part.corrupt` for inspection. `--verify-models` flags >20% size drift from registry expectations.
