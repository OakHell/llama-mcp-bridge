# Security Policy

## Supported Versions

Security fixes are applied to the latest `main` release line:

| Version | Supported |
| :--- | :--- |
| `1.14.x` | Yes |
| `1.13.x` | Critical fixes only |
| `< 1.13.0` | No |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately via GitHub Security Advisories at:
<https://github.com/OakHell/llama-mcp-bridge/security/advisories/new>

Include:
1. Affected version (`llama-mcp-install --version`) and OS/platform.
2. Reproduction steps or proof-of-concept.
3. Potential impact (e.g. archive extraction, MCP client config writes, `llama-server` subprocess invocation).

We aim to acknowledge reports within 72 hours and provide a remediation timeline once reproduced.

## Security Boundaries

### Sandbox & File Discovery
- **`sandbox_root` Containment (`sandbox.py`):** When `sandbox_root` is explicitly configured under `[bridge]` in `bridge.ini`, all file reads (`file_paths`, `image_paths`, `render_paths`, `audio_paths`, `gitignore_paths`), `search_files` queries, `inspect_mode` actions (`read_slice`, `list_dir`, `search_code`), and `output_path` writes (`resolve_safe_output_path()`) are strictly confined within `sandbox_root` with symlink escape protection and Windows drive-letter case normalisation; caller-supplied `sandbox_root` arguments can only narrow within the configured root. When `sandbox_root` is unset, `ask_preset` resolves relative paths against the current working directory and does not confine absolute `file_paths` to the workspace — set `[bridge] sandbox_root` in `bridge.ini` wherever strict containment is required.
- **Layered Ignore Precedence (`discovery.py`):** `build_ignore_matcher()` enforces `include` > `ignore` > `gitignore_paths` > `policy_root` `.gitignore` (stopping at `.git` or `sandbox_root` so parent `.gitignore` files outside the sandbox are never read). Structural `DEFAULT_IGNORES` (`.git`, `.venv`, `node_modules`, `__pycache__`) remain enforced even when matched by `include` patterns, and `<file path="...">` attributes/closing tags are escaped to prevent prompt-framing injection.

### Secret-Bearing File Redaction (`secrets.py`)
- **`secret_slices` & `⟦SEC:n⟧`:** `ask_preset(..., secret_slices=[...])` grants single-file, non-traversing read access (including out-of-sandbox or symlinked `.env`, `.pem`, `.key`, etc.) into an ephemeral `SecretVault`, injects `[SECRETS]...[/SECRETS]` for local inference only, and deterministically redacts all secret values and structural substrings from tool outputs using `⟦SEC:n⟧` with dictionary-free structural collision guards.
- **Automatic `file_paths` Eviction & Multimodal Suppression:** Passing secret-bearing files in `file_paths` automatically evicts them into `[SECRETS]`, forces `inspect_mode=False`, suspends `custom_tools`, suppresses multimodal file-write outputs (`output_audio`, `audio_output_path`, `output_image`, `image_output_path`, `render_paths`) when `secret_slices` are active or secrets are detected, emits an explicit penalty warning, and records `unsafe_secret_in_file_slice` in `AuditLogger`.
- **Hardened Extraction & Smuggling Detection:** Scans minified JSON multi-pair lines, splits inline comments into `(code, comment)` without discarding secrets in comments, applies Unicode `NFKC` + zero-width character normalization for smuggling detection, and filters standard PEM header/footer framing and short base64 padding lines.
- **Chat TUI (`chat_lite.py`):** `/secrets` registers slices in-memory and `session.json` is automatically scrubbed of registered secrets on disk.

### Optional Custom Tools (`custom_tools.py`)
- **Agency-Free Defaults:** Core MCP tools (`ask_preset`, `search_files`) do not expose shell execution or function-calling to local models.
- **Three-Gate `tools.ini` Containment & Capability Linting:** Optional `tools.ini` (`examples/tools.example.ini`) is uncurated and enforces three-gate opt-in (`[tools] custom_tools_enabled = true`, per-tool `enabled = true`, and explicit runtime opt-in), `shell=False` execution, stripped secret environment variables, canonical `resolve_sandbox_path()` containment, built-in curated tool/renderer shadow blocking (`builtin_tools.py`), static shell/inline-runner/WSL recursive capability classification (requiring `allow_write = true` + typed confirmation on `llama-mcp-tools register`), in-memory digest re-verification before execution, and session-cached runtime consent for model-initiated unsafe tool calls. On Windows, `.tools.hmac.key` and `.tools.reg.json` are ACL-restricted to the owning user (`icacls`); operators must ensure `--state-dir` is a private user-owned directory.

### Multi-Tenant & Audit Hardening
- `resolve_tenant_workspace` rejects symlinks before `chmod 0o700`, and `AuditLogger` stores 16-char SHA-256 hashes of `files_accessed` paths.
- `[enterprise]` multi-tenant isolation and audit logging have only been verified in automated tests and require independent security review prior to multi-tenant production deployment.

### Inference, Downloads & Releases
- **Local-Only Inference by Default:** `llama-server` binds to `127.0.0.1` unless explicitly configured otherwise in `bridge.ini`.
- **Archive & Download Verification:** Prebuilt `llama.cpp` archive extraction validates path traversal, symlink targets, uncompressed byte limits (`2 GiB`), and entry counts (`5,000`), and GGUF downloads verify Hugging Face `X-Linked-ETag` SHA-256 checksums when provided.
- **Signed Releases & SBOMs:** Tagged releases (`.github/workflows/release.yml`) publish Sigstore-signed wheels, sdists, and CycloneDX 1.5 SBOMs (`dist/sbom.cdx.json`).
