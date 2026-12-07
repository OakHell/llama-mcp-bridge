# Security Policy

## Supported Versions

Security fixes are applied to the latest `main` release line:

| Version | Supported |
| --- | --- |
| `1.5.x` | Yes |
| `1.4.x` | Critical fixes only |
| `< 1.4.0` | No |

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

- **`S11` `sandbox_root` Containment (`sandbox.py`):** All file reads (`file_paths`, `image_paths`, `render_paths`, `audio_paths`, `gitignore_paths`), `search_files` queries, `inspect_mode` actions (`read_slice`, `list_dir`, `search_code`), and `output_path` writes (`resolve_safe_output_path()`) are validated against `sandbox_root` (defaulting to `workspace` or `models_ini.parent`) with symlink escape protection and Windows drive-letter case normalisation.
- **`S13` Custom Tools Containment (`custom_tools.py`):** Optional `tools.ini` (`examples/tools.example.ini`) is uncurated and enforces three-gate opt-in (`[custom_tools] enabled = true`, per-tool `enabled = true`, and explicit runtime opt-in), `shell=False` execution, stripped secret environment variables, and canonical workspace path containment.
- **`S14` Secret-Bearing File Redaction (`secrets.py`):** `ask_preset(..., secret_slices=[...])` grants single-file, non-traversing read access (including out-of-sandbox or symlinked `.env`, `.pem`, `.key`, etc.) into an ephemeral `SecretVault`, injects `[SECRETS]...[/SECRETS]` for local inference only, and deterministically redacts all secret values and structural substrings from tool outputs using `⟦SEC:n⟧` with dictionary-free structural collision guards. Passing secret-bearing files in `file_paths` automatically evicts them into `[SECRETS]`, forces `inspect_mode=False` and suspends `custom_tools` for that turn, emits an explicit penalty warning, and records `unsafe_secret_in_file_slice` in `AuditLogger`. In `llama-mcp-chat`, `/secrets` registers slices and `session.json` is automatically scrubbed of registered secrets on disk.
- **Layered Ignore Precedence:** `build_ignore_matcher()` enforces `include` > `ignore` > `gitignore_paths` > `policy_root` `.gitignore` (stopping at `.git` or `sandbox_root` so parent `.gitignore` files outside the sandbox are never read).
- `[enterprise]` multi-tenant isolation (`E11`) and audit logging (`E3`) have only been verified in automated tests and require independent security review prior to multi-tenant production deployment.
- **File Discovery & Prompt Framing:** Structural `DEFAULT_IGNORES` (`.git`, `.venv`, `node_modules`, `__pycache__`) remain enforced even when matched by `include` patterns (`S6`), and `<file path="...">` attributes/closing tags are escaped to prevent prompt-framing injection (`S8`).
- **Multi-Tenant & Audit Hardening:** `resolve_tenant_workspace` rejects symlinks before `chmod 0o700` (`S7`), and `AuditLogger` stores 16-char SHA-256 hashes of `files_accessed` paths (`S9`).

- **Local-only inference by default:** `llama-server` binds to `127.0.0.1` unless explicitly configured otherwise in `bridge.ini`.
- **Agency-free specialist tools:** MCP tools (`ask_preset`, `ask_batch`, etc.) do not expose shell execution or function-calling to the local model; file and image access is brokered by the Python bridge within `.gitignore` and character budgets.
- **Archive & download verification:** Prebuilt `llama.cpp` archive extraction validates path traversal, symlink targets, uncompressed byte limits (`2 GiB`), and entry counts (`5,000`), and GGUF downloads verify Hugging Face `X-Linked-ETag` SHA-256 checksums when provided.
- **Signed Releases & SBOMs:** Tagged releases (`.github/workflows/release.yml`) publish Sigstore-signed wheels, sdists, and CycloneDX 1.5 SBOMs (`dist/sbom.cdx.json`).
