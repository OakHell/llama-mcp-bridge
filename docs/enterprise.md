# Enterprise Mode (`--enterprise`)

> **Warning:** `--enterprise` (`E1`–`E12`) is verified by automated unit and chaos tests only and has **not yet been field-validated in a live multi-tenant production environment**.

## Current Capabilities (`E1`–`E12`)

- **`E3` Rotating JSONL Audit Logs (`enterprise/audit.py`):** Records `files_accessed` (16-char SHA-256 hashes, `S9`), `custom_tool_exec`, and `unsafe_secret_in_file_slice` (`S14` `file_paths` secret eviction penalties).
- **`E7` Health & Watchdog Probes:** `/livez`, `/readyz`, and `systemd` `sd_notify` watchdog integration.
- **`E11` Multi-Tenant Isolation:** Per-tenant workspace containment (`resolve_tenant_workspace` rejects symlinks before `chmod 0o700`, `S7`), `allowed_presets`, and `shared_models_dir`.
- **Signed Bundles & SBOMs:** Sigstore/Cosign release verification (`signing.py`).

## Roadmap Preview (`v1.13.0`)
- `E13`: Per-tenant concurrency, token & VRAM quotas (`enterprise/quotas.py`).
- `E14`: Policy-selectable anti-tamper & hash-chained file lifetime verification (`enterprise/policy.py`).
- `E15`: Fleet Prometheus exposition & chain-head witness.
- `E16`: `llama-mcp-admin` CLI, transaction rollback, and signed downgrade ceremony.
