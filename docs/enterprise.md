# Enterprise Control Plane (`--enterprise`)

`llama-mcp-bridge` provides a `1.x`-stable enterprise control plane activated via `--enterprise` or `[bridge] enterprise_mode = true`.

## 1. Multi-Tenant Isolation & Quotas
- Pass `--tenant <id>` (with `--enterprise` or `[bridge] enterprise_mode = true`) to set `config.tenant` for per-tenant quota accounting. For strict filesystem and backend isolation, configure separate workspaces (or `resolve_tenant_workspace()`), explicit `sandbox_root` paths, and dedicated backend API keys per tenant.
- `TenantQuotaManager` (`enterprise/quotas.py`) enforces thread-safe per-tenant:
  - **Active concurrency** (`max_concurrent_requests`),
  - **Rolling-window token budgets** (`max_tokens_per_window`),
  - **VRAM ceilings** (`max_vram_mb`).

## 2. Integrity Policy & Hash-Chained Ledger
- Configure `[bridge] integrity_mode = none | static | chained`:
  - `static`: Verifies detached HMAC signatures over raw `bridge.ini` and `[custom_tools]` policy bytes **before** parsing (TOCTOU-safe).
  - `chained`: Enforces `static` verification plus an append-only, signed hash-chained ledger (`audit_chain.jsonl` + `.head.json`).
- **Anti-Downgrade Ratchet:** `effective_mode = max(--min-integrity-mode / LLAMA_MCP_MIN_INTEGRITY_MODE, bridge.ini[integrity_mode], ratchet_hwm)`. Unauthorised downgrades fail closed into `STANDBY` quarantine.

## 3. `llama-mcp-admin` CLI
- `llama-mcp-admin init-chain` — Initialise a signed genesis block and head anchor.
- `llama-mcp-admin verify-chain` — Verify genesis, `prev_hash` links, payload hashes, signatures, and head anchor.
- `llama-mcp-admin audit-rewind` — Reverse-walk blocks from head to genesis.
- `llama-mcp-admin set-integrity-mode <none|static|chained>` — Verify the chain, update the ratchet anchor, and record a signed transition block.
- `llama-mcp-admin --break-glass-reset-integrity` — Reset a locked/corrupted ratchet anchor (requires interactive TTY confirmation or `--recovery-token`), writing a persistent warning marker.

## 4. Fleet Prometheus Witness (`/metrics/prometheus`)
- `/metrics/prometheus` exposes standard Prometheus text format including `llama_mcp_chain_head_info{seq="...",block_hash="..."} 1` (external witness against local tail truncation), `llama_mcp_integrity_mode`, and per-tenant quota gauges.
