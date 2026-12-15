"""Rotating JSONL audit logger for MCP tool invocations."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

__all__ = ["AuditLogger"]


class AuditLogger:
    """Thread-safe rotating JSONL audit logger that excludes raw prompt payloads."""

    def __init__(
        self,
        log_path: Path | str,
        max_bytes: int = 10_485_760,
        backup_count: int = 5,
    ) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger(f"llama_mcp_bridge.audit.{id(self)}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        self._handler = RotatingFileHandler(
            self.log_path,
            maxBytes=max(1, max_bytes),
            backupCount=max(1, backup_count),
            encoding="utf-8",
        )
        self._handler.setFormatter(logging.Formatter("%(message)s"))
        self._logger.addHandler(self._handler)

    def record(
        self,
        *,
        request_id: str,
        workspace: str,
        tenant: str,
        tool: str,
        preset: str,
        input_text: str,
        files_accessed: list[str] | tuple[str, ...] = (),
        duration_ms: float,
        status: str,
        fallback_used: bool = False,
    ) -> dict[str, Any]:
        """Write a single JSONL audit record without storing raw prompt text."""
        input_sha256 = hashlib.sha256(input_text.encode("utf-8", errors="replace")).hexdigest()
        hashed_files = [
            hashlib.sha256(f.encode("utf-8", errors="replace")).hexdigest()[:16]
            for f in files_accessed
        ]
        entry: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "request_id": request_id,
            "workspace": workspace,
            "tenant": tenant,
            "tool": tool,
            "preset": preset,
            "input_sha256": input_sha256,
            "files_accessed": hashed_files,
            "duration_ms": round(duration_ms, 2),
            "status": status,
            "fallback_used": fallback_used,
        }
        self._logger.info(json.dumps(entry, sort_keys=True))
        return entry

    def record_custom_tool(
        self,
        *,
        tool_name: str,
        allowed: bool,
        exit_code: int | None = None,
        duration_ms: float = 0.0,
        workspace: str = "",
    ) -> dict[str, Any]:
        """Emit a structured ``custom_tool_exec`` audit event (never logging raw secrets)."""
        entry: dict[str, Any] = {
            "event": "custom_tool_exec",
            "tool": tool_name,
            "allowed": allowed,
            "exit_code": exit_code,
            "duration_ms": round(duration_ms, 2),
            "workspace": workspace,
        }
        self._logger.info(json.dumps(entry, sort_keys=True))
        return entry

    def record_unsafe_secret_usage(
        self,
        *,
        evicted_tokens: list[str],
        penalties: list[str],
        source: str = "file_slices",
        workspace: str = "",
    ) -> dict[str, Any]:
        """Emit an ``unsafe_secret_in_file_slice`` audit event (never logging raw secret values)."""
        entry: dict[str, Any] = {
            "event": "unsafe_secret_in_file_slice",
            "source": source,
            "evicted_tokens": list(evicted_tokens),
            "penalties": list(penalties),
            "workspace": workspace,
        }
        self._logger.info(json.dumps(entry, sort_keys=True))
        return entry

    def close(self) -> None:
        """Flush and close the underlying RotatingFileHandler."""
        self._handler.flush()
        self._handler.close()
        self._logger.removeHandler(self._handler)


class ChainedAuditLedger:
    """Append-only, signed hash-chained file-lifetime ledger."""

    def __init__(self, ledger_path: Path | str, signing_key: bytes) -> None:
        self.ledger_path = Path(ledger_path)
        self.head_path = self.ledger_path.with_suffix(".head.json")
        self._key = signing_key
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _compute_block_hash(seq: int, timestamp: str, prev_hash: str, event: str, payload_sha256: str) -> str:
        body = json.dumps(
            {
                "seq": seq,
                "timestamp": timestamp,
                "prev_hash": prev_hash,
                "event": event,
                "payload_sha256": payload_sha256,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(body).hexdigest()

    def _read_blocks(self) -> list[dict[str, Any]]:
        if not self.ledger_path.is_file():
            return []
        lines = [ln for ln in self.ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [json.loads(ln) for ln in lines]

    def append(self, event: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Append a signed block to the hash-chained ledger and update the signed head anchor."""
        from llama_mcp_bridge.enterprise.tenant import advisory_file_lock
        from llama_mcp_bridge.signing import sign_bytes_hmac

        with advisory_file_lock(self.ledger_path.with_suffix(".lock")):
            blocks = self._read_blocks()
            seq = len(blocks)
            prev_hash = blocks[-1]["block_hash"] if blocks else ("0" * 64)
            timestamp = datetime.now(UTC).isoformat()
            payload_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
            payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
            block_hash = self._compute_block_hash(seq, timestamp, prev_hash, event, payload_sha256)
            signature = sign_bytes_hmac(block_hash.encode("utf-8"), self._key)
            block: dict[str, Any] = {
                "seq": seq,
                "timestamp": timestamp,
                "prev_hash": prev_hash,
                "event": event,
                "payload_sha256": payload_sha256,
                "payload": payload,
                "block_hash": block_hash,
                "signature": signature,
            }
            with self.ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(block, sort_keys=True) + "\n")
            head_payload = json.dumps({"seq": seq, "block_hash": block_hash}, sort_keys=True)
            head_sig = sign_bytes_hmac(head_payload.encode("utf-8"), self._key)
            self.head_path.write_text(
                json.dumps({"seq": seq, "block_hash": block_hash, "signature": head_sig}, sort_keys=True),
                encoding="utf-8",
            )
        return block

    def verify_chain(self) -> tuple[bool, str]:
        """Verify genesis, prev_hash links, block hashes, signatures, and head anchor."""
        from llama_mcp_bridge.signing import verify_bytes_hmac

        try:
            blocks = self._read_blocks()
        except (OSError, json.JSONDecodeError) as exc:
            return False, f"Failed to read ledger: {exc}"

        if not blocks:
            if self.head_path.is_file():
                return False, "Ledger is empty/truncated while head anchor exists."
            return True, "empty"

        expected_prev = "0" * 64
        for idx, blk in enumerate(blocks):
            if not isinstance(blk, dict):
                return False, f"Invalid ledger block at index {idx}: expected JSON object"
            if blk.get("seq") != idx:
                return False, f"Sequence mismatch at index {idx}: got {blk.get('seq')}"
            if blk.get("prev_hash") != expected_prev:
                return False, f"Broken prev_hash link at seq {idx}"
            payload_bytes = json.dumps(blk.get("payload", {}), sort_keys=True).encode("utf-8")
            payload_sha = hashlib.sha256(payload_bytes).hexdigest()
            if payload_sha != blk.get("payload_sha256"):
                return False, f"Payload hash mismatch at seq {idx}"
            recomputed = self._compute_block_hash(
                idx,
                str(blk.get("timestamp", "")),
                expected_prev,
                str(blk.get("event", "")),
                payload_sha,
            )
            if recomputed != blk.get("block_hash"):
                return False, f"Block hash mismatch at seq {idx}"
            if not verify_bytes_hmac(recomputed.encode("utf-8"), str(blk.get("signature", "")), self._key):
                return False, f"Invalid block signature at seq {idx}"
            expected_prev = recomputed

        if not self.head_path.is_file():
            return False, "Missing signed head anchor."
        try:
            head = json.loads(self.head_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return False, f"Corrupt head anchor: {exc}"
        if not isinstance(head, dict):
            return False, "Corrupt head anchor: expected JSON object"
        head_payload = json.dumps({"seq": head.get("seq"), "block_hash": head.get("block_hash")}, sort_keys=True)
        if not verify_bytes_hmac(head_payload.encode("utf-8"), str(head.get("signature", "")), self._key):
            return False, "Invalid head anchor signature."
        if head.get("seq") != len(blocks) - 1 or head.get("block_hash") != expected_prev:
            return False, "Head anchor mismatch (possible tail truncation)."
        return True, "ok"
