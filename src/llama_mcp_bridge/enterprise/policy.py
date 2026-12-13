"""Integrity policy evaluation and anti-downgrade ratchet."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from llama_mcp_bridge.signing import sign_bytes_hmac, verify_bytes_hmac

if TYPE_CHECKING:
    from llama_mcp_bridge.enterprise.audit import ChainedAuditLedger

__all__ = [
    "INTEGRITY_MODES",
    "IntegrityPolicyError",
    "PolicyEvaluationResult",
    "evaluate_integrity_policy",
    "normalise_integrity_mode",
    "resolve_effective_integrity_mode",
]

INTEGRITY_MODES: tuple[str, ...] = ("none", "static", "chained")
_MODE_RANK: dict[str, int] = {"none": 0, "static": 1, "chained": 2}


class IntegrityPolicyError(RuntimeError):
    """Raised when an integrity policy or anti-downgrade ratchet check fails."""


@dataclass(frozen=True)
class PolicyEvaluationResult:
    """Outcome of evaluating integrity_mode against external floor and ratchet HWM."""

    effective_mode: str
    quarantined: bool
    reason: str = ""


def normalise_integrity_mode(mode: str | None) -> str:
    """Normalise and validate an integrity mode string."""
    val = (mode or "none").strip().lower()
    if val not in _MODE_RANK:
        raise ValueError(f"Invalid integrity_mode '{mode}'; expected one of {INTEGRITY_MODES}.")
    return val


def resolve_effective_integrity_mode(
    configured_mode: str,
    *,
    external_floor: str | None = None,
    ratchet_hwm: str | None = None,
) -> str:
    """Compute effective_mode = max(external_floor, configured_mode, ratchet_hwm)."""
    candidates = [normalise_integrity_mode(configured_mode)]
    if external_floor:
        candidates.append(normalise_integrity_mode(external_floor))
    if ratchet_hwm:
        candidates.append(normalise_integrity_mode(ratchet_hwm))
    return max(candidates, key=lambda m: _MODE_RANK[m])


def default_integrity_ratchet_path(base_dir: Path | None = None) -> Path:
    """Return the canonical integrity ratchet anchor path under *base_dir* (or config home)."""
    from llama_mcp_bridge.config import get_config_home

    return (base_dir if base_dir is not None else get_config_home()) / "integrity_ratchet.json"


def _read_ratchet_hwm(ratchet_path: Path, key: bytes) -> str | None:
    if not ratchet_path.is_file():
        return None
    try:
        data = json.loads(ratchet_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise IntegrityPolicyError(f"Corrupt integrity ratchet anchor at {ratchet_path}: expected JSON object")
        hwm = normalise_integrity_mode(str(data.get("hwm", "")))
        sig = str(data.get("signature", ""))
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise IntegrityPolicyError(f"Corrupt integrity ratchet anchor at {ratchet_path}: {exc}") from exc
    if not verify_bytes_hmac(hwm.encode("utf-8"), sig, key):
        raise IntegrityPolicyError(f"Invalid signature on integrity ratchet anchor at {ratchet_path}.")
    return hwm


def _write_ratchet_hwm(ratchet_path: Path, hwm: str, key: bytes) -> None:
    ratchet_path.parent.mkdir(parents=True, exist_ok=True)
    sig = sign_bytes_hmac(hwm.encode("utf-8"), key)
    ratchet_path.write_text(json.dumps({"hwm": hwm, "signature": sig}, sort_keys=True), encoding="utf-8")


def evaluate_integrity_policy(
    configured_mode: str,
    *,
    external_floor: str | None = None,
    ratchet_path: Path | None = None,
    key: bytes | None = None,
    signed_downgrade: bool = False,
    ledger: ChainedAuditLedger | None = None,
) -> PolicyEvaluationResult:
    """Evaluate integrity policy and enforce the anti-downgrade ratchet (fail-closed STANDBY)."""
    cfg_norm = normalise_integrity_mode(configured_mode)
    ext_norm = normalise_integrity_mode(external_floor) if external_floor else None
    hwm_norm: str | None = None

    if ratchet_path is not None and key is not None:
        try:
            hwm_norm = _read_ratchet_hwm(ratchet_path, key)
        except IntegrityPolicyError as exc:
            if ledger is not None:
                ledger.append("integrity_quarantine", {"reason": str(exc)})
            return PolicyEvaluationResult(effective_mode="chained", quarantined=True, reason=str(exc))

    effective = resolve_effective_integrity_mode(
        cfg_norm,
        external_floor=ext_norm,
        ratchet_hwm=None if signed_downgrade else hwm_norm,
    )

    if not signed_downgrade:
        if ext_norm is not None and _MODE_RANK[cfg_norm] < _MODE_RANK[ext_norm]:
            reason = f"Configured integrity_mode '{cfg_norm}' violates external floor '{ext_norm}'."
            if ledger is not None:
                ledger.append("integrity_downgrade_blocked", {"configured": cfg_norm, "floor": ext_norm})
            return PolicyEvaluationResult(effective_mode=effective, quarantined=True, reason=reason)
        if hwm_norm is not None and _MODE_RANK[cfg_norm] < _MODE_RANK[hwm_norm]:
            reason = f"Configured integrity_mode '{cfg_norm}' violates ratchet HWM '{hwm_norm}'."
            if ledger is not None:
                ledger.append("integrity_downgrade_blocked", {"configured": cfg_norm, "hwm": hwm_norm})
            return PolicyEvaluationResult(effective_mode=effective, quarantined=True, reason=reason)

    if ratchet_path is not None and key is not None and (
        hwm_norm is None or _MODE_RANK[effective] > _MODE_RANK[hwm_norm] or signed_downgrade
    ):
        _write_ratchet_hwm(ratchet_path, effective, key)

    return PolicyEvaluationResult(effective_mode=effective, quarantined=False)
