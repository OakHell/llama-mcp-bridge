"""Integrity policy evaluation and anti-downgrade ratchet."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from llama_mcp_bridge.builtin_tools import normalise_executable_name
from llama_mcp_bridge.signing import sign_bytes_hmac, verify_bytes_hmac

if TYPE_CHECKING:
    from llama_mcp_bridge.enterprise.audit import ChainedAuditLedger

__all__ = [
    "INTEGRITY_MODES",
    "TOOL_POLICY_MODES",
    "EnterpriseToolPolicy",
    "IntegrityPolicyError",
    "PolicyEvaluationResult",
    "evaluate_enterprise_tool_policy",
    "evaluate_integrity_policy",
    "normalise_integrity_mode",
    "parse_enterprise_tool_policy",
    "resolve_effective_integrity_mode",
]

INTEGRITY_MODES: tuple[str, ...] = ("none", "static", "chained")
TOOL_POLICY_MODES: tuple[str, ...] = ("inherit", "explicit_only", "disabled")
_MODE_RANK: dict[str, int] = {"none": 0, "static": 1, "chained": 2}


@dataclass(frozen=True)
class EnterpriseToolPolicy:
    """Org-wide custom-tool governance policy from ``[enterprise]``."""

    tool_policy: str = "inherit"
    allowed_tool_binaries: frozenset[str] = frozenset()
    blocked_tool_binaries: frozenset[str] = frozenset()


def _parse_binary_list(raw: str, field_name: str) -> frozenset[str]:
    items: set[str] = set()
    for part in raw.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        norm = normalise_executable_name(stripped)
        if not norm:
            raise ValueError(f"Invalid executable entry '{stripped}' in {field_name}.")
        items.add(norm)
    return frozenset(items)


def parse_enterprise_tool_policy(
    tool_policy: str = "inherit",
    *,
    allowed_tool_binaries: str = "",
    blocked_tool_binaries: str = "",
) -> EnterpriseToolPolicy:
    """Parse and normalise org-wide ``[enterprise]`` tool governance settings."""
    mode = (tool_policy or "inherit").strip().lower()
    if mode not in TOOL_POLICY_MODES:
        raise ValueError(f"Invalid tool_policy '{tool_policy}'; expected one of {TOOL_POLICY_MODES}.")
    return EnterpriseToolPolicy(
        tool_policy=mode,
        allowed_tool_binaries=_parse_binary_list(allowed_tool_binaries, "allowed_tool_binaries"),
        blocked_tool_binaries=_parse_binary_list(blocked_tool_binaries, "blocked_tool_binaries"),
    )


def evaluate_enterprise_tool_policy(
    policy: EnterpriseToolPolicy,
    command: str,
    *,
    requested_preset_access: str = "explicit_opt_in",
) -> tuple[bool, str, str]:
    """Evaluate *command* against *policy*, returning ``(allowed, effective_preset_access, reason)``."""
    if policy.tool_policy == "disabled":
        return False, "explicit_opt_in", "Custom tools are disabled org-wide by enterprise tool_policy=disabled."
    cmd_base = normalise_executable_name(command)
    if cmd_base in policy.blocked_tool_binaries:
        return False, "explicit_opt_in", f"Executable '{cmd_base}' is blocked by enterprise blocked_tool_binaries."
    if policy.allowed_tool_binaries and cmd_base not in policy.allowed_tool_binaries:
        return False, "explicit_opt_in", f"Executable '{cmd_base}' is not in enterprise allowed_tool_binaries."
    eff_access = "explicit_opt_in" if policy.tool_policy == "explicit_only" else requested_preset_access
    return True, eff_access, ""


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
