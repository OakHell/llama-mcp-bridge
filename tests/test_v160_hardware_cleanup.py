"""Unit tests for v1.6.0 HardwareSnapshot, supervisor.__all__, and import-order safety."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import FrozenInstanceError

import pytest

from llama_mcp_bridge import supervisor
from llama_mcp_bridge.hardware import HardwareSnapshot, SystemProfile, get_hardware_snapshot


def test_hardware_snapshot_immutability_and_residency_resolution() -> None:
    """HardwareSnapshot is frozen and resolves residency_idle_s / residency_models_max consistently."""
    prof = SystemProfile(
        os_name="linux",
        arch="x86_64",
        gpu_vendor="nvidia",
        gpu_name="RTX 4060",
        vram_gb=8.0,
        compute_cap="sm_89",
        distro_family="debian",
        tier="8gb",
    )
    snap = get_hardware_snapshot(residency="stingy", profile=prof)
    assert isinstance(snap, HardwareSnapshot)
    assert snap.tier == "8gb"
    assert snap.vram_gb == 8.0
    assert snap.gpu_vendor == "nvidia"
    assert snap.residency_models_max == 1
    assert snap.residency_idle_s > 0

    with pytest.raises(FrozenInstanceError):
        snap.tier = "12gb"  # type: ignore[misc]


def test_supervisor_all_exports_and_bidirectional_import_order() -> None:
    """Every symbol in supervisor.__all__ exists and supervisor<->bridge import cleanly in both orders."""
    for name in supervisor.__all__:
        assert hasattr(supervisor, name), f"Missing supervisor.__all__ export: {name}"

    for order in (
        "import llama_mcp_bridge.supervisor, llama_mcp_bridge.bridge",
        "import llama_mcp_bridge.bridge, llama_mcp_bridge.supervisor",
    ):
        res = subprocess.run([sys.executable, "-c", order], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Import failed for {order!r}: {res.stderr}"
