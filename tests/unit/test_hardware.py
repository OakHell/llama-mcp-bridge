"""Unit tests for multi-GPU hardware topology discovery and deduplication (F41)."""

from __future__ import annotations

from llama_mcp_bridge.hardware import (
    DeviceInfo,
    SystemProfile,
    deduplicate_devices,
    get_hardware_snapshot,
)


def test_deduplicate_devices_preserves_native_priority_and_backend_flags() -> None:
    cuda_card = DeviceInfo(
        device_id="cuda:0",
        name="NVIDIA GeForce RTX 4060",
        vendor="nvidia",
        backend="cuda",
        device_type="discrete",
        vram_total_mb=8192,
        vram_free_mb=7800,
        compute_score=2.0,
    )
    vk_dup = DeviceInfo(
        device_id="vulkan:0",
        name="NVIDIA GeForce RTX 4060",
        vendor="nvidia",
        backend="vulkan",
        device_type="discrete",
        vram_total_mb=8192,
        vram_free_mb=7800,
        compute_score=1.0,
    )
    arc_card = DeviceInfo(
        device_id="sycl:0",
        name="Intel Arc A770",
        vendor="intel",
        backend="sycl",
        device_type="discrete",
        vram_total_mb=16384,
        vram_free_mb=16000,
        compute_score=1.2,
    )
    deduped = deduplicate_devices([vk_dup, cuda_card, arc_card])
    assert len(deduped) == 2
    assert deduped[0].backend == "cuda"
    assert deduped[0].backends == ("cuda", "vulkan")
    assert deduped[1].backend == "sycl"


def test_hardware_snapshot_asymmetric_multi_gpu_properties() -> None:
    rtx = DeviceInfo("cuda:0", "RTX 4060", "nvidia", "cuda", "discrete", 8192, 7800, 2.0, ("cuda", "vulkan"))
    arc = DeviceInfo("sycl:0", "Intel Arc A770", "intel", "sycl", "discrete", 16384, 16000, 1.2, ("sycl",))
    prof = SystemProfile("linux", "x86_64", "nvidia", "RTX 4060", 8.0, "8.9", "ubuntu", "8gb")
    snap = get_hardware_snapshot(residency="moderate", profile=prof, devices=[rtx, arc])
    assert snap.has_multi_gpu is True
    assert snap.is_asymmetric_multi_gpu is True


def test_detect_devices_headless_ci_and_mocked_backends(monkeypatch) -> None:
    from unittest.mock import MagicMock

    from llama_mcp_bridge.hardware import detect_devices

    # 1. Headless CI: all vendor CLIs missing -> empty list, no crash
    monkeypatch.setattr("subprocess.run", MagicMock(side_effect=FileNotFoundError("no cli")))
    assert detect_devices() == []

    # 2. Mocked nvidia-smi + sycl-ls + vulkaninfo --summary with duplicate RTX
    def fake_run(cmd, **_kwargs):
        res = MagicMock(returncode=0)
        if cmd[0] == "nvidia-smi":
            res.stdout = "0, NVIDIA GeForce RTX 4060, 8192, 7800\n"
        elif cmd[0] == "sycl-ls":
            res.stdout = "[level_zero:gpu] Intel(R) Arc(TM) A770 Graphics\n"
        elif cmd[0] == "vulkaninfo":
            res.stdout = "deviceName = NVIDIA GeForce RTX 4060\ndeviceName = Intel(R) Arc(TM) A770 Graphics\n"
        return res

    monkeypatch.setattr("subprocess.run", fake_run)
    devs = detect_devices()
    assert len(devs) == 2
    assert devs[0].backend == "cuda"
    assert "vulkan" in devs[0].backends
    assert devs[1].backend == "sycl"
