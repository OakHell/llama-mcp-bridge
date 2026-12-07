"""End-to-end workflow tests for multi-GPU topology, routing, profiling, and tuning."""

from __future__ import annotations

from pathlib import Path

from llama_mcp_bridge.hardware import DeviceInfo, SystemProfile, get_hardware_snapshot
from llama_mcp_bridge.models_cli import run_multi_gpu_wizard
from llama_mcp_bridge.profiler import TelemetryStore, parse_stderr_offload


def test_wf_multi_gpu_profiler_and_tuning_e2e(tmp_path: Path) -> None:
    rtx = DeviceInfo("cuda:0", "RTX 4060", "nvidia", "cuda", "discrete", 8192, 7800, 2.0)
    vk = DeviceInfo("vulkan:0", "Intel Arc A770", "intel", "vulkan", "discrete", 16384, 16000, 1.2)
    prof = SystemProfile("linux", "x86_64", "nvidia", "RTX 4060", 8.0, "8.9", "ubuntu", "8gb")
    snap = get_hardware_snapshot(residency="moderate", profile=prof, devices=[rtx, vk])
    assert snap.has_multi_gpu is True
    assert snap.is_asymmetric_multi_gpu is True

    routing = run_multi_gpu_wizard(snap.devices, no_prompt=True)
    assert routing["coder"]["backend"] == "cuda"
    assert routing["digest"]["backend"] == "vulkan"

    store = TelemetryStore(tmp_path / "telemetry.json")
    obs = parse_stderr_offload("offloaded 18/32 layers to GPU\nCPU_Mapped model buffer size = 1024.0 MiB\n")
    store.record_offload("digest", obs)
    for _ in range(3):
        store.record_timings("digest", {"prompt_per_second": 90.0, "predicted_per_second": 20.0})
    alerts = store.evaluate_spillover_alerts()
    assert len(alerts) == 1
    recs = store.generate_tuning_recommendations()
    assert recs[0]["suggested_ngl"] == 18
