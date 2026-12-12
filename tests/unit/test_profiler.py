"""Unit tests for runtime offload profiler, spillover watchdog, and tuning advisor (F42-F44)."""

from __future__ import annotations

from pathlib import Path

from llama_mcp_bridge.hardware import DeviceInfo, SystemProfile, get_hardware_snapshot
from llama_mcp_bridge.installer import maybe_configure_multi_gpu
from llama_mcp_bridge.profiler import TelemetryStore, parse_stderr_offload


def test_parse_stderr_offload_and_cpu_mapped() -> None:
    stderr = (
        "llm_load_tensors: offloaded 24/32 layers to GPU\n"
        "llm_load_tensors: CPU_Mapped model buffer size = 1024.50 MiB\n"
    )
    obs = parse_stderr_offload(stderr, device_id="cuda:0")
    assert obs.offloaded_layers == 24
    assert obs.total_layers == 32
    assert obs.offload_ratio == 0.75
    assert obs.cpu_mapped_mb == 1024.5


def test_telemetry_store_ema_hysteresis_and_suppression(tmp_path: Path) -> None:
    t_path = tmp_path / "telemetry.json"
    store = TelemetryStore(t_path)
    obs = parse_stderr_offload(
        "offloaded 20/32 layers to GPU\nCPU_Mapped model buffer size = 768.00 MiB\n"
    )
    store.record_offload("coder", obs)
    store.record_timings("coder", {"prompt_per_second": 120.0, "predicted_per_second": 25.0, "prompt_n": 100, "predicted_n": 50})
    store.record_timings("coder", {"prompt_per_second": 140.0, "predicted_per_second": 30.0, "prompt_n": 100, "predicted_n": 50})
    # < 3 completions -> hysteresis suppresses alert
    assert store.evaluate_spillover_alerts() == []

    # 3rd completion -> chronic spillover alert triggers
    store.record_timings("coder", {"prompt_per_second": 130.0, "predicted_per_second": 28.0, "prompt_n": 100, "predicted_n": 50})
    alerts = store.evaluate_spillover_alerts()
    assert len(alerts) == 1
    assert alerts[0]["preset"] == "coder"

    # Intentional CPU / integrated preset -> suppressed
    suppressed = store.evaluate_spillover_alerts(
        presets_meta={"coder": {"execution_mode": "isolated", "backend": "cpu"}}
    )
    assert suppressed == []

    # Tuning recommendations & profile table
    recs = store.generate_tuning_recommendations()
    assert len(recs) == 1
    assert recs[0]["suggested_ngl"] == 20
    rows = store.format_profile_table()
    assert rows[0]["preset"] == "coder"
    assert rows[0]["completions"] == 3

    # Reload from atomic telemetry.json
    reloaded = TelemetryStore(t_path)
    assert reloaded.presets["coder"].completions == 3


def test_installer_maybe_configure_multi_gpu() -> None:
    rtx = DeviceInfo("cuda:0", "RTX 4060", "nvidia", "cuda", "discrete", 8192, 7800, 2.0)
    arc = DeviceInfo("sycl:0", "Intel Arc A770", "intel", "sycl", "discrete", 16384, 16000, 1.2)
    prof = SystemProfile("linux", "x86_64", "nvidia", "RTX 4060", 8.0, "8.9", "ubuntu", "8gb")
    snap = get_hardware_snapshot(residency="moderate", profile=prof, devices=[rtx, arc])
    assert maybe_configure_multi_gpu(snap, no_prompt=True, dry_run=True) == {}
    routing = maybe_configure_multi_gpu(snap, no_prompt=True, dry_run=False)
    assert routing["coder"]["execution_mode"] == "multi-server"
