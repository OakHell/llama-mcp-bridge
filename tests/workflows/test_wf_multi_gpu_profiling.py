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


def test_f47_multi_gpu_effective_rig_and_preset_tier() -> None:
    from llama_mcp_bridge.presets import resolve_effective_preset_tier

    rtx = DeviceInfo("cuda:0", "RTX 4060", "nvidia", "cuda", "discrete", 8192, 7800, 2.0)
    vk = DeviceInfo("vulkan:0", "Intel Arc A770", "intel", "vulkan", "discrete", 16384, 16000, 1.2)
    prof = SystemProfile("linux", "x86_64", "nvidia", "RTX 4060", 8.0, "8.9", "ubuntu", "8gb")
    snap = get_hardware_snapshot(residency="moderate", profile=prof, devices=[rtx, vk])
    assert snap.tier == "16gb"
    assert snap.vram_gb == 16.0

    tier_cuda, draft_cuda = resolve_effective_preset_tier({"execution_mode": "multi-server", "backend": "cuda", "device": "cuda:0"}, snap)
    assert tier_cuda == "8gb"
    assert draft_cuda is False

    tier_vk, draft_vk = resolve_effective_preset_tier({"execution_mode": "multi-server", "backend": "vulkan", "device": "vulkan:0"}, snap)
    assert tier_vk == "16gb"
    assert draft_vk is True

    tier_comb, draft_comb = resolve_effective_preset_tier({"execution_mode": "combined"}, snap)
    assert tier_comb == "24gb+"
    assert draft_comb is True


def test_b27_five_pass_modality_permutative_profile(tmp_path: Path, capsys: object) -> None:
    import json
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.config import load_config
    from llama_mcp_bridge.diagnostics import (
        _make_synthetic_png_b64,
        _make_synthetic_wav_b64,
        _render_bar,
        _render_sparkline,
        expand_modality_permutations,
        run_profile_benchmark,
    )

    assert len(_make_synthetic_png_b64()) > 20
    assert len(_make_synthetic_wav_b64()) > 100
    assert len(_render_sparkline([10.0, 20.0, 30.0])) == 3
    assert len(_render_bar(5.0, 10.0, width=10)) == 10
    assert expand_modality_permutations(["text", "image"], ["text"]) == [("text", "text"), ("image", "text")]

    models_ini = tmp_path / "models.ini"
    models_ini.write_text(
        "[*]\n\n[vision]\nmodalities_in = text, image, audio\nmodalities_out = text, audio\n\n[embed]\nmodalities_in = text\nmodalities_out = embedding\n",
        encoding="utf-8",
    )
    bridge_ini = tmp_path / "bridge.ini"
    bridge_ini.write_text(f"[bridge]\nworkspace = {tmp_path}\nmodels_ini = {models_ini}\nport = 8080\n", encoding="utf-8")
    cfg = load_config(tmp_path)

    mock_sup = MagicMock()
    mock_sup.ensure_running.return_value = True

    def _fake_post(url: str, **kwargs: object) -> MagicMock:
        resp = MagicMock(status_code=200)
        if url.endswith("/v1/audio/speech"):
            resp.content = b"RIFF" + b"\x00" * 2048
        elif url.endswith("/v1/embeddings"):
            resp.json.return_value = {"data": [{"embedding": [0.1, 0.2]}]}
        else:
            resp.json.return_value = {
                "usage": {"completion_tokens": 12},
                "timings": {"predicted_per_second": 45.0},
                "choices": [{"message": {"content": "local benchmark ready"}}],
            }
        return resp

    with (
        patch("llama_mcp_bridge.diagnostics.LlamaSupervisor", return_value=mock_sup),
        patch("llama_mcp_bridge.diagnostics.requests.post", side_effect=_fake_post),
    ):
        rc = run_profile_benchmark(cfg, json_output=True, cooldown_s=0.0, quick=True, no_prompt=True)
    assert rc == 0
    out = capsys.readouterr().out  # type: ignore[attr-defined]
    payload = json.loads(out)
    assert payload["passes"] == 3
    assert len(payload["results"]) == 7
    assert all(r["ok"] for r in payload["results"])

    with (
        patch("llama_mcp_bridge.diagnostics.LlamaSupervisor", return_value=mock_sup),
        patch("llama_mcp_bridge.diagnostics.requests.post", side_effect=_fake_post),
        patch("sys.stdin.isatty", return_value=True),
        patch("llama_mcp_bridge.diagnostics._wait_with_idle_countdown", return_value=True),
        patch("llama_mcp_bridge.profiler.TelemetryStore.evaluate_spillover_alerts", return_value=[{"preset": "vision"}]),
    ):
        rc2 = run_profile_benchmark(cfg, json_output=False, cooldown_s=0.01, presets_filter=["vision"], quick=True, no_prompt=False)
    assert rc2 == 0
    txt_out = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "llama.cpp" in txt_out
    assert "detected" in txt_out
