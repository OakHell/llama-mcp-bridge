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


def test_multi_gpu_effective_rig_and_preset_tier() -> None:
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


def test_five_pass_modality_permutative_profile(tmp_path: Path, capsys: object) -> None:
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
    out = capsys.readouterr().out  # type: ignore[attr-defined]  # -- dynamic runtime/platform-specific attribute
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
    txt_out = capsys.readouterr().out  # type: ignore[attr-defined]  # -- dynamic runtime/platform-specific attribute
    assert "llama.cpp" in txt_out
    assert "detected" in txt_out


def test_draft_model_compatibility_verify_and_pruning(tmp_path: Path, capsys: object) -> None:
    import json
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.config import get_models_ini_snapshot, load_config
    from llama_mcp_bridge.gguf_header import validate_draft_compatibility
    from llama_mcp_bridge.models_cli import run_verify_draft
    from llama_mcp_bridge.presets import prune_unreferenced_models

    models_dir = tmp_path / "models"
    canon_t = models_dir / "canonical" / "coder-7b"
    canon_d = models_dir / "canonical" / "coder-0.5b"
    canon_t.mkdir(parents=True)
    canon_d.mkdir(parents=True)
    t_file = canon_t / "coder-7b.gguf"
    d_file = canon_d / "coder-0.5b.gguf"
    t_file.write_bytes(b"GGUF" + b"\x00" * 64)
    d_file.write_bytes(b"GGUF" + b"\x00" * 32)

    models_ini = tmp_path / "models.ini"
    models_ini.write_text(
        f"[*]\n\n[coder]\nmodel = {t_file}\ndraft-model = {d_file}\ndraft-max = 8\n",
        encoding="utf-8",
    )
    bridge_ini = tmp_path / "bridge.ini"
    bridge_ini.write_text(f"[bridge]\nworkspace = {tmp_path}\nmodels_dir = {models_dir}\nmodels_ini = {models_ini}\nport = 8080\n", encoding="utf-8")

    snap = get_models_ini_snapshot(models_ini)
    assert snap.presets["coder"].draft_model == str(d_file)
    assert snap.presets["coder"].draft_max == 8

    # Pruning keeps referenced draft-model
    pruned = prune_unreferenced_models(models_ini, models_dir)
    assert d_file.exists()
    assert d_file.name not in pruned

    t_meta = MagicMock(file_size_bytes=4_000_000_000, raw_kv={"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["a", "b"]})
    d_meta_ok = MagicMock(file_size_bytes=400_000_000, raw_kv={"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["a", "b"]})
    d_meta_bad = MagicMock(file_size_bytes=400_000_000, raw_kv={"tokenizer.ggml.model": "llama", "tokenizer.ggml.tokens": ["a", "b"]})

    with patch("llama_mcp_bridge.gguf_header.parse_gguf_header", side_effect=[t_meta, d_meta_bad]):
        ok, msg = validate_draft_compatibility(t_file, d_file)
        assert ok is False
        assert "Tokenizer mismatch" in msg

    cfg = load_config(tmp_path)
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"timings": {"draft_n": 20, "draft_n_accepted": 15, "predicted_per_second": 88.5}}
    with (
        patch("llama_mcp_bridge.gguf_header.parse_gguf_header", side_effect=[t_meta, d_meta_ok]),
        patch("requests.post", return_value=ok_resp),
    ):
        rc = run_verify_draft(cfg, "coder", json_output=True)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]  # -- dynamic runtime/platform-specific attribute
    assert payload["acceptance_pct"] == 75.0


def test_prework_kv_cache_and_recall_bench(tmp_path: Path, capsys: object) -> None:
    import json
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.config import load_config
    from llama_mcp_bridge.models_cli import run_bench

    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[*]\n\n[digest]\nmodel = /tmp/digest.gguf\n", encoding="utf-8")
    bridge_ini = tmp_path / "bridge.ini"
    bridge_ini.write_text(f"[bridge]\nworkspace = {tmp_path}\nmodels_ini = {models_ini}\nport = 8080\n", encoding="utf-8")
    cfg = load_config(tmp_path)

    def _fake_post(url: str, **kwargs: object) -> MagicMock:
        msg = kwargs["json"]["messages"][0]["content"]  # type: ignore[index]  # -- test indexes dynamically typed JSON/dict payload
        resp = MagicMock(status_code=200)
        resp.json.return_value = {
            "choices": [{"message": {"content": f"Ack {msg}"}}],
            "timings": {"predicted_per_second": 64.0},
        }
        return resp

    with patch("requests.post", side_effect=_fake_post):
        rc = run_bench(cfg, preset="digest", json_output=True)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]  # -- dynamic runtime/platform-specific attribute
    assert payload["results"][0]["recall_pct"] == 100.0
    assert (tmp_path / "telemetry.json").is_file()
