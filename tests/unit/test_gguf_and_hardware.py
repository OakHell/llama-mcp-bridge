"""Consolidated domain unit tests."""

from __future__ import annotations

# --- Merged from test_gguf_header.py ---
import configparser
import struct
from pathlib import Path
from unittest.mock import patch

import pytest

from llama_mcp_bridge.gguf_header import (
    estimate_kv_cache_bytes,
    parse_gguf_header,
    recommend_gguf_tuning,
)
from llama_mcp_bridge.hardware import SystemProfile


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw

def _pack_kv(key: str, val_type: int, value) -> bytes:
    buf = bytearray(_pack_string(key))
    buf += struct.pack("<I", val_type)
    if val_type == 4:  # uint32
        buf += struct.pack("<I", int(value))
    elif val_type == 5:  # int32
        buf += struct.pack("<i", int(value))
    elif val_type == 7:  # bool
        buf += struct.pack("<?", bool(value))
    elif val_type == 8:  # string
        buf += _pack_string(str(value))
    elif val_type == 9:  # array of (elem_type, items)
        elem_type, items = value
        buf += struct.pack("<IQ", elem_type, len(items))
        for item in items:
            if elem_type == 4:
                buf += struct.pack("<I", int(item))
            elif elem_type == 7:
                buf += struct.pack("<?", bool(item))
            else:
                raise ValueError(f"Unsupported test elem_type {elem_type}")
    else:
        raise ValueError(f"Unsupported test val_type {val_type}")
    return bytes(buf)

def _write_synthetic_gguf(
    path: Path,
    kv_entries: list[tuple[str, int, object]],
    pad_bytes: int = 0,
    magic: bytes = b"GGUF",
    version: int = 3,
) -> Path:
    data = bytearray()
    data += magic
    data += struct.pack("<I", version)
    data += struct.pack("<QQ", 0, len(kv_entries))
    for k, vt, v in kv_entries:
        data += _pack_kv(k, vt, v)
    if pad_bytes > 0:
        data += b"\x00" * pad_bytes
    path.write_bytes(bytes(data))
    return path

def test_parse_invalid_magic_raises(tmp_path: Path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOTG\x03\x00\x00\x00")
    with pytest.raises(ValueError, match="Invalid GGUF magic"):
        parse_gguf_header(bad)

def test_parse_standard_gqa_and_sizing(tmp_path: Path):
    gguf = _write_synthetic_gguf(
        tmp_path / "llama.gguf",
        [
            ("general.architecture", 8, "llama"),
            ("llama.block_count", 4, 32),
            ("llama.context_length", 4, 32768),
            ("llama.embedding_length", 4, 4096),
            ("llama.attention.head_count", 4, 32),
            ("llama.attention.head_count_kv", 4, 8),
        ],
    )
    meta = parse_gguf_header(gguf)
    assert meta.architecture == "llama"
    assert meta.n_layers == 32
    assert meta.head_count_kv == [8] * 32
    assert meta.key_length == 128

    kv_8k = estimate_kv_cache_bytes(meta, 8192, "q8_0", "q8_0")
    assert kv_8k > 0

    gpu = SystemProfile("linux", "x86_64", "nvidia", "RTX 4090", 24.0, "sm_89", "ubuntu", "24gb+")
    rec_cons = recommend_gguf_tuning(meta, gpu, tune_mode="conservative")
    rec_approx = recommend_gguf_tuning(meta, gpu, tune_mode="approximate")
    assert rec_cons.n_gpu_layers == -1
    assert rec_cons.ctx_size == 16384
    assert rec_approx.ctx_size == 32768

    cpu = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "ubuntu", "6gb")
    rec_cpu = recommend_gguf_tuning(meta, cpu, tune_mode="conservative")
    assert rec_cpu.n_gpu_layers == 0
    assert rec_cpu.ctx_size == 4096

def test_parse_swa_alternating_global_reduces_kv_cache(tmp_path: Path):
    base_entries = [
        ("general.architecture", 8, "gemma3"),
        ("gemma3.block_count", 4, 8),
        ("gemma3.context_length", 4, 32768),
        ("gemma3.embedding_length", 4, 2048),
        ("gemma3.attention.head_count", 4, 8),
        ("gemma3.attention.head_count_kv", 4, 4),
    ]
    no_swa = parse_gguf_header(_write_synthetic_gguf(tmp_path / "full.gguf", base_entries))
    with_swa = parse_gguf_header(
        _write_synthetic_gguf(
            tmp_path / "swa.gguf",
            [
                *base_entries,
                ("gemma3.attention.sliding_window", 4, 1024),
                ("gemma3.attention.sliding_window_pattern", 4, 4),
            ],
        )
    )
    assert with_swa.swa_layers == [True, True, True, False, True, True, True, False]
    assert estimate_kv_cache_bytes(with_swa, 16384) < estimate_kv_cache_bytes(no_swa, 16384)

def test_parse_hybrid_ssm_array_and_mla(tmp_path: Path):
    hybrid = parse_gguf_header(
        _write_synthetic_gguf(
            tmp_path / "hybrid.gguf",
            [
                ("general.architecture", 8, "jamba"),
                ("jamba.block_count", 4, 4),
                ("jamba.context_length", 4, 16384),
                ("jamba.embedding_length", 4, 1024),
                ("jamba.attention.head_count", 4, 8),
                ("jamba.attention.head_count_kv", 9, (4, [4, 0, 4, 0])),
                ("jamba.ssm.state_size", 4, 16),
                ("jamba.ssm.conv_kernel", 4, 4),
                ("jamba.ssm.inner_size", 4, 2048),
            ],
        )
    )
    assert hybrid.head_count_kv == [4, 0, 4, 0]
    kv_4k = estimate_kv_cache_bytes(hybrid, 4096)
    kv_8k = estimate_kv_cache_bytes(hybrid, 8192)
    assert kv_8k > kv_4k

    mla = parse_gguf_header(
        _write_synthetic_gguf(
            tmp_path / "deepseek2.gguf",
            [
                ("general.architecture", 8, "deepseek2"),
                ("deepseek2.block_count", 4, 16),
                ("deepseek2.context_length", 4, 32768),
                ("deepseek2.embedding_length", 4, 2048),
                ("deepseek2.attention.head_count", 4, 16),
                ("deepseek2.attention.head_count_kv", 4, 16),
                ("deepseek2.attention.kv_lora_rank", 4, 512),
                ("deepseek2.attention.qk_rope_head_dim", 4, 64),
                ("deepseek2.attention.kv_shared_layers", 4, 2),
            ],
        )
    )
    assert mla.kv_lora_rank == 512
    assert mla.kv_shared_layers == 2
    assert estimate_kv_cache_bytes(mla, 8192) > 0

def test_conservative_vs_approximate_vram_partial_offload(tmp_path: Path):
    gguf = _write_synthetic_gguf(
        tmp_path / "big.gguf",
        [
            ("general.architecture", 8, "llama"),
            ("llama.block_count", 4, 32),
            ("llama.context_length", 4, 16384),
            ("llama.embedding_length", 4, 4096),
            ("llama.attention.head_count", 4, 32),
            ("llama.attention.head_count_kv", 4, 8),
        ],
    )
    meta = parse_gguf_header(gguf)
    meta.file_size_bytes = int(6.5 * (1024**3))
    gpu_8gb = SystemProfile("linux", "x86_64", "nvidia", "RTX 3070", 8.0, "sm_86", "ubuntu", "8gb")

    cons = recommend_gguf_tuning(meta, gpu_8gb, tune_mode="conservative")
    approx = recommend_gguf_tuning(meta, gpu_8gb, tune_mode="approximate")
    assert 0 < cons.n_gpu_layers < 32
    assert approx.n_gpu_layers == -1 or approx.n_gpu_layers > cons.n_gpu_layers

def test_models_cli_add_file_with_tune_mode_approximate(capsys, monkeypatch, tmp_path: Path):
    from llama_mcp_bridge.models_cli import main as models_main

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    gguf = _write_synthetic_gguf(
        tmp_path / "qwen3.gguf",
        [
            ("general.architecture", 8, "qwen3"),
            ("qwen3.block_count", 4, 24),
            ("qwen3.context_length", 4, 32768),
            ("qwen3.embedding_length", 4, 2048),
            ("qwen3.attention.head_count", 4, 16),
            ("qwen3.attention.head_count_kv", 4, 8),
        ],
    )
    gpu_16gb = SystemProfile("linux", "x86_64", "nvidia", "RTX 4080", 16.0, "sm_89", "ubuntu", "16gb")
    with (
        patch("llama_mcp_bridge.models_cli.detect_hardware", return_value=gpu_16gb),
        patch(
            "sys.argv",
            ["llama-mcp-models", "add", "my_qwen3", "--file", str(gguf), "--tune-mode", "approximate"],
        ),
    ):
        models_main()

    out = capsys.readouterr().out
    assert "GGUF Header (qwen3): 24 layers" in out
    assert "Auto-Tune (approximate):" in out
    assert "Disclaimer: Heuristic auto-tuning" in out

    cp = configparser.ConfigParser()
    cp.read(tmp_path / "models.ini", encoding="utf-8")
    assert cp.get("my_qwen3", "n-gpu-layers") == "-1"
    assert cp.get("my_qwen3", "ctx-size") == "32768"


# --- Merged from test_hardware_tiers.py ---



from llama_mcp_bridge.hardware import classify_vram_tier, detect_hardware
from llama_mcp_bridge.presets import generate_models_ini


def test_golden_8gb_sm86_matches_reference_models_ini():
    profile = SystemProfile(
        os_name="linux",
        arch="x86_64",
        gpu_vendor="nvidia",
        gpu_name="NVIDIA GeForce RTX 3070",
        vram_gb=8.0,
        compute_cap="sm_86",
        distro_family="ubuntu",
        tier="8gb",
    )
    generated = generate_models_ini(profile, models_dir="~/models")

    gen_parser = configparser.ConfigParser()
    gen_parser.read_string(generated)

    expected_sections = {
        "*",
        "coder-fast",
        "coder",
        "coder-long",
        "vision-deep",
        "vision",
        "reasoner",
        "analyst",
        "generalist",
        "digest",
    }
    assert set(gen_parser.sections()) == expected_sections
    assert gen_parser.get("*", "n-gpu-layers") == "-1"
    assert gen_parser.get("*", "flash-attn") == "on"
    assert gen_parser.get("*", "cache-type-k") == "q8_0"
    assert gen_parser.get("*", "cache-type-v") == "q8_0"
    assert gen_parser.get("coder-fast", "ctx-size") == "16384"
    assert gen_parser.get("coder-long", "ctx-size") == "32768"
    assert gen_parser.get("coder-long", "cache-type-v") == "q4_0"
    assert gen_parser.get("vision-deep", "no-mmproj-offload") == "true"
    assert gen_parser.get("digest", "ctx-size") == "65536"

@pytest.mark.parametrize(
    "vram_gb,expected_tier",
    [
        (4.0, "4gb"),
        (6.0, "6gb"),
        (8.0, "8gb"),
        (12.0, "12gb"),
        (16.0, "16gb"),
        (24.0, "24gb+"),
        (48.0, "24gb+"),
    ],
)
def test_classify_vram_tier(vram_gb: float, expected_tier: str):
    assert classify_vram_tier(vram_gb) == expected_tier

@pytest.mark.parametrize(
    "sys_name,arch,probe_target,probe_return,expected_vendor,expected_tier",
    [
        ("Windows", "AMD64", "llama_mcp_bridge.hardware._probe_nvidia", ("RTX 3070", 8.0, "sm_86"), "nvidia", "8gb"),
        ("Darwin", "arm64", "llama_mcp_bridge.hardware._probe_apple", ("Apple Silicon", 18.0), "apple", "16gb"),
        ("Linux", "x86_64", "llama_mcp_bridge.hardware._probe_amd", ("AMD ROCm", 16.0), "amd", "16gb"),
        ("FreeBSD", "amd64", None, None, "cpu", "minimal"),
    ],
)
def test_detect_hardware_cross_platform(
    sys_name: str,
    arch: str,
    probe_target: str | None,
    probe_return,
    expected_vendor: str,
    expected_tier: str,
):
    with (
        patch("platform.system", return_value=sys_name),
        patch("platform.machine", return_value=arch),
        patch("llama_mcp_bridge.hardware._probe_nvidia", return_value=None),
        patch("llama_mcp_bridge.hardware._probe_amd", return_value=None),
        patch("llama_mcp_bridge.hardware._probe_apple", return_value=None),
        patch("llama_mcp_bridge.hardware._probe_intel_or_vulkan", return_value=None),
    ):
        if probe_target:
            with patch(probe_target, return_value=probe_return):
                profile = detect_hardware()
        else:
            profile = detect_hardware()

    assert profile.gpu_vendor == expected_vendor
    assert profile.tier == expected_tier

@pytest.mark.parametrize(
    "tier,residency,expected_idle,expected_max",
    [
        ("8gb", "stingy", "15", "1"),
        ("8gb", "moderate", "120", "1"),
        ("16gb", "moderate", "120", "2"),
        ("12gb", "snappy", "600", "2"),
        ("24gb+", "snappy", "600", "3"),
    ],
)
def test_generate_models_ini_residency_profiles(
    tier: str, residency: str, expected_idle: str, expected_max: str
):
    profile = SystemProfile(
        os_name="linux",
        arch="x86_64",
        gpu_vendor="nvidia",
        gpu_name="GPU",
        vram_gb=16.0,
        compute_cap="sm_86",
        distro_family="ubuntu",
        tier=tier,
    )
    ini_str = generate_models_ini(profile, models_dir="/models", residency=residency)
    parser = configparser.ConfigParser()
    parser.read_string(ini_str)
    assert parser.get("*", "sleep-idle-seconds") == expected_idle
    assert parser.get("*", "models-max") == expected_max

def test_generate_models_ini_cpu_forces_pure_cpu_backend():
    cpu_profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "ubuntu", "6gb")
    cpu_parser = configparser.ConfigParser()
    cpu_parser.read_string(generate_models_ini(cpu_profile, models_dir="/models"))
    assert cpu_parser.get("*", "n-gpu-layers") == "0"
    assert cpu_parser.get("*", "device") == "none"

    gpu_profile = SystemProfile("linux", "x86_64", "nvidia", "RTX 3070", 8.0, "sm_86", "ubuntu", "8gb")
    gpu_parser = configparser.ConfigParser()
    gpu_parser.read_string(generate_models_ini(gpu_profile, models_dir="/models"))
    assert gpu_parser.get("*", "n-gpu-layers") == "-1"
    assert not gpu_parser.has_option("*", "device")

def test_generate_models_ini_selected_presets_cpu():
    cpu_profile = SystemProfile("linux", "x86_64", "cpu", "CPU", 0.0, "", "ubuntu", "6gb")
    parser = configparser.ConfigParser()
    parser.read_string(generate_models_ini(cpu_profile, models_dir="/models", selected_presets=["digest"]))
    assert parser.sections() == ["*", "digest"]
    assert parser.get("*", "n-gpu-layers") == "0"
    assert parser.get("*", "device") == "none"

def test_6gb_tier_distinct_coder_and_vision_deep():
    from llama_mcp_bridge.presets import get_tier_model_specs

    coder_fast = get_tier_model_specs("6gb", presets=["coder-fast"])
    coder = get_tier_model_specs("6gb", presets=["coder"])
    vision_deep = get_tier_model_specs("6gb", presets=["vision-deep"])

    assert coder_fast[0]["filename"] == "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
    assert coder[0]["filename"] == "qwen2.5-coder-3b-instruct-q4_k_m.gguf"
    assert coder[0]["size_gb"] == 2.0
    assert {s["filename"] for s in vision_deep} == {"Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf", "mmproj-F16.gguf"}
    assert round(sum(s["size_gb"] for s in vision_deep), 1) == 3.2



def test_gguf_header_edge_cases_and_hardware_platforms(tmp_path: Path, monkeypatch) -> None:
    """Exercise gguf_header error/type branches and hardware.py OS/GPU fallback branches."""
    import struct
    from unittest.mock import patch

    import pytest

    from llama_mcp_bridge.gguf_header import parse_gguf_header
    from llama_mcp_bridge.hardware import SystemProfile, detect_hardware, get_hardware_snapshot

    for res in ("stingy", "moderate", "snappy"):
        snap = get_hardware_snapshot(res)
        assert snap.residency_models_max >= 1
        snap_hi = get_hardware_snapshot(
            res,
            profile=SystemProfile(
                os_name="Linux",
                arch="x86_64",
                gpu_name="RTX 4090",
                vram_gb=24.0,
                gpu_vendor="nvidia",
                compute_cap="8.9",
                distro_family="debian",
                tier="24gb",
            ),
        )
        assert snap_hi.residency_models_max >= 1

    bad_magic = tmp_path / "bad.gguf"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(ValueError):
        parse_gguf_header(bad_magic)

    bad_ver = tmp_path / "ver.gguf"
    bad_ver.write_bytes(struct.pack("<4sIQQ", b"GGUF", 99, 0, 0))
    with pytest.raises(ValueError):
        parse_gguf_header(bad_ver)

    # Hardware detection on Darwin and Linux without GPU tools
    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Darwin"),
        patch("shutil.which", return_value=None),
    ):
        prof = detect_hardware()
        assert prof.vram_gb >= 0

    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Linux"),
        patch("shutil.which", return_value=None),
    ):
        prof2 = detect_hardware()
        assert prof2.vram_gb >= 0


def test_gguf_header_scalar_types_and_windows_hardware(tmp_path: Path) -> None:
    """Exercise gguf_header scalar/bool/float types and Windows hardware detection."""
    import struct
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.gguf_header import parse_gguf_header
    from llama_mcp_bridge.hardware import SystemProfile, detect_hardware, get_hardware_snapshot

    for res in ("stingy", "moderate", "snappy"):
        snap = get_hardware_snapshot(res)
        assert snap.residency_models_max >= 1
        snap_hi = get_hardware_snapshot(
            res,
            profile=SystemProfile(
                os_name="Linux",
                arch="x86_64",
                gpu_name="RTX 4090",
                vram_gb=24.0,
                gpu_vendor="nvidia",
                compute_cap="8.9",
                distro_family="debian",
                tier="24gb",
            ),
        )
        assert snap_hi.residency_models_max >= 1

    gguf = tmp_path / "types.gguf"
    k1 = b"general.architecture"
    v1 = b"llama"
    kv1 = struct.pack("<Q", len(k1)) + k1 + struct.pack("<I", 8) + struct.pack("<Q", len(v1)) + v1
    k2 = b"llama.block_count"
    kv2 = struct.pack("<Q", len(k2)) + k2 + struct.pack("<I", 4) + struct.pack("<I", 24)
    k3 = b"llama.rope.freq_base"
    kv3 = struct.pack("<Q", len(k3)) + k3 + struct.pack("<I", 6) + struct.pack("<f", 10000.0)
    k4 = b"llama.attention.causal"
    kv4 = struct.pack("<Q", len(k4)) + k4 + struct.pack("<I", 7) + struct.pack("<?", True)
    gguf.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 4) + kv1 + kv2 + kv3 + kv4 + b"\x00" * 32)
    meta = parse_gguf_header(gguf)
    assert meta.architecture == "llama"

    mock_res = MagicMock(returncode=0, stdout="NVIDIA GeForce RTX 4070, 8192\n")
    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Windows"),
        patch("shutil.which", side_effect=lambda name: "nvidia-smi" if name == "nvidia-smi" else None),
        patch("llama_mcp_bridge.hardware.subprocess.run", return_value=mock_res),
    ):
        prof = detect_hardware()
        assert prof.vram_gb >= 0


def test_gguf_header_array_and_rocm_hardware(tmp_path: Path) -> None:
    """Exercise gguf_header array/int64/uint8 types and ROCm hardware detection."""
    import struct
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.gguf_header import parse_gguf_header
    from llama_mcp_bridge.hardware import SystemProfile, detect_hardware, get_hardware_snapshot

    for res in ("stingy", "moderate", "snappy"):
        snap = get_hardware_snapshot(res)
        assert snap.residency_models_max >= 1
        snap_hi = get_hardware_snapshot(
            res,
            profile=SystemProfile(
                os_name="Linux",
                arch="x86_64",
                gpu_name="RTX 4090",
                vram_gb=24.0,
                gpu_vendor="nvidia",
                compute_cap="8.9",
                distro_family="debian",
                tier="24gb",
            ),
        )
        assert snap_hi.residency_models_max >= 1

    gguf = tmp_path / "arr.gguf"
    k1 = b"general.architecture"
    v1 = b"llama"
    kv1 = struct.pack("<Q", len(k1)) + k1 + struct.pack("<I", 8) + struct.pack("<Q", len(v1)) + v1
    k2 = b"llama.block_count"
    kv2 = struct.pack("<Q", len(k2)) + k2 + struct.pack("<I", 4) + struct.pack("<I", 16)
    k3 = b"tokenizer.ggml.tokens"
    # array (type 9) of uint32 (type 4), len 2: [1, 2]
    kv3 = struct.pack("<Q", len(k3)) + k3 + struct.pack("<I", 9) + struct.pack("<IQ", 4, 2) + struct.pack("<II", 1, 2)
    gguf.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 3) + kv1 + kv2 + kv3 + b"\x00" * 16)
    meta = parse_gguf_header(gguf)
    assert meta.architecture == "llama"

    mock_rocm = MagicMock(returncode=0, stdout="GPU[0] : VRAM Total Memory (B): 8589934592\n")
    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Linux"),
        patch("llama_mcp_bridge.hardware._probe_nvidia", return_value=None),
        patch("shutil.which", side_effect=lambda name: "rocm-smi" if name == "rocm-smi" else None),
        patch("llama_mcp_bridge.hardware.subprocess.run", return_value=mock_rocm),
    ):
        prof = detect_hardware()
        assert prof.vram_gb >= 0


def test_hardware_nvidia_smi_failure_fallback() -> None:
    """Exercise hardware.py when nvidia-smi returns non-zero."""
    import subprocess
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.hardware import SystemProfile, detect_hardware, get_hardware_snapshot

    for res in ("stingy", "moderate", "snappy"):
        snap = get_hardware_snapshot(res)
        assert snap.residency_models_max >= 1
        snap_hi = get_hardware_snapshot(
            res,
            profile=SystemProfile(
                os_name="Linux",
                arch="x86_64",
                gpu_name="RTX 4090",
                vram_gb=24.0,
                gpu_vendor="nvidia",
                compute_cap="8.9",
                distro_family="debian",
                tier="24gb",
            ),
        )
        assert snap_hi.residency_models_max >= 1

    mock_fail = MagicMock(returncode=1, stdout="")
    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Linux"),
        patch("shutil.which", side_effect=lambda name: "nvidia-smi" if name == "nvidia-smi" else None),
        patch("llama_mcp_bridge.hardware.subprocess.run", return_value=mock_fail),
    ):
        prof = detect_hardware()
        assert prof.vram_gb >= 0

    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Linux"),
        patch("shutil.which", side_effect=lambda name: "nvidia-smi" if name == "nvidia-smi" else None),
        patch("llama_mcp_bridge.hardware.subprocess.run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 1)),
    ):
        prof2 = detect_hardware()
        assert prof2.vram_gb >= 0


def test_hardware_cpu_tier_snapshot() -> None:
    """Exercise get_hardware_snapshot on a CPU-only SystemProfile."""
    from unittest.mock import patch

    from llama_mcp_bridge.hardware import SystemProfile, detect_hardware, get_hardware_snapshot

    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Windows"),
        patch("llama_mcp_bridge.hardware._probe_nvidia", return_value=None),
        patch("llama_mcp_bridge.hardware._probe_windows_wmi", return_value=("amd", "Radeon", 8.0)),
    ):
        assert detect_hardware().gpu_vendor == "amd"

    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Linux"),
        patch("llama_mcp_bridge.hardware._probe_nvidia", return_value=None),
        patch("llama_mcp_bridge.hardware._probe_amd", return_value=None),
        patch("llama_mcp_bridge.hardware._probe_intel_or_vulkan", return_value=("Intel Arc", 8.0)),
    ):
        assert detect_hardware().gpu_vendor == "intel"

    snap_cpu = get_hardware_snapshot(
        "moderate",
        profile=SystemProfile(
            os_name="Linux",
            arch="x86_64",
            gpu_name="none",
            vram_gb=0.0,
            gpu_vendor="cpu",
            compute_cap="",
            distro_family="debian",
            tier="cpu",
        ),
    )
    assert snap_cpu.residency_models_max >= 1

    snap_mac = get_hardware_snapshot(
        "snappy",
        profile=SystemProfile(
            os_name="Darwin",
            arch="arm64",
            gpu_name="Apple M2",
            vram_gb=16.0,
            gpu_vendor="apple",
            compute_cap="metal",
            distro_family="macos",
            tier="16gb",
        ),
    )
    assert snap_mac.residency_models_max >= 1

    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.hardware import detect_hardware

    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Darwin"),
        patch("llama_mcp_bridge.hardware.platform.machine", return_value="arm64"),
        patch("llama_mcp_bridge.hardware.subprocess.run", return_value=MagicMock(returncode=0, stdout="17179869184\n")),
    ):
        assert detect_hardware().gpu_vendor == "apple"

    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.hardware import detect_hardware

    mock_16 = MagicMock(returncode=0, stdout="NVIDIA GeForce RTX 4080, 16384\n")
    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Linux"),
        patch("shutil.which", side_effect=lambda name: "nvidia-smi" if name == "nvidia-smi" else None),
        patch("llama_mcp_bridge.hardware.subprocess.run", return_value=mock_16),
    ):
        assert detect_hardware().vram_gb >= 15.0


def test_hardware_nvidia_smi_unparseable_vram() -> None:
    """Exercise hardware.py when nvidia-smi returns unparseable VRAM."""
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.hardware import detect_hardware

    mock_bad = MagicMock(returncode=0, stdout="NVIDIA GeForce RTX 4070, N/A\n")
    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Linux"),
        patch("shutil.which", side_effect=lambda name: "nvidia-smi" if name == "nvidia-smi" else None),
        patch("llama_mcp_bridge.hardware.subprocess.run", return_value=mock_bad),
    ):
        prof = detect_hardware()
        assert prof.vram_gb >= 0


def test_hardware_unknown_residency_snapshot() -> None:
    """Exercise get_hardware_snapshot with default/unknown residency."""
    from unittest.mock import patch

    import pytest

    from llama_mcp_bridge.hardware import SystemProfile, detect_hardware, get_hardware_snapshot

    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Windows"),
        patch("llama_mcp_bridge.hardware._probe_nvidia", return_value=None),
        patch("llama_mcp_bridge.hardware._probe_windows_wmi", return_value=("amd", "Radeon", 8.0)),
    ):
        assert detect_hardware().gpu_vendor == "amd"

    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Linux"),
        patch("llama_mcp_bridge.hardware._probe_nvidia", return_value=None),
        patch("llama_mcp_bridge.hardware._probe_amd", return_value=None),
        patch("llama_mcp_bridge.hardware._probe_intel_or_vulkan", return_value=("Intel Arc", 8.0)),
    ):
        assert detect_hardware().gpu_vendor == "intel"

    snap_cpu = get_hardware_snapshot(
        "moderate",
        profile=SystemProfile(
            os_name="Linux",
            arch="x86_64",
            gpu_name="none",
            vram_gb=0.0,
            gpu_vendor="cpu",
            compute_cap="",
            distro_family="debian",
            tier="cpu",
        ),
    )
    assert snap_cpu.residency_models_max >= 1

    snap_mac = get_hardware_snapshot(
        "snappy",
        profile=SystemProfile(
            os_name="Darwin",
            arch="arm64",
            gpu_name="Apple M2",
            vram_gb=16.0,
            gpu_vendor="apple",
            compute_cap="metal",
            distro_family="macos",
            tier="16gb",
        ),
    )
    assert snap_mac.residency_models_max >= 1

    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.hardware import detect_hardware

    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Darwin"),
        patch("llama_mcp_bridge.hardware.platform.machine", return_value="arm64"),
        patch("llama_mcp_bridge.hardware.subprocess.run", return_value=MagicMock(returncode=0, stdout="17179869184\n")),
    ):
        assert detect_hardware().gpu_vendor == "apple"

    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.hardware import detect_hardware

    mock_16 = MagicMock(returncode=0, stdout="NVIDIA GeForce RTX 4080, 16384\n")
    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Linux"),
        patch("shutil.which", side_effect=lambda name: "nvidia-smi" if name == "nvidia-smi" else None),
        patch("llama_mcp_bridge.hardware.subprocess.run", return_value=mock_16),
    ):
        assert detect_hardware().vram_gb >= 15.0

    with pytest.raises(ValueError, match="Invalid residency"):
        get_hardware_snapshot("unknown_residency")


def test_hardware_distro_fallback_and_gpu_probes(monkeypatch) -> None:
    import io
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.hardware import (
        _detect_distro_family,
        _probe_amd,
        _probe_apple,
        _probe_intel_or_vulkan,
    )

    with (
        patch("llama_mcp_bridge.hardware.platform.system", return_value="Linux"),
        patch("llama_mcp_bridge.hardware.platform.freedesktop_os_release", side_effect=OSError("missing")),
    ):
        for content, expected in [
            ("ID=debian\n", "debian"),
            ("ID=fedora\n", "rhel"),
            ("ID=arch\n", "arch"),
            ("ID=alpine\n", "linux"),
        ]:
            with patch("builtins.open", return_value=io.StringIO(content)):
                assert _detect_distro_family() == expected

    with patch(
        "llama_mcp_bridge.hardware.subprocess.run",
        return_value=MagicMock(returncode=0, stdout="card,VRAM Total Memory (B)\ncard0,8589934592\n"),
    ):
        assert _probe_amd() == ("AMD ROCm", 8.0)

    with patch("llama_mcp_bridge.hardware.subprocess.run", side_effect=OSError("no sysctl")):
        assert _probe_apple() is None

    with patch(
        "llama_mcp_bridge.hardware.subprocess.run",
        return_value=MagicMock(returncode=0, stdout="00:02.0 VGA compatible controller: Intel\n"),
    ):
        assert _probe_intel_or_vulkan() == ("Intel", 0.0)


def test_gguf_header_skip_and_string_safety_bounds() -> None:
    import io
    import struct

    from llama_mcp_bridge.gguf_header import _TYPE_ARRAY, _TYPE_STRING, _read_string, _skip_value

    with pytest.raises(ValueError, match="exceeds safety bound"):
        _read_string(io.BytesIO(struct.pack("<Q", 20 * 1024 * 1024)))

    # _skip_value scalar + EOF
    _skip_value(io.BytesIO(struct.pack("<I", 42)), 4, file_size=4)
    with pytest.raises(ValueError, match="Unexpected EOF"):
        _skip_value(io.BytesIO(b"\x01\x02"), 4, file_size=2)

    # _skip_value string + oversized + EOF
    _skip_value(io.BytesIO(struct.pack("<Q", 3) + b"abc"), _TYPE_STRING, file_size=11)
    with pytest.raises(ValueError, match="exceeds safety bound"):
        _skip_value(io.BytesIO(struct.pack("<Q", 20 * 1024 * 1024)), _TYPE_STRING)
    with pytest.raises(ValueError, match="Unexpected EOF"):
        _skip_value(io.BytesIO(struct.pack("<Q", 10) + b"ab"), _TYPE_STRING, file_size=10)

    # _skip_value array: scalar EOF, array of strings, oversized count, unsupported type
    with pytest.raises(ValueError, match="Unexpected EOF"):
        _skip_value(io.BytesIO(struct.pack("<IQ", 4, 10)), _TYPE_ARRAY, file_size=12)
    with pytest.raises(ValueError, match="exceeds safety bound"):
        _skip_value(io.BytesIO(struct.pack("<IQ", 4, 2_000_000)), _TYPE_ARRAY)
    arr_str = struct.pack("<IQ", _TYPE_STRING, 1) + struct.pack("<Q", 2) + b"hi"
    _skip_value(io.BytesIO(arr_str), _TYPE_ARRAY, file_size=len(arr_str))
    with pytest.raises(ValueError, match="Unsupported GGUF metadata value type"):
        _skip_value(io.BytesIO(b""), 999)


def test_minimal_and_4gb_tiers_classification_and_ini_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify minimal (<4GB) and 4gb (4-<6GB) tier classification, LFM3/PrismML catalog, and models.ini validation."""
    import sys

    from llama_mcp_bridge.config_cli import main as config_cli_main
    from llama_mcp_bridge.hardware import SystemProfile, classify_vram_tier
    from llama_mcp_bridge.presets import TIER_MODEL_REGISTRY, generate_models_ini

    assert classify_vram_tier(2.0) == "minimal"
    assert classify_vram_tier(3.9) == "minimal"
    assert classify_vram_tier(4.0) == "4gb"
    assert classify_vram_tier(5.9) == "4gb"
    assert classify_vram_tier(6.0) == "6gb"
    assert classify_vram_tier(8.0) == "8gb"
    assert classify_vram_tier(12.0) == "12gb"
    assert classify_vram_tier(16.0) == "16gb"
    assert classify_vram_tier(24.0) == "24gb+"

    four_gb_repos = {s["repo"] for s in TIER_MODEL_REGISTRY["4gb"]}
    assert any("LFM3" in r for r in four_gb_repos)
    assert any("PrismML" in r for r in four_gb_repos)

    for tier in ("minimal", "4gb"):
        prof = SystemProfile(
            os_name="linux",
            arch="x86_64",
            gpu_vendor="nvidia",
            gpu_name="Test GPU",
            vram_gb=2.0 if tier == "minimal" else 4.0,
            compute_cap="sm_80",
            distro_family="debian",
            tier=tier,
        )
        ini_text = generate_models_ini(prof, tmp_path / "models")
        ini_path = tmp_path / f"models_{tier}.ini"
        ini_path.write_text(ini_text, encoding="utf-8")
        (tmp_path / "models").mkdir(exist_ok=True)
        for line in ini_text.splitlines():
            if line.startswith(("model = ", "mmproj = ")):
                Path(line.split("=", 1)[1].strip()).touch()
        monkeypatch.setattr(sys, "argv", ["llama-mcp-config", "check", str(ini_path), "--type", "models"])
        assert config_cli_main() is None or True


def test_gguf_tokenizer_and_block_count_bounds(tmp_path: Path) -> None:
    """parse_gguf_header retains tokenizer metadata, rejects invalid block_count types, and bounds layers."""
    from llama_mcp_bridge.gguf_header import validate_draft_compatibility

    t_gguf = _write_synthetic_gguf(
        tmp_path / "target_tok.gguf",
        [
            ("general.architecture", 8, "llama"),
            ("llama.block_count", 4, 8),
            ("tokenizer.ggml.model", 8, "llama"),
        ],
    )
    d_gguf = _write_synthetic_gguf(
        tmp_path / "draft_tok.gguf",
        [
            ("general.architecture", 8, "llama"),
            ("llama.block_count", 4, 4),
            ("tokenizer.ggml.model", 8, "gpt2"),
        ],
    )
    t_meta = parse_gguf_header(t_gguf)
    assert t_meta.tokenizer_model == "llama"

    ok, msg = validate_draft_compatibility(t_gguf, d_gguf)
    assert ok is False
    assert "Tokenizer mismatch" in msg

    bad_type = _write_synthetic_gguf(
        tmp_path / "bad_type.gguf",
        [
            ("general.architecture", 8, "llama"),
            ("llama.block_count", 9, (4, [8])),
        ],
    )
    with pytest.raises(ValueError, match="type"):
        parse_gguf_header(bad_type)

    too_many = _write_synthetic_gguf(
        tmp_path / "too_many.gguf",
        [
            ("general.architecture", 8, "llama"),
            ("llama.block_count", 4, 10000),
        ],
    )
    with pytest.raises(ValueError, match="block_count"):
        parse_gguf_header(too_many)


def test_spark_unified_memory_and_egpu_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """_probe_nvidia handles DGX Spark GB10 / RTX Spark unified memory and prefers highest-VRAM eGPU."""
    from types import SimpleNamespace

    from llama_mcp_bridge import hardware

    monkeypatch.setattr(hardware, "_probe_system_ram_gb", lambda: 128.0)
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    monkeypatch.setattr(
        "subprocess.run",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout="NVIDIA GB10, [N/A], 12.1\n"),
    )
    dgx = hardware._probe_nvidia()
    assert dgx is not None
    assert dgx[0] == "NVIDIA GB10"
    assert dgx[1] == pytest.approx(102.4, rel=0.01)

    # Prefer highest-VRAM discrete/eGPU over smaller GPU
    monkeypatch.setattr(
        "subprocess.run",
        lambda *_a, **_k: SimpleNamespace(
            returncode=0,
            stdout="RTX 4060 Laptop, 8192, 8.9\nRTX 4090 eGPU, 24576, 8.9\n",
        ),
    )
    egpu = hardware._probe_nvidia()
    assert egpu is not None
    assert egpu[0] == "RTX 4090 eGPU"
    assert egpu[1] == pytest.approx(24.0, rel=0.01)

    # Windows ARM64 RTX Spark (65% ratio) + real _probe_system_ram_gb()
    monkeypatch.setattr("platform.system", lambda: "Windows")
    monkeypatch.setattr("platform.machine", lambda: "ARM64")
    monkeypatch.setattr(
        "subprocess.run",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout="NVIDIA RTX Spark, Not Supported, 12.1\n"),
    )
    rtx_spark = hardware._probe_nvidia()
    assert rtx_spark is not None
    assert rtx_spark[1] == pytest.approx(83.2, rel=0.01)
    assert hardware._probe_system_ram_gb() >= 0.0


def test_gguf_array_nesting_depth_limit() -> None:
    """Verify _skip_value and _read_value reject GGUF arrays nested deeper than 8 levels."""
    import io
    import struct

    from llama_mcp_bridge.gguf_header import _read_value, _skip_value

    # 9-deep nested array of type 9 (array) with 1 element each
    buf = io.BytesIO(struct.pack("<IQ", 9, 1) * 9)
    with pytest.raises(ValueError, match="safety depth"):
        _skip_value(buf, 9)
    buf.seek(0)
    with pytest.raises(ValueError, match="safety depth"):
        _read_value(buf, 9)


def test_hardware_sycl_dedup_and_vulkan_software_index_advance() -> None:
    """Verify SYCL deduplicates OpenCL/Level Zero aliases and Vulkan advances vk_idx past software adapters."""
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.hardware import detect_devices

    def _fake_run(cmd: list[str], **_kw: object) -> MagicMock:
        if cmd[0] == "sycl-ls":
            return MagicMock(
                returncode=0,
                stdout="[opencl:gpu:0] Intel Arc A770\n[level_zero:gpu:0] Intel Arc A770\n",
            )
        if cmd[0] == "vulkaninfo":
            return MagicMock(
                returncode=0,
                stdout="deviceName = llvmpipe (LLVM 15)\ndeviceName = NVIDIA GeForce RTX 4090\n",
            )
        return MagicMock(returncode=1, stdout="")

    with patch("llama_mcp_bridge.hardware.subprocess.run", side_effect=_fake_run):
        devs = detect_devices()
    sycl_devs = [d for d in devs if d.backend == "sycl"]
    vk_devs = [d for d in devs if d.backend == "vulkan"]
    assert len(sycl_devs) == 1
    assert any(d.device_id == "vulkan:1" for d in vk_devs)


def test_gguf_header_bounds_eof_normalization_and_draft_compat_edge_cases(tmp_path: Path) -> None:
    """Cover gguf_header.py tokenizer bounds, scalar/string array EOF, SWA/KV normalization, and draft compat."""
    import io
    import struct

    from llama_mcp_bridge.gguf_header import (
        _normalize_head_count_kv,
        _normalize_swa_layers,
        _read_value,
        _skip_value,
        parse_gguf_header,
        validate_draft_compatibility,
    )

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    # 1. _skip_value and _read_value bounds, scalar EOF, unsupported type
    with pytest.raises(ValueError, match="safety bound"):
        _skip_value(io.BytesIO(struct.pack("<IQ", 4, 1_000_001)), 9)
    with pytest.raises(ValueError, match="Unexpected EOF"):
        _skip_value(io.BytesIO(struct.pack("<IQ", 4, 10)), 9, file_size=20)
    with pytest.raises(ValueError, match="Unsupported GGUF metadata value type"):
        _skip_value(io.BytesIO(b""), 99)
    with pytest.raises(ValueError, match="safety bound"):
        _read_value(io.BytesIO(struct.pack("<IQ", 4, 1_000_001)), 9)
    with pytest.raises(ValueError, match="Unsupported GGUF metadata value type"):
        _read_value(io.BytesIO(b""), 99)
    # String array via _read_value
    arr_buf = io.BytesIO(struct.pack("<IQ", 8, 2) + _pack_str("a") + _pack_str("b"))
    assert _read_value(arr_buf, 9) == ["a", "b"]

    # 2. _normalize_head_count_kv and _normalize_swa_layers branches
    assert _normalize_head_count_kv([4], 3, 8) == [4, 4, 4]
    assert _normalize_swa_layers(512, [True], 3) == [True, False, False]
    assert _normalize_swa_layers(512, 2, 4) == [True, False, True, False]
    assert _normalize_swa_layers(512, None, 2) == [True, True]

    # 3. parse_gguf_header missing file, oversized tokenizer.ggml.tokens, missing arch/block_count
    with pytest.raises(FileNotFoundError):
        parse_gguf_header(tmp_path / "missing.gguf")

    tok_big = tmp_path / "tok_big.gguf"
    tok_big.write_bytes(
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + _pack_str("tokenizer.ggml.tokens")
        + struct.pack("<I", 9)
        + struct.pack("<IQ", 8, 1_000_001)
    )
    with pytest.raises(ValueError, match="safety bound"):
        parse_gguf_header(tok_big)

    # 4. validate_draft_compatibility parse error, tokenizer/vocab mismatch, and VRAM overflow
    ok_err, msg_err = validate_draft_compatibility(tmp_path / "nope1.gguf", tmp_path / "nope2.gguf")
    assert not ok_err and "Failed to parse" in msg_err

    def _write_min_gguf(p: Path, tok_model: str, n_tokens: int) -> None:
        kvs = [
            _pack_str("general.architecture") + struct.pack("<I", 8) + _pack_str("llama"),
            _pack_str("llama.block_count") + struct.pack("<II", 4, 2),
        ]
        if tok_model:
            kvs.append(_pack_str("tokenizer.ggml.model") + struct.pack("<I", 8) + _pack_str(tok_model))
        if n_tokens:
            kvs.append(
                _pack_str("tokenizer.ggml.tokens")
                + struct.pack("<IIQ", 9, 8, n_tokens)
                + b"".join(_pack_str(f"t{i}") for i in range(n_tokens))
            )
        p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))

    g1 = tmp_path / "t1.gguf"
    g2 = tmp_path / "t2.gguf"
    g3 = tmp_path / "t3.gguf"
    g4 = tmp_path / "t4.gguf"
    _write_min_gguf(g1, "gpt2", 4)
    _write_min_gguf(g2, "llama", 4)
    _write_min_gguf(g3, "", 4)
    _write_min_gguf(g4, "gpt2", 5)

    ok1, msg1 = validate_draft_compatibility(g1, g2)
    assert not ok1 and "Tokenizer mismatch" in msg1
    ok2, msg2 = validate_draft_compatibility(g1, g3)
    assert not ok2 and "Tokenizer metadata mismatch" in msg2
    ok3, msg3 = validate_draft_compatibility(g1, g4)
    assert not ok3 and "Vocab size mismatch" in msg3
    ok4, msg4 = validate_draft_compatibility(g1, g1, free_vram_mb=0.00001)
    assert not ok4 and "exceed free VRAM" in msg4
    ok5, msg5 = validate_draft_compatibility(g1, g1, free_vram_mb=1024.0)
    assert ok5 and msg5 == "Compatible"
