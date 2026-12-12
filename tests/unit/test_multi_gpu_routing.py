"""Unit tests for multi-GPU setup wizard and supervisor backend routing (F41b, F41c)."""

from __future__ import annotations

import pytest

from llama_mcp_bridge.hardware import DeviceInfo
from llama_mcp_bridge.models_cli import run_multi_gpu_wizard
from llama_mcp_bridge.supervisor import MultiServerPool, resolve_device_launch_args


def test_multi_gpu_wizard_no_prompt_role_specialized_routing() -> None:
    rtx = DeviceInfo("cuda:0", "RTX 4060", "nvidia", "cuda", "discrete", 8192, 7800, 2.0)
    arc = DeviceInfo("sycl:0", "Intel Arc A770", "intel", "sycl", "discrete", 16384, 16000, 1.2)
    routing = run_multi_gpu_wizard([rtx, arc], no_prompt=True)
    assert routing["coder"]["execution_mode"] == "multi-server"
    assert routing["coder"]["backend"] == "cuda"
    assert routing["coder"]["device"] == "cuda:0"
    assert routing["digest"]["backend"] == "sycl"
    assert routing["digest"]["device"] == "sycl:0"

    # Same-backend combined pooling & single-GPU isolated
    rtx2 = DeviceInfo("cuda:1", "RTX 4060", "nvidia", "cuda", "discrete", 8192, 7800, 2.0)
    combined = run_multi_gpu_wizard([rtx, rtx2], choice="2")
    assert combined["coder"]["execution_mode"] == "combined"
    assert "0.50,0.50" in combined["coder"]["tensor_split"]

    isolated = run_multi_gpu_wizard([rtx, arc], choice="3")
    assert isolated["coder"]["execution_mode"] == "isolated"


def test_resolve_device_launch_args_and_cross_backend_rejection() -> None:
    args, env = resolve_device_launch_args(backend="cuda", device="cuda:0", execution_mode="isolated")
    assert args == ["--device", "cuda:0"]
    assert env["CUDA_VISIBLE_DEVICES"] == "0"

    args_ts, _ = resolve_device_launch_args(backend="cuda", tensor_split="0.5,0.5", execution_mode="combined")
    assert args_ts == ["--tensor-split", "0.5,0.5"]

    with pytest.raises(ValueError, match="cross-native-backend"):
        resolve_device_launch_args(backend="cuda", device="sycl:0", tensor_split="0.5,0.5", execution_mode="combined")


def test_multi_server_pool_port_assignment_and_shutdown() -> None:
    pool = MultiServerPool(base_port=8081)
    p1 = pool.assign_port("cuda:0", device_id="cuda:0", vram_mb=8192)
    p2 = pool.assign_port("sycl:0", device_id="sycl:0", vram_mb=16384)
    assert p1 == 8081
    assert p2 == 8082
    assert pool.assign_port("cuda:0") == 8081
    assert pool.shutdown_all() == 2
    assert pool.get_pool("cuda:0") is None
