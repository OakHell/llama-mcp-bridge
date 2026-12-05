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


def test_module_level_import_graph_is_strict_dag() -> None:
    """Module-level import graph of src/llama_mcp_bridge/ must be a strict DAG (zero cycles)."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "src" / "llama_mcp_bridge"
    graph: dict[str, set[str]] = {}
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root.parent).with_suffix("")
        mod = ".".join(rel.parts[:-1] if rel.name == "__init__" else rel.parts)
        tree = ast.parse(p.read_text(encoding="utf-8"))
        edges: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("llama_mcp_bridge"):
                edges.add(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("llama_mcp_bridge"):
                        edges.add(alias.name)
        graph[mod] = edges

    # Tarjan SCC
    idx: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []
    counter = [0]

    def dfs(v: str) -> None:
        idx[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in graph.get(v, ()):
            if w not in idx:
                dfs(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], idx[w])
        if low[v] == idx[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1 or v in graph.get(v, ()):
                sccs.append(comp)

    for node_name in graph:
        if node_name not in idx:
            dfs(node_name)

    assert sccs == [], f"Module-level import cycles detected: {sccs}"
