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
    snap = get_hardware_snapshot(residency="stingy", profile=prof, devices=[])
    assert isinstance(snap, HardwareSnapshot)
    assert snap.tier == "8gb"
    assert snap.vram_gb == 8.0
    assert snap.gpu_vendor == "nvidia"
    assert snap.residency_models_max == 1
    assert snap.residency_idle_s > 0

    with pytest.raises(FrozenInstanceError):
        snap.tier = "12gb"  # type: ignore[misc]


def test_supervisor_all_exports_and_all_module_import_orders() -> None:
    """Every symbol in supervisor.__all__ exists and all package modules import cleanly in any order."""
    import pkgutil

    import llama_mcp_bridge

    for name in supervisor.__all__:
        assert hasattr(supervisor, name), f"Missing supervisor.__all__ export: {name}"

    modules = sorted(
        info.name
        for info in pkgutil.walk_packages(llama_mcp_bridge.__path__, prefix="llama_mcp_bridge.")
    )
    assert len(modules) > 10, f"Expected full package discovery, got {modules}"

    # 1. Standalone import of every module
    for mod in modules:
        res = subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Standalone import failed for {mod!r}: {res.stderr}"

    # 2. Forward and reverse sorted all-module import orders
    for label, ordered in (("forward", modules), ("reverse", list(reversed(modules)))):
        code = "; ".join(f"import {m}" for m in ordered)
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{label} all-module import failed: {res.stderr}"


def test_module_level_import_graph_is_strict_dag() -> None:
    """Runtime import graph of src/llama_mcp_bridge/ must be a strict DAG (zero cycles)."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent.parent / "src" / "llama_mcp_bridge"
    assert root.is_dir(), f"Expected package directory at {root}"

    def _is_type_checking_guard(test: ast.expr) -> bool:
        if isinstance(test, ast.Name):
            return test.id == "TYPE_CHECKING"
        if isinstance(test, ast.Attribute):
            return test.attr == "TYPE_CHECKING"
        return False

    def _collect_runtime_imports(stmts: list[ast.stmt], edges: set[str]) -> None:
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(node, ast.If) and _is_type_checking_guard(node.test):
                _collect_runtime_imports(node.orelse, edges)
                continue
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("llama_mcp_bridge"):
                edges.add(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("llama_mcp_bridge"):
                        edges.add(alias.name)
            for child_attr in ("body", "orelse", "finalbody"):
                child = getattr(node, child_attr, None)
                if isinstance(child, list):
                    _collect_runtime_imports(child, edges)
            for handler in getattr(node, "handlers", []):
                _collect_runtime_imports(handler.body, edges)

    graph: dict[str, set[str]] = {}
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root.parent).with_suffix("")
        mod = ".".join(rel.parts[:-1] if rel.name == "__init__" else rel.parts)
        tree = ast.parse(p.read_text(encoding="utf-8"))
        edges: set[str] = set()
        _collect_runtime_imports(tree.body, edges)
        graph[mod] = edges

    assert len(graph) > 10, f"Expected full package AST scan, got {len(graph)} modules"

    # DFS cycle detection with exact cycle paths (a -> b -> c -> a)
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=visited
    path: list[str] = []
    cycles: list[str] = []

    def dfs(v: str) -> None:
        state[v] = 1
        path.append(v)
        for w in sorted(graph.get(v, ())):
            if w not in graph:
                continue
            if state.get(w, 0) == 1:
                idx = path.index(w)
                cycles.append(" -> ".join([*path[idx:], w]))
            elif state.get(w, 0) == 0:
                dfs(w)
        path.pop()
        state[v] = 2

    for node_name in sorted(graph):
        if state.get(node_name, 0) == 0:
            dfs(node_name)

    assert cycles == [], f"Runtime import cycles detected: {cycles}"
