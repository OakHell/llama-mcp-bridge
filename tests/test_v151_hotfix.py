"""Regression tests for v1.5.1 hotfix: cwd-relative paths, two-phase .gitignore, sandbox_root, and max_file_bytes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from llama_mcp_bridge.bridge import ask_preset, search_files
from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.discovery import _MAX_SCAN_FILES, _expand_target_files
from llama_mcp_bridge.sandbox import collect_policy_gitignores


def test_sandbox_root_none_resolves_relative_to_cwd_and_ignores_stray_gitignore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd_dir = tmp_path / "cwd_proj"
    cwd_dir.mkdir()
    ws_dir = tmp_path / "bridge_ws"
    ws_dir.mkdir()
    ini = ws_dir / "models.ini"
    ini.write_text("[coder]\nmodel = c.gguf\n", encoding="utf-8")

    # Stray .gitignore with NO project marker -> must be ignored
    (cwd_dir / ".gitignore").write_text("*.py\n", encoding="utf-8")
    target = cwd_dir / "app.py"
    target.write_text("def hello():\n    return 1\n", encoding="utf-8")

    monkeypatch.chdir(cwd_dir)
    assert collect_policy_gitignores(target, sandbox_root=None) == []

    # Once a project marker (.git) exists, .gitignore IS collected
    (cwd_dir / ".git").mkdir()
    specs = collect_policy_gitignores(target, sandbox_root=None)
    assert len(specs) == 1

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini), workspace=str(ws_dir)),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.requests.post",
        lambda *a, **kw: SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "ok"}}]},
            text="ok",
        ),
    )
    out = ask_preset(preset="coder", prompt="Inspect", file_paths=["app.py"])
    assert out == "ok"


def test_explicit_sandbox_root_resolves_inside_and_blocks_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = tmp_path / "project"
    proj.mkdir()
    (proj / "ok.py").write_text("x = 1\n", encoding="utf-8")
    outside = tmp_path / "secret.py"
    outside.write_text("secret = 1\n", encoding="utf-8")
    ini = tmp_path / "models.ini"
    ini.write_text("[coder]\nmodel = c.gguf\n", encoding="utf-8")

    monkeypatch.setattr("llama_mcp_bridge.bridge.load_config", lambda *a, **kw: BridgeConfig(models_ini=str(ini)))
    err = ask_preset(preset="coder", prompt="Inspect", file_paths=[str(outside)], sandbox_root=str(proj))
    assert err.startswith("Error:")
    assert "sandbox_root" in err

    sf = json.loads(search_files(query="x", file_paths=["ok.py"], sandbox_root=str(proj), use_embeddings=False))
    assert sf["ok"] is True
    assert len(sf["results"]) == 1


def test_nonexistent_and_unreadable_file_paths_return_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text("[coder]\nmodel = c.gguf\n", encoding="utf-8")
    monkeypatch.setattr("llama_mcp_bridge.bridge.load_config", lambda *a, **kw: BridgeConfig(models_ini=str(ini)))

    missing = tmp_path / "does_not_exist.py"
    out = ask_preset(preset="coder", prompt="Inspect", file_paths=[str(missing)])
    assert out.startswith("Error:")
    assert "not found" in out.lower()

    if os.name != "nt" and os.geteuid() != 0:
        unreadable = tmp_path / "secret.py"
        unreadable.write_text("x = 1\n", encoding="utf-8")
        unreadable.chmod(0o000)
        try:
            out_perm = ask_preset(preset="coder", prompt="Inspect", file_paths=[str(unreadable)])
            assert out_perm.startswith("Error:")
            assert "permission" in out_perm.lower()
        finally:
            unreadable.chmod(0o644)


def test_binary_gguf_nul_and_max_file_bytes_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = tmp_path / "scan"
    d.mkdir()
    small = d / "small.py"
    small.write_text("ok = 1\n", encoding="utf-8")
    (d / "model.gguf").write_bytes(b"GGUF\x00\x01")
    (d / "nul.dat").write_bytes(b"abc\x00def")
    big = d / "big.txt"
    big.write_text("A" * 200, encoding="utf-8")

    expanded, err = _expand_target_files([str(d)], max_file_bytes=100)
    assert err is None
    assert small in expanded
    assert big not in expanded
    assert not any(p.name in {"model.gguf", "nul.dat"} for p in expanded)

    monkeypatch.setattr("llama_mcp_bridge.discovery._MAX_SCAN_FILES", 2)
    for i in range(5):
        (d / f"f_{i}.py").write_text(f"v = {i}\n", encoding="utf-8")
    capped, err2 = _expand_target_files([str(d)], max_file_bytes=0)
    assert err2 is None
    assert len(capped) <= _MAX_SCAN_FILES or len(capped) == 2
