"""Consolidated domain unit tests."""

from __future__ import annotations

# --- Merged from test_v150_wave2_sandbox.py ---
from pathlib import Path

import pytest

from llama_mcp_bridge.bridge import ask_preset
from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.discovery import resolve_safe_output_path
from llama_mcp_bridge.sandbox import (
    SandboxViolationError,
    build_ignore_matcher,
    collect_policy_gitignores,
    resolve_sandbox_path,
)


def test_resolve_sandbox_path_rejects_traversal_and_symlink_escape(tmp_path: Path) -> None:
    sb = tmp_path / "sandbox"
    sb.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")

    inside = sb / "ok.txt"
    inside.write_text("hello", encoding="utf-8")
    assert resolve_sandbox_path("ok.txt", sb) == inside.resolve()

    with pytest.raises(SandboxViolationError):
        resolve_sandbox_path("../secret.txt", sb)

    link = sb / "escape_link.txt"
    link.symlink_to(outside)
    with pytest.raises(SandboxViolationError):
        resolve_sandbox_path(link, sb)

    # output_path writes also reject traversal and symlink escapes
    with pytest.raises(ValueError):
        resolve_safe_output_path("../secret.txt", sb)
    with pytest.raises(ValueError):
        resolve_safe_output_path(str(link), sb)

def test_ask_preset_enforces_sandbox_root_on_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sb = tmp_path / "sandbox"
    sb.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("print('secret')\n", encoding="utf-8")
    ini = sb / "models.ini"
    ini.write_text("[coder]\nmodel = c.gguf\n", encoding="utf-8")

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini), sandbox_root=str(sb)),
    )
    out = ask_preset(preset="coder", prompt="Read", file_paths=[str(outside)])
    assert out.startswith("Error:")
    assert "sandbox_root" in out

def test_collect_policy_gitignores_stops_at_sandbox_root_and_git(tmp_path: Path) -> None:
    # .gitignore above sandbox_root must NEVER be collected
    (tmp_path / ".gitignore").write_text("*.above\n", encoding="utf-8")

    sb = tmp_path / "sandbox"
    sub = sb / "repo" / "pkg"
    sub.mkdir(parents=True)
    (sb / ".gitignore").write_text("*.sb\n", encoding="utf-8")
    (sb / "repo" / ".git").mkdir()
    (sb / "repo" / ".gitignore").write_text("*.repo\n", encoding="utf-8")
    (sub / ".gitignore").write_text("*.pkg\n", encoding="utf-8")

    specs = collect_policy_gitignores(sub, sb)
    anchors = [anchor for anchor, _ in specs]
    assert tmp_path.resolve() not in anchors
    assert sb.resolve() not in anchors  # stopped at .git inside sb/repo
    assert anchors == [(sb / "repo").resolve(), sub.resolve()]

def test_build_ignore_matcher_precedence_layering(tmp_path: Path) -> None:
    sb = tmp_path / "sandbox"
    sb.mkdir()
    (sb / ".gitignore").write_text("*.log\n", encoding="utf-8")
    ext_ig = sb / "extra.ignore"
    ext_ig.write_text("*.tmp\n", encoding="utf-8")

    log_f = sb / "app.log"
    tmp_f = sb / "cache.tmp"
    ign_f = sb / "secret.key"
    inc_f = sb / "keep.log"
    for f in (log_f, tmp_f, ign_f, inc_f):
        f.write_text("x", encoding="utf-8")

    matcher = build_ignore_matcher(
        sandbox_root=sb,
        use_gitignore=True,
        gitignore_paths=[str(ext_ig)],
        ignore=["*.key"],
        include=["keep.log"],
    )
    assert matcher(log_f, False) is True
    assert matcher(tmp_f, False) is True
    assert matcher(ign_f, False) is True
    assert matcher(inc_f, False) is False  # include overrides .gitignore

def test_resolve_effective_sandbox_root_hierarchy(tmp_path: Path) -> None:
    from llama_mcp_bridge.config import _resolve_effective_sandbox_root

    ws = tmp_path / "ws"
    ws.mkdir()
    sb = tmp_path / "sb"
    sb.mkdir()
    ini = tmp_path / "sub" / "models.ini"
    ini.parent.mkdir()
    ini.write_text("", encoding="utf-8")

    assert _resolve_effective_sandbox_root(BridgeConfig(sandbox_root=str(sb), workspace=str(ws))) == sb.resolve()
    assert _resolve_effective_sandbox_root(BridgeConfig(workspace=str(ws), models_ini=str(ini))) == Path.cwd().resolve()


# --- Merged from test_v151_hotfix.py ---
import json
import os
from types import SimpleNamespace

from llama_mcp_bridge.bridge import search_files
from llama_mcp_bridge.discovery import _MAX_SCAN_FILES, _expand_target_files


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



def test_sandbox_gitignore_and_oserror_edge_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise sandbox.py OSError guards in _load_gitignore_lines, find_confirmed_project_root, and collect_policy_gitignores."""
    from llama_mcp_bridge import sandbox

    gi = tmp_path / ".gitignore"
    gi.write_text("*.log\n", encoding="utf-8")
    monkeypatch.setattr(Path, "read_text", lambda *_a, **_k: (_ for _ in ()).throw(OSError("perm")))
    assert sandbox._load_gitignore_lines(gi) is None

    monkeypatch.setattr(Path, "resolve", lambda *_a, **_k: (_ for _ in ()).throw(OSError("res")))
    assert sandbox.find_confirmed_project_root(tmp_path) is None
    assert sandbox.collect_policy_gitignores(tmp_path, sandbox_root=None) == []
