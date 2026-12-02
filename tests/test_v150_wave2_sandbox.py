"""Wave 2 tests for S11 sandbox_root containment, policy_root .gitignore, and layered ignore precedence."""

from __future__ import annotations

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
    assert _resolve_effective_sandbox_root(BridgeConfig(workspace=str(ws), models_ini=str(ini))) == ws.resolve()
    assert _resolve_effective_sandbox_root(BridgeConfig(models_ini=str(ini))) == ini.parent.resolve()
