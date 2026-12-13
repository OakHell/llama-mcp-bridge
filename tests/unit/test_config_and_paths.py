"""Consolidated domain unit tests."""

from __future__ import annotations

# --- Merged from test_v160_ini_snapshot.py ---
import os
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from llama_mcp_bridge.config import (
    IniSnapshot,
    PresetSpec,
    get_models_ini_snapshot,
    invalidate_models_ini_snapshot,
)
from llama_mcp_bridge.presets import resolve_preset_metadata


def test_ini_snapshot_caches_by_mtime_ns_and_rebuilds_on_edit(tmp_path: Path) -> None:
    """Repeated get_models_ini_snapshot() returns the same instance until models.ini changes."""
    invalidate_models_ini_snapshot()
    ini = tmp_path / "models.ini"
    ini.write_text("[*]\nctx-size = 4096\n\n[digest]\nmodel = a.gguf\n", encoding="utf-8")

    snap1 = get_models_ini_snapshot(ini)
    snap2 = get_models_ini_snapshot(ini)
    assert snap1 is snap2

    # Edit file and bump mtime_ns + size
    ini.write_text("[*]\nctx-size = 8192\n\n[digest]\nmodel = b.gguf\n", encoding="utf-8")
    st = ini.stat()
    os.utime(ini, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    snap3 = get_models_ini_snapshot(ini)
    assert snap3 is not snap1
    assert snap3.presets["digest"].model_path == "b.gguf"
    assert snap3.presets["digest"].ctx_size == 8192

def test_ini_snapshot_and_preset_spec_are_immutable_and_inherit_defaults(tmp_path: Path) -> None:
    """PresetSpec and IniSnapshot are frozen and inherit [*] defaults, system-prompt-file, and modalities."""
    invalidate_models_ini_snapshot()
    prompt_file = tmp_path / "sys.txt"
    prompt_file.write_text("From file prompt.", encoding="utf-8")

    ini = tmp_path / "models.ini"
    ini.write_text(
        "[*]\n"
        "ctx-size = 4096\n"
        "fallback-preset = digest\n"
        "embeddings-preset = embed\n"
        "show_thinking = true\n"
        "\n"
        "[digest]\n"
        "model = digest.gguf\n"
        f"system-prompt-file = {prompt_file.name}\n"
        "modalities_in = text\n"
        "modalities_out = text\n"
        "\n"
        "[vision]\n"
        "model = vision.gguf\n"
        "system-prompt = Inline vision.\n"
        "modalities_in = text,image\n"
        "modalities_out = text\n"
        "ctx-size = 16384\n"
        "\n"
        "[embed]\n"
        "model = embed.gguf\n"
        "embeddings = true\n"
        "modalities_out = embedding\n",
        encoding="utf-8",
    )

    snap = get_models_ini_snapshot(ini)
    assert isinstance(snap, IniSnapshot)
    digest_spec = snap.presets["digest"]
    assert isinstance(digest_spec, PresetSpec)
    assert digest_spec.system_prompt == "From file prompt."
    assert digest_spec.ctx_size == 4096
    assert digest_spec.show_thinking is True
    assert digest_spec.embeddings_preset == "embed"
    assert digest_spec.is_embedding_only is False

    vision_spec = snap.presets["vision"]
    assert vision_spec.system_prompt == "Inline vision."
    assert vision_spec.modalities_in == ("text", "image")
    assert vision_spec.modalities_out == ("text",)
    assert vision_spec.fallback_preset == "digest"
    assert vision_spec.ctx_size == 16384

    assert snap.presets["embed"].is_embedding_only is True

    # Self-exclusion on fallback_preset via resolve_preset_metadata
    digest_meta = resolve_preset_metadata(ini, "digest")
    assert digest_meta["fallback_preset"] is None

    with pytest.raises(FrozenInstanceError):
        snap.path = "mutated"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        digest_spec.ctx_size = 1234  # type: ignore[misc]
    with pytest.raises(TypeError):
        snap.presets["new"] = digest_spec  # type: ignore[index]

def test_invalidate_models_ini_snapshot_forces_fresh_parse(tmp_path: Path) -> None:
    """invalidate_models_ini_snapshot() evicts the cached snapshot so the next call rebuilds it."""
    invalidate_models_ini_snapshot()
    ini = tmp_path / "models.ini"
    ini.write_text("[digest]\nmodel = a.gguf\n", encoding="utf-8")

    snap1 = get_models_ini_snapshot(ini)
    invalidate_models_ini_snapshot(ini)
    snap2 = get_models_ini_snapshot(ini)
    assert snap2 is not snap1
    assert snap2.presets["digest"].model_path == "a.gguf"


# --- Merged from test_v160_atomic_paths.py ---

from unittest.mock import patch

from llama_mcp_bridge.paths import atomic_write_bytes, atomic_write_text, link_or_copy_file


def test_atomic_write_text_and_bytes_create_parents_and_skip_unchanged(tmp_path: Path) -> None:
    """atomic_write_text/bytes create parent dirs, leave no .tmp files, and preserve mtime_ns when unchanged."""
    target = tmp_path / "nested" / "dir" / "config.ini"
    assert atomic_write_text(target, "hello\n", skip_if_unchanged=True) is True
    assert target.read_text(encoding="utf-8") == "hello\n"
    assert list(target.parent.glob("*.tmp")) == []

    mtime_before = target.stat().st_mtime_ns
    assert atomic_write_text(target, "hello\n", skip_if_unchanged=True) is False
    assert target.stat().st_mtime_ns == mtime_before

    assert atomic_write_bytes(target, b"world\n", skip_if_unchanged=True) is True
    assert target.read_bytes() == b"world\n"
    assert list(target.parent.glob("*.tmp")) == []

def test_atomic_write_bytes_cleans_temp_file_on_replace_failure(tmp_path: Path) -> None:
    """Simulated os.replace failure cleans up the sibling .tmp file."""
    target = tmp_path / "out.bin"
    with (
        patch("llama_mcp_bridge.paths.os.replace", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        atomic_write_bytes(target, b"payload")
    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []

def test_link_or_copy_file_symlink_and_windows_fallback(tmp_path: Path) -> None:
    """link_or_copy_file creates a symlink when supported and falls back to shutil.copy2 on OSError."""
    src = tmp_path / "source.txt"
    src.write_text("skill content", encoding="utf-8")

    sym_dst = tmp_path / "sub1" / "link.txt"
    mode = link_or_copy_file(src, sym_dst)
    assert mode in {"symlink", "copy"}
    if mode == "symlink":
        assert sym_dst.is_symlink()
    else:
        assert not sym_dst.is_symlink()
    assert sym_dst.read_text(encoding="utf-8") == "skill content"

    copy_dst = tmp_path / "sub2" / "copy.txt"
    with patch("llama_mcp_bridge.paths.os.symlink", side_effect=OSError("privilege not held")):
        mode2 = link_or_copy_file(src, copy_dst)
    assert mode2 == "copy"
    assert not copy_dst.is_symlink()
    assert copy_dst.read_text(encoding="utf-8") == "skill content"


# --- Merged from test_v150_wave1_config_presets.py ---

from unittest.mock import MagicMock

from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.presets import regenerate_models_ini


def test_system_prompt_inheritance_and_file(tmp_path: Path) -> None:
    prompt_file = tmp_path / "coder.txt"
    prompt_file.write_text("From file", encoding="utf-8")
    ini = tmp_path / "models.ini"
    ini.write_text(
        "[*]\nsystem-prompt = Wildcard prompt\n\n"
        "[coder]\nmodel = c.gguf\nsystem-prompt = Coder prompt\n\n"
        "[analyst]\nmodel = a.gguf\n\n"
        "[file_preset]\nmodel = f.gguf\n",
        encoding="utf-8",
    )

    assert resolve_preset_metadata(ini, "coder")["system_prompt"] == "Coder prompt"
    assert resolve_preset_metadata(ini, "analyst")["system_prompt"] == "Wildcard prompt"
    assert resolve_preset_metadata(ini, "coder", system_prompt="Override")["system_prompt"] == "Override"

    ini.write_text("[file_preset]\nmodel = f.gguf\nsystem-prompt-file = coder.txt\n", encoding="utf-8")
    assert resolve_preset_metadata(ini, "file_preset")["system_prompt"] == "From file"

def test_fallback_preset_self_exclusion_opt_out_and_cycle_guard(tmp_path: Path, monkeypatch) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text(
        "[*]\nfallback-preset = digest\n\n"
        "[coder]\nmodel = c.gguf\n\n"
        "[digest]\nmodel = d.gguf\n\n"
        "[no_fb]\nmodel = n.gguf\nfallback-preset =\n\n"
        "[a]\nmodel = a.gguf\nfallback-preset = b\n\n"
        "[b]\nmodel = b.gguf\nfallback-preset = a\n",
        encoding="utf-8",
    )

    assert resolve_preset_metadata(ini, "coder")["fallback_preset"] == "digest"
    assert resolve_preset_metadata(ini, "digest")["fallback_preset"] is None
    assert resolve_preset_metadata(ini, "no_fb")["fallback_preset"] is None

    from llama_mcp_bridge.bridge import query_llama

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini), fallback_on_oom=True),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    oom_resp = MagicMock(status_code=500, text="out of memory")
    with patch("llama_mcp_bridge.bridge.requests.post", side_effect=[oom_resp, oom_resp]) as mock_post:
        out = query_llama(
            model="a",
            system_prompt="",
            prompt="hi",
            fallback_preset="b",
        )
    assert mock_post.call_count == 2
    assert "out of memory" in out.lower()

def test_embeddings_preset_cascade(tmp_path: Path) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text(
        "[*]\nembeddings-preset = embed-wild\n\n"
        "[coder]\nmodel = c.gguf\nembeddings-preset = embed-coder\n\n"
        "[analyst]\nmodel = a.gguf\n\n"
        "[embed-top]\nmodel = e.gguf\nembeddings = true\n",
        encoding="utf-8",
    )
    assert resolve_preset_metadata(ini, "coder")["embeddings_preset"] == "embed-coder"
    assert resolve_preset_metadata(ini, "analyst")["embeddings_preset"] == "embed-wild"

    ini.write_text(
        "[analyst]\nmodel = a.gguf\n\n[embed-top]\nmodel = e.gguf\nembeddings = true\n",
        encoding="utf-8",
    )
    assert resolve_preset_metadata(ini, "analyst")["embeddings_preset"] == "embed-top"

def test_regenerate_models_ini_preserves_comments_and_backfills(tmp_path: Path) -> None:
    ini = tmp_path / "models.ini"
    ini.write_text(
        "# User header comment\n"
        "[*]\nthreads = 8\n\n"
        "[coder]\nmodel = missing.gguf\ncustom-key = keep-me\n\n"
        "[digest]\nmodel = missing-d.gguf\n",
        encoding="utf-8",
    )
    changed, msg = regenerate_models_ini(ini)
    assert changed is True
    assert "Regenerated" in msg
    text = ini.read_text(encoding="utf-8")
    assert "# User header comment" in text
    assert "custom-key = keep-me" in text
    assert "fallback-preset = digest" in text
    assert "system-prompt =" in text
    assert list(tmp_path.glob("models.ini.bak.*"))

def test_multiline_system_prompt_roundtrip_and_migrate_preserves_ctx_size(tmp_path: Path, monkeypatch) -> None:
    from llama_mcp_bridge.presets import _BUILTIN_SYSTEM_PROMPTS, migrate_models_ini

    monkeypatch.setitem(_BUILTIN_SYSTEM_PROMPTS, "coder", "Line one.\nLine two.")
    ini = tmp_path / "models.ini"
    ini.write_text(
        "[*]\nthreads = 8\n\n"
        "[coder]\nmodel = c.gguf\nctx-size = 12345\n\n"
        "[digest]\nmodel = d.gguf\n\n"
        "[embed]\nmodel = e.gguf\nembeddings = true\n",
        encoding="utf-8",
    )

    assert migrate_models_ini(ini) is True
    assert resolve_preset_metadata(ini, "coder")["system_prompt"] == "Line one.\nLine two."
    assert resolve_preset_metadata(ini, "coder")["fallback_preset"] == "digest"
    assert resolve_preset_metadata(ini, "coder")["embeddings_preset"] == "embed"
    assert "ctx-size = 12345" in ini.read_text(encoding="utf-8")

    changed, _ = regenerate_models_ini(ini)
    assert changed is False
    assert resolve_preset_metadata(ini, "coder")["system_prompt"] == "Line one.\nLine two."


# --- Merged from test_v152_hotfix.py ---
import json
from types import SimpleNamespace

from llama_mcp_bridge.bridge import ask_preset, search_files
from llama_mcp_bridge.config import load_config
from llama_mcp_bridge.inspector import _parse_action, run_bounded_inspection


def test_load_config_leaves_sandbox_root_empty_when_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load_config() must not default config.sandbox_root to workspace/LLAMA_MCP_HOME."""
    home = tmp_path / "mnt_ai"
    home.mkdir()
    (home / "bridge.ini").write_text("[bridge]\nauto_spawn = false\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(home))

    cfg = load_config()
    assert cfg.workspace == str(home.resolve())
    assert cfg.sandbox_root == ""

def test_relative_paths_resolve_against_cwd_not_llama_mcp_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ask_preset, search_files, and ask_batch must resolve relative paths against cwd."""
    home = tmp_path / "mnt_ai"
    home.mkdir()
    (home / "bridge.ini").write_text("[bridge]\nauto_spawn = false\n", encoding="utf-8")
    (home / "models.ini").write_text(
        "[digest]\nmodel = dummy.gguf\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLAMA_MCP_HOME", str(home))

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "app.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
    monkeypatch.chdir(repo)

    # 1. search_files resolves relative 'src' against cwd (repo), not home
    search_raw = search_files(query="hello", file_paths=["src"], use_embeddings=False)
    search_data = json.loads(search_raw)
    assert "results" in search_data
    assert any("src/app.py" in Path(r["path"]).as_posix() for r in search_data["results"])

    # 2. ask_preset resolves relative 'src' against cwd (repo), not home
    mock_resp = SimpleNamespace(
        status_code=200,
        json=lambda: {"choices": [{"message": {"content": "ok"}}]},
        text="ok",
    )
    with (
        patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", return_value=None),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=mock_resp),
    ):
        res = ask_preset(preset="digest", prompt="Check", file_paths=["src/app.py"])
        assert res == "ok"

def test_parse_action_xml_tool_call() -> None:
    """_parse_action() parses <tool_call><function=...> XML blocks and rejects malformed ones."""
    xml = (
        "<tool_call>\n"
        "<function=search_code>\n"
        "<parameter=path>\n"
        "src/llama_mcp_bridge/hygiene.py\n"
        "</parameter>\n"
        "<parameter=query>\n"
        "strip_explicit_tags\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    obj, err = _parse_action(xml)
    assert err is None
    assert obj == {
        "action": "search_code",
        "paths": ["src/llama_mcp_bridge/hygiene.py"],
        "query": "strip_explicit_tags",
    }

    bad_obj, bad_err = _parse_action("<tool_call><broken></tool_call>")
    assert bad_obj is None
    assert bad_err is not None
    assert "Malformed <tool_call>" in bad_err

def test_run_bounded_inspection_handles_xml_tool_call(tmp_path: Path) -> None:
    """run_bounded_inspection() executes XML <tool_call> actions without leaking tags."""
    (tmp_path / "hygiene.py").write_text("def strip_explicit_tags(x):\n    return x\n", encoding="utf-8")

    replies = iter([
        (
            "<tool_call>\n"
            "<function=search_code>\n"
            "<parameter=path>\n"
            "hygiene.py\n"
            "</parameter>\n"
            "<parameter=query>\n"
            "strip_explicit_tags\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        ),
        "Found strip_explicit_tags in hygiene.py.",
    ])

    result = run_bounded_inspection(
        "Find strip_explicit_tags",
        query_fn=lambda _p: next(replies),
        sandbox_root=tmp_path,
        max_steps=3,
    )
    assert "<tool_call>" not in result
    assert "Found strip_explicit_tags in hygiene.py." in result



def test_check_per_file_coverage_thresholds(tmp_path: Path) -> None:
    """Verify scripts/check_per_file_coverage.py enforces total and per-file floors."""
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "check_per_file_coverage",
        Path(__file__).resolve().parents[2] / "scripts" / "check_per_file_coverage.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cov_file = tmp_path / "coverage.json"
    cov_file.write_text(
        json.dumps(
            {
                "totals": {"percent_covered": 82.0},
                "files": {"a.py": {"summary": {"percent_covered": 78.0}}},
            }
        ),
        encoding="utf-8",
    )
    assert mod.main(["--coverage-file", str(cov_file), "--min-file", "75", "--min-total", "80"]) == 0

    cov_file.write_text(
        json.dumps(
            {
                "totals": {"percent_covered": 82.0},
                "files": {"a.py": {"summary": {"percent_covered": 70.0}}},
            }
        ),
        encoding="utf-8",
    )
    assert mod.main(["--coverage-file", str(cov_file), "--min-file", "75", "--min-total", "80"]) == 1


def test_config_cli_rejects_blank_model_option(tmp_path: Path) -> None:
    """Verify check_ini_file rejects a preset with a blank model option."""
    from llama_mcp_bridge.config_cli import check_ini_file

    ini = tmp_path / "models.ini"
    ini.write_text("[*]\n\n[digest]\nmodel =   \n", encoding="utf-8")
    errs = check_ini_file(ini, "models")
    assert any("blank 'model'" in e for e in errs)
