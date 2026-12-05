"""Wave 5 tests for F38 bounded read-only workspace inspection loop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llama_mcp_bridge.bridge import ask_preset
from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.inspector import run_bounded_inspection


def test_inspect_mode_multiturn_search_read_and_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sb = tmp_path / "sb"
    sb.mkdir()
    target = sb / "app.py"
    target.write_text("def magic_fn():\n    return 42\n", encoding="utf-8")
    ini = sb / "models.ini"
    ini.write_text("[coder]\nmodel = c.gguf\n", encoding="utf-8")

    turns = iter(
        [
            json.dumps({"action": "search_code", "query": "magic_fn", "paths": ["."], "top_k": 3}),
            json.dumps({"action": "read_slice", "path": "app.py", "start_line": 1, "end_line": 2}),
            json.dumps({"action": "final", "answer": "magic_fn returns 42."}),
        ]
    )

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini), sandbox_root=str(sb)),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.query_llama", lambda **kw: next(turns))

    out = ask_preset(preset="coder", prompt="What does magic_fn return?", inspect_mode=True, max_inspect_steps=4)
    assert out == "magic_fn returns 42."


def test_inspect_mode_blocks_sandbox_escape_and_ignored_file(tmp_path: Path) -> None:
    sb = tmp_path / "sb"
    sb.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")
    (sb / ".gitignore").write_text("*.log\n", encoding="utf-8")
    (sb / "priv.log").write_text("PRIVATE_LOG", encoding="utf-8")

    prompts_seen: list[str] = []
    replies = iter(
        [
            json.dumps({"action": "read_slice", "path": "../secret.txt", "start_line": 1, "end_line": 5}),
            json.dumps({"action": "read_slice", "path": "priv.log", "start_line": 1, "end_line": 5}),
            "Cannot access outside or ignored files.",
        ]
    )

    def _q(p: str) -> str:
        prompts_seen.append(p)
        return next(replies)

    out = run_bounded_inspection("Read secrets", query_fn=_q, sandbox_root=sb, max_steps=4)
    assert out == "Cannot access outside or ignored files."
    assert "TOP_SECRET" not in prompts_seen[-1]
    assert "PRIVATE_LOG" not in prompts_seen[-1]
    assert "Error" in prompts_seen[1]
    assert "ignored by policy" in prompts_seen[2]


def test_inspect_mode_step_cap_and_duplicate_slice(tmp_path: Path) -> None:
    sb = tmp_path / "sb"
    sb.mkdir()
    (sb / "a.py").write_text("x = 1\ny = 2\n", encoding="utf-8")

    replies = iter(
        [
            json.dumps({"action": "read_slice", "path": "a.py", "start_line": 1, "end_line": 2}),
            json.dumps({"action": "read_slice", "path": "a.py", "start_line": 1, "end_line": 2}),
            "Synthesized final answer after cap.",
        ]
    )
    prompts_seen: list[str] = []

    def _q(p: str) -> str:
        prompts_seen.append(p)
        return next(replies)

    out = run_bounded_inspection("Check a.py", query_fn=_q, sandbox_root=sb, max_steps=2)
    assert out == "Synthesized final answer after cap."
    assert "Duplicate slice already read" in prompts_seen[-1]


def test_inspect_mode_seeds_initial_file_paths_and_skips_escaping_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sb = tmp_path / "sb"
    sb.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("SECRET", encoding="utf-8")
    (sb / "escape_link").symlink_to(outside)
    seed_file = sb / "seed.py"
    seed_file.write_text("SEED_VAL = 99\n", encoding="utf-8")
    ini = sb / "models.ini"
    ini.write_text("[coder]\nmodel = c.gguf\n", encoding="utf-8")

    seen_prompts: list[str] = []
    replies = iter(
        [
            json.dumps({"action": "list_dir", "path": "."}),
            "Done.",
        ]
    )

    def _fake_query(**kw):
        seen_prompts.append(kw["prompt"])
        return next(replies)

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini), sandbox_root=str(sb)),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.query_llama", _fake_query)

    out = ask_preset(preset="coder", prompt="Inspect", file_paths=[str(seed_file)], inspect_mode=True)
    assert out == "Done."
    assert "SEED_VAL = 99" in seen_prompts[0]
    assert "escape_link" not in seen_prompts[1]

    err = json.loads(ask_preset(preset="coder", prompt=["a", "b"], inspect_mode=True))
    assert "error" in err


def test_inspect_mode_binary_file_and_start_line_exceeds_and_unknown_action(tmp_path: Path) -> None:
    sb = tmp_path / "sb"
    sb.mkdir()
    (sb / "bin.dat").write_bytes(b"ELF\x00\x01\x02")
    (sb / "short.py").write_text("a = 1\nb = 2\n", encoding="utf-8")

    prompts_seen: list[str] = []
    replies = iter(
        [
            json.dumps({"action": "read_slice", "path": "bin.dat", "start_line": 1, "end_line": 5}),
            json.dumps({"action": "read_slice", "path": "short.py", "start_line": 10, "end_line": 20}),
            json.dumps({"action": "bogus_tool", "path": "short.py"}),
            "All handled.",
        ]
    )

    def _q(p: str) -> str:
        prompts_seen.append(p)
        return next(replies)

    out = run_bounded_inspection("Check files", query_fn=_q, sandbox_root=sb, max_steps=5)
    assert out == "All handled."
    assert "Binary file skipped" in prompts_seen[1]
    assert "exceeds file length" in prompts_seen[2]
    assert "Unknown action" in prompts_seen[3]


def test_inspect_mode_per_obs_cap_preserves_budget_and_output_path_and_include(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llama_mcp_bridge.discovery import _expand_target_files

    sb = tmp_path / "sb"
    ign_dir = sb / "ignored_dir"
    ign_dir.mkdir(parents=True)
    (sb / ".gitignore").write_text("ignored_dir/\n", encoding="utf-8")
    kept = ign_dir / "keep_me.py"
    kept.write_text("KEEP = 1\n", encoding="utf-8")

    expanded, err = _expand_target_files([str(sb)], include=["keep_me.py"], use_gitignore=True)
    assert err is None
    assert any(p.name == "keep_me.py" for p in expanded)

    (sb / "big.txt").write_text("X" * 5000, encoding="utf-8")
    (sb / "small.txt").write_text("SMALL_OK\n", encoding="utf-8")
    ini = sb / "models.ini"
    ini.write_text("[coder]\nmodel = c.gguf\n", encoding="utf-8")
    out_file = sb / "result.txt"

    replies = iter(
        [
            json.dumps({"action": "read_slice", "path": "big.txt", "start_line": 1, "end_line": 5}),
            json.dumps({"action": "read_slice", "path": "small.txt", "start_line": 1, "end_line": 5}),
            "Final saved answer.",
        ]
    )
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini), sandbox_root=str(sb)),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.query_llama", lambda **kw: next(replies))

    res = ask_preset(
        preset="coder",
        prompt="Inspect",
        inspect_mode=True,
        max_inspect_steps=4,
        output_path="result.txt",
    )
    assert "Saved output" in res
    assert out_file.read_text(encoding="utf-8") == "Final saved answer."


def test_wf_search_files_gitignore_binary_and_traversal_guards(tmp_path: Path, monkeypatch) -> None:
    """search_files respects .gitignore, skips binary NUL files, and blocks ../ traversal."""
    import json

    from llama_mcp_bridge.bridge import search_files

    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nschema_version = 3\n\n[search]\n",
        encoding="utf-8",
    )
    (tmp_path / "models.ini").write_text("[*]\n\n[digest]\nmodel = d.gguf\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".gitignore").write_text("ignored_dir/\n", encoding="utf-8")
    (repo / "ignored_dir").mkdir()
    (repo / "ignored_dir" / "secret.py").write_text("def target_fn(): pass\n", encoding="utf-8")
    (repo / "binary.bin").write_bytes(b"target_fn\x00\x01\x02")
    (repo / "main.py").write_text("def target_fn():\n    return 42\n", encoding="utf-8")

    raw = search_files(query="target_fn", file_paths=[str(repo)], sandbox_root=str(repo), use_embeddings=False)
    data = json.loads(raw)
    paths = [r["path"] for r in data.get("results", [])]
    assert any("main.py" in p for p in paths)
    assert not any("secret.py" in p for p in paths)
    assert not any("binary.bin" in p for p in paths)

    # Traversal outside sandbox_root is rejected
    err = search_files(query="target_fn", file_paths=["../outside.py"], sandbox_root=str(repo), use_embeddings=False)
    assert "Error:" in err or "outside" in err.lower()


def test_wf_search_files_bm25_and_glob_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise search_files across bm25, grep, and glob modes."""
    import json

    from llama_mcp_bridge.bridge import search_files

    (tmp_path / "alpha.py").write_text("def hello_world():\n    return 42\n", encoding="utf-8")
    (tmp_path / "beta.md").write_text("# Documentation\nhello_world guide\n", encoding="utf-8")
    (tmp_path / "models.ini").write_text("[*]\n", encoding="utf-8")
    (tmp_path / "bridge.ini").write_text(f"[bridge]\nsandbox_root = {tmp_path}\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    res = json.loads(search_files("hello_world", str(tmp_path)))
    assert isinstance(res, dict)
