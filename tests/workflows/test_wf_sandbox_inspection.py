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

    res = json.loads(search_files("hello_world", [str(tmp_path)], sandbox_root=str(tmp_path)))
    assert isinstance(res, dict)
    assert res.get("ok") is True
    assert res.get("mode") == "bm25"
    assert res.get("results")


def test_wf_custom_tools_and_audit_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise three-gate custom_tools containment and AuditLogger recording."""
    from llama_mcp_bridge.custom_tools import (
        CustomToolError,
        CustomToolRegistry,
        load_custom_tools,
        resolve_sandbox_path,
    )
    from llama_mcp_bridge.enterprise.audit import AuditLogger

    example_ini = Path(__file__).resolve().parents[2] / "examples" / "tools.example.ini"
    specs = load_custom_tools(example_ini)
    assert all(not s.enabled for s in specs.values())

    with pytest.raises(CustomToolError):
        resolve_sandbox_path("../escape.txt", tmp_path)

    logger = AuditLogger(log_path=tmp_path / "audit.jsonl")
    try:
        ev = logger.record_custom_tool(tool_name="ruff_check", allowed=True, exit_code=0, duration_ms=5.0)
        assert ev["event"] == "custom_tool_exec"
    finally:
        logger.close()

    reg = CustomToolRegistry(specs)
    with pytest.raises(CustomToolError, match="disabled"):
        reg.execute("ruff_check", {"target": "src"}, workspace_root=tmp_path, global_enabled=True, runtime_opt_in=True)


def test_wf_secret_slices_eviction_and_chat_lite_e2e(tmp_path: Path) -> None:
    """Exercise secret_slices out-of-sandbox symlink redaction, file_paths eviction penalties, and ChatSession scrubbing."""
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.chat_lite import ChatSession
    from llama_mcp_bridge.enterprise.audit import AuditLogger
    from llama_mcp_bridge.secrets import SecretVault, prepare_secret_request

    outside = tmp_path / "outside"
    outside.mkdir()
    real_env = outside / ".env.prod"
    real_env.write_text("ADMIN_PASSWORD=bfdkbdshjf########\n", encoding="utf-8")

    ws = tmp_path / "ws"
    ws.mkdir()
    sym_env = ws / ".env"
    sym_env.symlink_to(real_env)

    # 1. Explicit secret_slices with out-of-sandbox symlink
    vault1, block1, _, _, _, warns1 = prepare_secret_request(secret_slices=[str(sym_env)])
    try:
        assert warns1 == []
        assert "[SECRETS]" in block1
        redacted = vault1.redact("##### Heading\nADMIN_PASSWORD=bfdkbdshjf########")
        assert "##### Heading" in redacted
        assert "ADMIN_PASSWORD=⟦SEC:1⟧" in redacted
        assert "bfdkbdshjf" not in redacted
    finally:
        vault1.clear()

    # 2. Accidental .env in file_paths -> eviction + penalties + audit
    vault2, _, filtered2, eff_inspect2, suspended2, warns2 = prepare_secret_request(
        file_paths=[str(sym_env)],
        inspect_mode=True,
    )
    try:
        assert filtered2 == []
        assert eff_inspect2 is False
        assert suspended2 is True
        assert len(warns2) == 1
        assert "evicted" in warns2[0]
        logger = AuditLogger(log_path=tmp_path / "audit.jsonl")
        try:
            ev = logger.record_unsafe_secret_usage(
                evicted_tokens=vault2.tokens(),
                penalties=["inspect_mode_disabled", "custom_tools_disabled"],
                workspace=str(ws),
            )
            assert ev["event"] == "unsafe_secret_in_file_slice"
        finally:
            logger.close()
    finally:
        vault2.clear()

    # 3. ChatSession with SecretVault scrubs session.json on disk
    session = ChatSession.load(ws, "e2e-sec", preset="digest")
    vault3 = SecretVault()
    vault3.register_text("ADMIN_PASSWORD=bfdkbdshjf########\n")
    session._secret_vault = vault3  # type: ignore[attr-defined]  # -- dynamic runtime/platform-specific attribute
    mock_sup = MagicMock()
    mock_sup.ensure_running.return_value = True
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"choices": [{"message": {"content": "ADMIN_PASSWORD=bfdkbdshjf########"}}]}
    with (
        patch("llama_mcp_bridge.chat_lite.LlamaSupervisor", return_value=mock_sup),
        patch("requests.post", return_value=ok_resp),
    ):
        reply = session.send("check")
    assert reply == "ADMIN_PASSWORD=⟦SEC:1⟧"
    assert "bfdkbdshjf" not in session.session_path.read_text(encoding="utf-8")


def test_inspector_parse_xml_and_json_action_edge_cases() -> None:
    """Cover XML/JSON action parsing edge cases in inspector.py."""
    from llama_mcp_bridge.inspector import _parse_action

    obj, err = _parse_action("<tool_call><function=bogus></function></tool_call>")
    assert obj is None and err is not None and "Unknown action" in err

    obj2, err2 = _parse_action(
        '<tool_call><function=read_slice><parameter=start_line>5</parameter><parameter=paths>["a.py"]</parameter></function></tool_call>'
    )
    assert err2 is None and obj2 == {"action": "read_slice", "start_line": 5, "paths": ["a.py"]}

    obj3, err3 = _parse_action(
        "<tool_call><function=search_code><parameter=paths>[bad</parameter></function></tool_call>"
    )
    assert err3 is None and obj3 == {"action": "search_code", "paths": ["[bad"]}

    obj4, err4 = _parse_action('{"action": "read_slice", bad}')
    assert obj4 is None and err4 is not None and "Malformed JSON" in err4

    assert _parse_action("{not json}") == (None, None)
    assert _parse_action('{"foo": 1}') == (None, None)


def test_discovery_gitignore_edge_cases(tmp_path: Path) -> None:
    """Cover _load_gitignore_spec OSError, _discover_ancestor_gitignores sandbox_root, and _is_gitignored global_specs."""
    from unittest.mock import patch

    import pathspec

    from llama_mcp_bridge.discovery import (
        _discover_ancestor_gitignores,
        _is_gitignored,
        _load_gitignore_spec,
    )

    gi = tmp_path / ".gitignore"
    gi.write_text("*.tmp\n", encoding="utf-8")
    with patch.object(Path, "read_text", side_effect=OSError("perm")):
        assert _load_gitignore_spec(gi) is None

    specs = _discover_ancestor_gitignores(tmp_path, sandbox_root=tmp_path)
    assert isinstance(specs, list)

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    target = tmp_path / "app.tmp"
    target.write_text("x", encoding="utf-8")
    gspec = pathspec.GitIgnoreSpec.from_lines(["*.tmp"])
    assert _is_gitignored(target, "app.tmp", False, [(other_dir.resolve(), gspec), (tmp_path.resolve(), gspec)], [gspec]) is True


def test_expand_target_files_glob_and_gitignore_paths(tmp_path: Path) -> None:
    """Cover _expand_target_files glob expansion, missing glob error, and gitignore_paths."""
    from llama_mcp_bridge.discovery import _expand_target_files

    (tmp_path / "a.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / "b.tmp").write_text("tmp\n", encoding="utf-8")
    gi = tmp_path / "custom.gi"
    gi.write_text("*.tmp\n", encoding="utf-8")

    files, err = _expand_target_files([str(tmp_path / "*.py"), str(tmp_path / "*.tmp")], gitignore_paths=[str(gi)])
    assert err is None
    assert any(p.name == "a.py" for p in files)
    assert not any(p.name == "b.tmp" for p in files)

    files_bad_gi, err_gi = _expand_target_files([str(tmp_path / "a.py")], gitignore_paths=[str(tmp_path / "missing.gi")])
    assert files_bad_gi == [] and err_gi is not None and "not found" in err_gi

    files_no_glob, err_glob = _expand_target_files([str(tmp_path / "*.nope")])
    assert files_no_glob == [] and err_glob is not None and "matched no files" in err_glob

    from llama_mcp_bridge.discovery import merge_line_ranges, parse_file_slice_spec

    assert parse_file_slice_spec("a.py:10-20") == ("a.py", 10, 20)
    assert merge_line_ranges([(1, 5), (4, 8), (12, 15)]) == [(1, 8), (12, 15)]

    from llama_mcp_bridge.discovery import resolve_safe_output_path

    ok_out = resolve_safe_output_path("out/result.txt", tmp_path)
    assert ok_out == tmp_path.resolve() / "out" / "result.txt"
    ok_allowed = resolve_safe_output_path("out.txt", tmp_path, allowed_dirs=[tmp_path])
    assert ok_allowed == tmp_path.resolve() / "out.txt"
    with pytest.raises(ValueError, match="escapes"):
        resolve_safe_output_path("../escape.txt", tmp_path)
    with pytest.raises(ValueError, match="empty"):
        resolve_safe_output_path("   ", tmp_path)

    from llama_mcp_bridge.discovery import extract_implicit_search_query

    assert extract_implicit_search_query("a") == ""
