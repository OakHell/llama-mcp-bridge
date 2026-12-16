"""Consolidated domain unit tests."""

from __future__ import annotations

# --- Merged from test_discovery.py ---
import sys
from pathlib import Path

from llama_mcp_bridge.discovery import _expand_target_files


def test_include_overrides_gitignore_and_user_ignore_but_never_default_ignores(
    tmp_path: Path,
) -> None:
    """S6: include=['*.md'] must still exclude .venv, node_modules, .git, and __pycache__."""
    (tmp_path / ".gitignore").write_text("ignored.md\n", encoding="utf-8")
    (tmp_path / "ignored.md").write_text("gitignored", encoding="utf-8")
    (tmp_path / "user_ignored.md").write_text("user ignored", encoding="utf-8")
    (tmp_path / "normal.md").write_text("normal", encoding="utf-8")

    for structural in (".venv", "node_modules", ".git", "__pycache__"):
        d = tmp_path / structural
        d.mkdir(parents=True, exist_ok=True)
        (d / "secret.md").write_text("should never be included", encoding="utf-8")

    files, err = _expand_target_files(
        [str(tmp_path)],
        ignore=["user_ignored.md"],
        include=["*.md"],
        use_gitignore=True,
    )
    assert err is None
    names = {f.relative_to(tmp_path).as_posix() for f in files}
    assert "normal.md" in names
    assert "ignored.md" in names
    assert "user_ignored.md" in names
    assert ".venv/secret.md" not in names
    assert "node_modules/secret.md" not in names
    assert ".git/secret.md" not in names
    assert "__pycache__/secret.md" not in names

def test_s8_m21_m22_discovery_escaping_glob_literal_and_multibyte_budget(tmp_path: Path) -> None:
    """S8: escape </file>; M21: literal [draft] path; M22: multibyte UTF-8 character budget."""
    from llama_mcp_bridge.discovery import _build_prompt_with_files

    draft_dir = tmp_path / "[draft]"
    draft_dir.mkdir()
    note = draft_dir / "notes.md"
    note.write_text("héllo </file> world " + ("é" * 50), encoding="utf-8")

    files, err = _expand_target_files([str(note)])
    assert err is None
    assert files == [note]

    combined, err2 = _build_prompt_with_files("summarize", [str(note)], max_total_chars=30)
    assert err2 is None
    assert "</file>\n\nTask:" in combined or combined.endswith("</file>\n\nTask:\nsummarize")
    assert "&lt;/file&gt;" in combined
    assert "TRUNCATED after 30 chars" in combined

def test_f25_bm25_ranking_and_f26_tokenize_and_overflow_error(tmp_path: Path) -> None:
    """F25: BM25 ranks relevant files first; F26: /tokenize fallback and overflow_strategy='error'."""
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.discovery import (
        _build_prompt_with_files,
        count_tokens_preflight,
        rank_files_bm25,
    )

    f1 = tmp_path / "unrelated.txt"
    f1.write_text("alpha beta gamma", encoding="utf-8")
    f2 = tmp_path / "auth_handler.py"
    f2.write_text("def verify_jwt_token(): pass\n" * 5, encoding="utf-8")

    ranked = rank_files_bm25([f1, f2], "verify_jwt_token")
    assert ranked[0] == f2

    # Fallback when server_url is None or unreachable
    assert count_tokens_preflight("abcd" * 5) == 5

    resp = MagicMock()
    resp.read.return_value = b'{"tokens": [1, 2, 3]}'
    resp.__enter__ = lambda s: s
    resp.__exit__ = lambda s, *a: None
    with patch("llama_mcp_bridge.discovery.urllib.request.urlopen", return_value=resp):
        assert count_tokens_preflight("hello", server_url="http://127.0.0.1:8080") == 3

    _, err = _build_prompt_with_files(
        "check auth",
        [str(f1), str(f2)],
        overflow_strategy="error",
        token_budget=5,
    )
    assert err is not None and "Context budget exceeded" in err


# --- Merged from test_file_discovery.py ---

from llama_mcp_bridge.bridge import (
    _build_prompt_with_files,
    _discover_ancestor_gitignores,
    _is_gitignored,
)


def test_gitignore_cascade(tmp_path: Path):
    (tmp_path / ".gitignore").write_text("node_modules/\n*.log\n")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / ".gitignore").write_text("temp/\n*.tmp\n")

    (tmp_path / "node_modules").mkdir()
    (tmp_path / "nested" / "temp").mkdir()
    (tmp_path / "app.log").write_text("log")
    (tmp_path / "nested" / "tempfile.tmp").write_text("tmp")
    (tmp_path / "nested" / "file.txt").write_text("ok")

    specs = _discover_ancestor_gitignores(tmp_path / "nested" / "file.txt")
    assert len(specs) >= 2

def test_gitignore_negations(tmp_path: Path):
    (tmp_path / ".gitignore").write_text("*.log\n!important.log\n")
    (tmp_path / "app.log").write_text("ignore me")
    (tmp_path / "important.log").write_text("keep me")

    specs = _discover_ancestor_gitignores(tmp_path)
    assert _is_gitignored(
        tmp_path / "app.log",
        rel_path="app.log",
        is_dir=False,
        scoped_specs=specs,
        global_specs=[],
    )
    assert not _is_gitignored(
        tmp_path / "important.log",
        rel_path="important.log",
        is_dir=False,
        scoped_specs=specs,
        global_specs=[],
    )

def test_include_ignore_precedence(tmp_path: Path):
    (tmp_path / "skip.log").write_text("skip")
    (tmp_path / "keep.txt").write_text("keep")

    files, _ = _expand_target_files(
        [str(tmp_path)], ignore=["*.log", "*.txt"], include=["keep.txt"]
    )
    assert files == [tmp_path / "keep.txt"]

def test_budget_sorting(tmp_path: Path):
    (tmp_path / "small.txt").write_text("a" * 100)
    (tmp_path / "large.txt").write_text("a" * 1000)

    prompt, err = _build_prompt_with_files("Check", [str(tmp_path)], max_total_chars=500)
    assert err is None
    assert "small.txt" in prompt
    assert prompt.index("small.txt") < prompt.index("large.txt")
    assert "TRUNCATED" in prompt

def test_binary_file_skipping(tmp_path: Path):
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00")
    (tmp_path / "code.py").write_text("print('hello')\n")

    prompt, err = _build_prompt_with_files("Check", [str(tmp_path)])
    assert err is None
    assert "code.py" in prompt
    assert "image.png" not in prompt
    assert "print('hello')" in prompt

def test_ask_coder_long_context_budget_footer(tmp_path: Path):
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.bridge import ask_preset
    from llama_mcp_bridge.config import BridgeConfig

    ini = tmp_path / "models.ini"
    ini.write_text("[coder-long]\nmodel = c.gguf\n", encoding="utf-8")
    f1 = tmp_path / "a.py"
    f1.write_text("print('a')\n")
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"choices": [{"message": {"content": "Analysis done."}}]}

    with (
        patch("llama_mcp_bridge.bridge.load_config", return_value=BridgeConfig(models_ini=str(ini))),
        patch("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running"),
        patch("llama_mcp_bridge.bridge.requests.post", return_value=mock_resp),
    ):
        out = ask_preset(preset="coder-long", prompt="Analyse", file_paths=[str(f1)])
    assert out == "Analysis done."


# --- Merged from test_v140_wave2.py ---
import configparser
import json
from types import SimpleNamespace
from typing import Any

import pytest

from llama_mcp_bridge.bridge import ask_preset
from llama_mcp_bridge.config import CURRENT_SCHEMA_VERSION, BridgeConfig, migrate_bridge_ini
from llama_mcp_bridge.discovery import (
    detect_search_backend,
    expand_adaptive_window,
    search_keyword_slices,
)
from llama_mcp_bridge.installer import _run_doctor


def test_detect_search_backend_rg_and_python_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("llama_mcp_bridge.discovery._safe_which", lambda name: f"/bin/{name}" if name == "rg" else None)
    assert detect_search_backend() == "rg"

    monkeypatch.setattr("llama_mcp_bridge.discovery._safe_which", lambda name: None)
    assert detect_search_backend() == "python"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only findstr backend detection")
def test_detect_search_backend_windows_findstr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "llama_mcp_bridge.discovery._safe_which",
        lambda name: f"C:\\Windows\\{name}.exe" if name == "findstr" else None,
    )
    assert detect_search_backend() == "findstr"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only grep backend detection")
def test_detect_search_backend_posix_grep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "llama_mcp_bridge.discovery._safe_which",
        lambda name: f"/usr/bin/{name}" if name == "grep" else None,
    )
    assert detect_search_backend() == "grep"

def test_schema_v3_migration_and_doctor_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bridge_ini = tmp_path / "bridge.ini"
    bridge_ini.write_text("[bridge]\nschema_version = 2\n[renderers]\npdf_renderer = none\nsvg_renderer = none\n", encoding="utf-8")

    monkeypatch.setattr("llama_mcp_bridge.discovery._safe_which", lambda name: None)
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    monkeypatch.setattr(
        "llama_mcp_bridge.installer.load_config",
        lambda *a, **kw: BridgeConfig(
            workspace=str(tmp_path),
            models_dir=str(tmp_path / "models"),
            models_ini=str(tmp_path / "models.ini"),
            search_backend="python",
        ),
    )

    _run_doctor(json_output=True)
    doc_out = json.loads(capsys.readouterr().out)
    search_checks = [c for c in doc_out["checks"] if c["check"] == "Search"]
    assert search_checks and search_checks[0]["status"] == "WARN"
    assert "ripgrep" in search_checks[0]["details"]

    changed, msg = migrate_bridge_ini(bridge_ini, dry_run=False)
    assert changed is True
    assert f"v2 -> v{CURRENT_SCHEMA_VERSION}" in msg
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(bridge_ini, encoding="utf-8")
    assert cp.get("bridge", "schema_version") == "3"
    assert cp.get("search", "search_backend") == "python"

def test_expand_adaptive_window_structural_boundaries() -> None:
    py_lines = [
        "@decorator",
        "def target_fn():",
        "    x = 1",
        "    return x",
        "",
        "def other():",
        "    pass",
    ]
    assert expand_adaptive_window(py_lines, 3, min_context=1, max_window=20) == (1, 5)

    md_lines = ["# Title", "intro", "more", "# Next"]
    assert expand_adaptive_window(md_lines, 1, min_context=1, max_window=20) == (1, 3)

    brace_lines = ["function f() {", "  return 1;", "}"]
    assert expand_adaptive_window(brace_lines, 1, min_context=1, max_window=20) == (1, 3)

def test_search_keyword_slices_all_backends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "sample.py"
    f.write_text("def hello():\n    return 'needle'\n", encoding="utf-8")

    # Python backend
    ctx_py, acc_py = search_keyword_slices("needle", [tmp_path], backend="python")
    assert "needle" in ctx_py
    assert str(f.resolve()) in acc_py

    # Mocked rg, findstr, grep
    for b in ("rg", "findstr", "grep"):
        monkeypatch.setattr("llama_mcp_bridge.discovery._safe_which", lambda name, b=b: f"/bin/{b}" if name == b else None)
        monkeypatch.setattr(
            "llama_mcp_bridge.discovery.subprocess.run",
            lambda *a, **kw: SimpleNamespace(returncode=0, stdout=f"{f}:2:    return 'needle'\n", stderr=""),
        )
        ctx_b, _ = search_keyword_slices("needle", [tmp_path], backend=b)
        assert "needle" in ctx_b

def test_ask_preset_search_query_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "mod.py"
    f.write_text("def find_me():\n    return 99\n", encoding="utf-8")

    ini_path = tmp_path / "models.ini"
    cp = configparser.ConfigParser(interpolation=None)
    cp["digest"] = {"model": "/tmp/digest.gguf"}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(
            workspace=str(tmp_path),
            models_ini=str(ini_path),
            search_backend="python",
        ),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)

    captured: list[str] = []

    def _fake_post(url: str, json: dict[str, Any], **kwargs: Any) -> SimpleNamespace:
        if url.endswith("/v1/chat/completions"):
            captured.append(json["messages"][-1]["content"])
            return SimpleNamespace(
                status_code=200,
                json=lambda: {"choices": [{"message": {"content": "found"}}]},
                text="found",
            )
        return SimpleNamespace(status_code=404, json=dict, text="")

    monkeypatch.setattr("llama_mcp_bridge.bridge.requests.post", _fake_post)

    out = ask_preset(preset="digest", prompt="Explain", search_query="find_me")
    assert "found" in out
    assert "def find_me():" in captured[0]

def test_parse_line_hits_windows_drive_letter() -> None:
    from llama_mcp_bridge.builtin_tools import parse_grep_line_hits

    hits = parse_grep_line_hits(r"C:\Users\dev\app.py:42:    return 'ok'" + "\n")
    assert hits == [(Path(r"C:\Users\dev\app.py"), 42)]


# --- Merged from test_v140_wave3.py ---




from typing import Self

from llama_mcp_bridge.bridge import _assemble_tiered_context
from llama_mcp_bridge.discovery import (
    SectionChunk,
    fuse_rrf_rankings,
    rank_sections_bm25,
    rank_sections_hybrid,
    split_structural_sections,
)


def test_split_structural_sections_and_bm25_identifiers() -> None:
    text = (
        "def getUserProfile():\n"
        "    return {'user_id': 1}\n\n"
        "def calculate_tax_rate():\n"
        "    return 0.15\n"
    )
    sections = split_structural_sections("app.py", text, max_section_lines=80)
    assert len(sections) == 2
    assert sections[0].start_line == 1
    assert sections[1].start_line == 4

    ranked = rank_sections_bm25("user profile", sections)
    assert ranked[0].rel_path == "app.py"
    assert "getUserProfile" in ranked[0].text

    ranked2 = rank_sections_bm25("tax rate", sections)
    assert "calculate_tax_rate" in ranked2[0].text

def test_fuse_rrf_and_rank_sections_hybrid_with_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    s1 = SectionChunk("a.py", 1, 5, "alpha")
    s2 = SectionChunk("b.py", 1, 5, "beta")
    fused = fuse_rrf_rankings([s1, s2], [s2, s1], k=60)
    assert set(fused) == {s1, s2}

    # Mocked /v1/embeddings favouring s2
    class _Resp:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *a: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({
                "data": [
                    {"embedding": [0.0, 1.0]},
                    {"embedding": [1.0, 0.0]},
                    {"embedding": [0.0, 1.0]},
                ]
            }).encode("utf-8")

    monkeypatch.setattr("llama_mcp_bridge.discovery.urllib.request.urlopen", lambda *a, **kw: _Resp())
    hyb = rank_sections_hybrid("alpha", [s1, s2], embeddings_enabled=True, server_url="http://127.0.0.1:8080")
    assert len(hyb) == 2

    # Fallback to BM25 on error
    def _fail(*a: Any, **kw: Any) -> Any:
        raise OSError("connection refused")

    monkeypatch.setattr("llama_mcp_bridge.discovery.urllib.request.urlopen", _fail)
    hyb_fb = rank_sections_hybrid("alpha", [s1, s2], embeddings_enabled=True, server_url="http://127.0.0.1:8080")
    assert hyb_fb[0] == s1

def test_assemble_tiered_context_priority_and_ask_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f1 = tmp_path / "pinned.py"
    f1.write_text("PINNED = 1\n", encoding="utf-8")
    f2 = tmp_path / "searched.py"
    f2.write_text("def hit_symbol():\n    return 2\n", encoding="utf-8")
    f3 = tmp_path / "extra.py"
    f3.write_text("EXTRA = " + ("x" * 400) + "\n", encoding="utf-8")

    assembled, err = _assemble_tiered_context(
        prompt="Inspect",
        file_slices=[f"{f1}:1-1"],
        search_query="hit_symbol",
        file_paths=[str(f2), str(f3)],
        search_backend="python",
        ignore=None,
        max_total_chars=100_000,
        token_budget=110,
        server_url="",
        api_key="",
    )
    assert err is None
    assert "PINNED = 1" in assembled
    assert "hit_symbol" in assembled
    assert "EXTRA =" not in assembled

    # End-to-end ask_preset with use_embeddings=False
    ini_path = tmp_path / "models.ini"
    cp = configparser.ConfigParser(interpolation=None)
    cp["digest"] = {"model": "/tmp/digest.gguf"}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(workspace=str(tmp_path), models_ini=str(ini_path), search_backend="python"),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.requests.post",
        lambda url, **kw: SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "tiered-ok"}}], "tokens": [1, 2, 3]},
            text="tiered-ok",
        ),
    )
    out = ask_preset(
        preset="digest",
        prompt="Inspect",
        search_query="hit_symbol",
        file_paths=[f"{f1}:1-1", str(f2)],
        use_embeddings=False,
    )
    assert "tiered-ok" in out


# --- Merged from test_v141_embeddings.py ---


import sys

from llama_mcp_bridge.installer import main as installer_main
from llama_mcp_bridge.presets import install_embedding_preset, is_embedding_only_preset


def test_install_embedding_preset_and_direct_call_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[digest]\nmodel = /tmp/digest.gguf\n", encoding="utf-8")
    models_dir = tmp_path / "models"

    name, link_p = install_embedding_preset(models_ini, models_dir, variant="default")
    assert name == "embed"
    assert "Qwen3-Embedding-0.6B-Q8_0.gguf" in str(link_p)

    cp = configparser.ConfigParser(interpolation=None)
    cp.read(models_ini, encoding="utf-8")
    assert is_embedding_only_preset(cp["embed"]) is True
    assert is_embedding_only_preset(cp["digest"]) is False
    assert cp.get("embed", "pooling") == "last"

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(models_ini)),
    )
    out = ask_preset(preset="embed", prompt="hello")
    assert "embedding-only preset" in out
    assert "use_embeddings=True" in out

def test_cli_enable_embeddings_and_lite_over_existing_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge_ini = tmp_path / "bridge.ini"
    bridge_ini.write_text("[bridge]\nschema_version = 3\n[search]\nsearch_backend = python\n", encoding="utf-8")
    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[digest]\nmodel = /tmp/digest.gguf\n", encoding="utf-8")

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    monkeypatch.setattr("llama_mcp_bridge.model_download._download_spec_list", lambda *a, **kw: None)
    monkeypatch.setattr(sys, "argv", ["llama-mcp-install", "--enable-embeddings=lite"])
    installer_main()

    bcp = configparser.ConfigParser(interpolation=None)
    bcp.read(bridge_ini, encoding="utf-8")
    assert bcp.get("search", "embeddings_preset") == "embed-lite"

    mcp = configparser.ConfigParser(interpolation=None)
    mcp.read(models_ini, encoding="utf-8")
    assert mcp.has_section("embed-lite")
    assert mcp.get("embed-lite", "pooling") == "mean"

def test_rank_sections_hybrid_sends_model_and_instruction_prefixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s1 = SectionChunk("a.py", 1, 5, "def foo(): pass")
    captured: list[dict[str, Any]] = []

    class _Resp:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *a: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({
                "data": [
                    {"embedding": [1.0, 0.0]},
                    {"embedding": [1.0, 0.0]},
                ]
            }).encode("utf-8")

    def _fake_urlopen(req: Any, **kw: Any) -> _Resp:
        captured.append(json.loads(req.data.decode("utf-8")))
        return _Resp()

    monkeypatch.setattr("llama_mcp_bridge.discovery.urllib.request.urlopen", _fake_urlopen)

    rank_sections_hybrid(
        "find foo",
        [s1],
        embeddings_enabled=True,
        server_url="http://127.0.0.1:8080",
        embeddings_model="embed",
    )
    assert captured[0]["model"] == "embed"
    assert captured[0]["input"][0].startswith("Instruct: Retrieve relevant code")

    rank_sections_hybrid(
        "find foo",
        [s1],
        embeddings_enabled=True,
        server_url="http://127.0.0.1:8080",
        embeddings_model="embed-lite",
    )
    assert captured[1]["model"] == "embed-lite"
    assert captured[1]["input"][0].startswith("search_query: ")
    assert captured[1]["input"][1].startswith("search_document: ")

def test_doctor_embeddings_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bridge_ini = tmp_path / "bridge.ini"
    bridge_ini.write_text("[bridge]\nschema_version = 3\n", encoding="utf-8")
    models_ini = tmp_path / "models.ini"
    models_ini.write_text("[embed]\nmodel = /tmp/nonexistent_embed.gguf\nembeddings = true\n", encoding="utf-8")

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    monkeypatch.setattr(
        "llama_mcp_bridge.installer.load_config",
        lambda *a, **kw: BridgeConfig(
            workspace=str(tmp_path),
            models_dir=str(tmp_path / "models"),
            models_ini=str(models_ini),
            embeddings_preset="embed",
        ),
    )
    _run_doctor(json_output=True)
    out = json.loads(capsys.readouterr().out)
    emb_checks = [c for c in out["checks"] if c["check"] == "Embeddings"]
    assert emb_checks and emb_checks[0]["status"] == "WARN"
    assert "preset=embed" in emb_checks[0]["details"]

def test_prompt_embedding_choice_and_hf_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    from llama_mcp_bridge.installer import _prompt_embedding_choice
    from llama_mcp_bridge.presets import EMBEDDING_PRESET_SPECS

    monkeypatch.setattr("llama_mcp_bridge.installer.Prompt.ask", lambda *a, **kw: "1")
    assert _prompt_embedding_choice() == "default"
    monkeypatch.setattr("llama_mcp_bridge.installer.Prompt.ask", lambda *a, **kw: "2")
    assert _prompt_embedding_choice() == "lite"
    monkeypatch.setattr("llama_mcp_bridge.installer.Prompt.ask", lambda *a, **kw: "3")
    assert _prompt_embedding_choice() is None

    for name, spec in EMBEDDING_PRESET_SPECS.items():
        url = f"https://huggingface.co/{spec['repo']}/resolve/main/{spec['filename']}"
        assert url.startswith("https://huggingface.co/") and url.endswith(".gguf"), name


# --- Merged from test_v142_ctx_budget.py ---








def test_ask_preset_coder_ctx_size_enforced_with_large_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    large = tmp_path / "large.py"
    lines = [f"def fn_{i}():\n    return '{'x' * 220}_{i}'\n" for i in range(800)]
    lines.append("def hygiene_check():\n    return 'clean'\n")
    large.write_text("".join(lines), encoding="utf-8")

    ini_path = tmp_path / "models.ini"
    cp = configparser.ConfigParser(interpolation=None)
    cp["coder"] = {"model": "/tmp/coder.gguf", "ctx-size": "16384"}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(
            workspace=str(tmp_path),
            models_ini=str(ini_path),
            search_backend="python",
            auto_spawn=False,
        ),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)

    captured: list[str] = []

    def _fake_post(url: str, json: dict[str, Any], **kwargs: Any) -> SimpleNamespace:
        if url.endswith("/tokenize"):
            return SimpleNamespace(
                status_code=200,
                json=lambda: {"tokens": [1] * max(1, len(json["content"]) // 4)},
                text="",
            )
        captured.append(json["messages"][-1]["content"])
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "ok"}}]},
            text="ok",
        )

    monkeypatch.setattr("llama_mcp_bridge.bridge.requests.post", _fake_post)

    out = ask_preset(
        preset="coder",
        prompt="Inspect hygiene",
        file_paths=[str(large)],
        search_query="hygiene_check",
        max_tokens=4096,
    )
    assert "ok" in out
    assert "hygiene_check" in captured[0]
    assert (len(captured[0]) // 4) < (16384 - 4096)

def test_preflight_tokenize_guard_trims_tier3_when_exceeding_ctx(tmp_path: Path) -> None:
    f1 = tmp_path / "t1.py"
    f1.write_text("PINNED = 1\n", encoding="utf-8")
    f3 = tmp_path / "t3.py"
    f3.write_text("BIG = " + ("a" * 2000) + "\n", encoding="utf-8")

    assembled, err = _assemble_tiered_context(
        prompt="Inspect",
        file_slices=[f"{f1}:1-1"],
        search_query=None,
        file_paths=[str(f3)],
        search_backend="python",
        ignore=None,
        max_total_chars=100_000,
        token_budget=10_000,
        server_url="",
        api_key="",
        system_prompt="S" * 1000,
        max_tokens=1000,
        preset_ctx_size=2048,
    )
    assert err is None
    assert "PINNED = 1" in assembled
    assert "BIG =" not in assembled

def test_server_json_description_length_and_wording() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    data = json.loads((root / "server.json").read_text(encoding="utf-8"))
    desc = data["description"]
    assert len(desc) <= 100
    assert "7 GGUF models" not in desc
    assert "hybrid search" in desc

def test_tiered_context_deduplicates_overlapping_ranges(tmp_path: Path) -> None:
    f = tmp_path / "mod.py"
    f.write_text("def hygiene():\n    return 'clean'\n", encoding="utf-8")

    assembled, err = _assemble_tiered_context(
        prompt="Check hygiene",
        file_slices=None,
        search_query="hygiene",
        file_paths=[str(f)],
        search_backend="python",
        ignore=None,
        max_total_chars=100_000,
        token_budget=10_000,
        server_url="",
        api_key="",
        preset_ctx_size=16384,
    )
    assert err is None
    assert assembled.count("<file_slice ") == 1

def test_ask_preset_payload_uses_only_file_slice_tags_and_respects_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    large = tmp_path / "big.py"
    lines = [f"def fn_{i}():\n    return '{'x' * 220}_{i}'\n" for i in range(800)]
    lines.append("def hygiene_target():\n    return 'ok'\n")
    full_text = "".join(lines)
    large.write_text(full_text, encoding="utf-8")

    ini_path = tmp_path / "models.ini"
    cp = configparser.ConfigParser(interpolation=None)
    cp["coder"] = {"model": "/tmp/coder.gguf", "ctx-size": "16384"}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(
            workspace=str(tmp_path),
            models_ini=str(ini_path),
            search_backend="python",
            auto_spawn=False,
        ),
    )

    captured_prompts: list[str] = []

    def _fake_query_llama(*args: Any, **kwargs: Any) -> str:
        captured_prompts.append(kwargs.get("prompt", args[2] if len(args) > 2 else ""))
        return "ok"

    monkeypatch.setattr("llama_mcp_bridge.bridge.query_llama", _fake_query_llama)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge._count_tokens_or_chars",
        lambda text, *a, **kw: max(1, len(text) // 4) if text else 0,
    )

    out = ask_preset(
        preset="coder",
        prompt="Check hygiene",
        file_paths=[str(large)],
        search_query="hygiene_target",
        use_embeddings=True,
    )
    assert "ok" in out
    sent = captured_prompts[0]
    assert "<file_slice " in sent
    assert "<file " not in sent
    assert "hygiene_target" in sent
    assert len(sent) < len(full_text) * 0.25


# --- Merged from test_v150_search_files.py ---


from unittest.mock import MagicMock, patch

from llama_mcp_bridge.bridge import search_files


def test_search_files_hybrid_embeddings_and_no_llm_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "mod.py"
    f.write_text(
        "def alpha_fn():\n    return 1\n\ndef compute_rrf():\n    return 2\n",
        encoding="utf-8",
    )
    ini = tmp_path / "models.ini"
    ini.write_text("[embed]\nmodel = e.gguf\nembeddings = true\n", encoding="utf-8")

    def _fake_urlopen(req, timeout=None):
        payload = json.loads(req.data.decode("utf-8"))
        body = json.dumps({"data": [{"embedding": [0.1, 0.2]} for _ in payload["input"]]}).encode("utf-8")
        cm = MagicMock()
        cm.__enter__.return_value = cm
        cm.read.return_value = body
        return cm

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini), sandbox_root=str(tmp_path)),
    )
    with (
        patch("urllib.request.urlopen", side_effect=_fake_urlopen),
        patch("llama_mcp_bridge.bridge.requests.post") as mock_llm,
    ):
        raw = search_files(query="compute_rrf", file_paths=[str(f)], top_k=2)

    mock_llm.assert_not_called()
    data = json.loads(raw)
    assert data["ok"] is True
    assert data["mode"] == "hybrid"
    assert data["embeddings_preset"] == "embed"
    assert len(data["results"]) >= 1
    assert "location" in data["results"][0]
    assert "score" in data["results"][0]
    assert "compute_rrf" in data["results"][0]["snippet"]

def test_search_files_bm25_fallback_when_disabled_or_unconfigured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "app.py"
    f.write_text("def target_symbol():\n    return 42\n", encoding="utf-8")
    ini = tmp_path / "models.ini"
    ini.write_text("[coder]\nmodel = c.gguf\n", encoding="utf-8")

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini), sandbox_root=str(tmp_path)),
    )
    data = json.loads(search_files(query="target_symbol", file_paths=[str(f)], use_embeddings=False))
    assert data["ok"] is True
    assert data["mode"] == "bm25"

    data2 = json.loads(search_files(query="target_symbol", file_paths=[str(f)], use_embeddings=True))
    assert data2["ok"] is True
    assert data2["mode"] == "bm25"

def test_search_files_sandbox_and_ignore_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sb = tmp_path / "sb"
    sb.mkdir()
    outside = tmp_path / "secret.py"
    outside.write_text("secret = 1\n", encoding="utf-8")
    (sb / ".gitignore").write_text("*.log\n", encoding="utf-8")
    (sb / "skip.log").write_text("def hidden_sym():\n    pass\n", encoding="utf-8")
    (sb / "keep.log").write_text("def kept_sym():\n    pass\n", encoding="utf-8")

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(sb / "models.ini"), sandbox_root=str(sb)),
    )
    err = json.loads(search_files(query="secret", file_paths=[str(outside)], use_embeddings=False))
    assert err["ok"] is False
    assert "sandbox_root" in err["error"]

    res = json.loads(
        search_files(
            query="sym",
            file_paths=[str(sb)],
            include=["keep.log"],
            use_embeddings=False,
        )
    )
    assert res["ok"] is True
    paths = [r["path"] for r in res["results"]]
    assert any(p.endswith("keep.log") for p in paths)
    assert not any(p.endswith("skip.log") for p in paths)

def test_search_files_bounds_and_empty_query(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "big.py"
    f.write_text("def one():\n    return 'x' * 50\n\ndef two():\n    return 'y' * 50\n", encoding="utf-8")
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(tmp_path / "models.ini"), sandbox_root=str(tmp_path)),
    )
    empty_res = json.loads(search_files(query="   ", file_paths=[str(f)]))
    assert empty_res["ok"] is False

    bounded = json.loads(search_files(query="one two", file_paths=[str(f)], top_k=1, max_chars=20, use_embeddings=False))
    assert bounded["ok"] is True
    assert len(bounded["results"]) == 1
    assert len(bounded["results"][0]["snippet"]) <= 20

def test_search_files_merges_multiple_ranges_on_same_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "app.py"
    f.write_text("\n".join(f"line_{i} = {i}" for i in range(1, 30)), encoding="utf-8")
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(tmp_path / "models.ini"), sandbox_root=str(tmp_path)),
    )
    res = json.loads(
        search_files(
            query="line_2 line_22",
            file_paths=[f"{f}:1-5", f"{f}:20-25"],
            use_embeddings=False,
        )
    )
    assert res["ok"] is True
    assert res["total_sections"] == 2
    locs = {r["location"] for r in res["results"]}
    assert f"{f}:1-5" in locs
    assert f"{f}:20-25" in locs


# --- Merged from test_v150_wave3_unified_paths.py ---






from llama_mcp_bridge.discovery import extract_implicit_search_query
from llama_mcp_bridge.sandbox import parse_file_path_spec


def test_parse_file_path_spec_windows_drive_and_slices() -> None:
    assert parse_file_path_spec(r"C:\repo\app.py") == (r"C:\repo\app.py", None)
    assert parse_file_path_spec(r"C:\repo\app.py:10-20") == (r"C:\repo\app.py", [(10, 20)])
    assert parse_file_path_spec("src/app.py:10-20,45-60") == ("src/app.py", [(10, 20), (45, 60)])

def test_extract_implicit_search_query_strips_filler() -> None:
    q = extract_implicit_search_query(
        "Please explain `parse_file_path_spec` in sandbox.py concisely."
    )
    assert "parse_file_path_spec" in q
    assert "sandbox.py" in q
    assert "please" not in q.lower()
    assert "explain" not in q.lower()

def test_extract_implicit_search_query_no_redos() -> None:
    import time

    t0 = time.perf_counter()
    for payload in ("a" + "_0" * 5000 + "!", "a" + "A0" * 5000 + "!"):
        extract_implicit_search_query(payload)
    assert (time.perf_counter() - t0) < 0.1

def test_mixed_directory_and_slice_cross_deduplication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = tmp_path / "src"
    d.mkdir()
    sub = d / "sub.py"
    sub.write_text("\n".join(f"line_{i} = {i}" for i in range(1, 41)), encoding="utf-8")
    sib = d / "sib.py"
    sib.write_text("def sibling():\n    return 42\n", encoding="utf-8")
    ini = tmp_path / "models.ini"
    ini.write_text("[coder]\nmodel = c.gguf\nctx-size = 8192\n", encoding="utf-8")

    captured: list[dict] = []

    def _fake_post(url: str, json: dict, **kwargs):
        captured.append(json)
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "ok"}}]},
            text="ok",
        )

    monkeypatch.setattr("llama_mcp_bridge.bridge.load_config", lambda *a, **kw: BridgeConfig(models_ini=str(ini)))
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr("llama_mcp_bridge.bridge.requests.post", _fake_post)

    out = ask_preset(preset="coder", prompt="Inspect", file_paths=[str(d), f"{sub}:10-20"])
    assert out == "ok"
    user_msg = captured[-1]["messages"][-1]["content"]
    assert user_msg.count("line_15 = 15") == 1
    assert "def sibling():" in user_msg

def test_use_embeddings_without_search_query_invokes_embeddings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "mod.py"
    f.write_text("def compute_rrf():\n    return 1\n\ndef helper():\n    return 2\n", encoding="utf-8")
    ini = tmp_path / "models.ini"
    ini.write_text(
        "[coder]\nmodel = c.gguf\nctx-size = 8192\n\n[embed]\nmodel = e.gguf\nembeddings = true\n",
        encoding="utf-8",
    )

    emb_calls: list[str] = []

    def _fake_post(url: str, json: dict, **kwargs):
        if url.endswith("/v1/embeddings"):
            emb_calls.append(url)
            return SimpleNamespace(
                status_code=200,
                json=lambda: {"data": [{"embedding": [0.1, 0.2]} for _ in json["input"]]},
                text="ok",
            )
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "ok"}}]},
            text="ok",
        )

    import json as _json

    def _fake_urlopen(req, timeout=None):
        url = getattr(req, "full_url", str(req))
        if url.endswith("/v1/embeddings"):
            emb_calls.append(url)
            payload = _json.loads(req.data.decode("utf-8"))
            body = _json.dumps({"data": [{"embedding": [0.1, 0.2]} for _ in payload["input"]]}).encode("utf-8")
            from unittest.mock import MagicMock

            cm = MagicMock()
            cm.__enter__.return_value = cm
            cm.read.return_value = body
            return cm
        raise OSError("unexpected urlopen")

    monkeypatch.setattr("llama_mcp_bridge.bridge.load_config", lambda *a, **kw: BridgeConfig(models_ini=str(ini)))
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr("llama_mcp_bridge.bridge.requests.post", _fake_post)
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        out = ask_preset(preset="coder", prompt="Explain `compute_rrf`", file_paths=[str(f)], use_embeddings=True)
    assert out == "ok"
    assert len(emb_calls) >= 1



def test_discovery_empty_repo_binary_files_and_tiny_budget(tmp_path: Path) -> None:
    """Exercise discovery on empty repos, binary/non-UTF8 files, and tiny char budgets."""
    from llama_mcp_bridge.discovery import chunk_files_for_budget, search_keyword_slices

    # 1. Empty directory
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    ctx, _ = search_keyword_slices("anything", [empty_dir], max_total_chars=500)
    assert ctx == ""

    # 2. Binary / non-UTF8 file + valid text file with tiny budget
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "bin.dat").write_bytes(b"\xff\xfe\x00\x01binary\x00data")
    (repo / "a.py").write_text("def alpha():\n    return 'alpha'\n" * 20, encoding="utf-8")
    (repo / "b.py").write_text("def beta():\n    return 'alpha'\n" * 20, encoding="utf-8")

    ctx2, _ = search_keyword_slices("alpha", [repo], max_total_chars=120)
    assert isinstance(ctx2, str)
    assert len(ctx2) > 0

    # 3. chunk_files_for_budget
    chunks, err = chunk_files_for_budget(
        "Summarise",
        [str(repo / "a.py"), str(repo / "b.py")],
    )
    assert err is None
    assert len(chunks) >= 1


def test_search_keyword_slices_python_fallback_and_missing_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from llama_mcp_bridge.discovery import search_keyword_slices

    f = tmp_path / "code.py"
    f.write_text("def target_fn():\n    return 123\n", encoding="utf-8")
    bin_f = tmp_path / "blob.bin"
    bin_f.write_bytes(b"\x00\x01target_fn\x02")

    monkeypatch.setattr("llama_mcp_bridge.discovery._safe_which", lambda name: None)
    ctx, accessed = search_keyword_slices("target_fn", [tmp_path], backend="python")
    assert "target_fn" in ctx and len(accessed) >= 1

    ctx_empty, _ = search_keyword_slices("no_such_symbol_xyz", [tmp_path], backend="python")
    assert ctx_empty == ""

    ctx_miss, _ = search_keyword_slices("target_fn", [tmp_path / "missing_dir"], backend="python")
    assert "Error:" in ctx_miss or ctx_miss == ""

    assert search_keyword_slices("", [tmp_path]) == ("", [])
    (tmp_path / "dense.py").write_text("\n".join(f"x_{i} = {i}" for i in range(25)), encoding="utf-8")
    ctx_lim, _ = search_keyword_slices(
        "x_",
        [tmp_path],
        backend="python",
        max_matches=1,
        max_window=2,
        ignore_patterns=["*.tmp"],
    )
    assert "x_" in ctx_lim


def test_discovery_render_tools_and_output_path_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise resolve_safe_output_path guards and render_document_to_images tool chains."""
    from types import SimpleNamespace

    from llama_mcp_bridge.discovery import render_ephemeral_images, resolve_safe_output_path

    ws = tmp_path / "ws"
    ws.mkdir()
    sub = ws / "adir"
    sub.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")

    with pytest.raises(ValueError, match="directory"):
        resolve_safe_output_path(str(sub), ws)

    link = ws / "escape_link.txt"
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink escapes"):
        resolve_safe_output_path(str(link), ws)

    with pytest.raises(ValueError, match="escapes"):
        resolve_safe_output_path(str(outside), ws)

    pdf = ws / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    svg = ws / "img.svg"
    svg.write_text("<svg></svg>", encoding="utf-8")

    cmds_seen: list[list[str]] = []
    monkeypatch.setattr("llama_mcp_bridge.discovery.shutil.which", lambda t: f"/usr/bin/{t}")

    def _fake_run(cmd: list[str], **_kw: object) -> SimpleNamespace:
        cmds_seen.append(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("llama_mcp_bridge.discovery.subprocess.run", _fake_run)

    for pdf_tool in ("mutool", "gs", "magick"):
        monkeypatch.setattr(
            "llama_mcp_bridge.discovery.detect_renderers",
            lambda t=pdf_tool: {"pdf_renderer": t, "svg_renderer": "inkscape"},
        )
        with render_ephemeral_images([str(pdf)]):
            pass

    for svg_tool in ("inkscape", "magick"):
        monkeypatch.setattr(
            "llama_mcp_bridge.discovery.detect_renderers",
            lambda t=svg_tool: {"pdf_renderer": "pdftoppm", "svg_renderer": t},
        )
        with render_ephemeral_images([str(svg)]):
            pass

    assert any("mutool" in c[0] for c in cmds_seen)
    assert any("gs" in c[0] for c in cmds_seen)
    assert any("inkscape" in c[0] for c in cmds_seen)


def test_ripgrep_option_injection_hardening(tmp_path: Path) -> None:
    """Verify ripgrep passes pattern after -e and roots after -- to prevent option injection."""
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.discovery import search_keyword_slices

    dash_dir = tmp_path / "-weird-root"
    dash_dir.mkdir()
    sample = dash_dir / "file.py"
    sample.write_text("--flag-match\n", encoding="utf-8")

    captured: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: object) -> MagicMock:
        captured.append(list(cmd))
        return MagicMock(returncode=0, stdout=f"{sample}:1:--flag-match\n")

    with (
        patch("llama_mcp_bridge.discovery._safe_which", return_value="/usr/bin/rg"),
        patch("llama_mcp_bridge.discovery.subprocess.run", side_effect=_fake_run),
    ):
        ctx, _accessed = search_keyword_slices("--pre=echo", [dash_dir], backend="rg")

    assert captured, "Expected subprocess.run to be invoked for rg"
    cmd = captured[0]
    assert "--with-filename" in cmd
    e_idx = cmd.index("-e")
    sep_idx = cmd.index("--")
    assert cmd[e_idx + 1] == "--pre=echo"
    assert sep_idx > e_idx + 1
    assert cmd[sep_idx + 1] == str(dash_dir)
    assert "--flag-match" in ctx


def test_search_keyword_slices_rejects_symlink_escaping_sandbox(tmp_path: Path) -> None:
    """Verify search_keyword_slices skips symlinks that resolve outside sandbox_root."""
    from llama_mcp_bridge.discovery import search_keyword_slices

    outside = tmp_path / "outside.txt"
    outside.write_text("ESCAPED_NEEDLE_123\n", encoding="utf-8")
    sb = tmp_path / "sandbox"
    sb.mkdir()
    inside = sb / "inside.txt"
    inside.write_text("SAFE_NEEDLE_456\n", encoding="utf-8")
    link = sb / "escape.txt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks not permitted on this platform")

    ctx, files = search_keyword_slices("ESCAPED_NEEDLE_123", [sb], backend="python", sandbox_root=sb)
    assert ctx == ""
    assert files == []
    ctx_ok, files_ok = search_keyword_slices("SAFE_NEEDLE_456", [sb], backend="python", sandbox_root=sb)
    assert "SAFE_NEEDLE_456" in ctx_ok
    assert any("inside.txt" in f for f in files_ok)
