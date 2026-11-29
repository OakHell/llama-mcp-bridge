"""Regression tests for file discovery precedence and structural DEFAULT_IGNORES (T27, S6)."""

from __future__ import annotations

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
