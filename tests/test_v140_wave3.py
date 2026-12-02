"""Unit tests for v1.4.0 Wave 3: hybrid BM25 + /v1/embeddings RRF (F37) and 3-tier /tokenize budgeter (T39)."""

from __future__ import annotations

import configparser
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest

from llama_mcp_bridge.bridge import _assemble_tiered_context, ask_preset
from llama_mcp_bridge.config import BridgeConfig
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
        file_slices=[f"{f1}:1-1"],
        search_query="hit_symbol",
        file_paths=[str(f2)],
        use_embeddings=False,
    )
    assert "tiered-ok" in out
