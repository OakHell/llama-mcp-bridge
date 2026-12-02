"""Tests for standalone sandboxed search_files MCP tool and run_semantic_search helper."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from llama_mcp_bridge.bridge import search_files
from llama_mcp_bridge.config import BridgeConfig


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
