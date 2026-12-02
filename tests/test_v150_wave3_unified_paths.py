"""Wave 3 tests for unified file_paths slicing, cross-deduplication, and implicit semantic search."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from llama_mcp_bridge.bridge import ask_preset
from llama_mcp_bridge.config import BridgeConfig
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
