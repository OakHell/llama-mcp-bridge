"""Regression tests for v1.4.2: ctx-size enforcement, /tokenize guard, and server.json metadata."""

from __future__ import annotations

import configparser
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llama_mcp_bridge.bridge import _assemble_tiered_context, ask_preset
from llama_mcp_bridge.config import BridgeConfig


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
