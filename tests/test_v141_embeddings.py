"""Unit tests for v1.4.1: embedding presets, --enable-embeddings, and /v1/embeddings prefixes."""

from __future__ import annotations

import configparser
import json
import sys
from pathlib import Path
from typing import Any, Self

import pytest

from llama_mcp_bridge.bridge import ask_preset
from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.discovery import SectionChunk, rank_sections_hybrid
from llama_mcp_bridge.installer import _run_doctor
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


def test_ask_batch_rejects_embedding_preset_and_status_excludes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from llama_mcp_bridge.bridge import ask_batch, get_bridge_status
    from llama_mcp_bridge.presets import EMBEDDING_PRESET_SPECS

    models_ini = tmp_path / "models.ini"
    models_ini.write_text(
        "[digest]\nmodel = /tmp/digest.gguf\n[embed]\nmodel = /tmp/embed.gguf\nembeddings = true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(models_ini)),
    )
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.LlamaSupervisor.get_status",
        lambda self: {"status": "standby", "configured_presets": ["digest", "embed"]},
    )

    st = json.loads(get_bridge_status())
    assert st["configured_presets"] == ["digest"]
    assert st["embedding_presets"] == ["embed"]

    raw = asyncio.run(ask_batch(preset="embed", prompts=["hi"]))
    assert "embedding-only preset" in json.loads(raw)["error"]

    assert EMBEDDING_PRESET_SPECS["embed"]["repo"] == "Qwen/Qwen3-Embedding-0.6B-GGUF"
    assert EMBEDDING_PRESET_SPECS["embed-lite"]["repo"] == "nomic-ai/nomic-embed-text-v1.5-GGUF"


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
