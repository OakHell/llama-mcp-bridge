"""Regression tests for v1.0.8 hardening across supervisor, discovery, hygiene, and CLIs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from llama_mcp_bridge import client_config, discovery, hardware, hygiene, paths, presets
from llama_mcp_bridge.http_resilience import CircuitBreakerOpenError, ResilientHttpClient
from llama_mcp_bridge.supervisor import LlamaServerConfig, LlamaSupervisor, ModelLeaseTracker


def test_lease_tracker_evicts_multiple_and_rolls_back() -> None:
    tracker = ModelLeaseTracker()
    loaded = {"m1", "m2"}
    unloaded: list[str] = []

    def _unload(name: str) -> bool:
        unloaded.append(name)
        return True

    ok, _ = tracker.acquire_or_extend(
        "m3",
        models_max=1,
        idle_timeout_s=60,
        loaded_models=loaded,
        unload_fn=_unload,
    )
    assert ok is True
    assert unloaded == ["m1", "m2"]
    assert loaded == set()


def test_supervisor_ensure_running_health_first_short_circuit(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = LlamaServerConfig(auto_spawn=False)
    sup = LlamaSupervisor(cfg)
    monkeypatch.setattr(sup, "_check_health", lambda: True)
    assert sup.ensure_running() is True


def test_supervisor_poll_until_healthy_fail_fast_on_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = LlamaServerConfig(max_retries=5, poll_interval_seconds=1.0)
    sup = LlamaSupervisor(cfg)
    sup._process = MagicMock()
    monkeypatch.setattr(sup, "_check_health", lambda: False)
    monkeypatch.setattr(sup, "_is_process_running", lambda: False)
    assert sup._poll_until_healthy() is False
    assert "exited" in sup._health_status.error_message.lower()


def test_clean_mcp_output_respects_include_audit_notice() -> None:
    raw = "<think>" + ("reasoning " * 40) + "</think>\nFinal answer."
    with_notice = hygiene.clean_mcp_output(raw, include_audit_notice=True)
    without_notice = hygiene.clean_mcp_output(raw, include_audit_notice=False)
    assert "[System Notice:" in with_notice
    assert "[System Notice:" not in without_notice
    assert without_notice == "Final answer."


def test_discovery_posix_glob_and_chunk_files(tmp_path: Path) -> None:
    assert discovery._matches_any_pattern("sub\\dir\\file.py", {"sub/dir/*.py"}) is True
    f1 = tmp_path / "a.py"
    f2 = tmp_path / "b.py"
    f1.write_text("x = 1\n" * 100, encoding="utf-8")
    f2.write_text("y = 2\n" * 100, encoding="utf-8")
    chunks, err = discovery.chunk_files_for_budget("summarise", [str(f1), str(f2)], token_budget=150)
    assert err is None
    assert len(chunks) >= 2


def test_hardware_intel_pci_filter_ignores_non_display(monkeypatch: pytest.MonkeyPatch) -> None:
    res = SimpleNamespace(returncode=0, stdout="00:1f.0 ISA bridge [0601]: Intel Corporation [8086:a305]\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: res)
    assert hardware._probe_intel_or_vulkan() is None


def test_client_config_refuses_jsonc_overwrite_and_supports_zed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData" / "Roaming"))
    zed_dir = (
        tmp_path / "AppData" / "Roaming" / "Zed"
        if sys.platform == "win32"
        else tmp_path / ".config" / "zed"
    )
    zed_dir.mkdir(parents=True)
    cfg_file = zed_dir / "settings.json"
    original = "// JSONC comment\n{ invalid json }\n"
    cfg_file.write_text(original, encoding="utf-8")
    client_config._configure_client("zed", apply=True, dry_run=False)
    assert cfg_file.read_text(encoding="utf-8") == original

    cfg_file.write_text("{}\n", encoding="utf-8")
    client_config._configure_client("zed", apply=True, dry_run=False)
    data = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert "context_servers" in data
    assert "local-ai" in data["context_servers"]


def test_circuit_breaker_open_handled_in_presets(monkeypatch: pytest.MonkeyPatch) -> None:
    client = ResilientHttpClient(max_retries=0)
    monkeypatch.setattr(
        presets.DEFAULT_HTTP_CLIENT,
        "urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(CircuitBreakerOpenError("open")),
    )
    assert presets.probe_model_metadata("https://example.com/a.gguf") == (False, None, None)
    assert presets.search_hf_gguf_models("qwen") == []
    assert client is not None


def test_prune_unreferenced_models_cleans_corrupt_and_broken_symlink(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "a.gguf.part.corrupt").write_bytes(b"bad")
    broken = models_dir / "broken.gguf"
    broken.symlink_to(tmp_path / "missing.gguf")
    pruned = presets.prune_unreferenced_models(tmp_path / "models.ini", models_dir, dry_run=False)
    assert "a.gguf.part.corrupt" in pruned
    assert "broken.gguf" in pruned


def test_paths_rejects_traversal_and_special_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    with pytest.raises(ValueError):
        paths.register_named_workspace("..", tmp_path)
    with pytest.raises(ValueError):
        paths.register_named_workspace("bad/name", tmp_path)
    assert paths.read_named_workspace("..") is None
