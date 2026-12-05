"""Unit tests for v1.3.0 Wave 3: ephemeral .pdf/.svg rendering (F34) and [renderers] config."""

from __future__ import annotations

import configparser
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llama_mcp_bridge.bridge import ask_preset, get_bridge_status
from llama_mcp_bridge.config import BridgeConfig, load_config
from llama_mcp_bridge.discovery import (
    _build_prompt_with_files,
    detect_renderers,
    render_ephemeral_images,
)
from llama_mcp_bridge.installer import ensure_renderers_in_bridge_ini


def _write_vision_ini(ini_path: Path, *, with_image: bool = True, with_mmproj: bool = True) -> None:
    cp = configparser.ConfigParser(interpolation=None)
    sec: dict[str, str] = {"model": "/tmp/vision.gguf"}
    sec["modalities_in"] = "text,image" if with_image else "text"
    if with_mmproj:
        sec["mmproj"] = "/tmp/mmproj.gguf"
    cp["vision"] = sec
    cp["digest"] = {"model": "/tmp/digest.gguf"}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)


def test_mermaid_rejected_in_render_paths_and_accepted_as_text(tmp_path: Path) -> None:
    mmd = tmp_path / "flow.mmd"
    mmd.write_text("graph TD;\n  A-->B;\n", encoding="utf-8")

    with pytest.raises(ValueError, match="target_files"), render_ephemeral_images([str(mmd)]):
        pass

    prompt, err = _build_prompt_with_files("Explain", [str(mmd)])
    assert err is None
    assert "graph TD;" in prompt


def test_detect_renderers_and_bridge_ini_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "llama_mcp_bridge.discovery.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in {"mutool", "resvg"} else None,
    )
    detected = detect_renderers()
    assert detected == {"pdf_renderer": "mutool", "svg_renderer": "resvg"}

    bridge_ini = tmp_path / "bridge.ini"
    bridge_ini.write_text("[bridge]\nhost = 127.0.0.1\n", encoding="utf-8")
    ensure_renderers_in_bridge_ini(bridge_ini)

    cp = configparser.ConfigParser(interpolation=None)
    cp.read(bridge_ini, encoding="utf-8")
    assert cp.get("renderers", "pdf_renderer") == "mutool"
    assert cp.get("renderers", "svg_renderer") == "resvg"

    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    cfg = load_config(explicit_dir=tmp_path)
    assert cfg.pdf_renderer == "mutool"
    assert cfg.svg_renderer == "resvg"

    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.get_status", lambda self: {"status": "standby"})
    status = json.loads(get_bridge_status())
    assert status["renderers"] == {"pdf_renderer": "mutool", "svg_renderer": "resvg"}


def test_ask_preset_render_paths_preflight_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    ini_no_img = tmp_path / "no_img.ini"
    _write_vision_ini(ini_no_img, with_image=False, with_mmproj=True)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_no_img)),
    )
    out = ask_preset(preset="vision", prompt="Read", render_paths=[str(pdf)])
    assert out.startswith("Error:")
    assert "modalities_in = text,image" in out

    ini_no_mm = tmp_path / "no_mm.ini"
    _write_vision_ini(ini_no_mm, with_image=True, with_mmproj=False)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_no_mm)),
    )
    out2 = ask_preset(preset="vision", prompt="Read", render_paths=[str(pdf)])
    assert out2.startswith("Error:")
    assert "mmproj" in out2


def test_render_ephemeral_images_missing_renderer_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "doc.pdf"
    svg = tmp_path / "diag.svg"
    pdf.write_bytes(b"%PDF")
    svg.write_text("<svg/>", encoding="utf-8")

    monkeypatch.setattr("llama_mcp_bridge.discovery.shutil.which", lambda name: None)

    with pytest.raises(RuntimeError, match="pdftoppm"), render_ephemeral_images([str(pdf)]):
        pass

    with pytest.raises(RuntimeError, match="rsvg-convert"), render_ephemeral_images([str(svg)]):
        pass


def test_ask_preset_render_paths_encodes_png_and_cleans_tmpdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "doc.pdf"
    svg = tmp_path / "diag.svg"
    pdf.write_bytes(b"%PDF")
    svg.write_text("<svg/>", encoding="utf-8")

    ini_path = tmp_path / "models.ini"
    _write_vision_ini(ini_path, with_image=True, with_mmproj=True)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_path)),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr("llama_mcp_bridge.discovery.shutil.which", lambda name: f"/usr/bin/{name}")

    created_tmpdirs: list[Path] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        exe = Path(cmd[0]).name
        if exe == "pdftoppm":
            prefix = Path(cmd[-1])
            created_tmpdirs.append(prefix.parent)
            (prefix.parent / f"{prefix.name}-1.png").write_bytes(b"\x89PNGPDF")
        elif exe == "rsvg-convert":
            out_png = Path(cmd[cmd.index("-o") + 1])
            created_tmpdirs.append(out_png.parent)
            out_png.write_bytes(b"\x89PNGSVG")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("llama_mcp_bridge.discovery.subprocess.run", _fake_run)

    captured_payloads: list[dict[str, Any]] = []

    def _fake_post(url: str, json: dict[str, Any], **kwargs: Any) -> SimpleNamespace:
        captured_payloads.append(json)
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "vision-ok"}}]},
            text="vision-ok",
        )

    monkeypatch.setattr("llama_mcp_bridge.bridge.requests.post", _fake_post)

    out = ask_preset(
        preset="vision",
        prompt="Inspect",
        render_paths=[str(pdf), str(svg)],
    )
    assert "vision-ok" in out
    user_content = captured_payloads[0]["messages"][-1]["content"]
    img_parts = [p for p in user_content if p.get("type") == "image_url"]
    assert len(img_parts) == 2
    assert all(p["image_url"]["url"].startswith("data:image/png;base64,") for p in img_parts)
    assert created_tmpdirs and all(not d.exists() for d in created_tmpdirs)

    # Also verify cleanup when llama-server fails
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.requests.post",
        lambda *a, **kw: SimpleNamespace(status_code=500, text="server error"),
    )
    err = ask_preset(preset="vision", prompt="Inspect", render_paths=[str(pdf)])
    assert "500" in err or "Error" in err
    assert all(not d.exists() for d in created_tmpdirs)


def test_migrate_bridge_ini_v1_to_v2_and_refresh_renderers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llama_mcp_bridge.config import CURRENT_SCHEMA_VERSION, migrate_bridge_ini

    ini = tmp_path / "bridge.ini"
    ini.write_text("[bridge]\nschema_version = 1\nhost = 127.0.0.1\n", encoding="utf-8")
    monkeypatch.setattr(
        "llama_mcp_bridge.discovery.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in {"pdftoppm", "rsvg-convert"} else None,
    )
    changed, msg = migrate_bridge_ini(ini, dry_run=False)
    assert changed is True
    assert f"v1 -> v{CURRENT_SCHEMA_VERSION}" in msg

    cp = configparser.ConfigParser(interpolation=None)
    cp.read(ini, encoding="utf-8")
    assert cp.get("bridge", "schema_version") == str(CURRENT_SCHEMA_VERSION)
    assert cp.get("renderers", "pdf_renderer") == "pdftoppm"
    assert cp.get("renderers", "svg_renderer") == "rsvg-convert"

    # When already at v2, newly installed renderers are refreshed
    monkeypatch.setattr(
        "llama_mcp_bridge.discovery.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in {"mutool", "inkscape"} else None,
    )
    changed2, msg2 = migrate_bridge_ini(ini, dry_run=False)
    assert changed2 is True
    assert "Refreshed [renderers]" in msg2
    cp2 = configparser.ConfigParser(interpolation=None)
    cp2.read(ini, encoding="utf-8")
    assert cp2.get("renderers", "pdf_renderer") == "mutool"
    assert cp2.get("renderers", "svg_renderer") == "inkscape"


def test_vision_preflight_infers_image_from_mmproj_when_modalities_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    ini_path = tmp_path / "models.ini"
    cp = configparser.ConfigParser(interpolation=None)
    cp["vision"] = {"model": "/tmp/vision.gguf", "mmproj": "/tmp/mmproj.gguf"}
    with ini_path.open("w", encoding="utf-8") as fh:
        cp.write(fh)

    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.load_config",
        lambda *a, **kw: BridgeConfig(models_ini=str(ini_path)),
    )
    monkeypatch.setattr("llama_mcp_bridge.bridge.LlamaSupervisor.ensure_running", lambda self: None)
    monkeypatch.setattr("llama_mcp_bridge.discovery.shutil.which", lambda name: f"/usr/bin/{name}")

    def _fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        if Path(cmd[0]).name == "pdftoppm":
            prefix = Path(cmd[-1])
            (prefix.parent / f"{prefix.name}-1.png").write_bytes(b"\x89PNGPDF")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("llama_mcp_bridge.discovery.subprocess.run", _fake_run)
    monkeypatch.setattr(
        "llama_mcp_bridge.bridge.requests.post",
        lambda *a, **kw: SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "inferred-ok"}}]},
            text="inferred-ok",
        ),
    )

    out = ask_preset(preset="vision", prompt="Inspect", render_paths=[str(pdf)])
    assert "inferred-ok" in out


def test_migrate_models_ini_backfills_modalities_and_doctor_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from llama_mcp_bridge.installer import _run_doctor
    from llama_mcp_bridge.presets import migrate_models_ini

    models_ini = tmp_path / "models.ini"
    models_ini.write_text(
        "# User comment\n"
        "[*]\n"
        "models-max = 2\n\n"
        "[vision]\n"
        "model = /tmp/vision.gguf\n"
        "mmproj = /tmp/mmproj.gguf\n\n"
        "[coder]\n"
        "model = /tmp/coder.gguf\n\n"
        "[speaker]\n"
        "model = /tmp/tts.gguf\n"
        "modalities_in = text,audio\n"
        "modalities_out = audio\n",
        encoding="utf-8",
    )

    bridge_ini = tmp_path / "bridge.ini"
    bridge_ini.write_text(
        "[bridge]\nschema_version = 2\n[renderers]\npdf_renderer = none\nsvg_renderer = none\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))
    monkeypatch.setattr("llama_mcp_bridge.installer.load_config", lambda *a, **kw: BridgeConfig(
        workspace=str(tmp_path),
        models_dir=str(tmp_path / "models"),
        models_ini=str(models_ini),
    ))
    _run_doctor(json_output=True)
    doc_out = json.loads(capsys.readouterr().out)
    mod_checks = [c for c in doc_out["checks"] if c["check"] == "Model modalities"]
    assert mod_checks and mod_checks[0]["status"] == "WARN"

    changed = migrate_models_ini(models_ini, dry_run=False)
    assert changed is True
    text = models_ini.read_text(encoding="utf-8")
    assert "# User comment" in text

    cp = configparser.ConfigParser(interpolation=None)
    cp.read(models_ini, encoding="utf-8")
    assert cp.get("vision", "modalities_in") == "text,image"
    assert cp.get("vision", "modalities_out") == "text"
    assert cp.get("coder", "modalities_in") == "text"
    assert cp.get("coder", "modalities_out") == "text"
    assert cp.get("speaker", "modalities_in") == "text,audio"
    assert cp.get("speaker", "modalities_out") == "audio"
    assert not cp.has_option("*", "modalities_in")

    # Idempotent second run
    assert migrate_models_ini(models_ini, dry_run=False) is False
