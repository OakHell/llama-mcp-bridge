"""Unit tests for builtin_tools.py, capability classification, WSL unwrapping, and runtime consent."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from llama_mcp_bridge.builtin_tools import (
    build_pdf_render_cmd,
    build_svg_render_cmd,
    detect_builtin_renderers,
    is_shadow_blocked,
    resolve_ghostscript_binary,
    resolve_imagemagick_binary,
    run_renderer_cmd,
    run_rg_search,
)
from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.custom_tools import (
    CustomToolError,
    CustomToolRegistry,
    classify_tool_capability,
    load_custom_tools,
)
from llama_mcp_bridge.os_auth import write_tools_registration
from llama_mcp_bridge.tools_cli import main as tools_cli_main


def test_builtin_grepper_flag_injection_truncation_and_timeout(tmp_path: Path) -> None:
    """Verify run_rg_search enforces -e <pattern> -- <roots>, bounded output, and timeout handling."""
    captured: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: object) -> SimpleNamespace:
        captured.append(cmd)
        return SimpleNamespace(returncode=0, stdout=b"a:1:match\n" * 20)

    with patch("llama_mcp_bridge.builtin_tools.resolve_rg_binary", return_value="/usr/bin/rg"):
        res = run_rg_search("--pre=evil", [tmp_path], max_output_bytes=32, run_fn=_fake_run)

    assert res.ok is True
    assert res.truncated is True
    assert len(res.stdout.encode("utf-8")) <= 32
    idx_e = captured[0].index("-e")
    idx_sep = captured[0].index("--")
    assert captured[0][idx_e + 1] == "--pre=evil"
    assert idx_sep == idx_e + 2

    with patch("llama_mcp_bridge.builtin_tools.resolve_rg_binary", return_value="/usr/bin/rg"):
        res_to = run_rg_search(
            "needle",
            [tmp_path],
            timeout_s=5,
            run_fn=lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired("rg", 5)),
        )
    assert res_to.ok is False
    assert "timed out" in res_to.error

    with patch("llama_mcp_bridge.builtin_tools.resolve_rg_binary", return_value=None):
        res_miss = run_rg_search("needle", [tmp_path])
    assert res_miss.ok is False

    # Exit status 2 (regex error) returns ok=False
    with patch("llama_mcp_bridge.builtin_tools.resolve_rg_binary", return_value="/usr/bin/rg"):
        res_err = run_rg_search(
            "[unclosed",
            [tmp_path],
            regex=True,
            run_fn=lambda *_a, **_kw: SimpleNamespace(returncode=2, stdout=b"", stderr=b"regex parse error"),
        )
    assert res_err.ok is False
    assert "regex parse error" in res_err.error


def test_builtin_renderer_discovery_windows_convert_guard_and_dsafer(
    tmp_path: Path,
) -> None:
    """Verify Ghostscript -dSAFER, Windows gswin64c/gswin32c preference, and System32\\convert.exe guard."""
    if sys.platform == "win32":
        with patch(
            "llama_mcp_bridge.builtin_tools._which_safe",
            side_effect=lambda b: r"C:\Windows\System32\convert.exe" if b == "convert" else None,
        ):
            assert resolve_imagemagick_binary() is None

        with patch(
            "llama_mcp_bridge.builtin_tools._which_safe",
            side_effect=lambda b: r"C:\Program Files\gs\gswin64c.exe" if b == "gswin64c" else None,
        ):
            gs = resolve_ghostscript_binary()
            assert gs is not None and gs[0] == "gswin64c"
            detected = detect_builtin_renderers()
            assert detected["pdf_renderer"] == "gswin64c"

    cmd = build_pdf_render_cmd("gs", "/usr/bin/gs", tmp_path / "a.pdf", tmp_path, 0, max_pages=999, dpi=999)
    assert "-dSAFER" in cmd
    assert "-dLastPage=20" in cmd
    assert "-r300" in cmd

    svg_cmd = build_svg_render_cmd("rsvg-convert", "/usr/bin/rsvg-convert", tmp_path / "a.svg", tmp_path / "a.png")
    assert svg_cmd[:3] == ["/usr/bin/rsvg-convert", "-f", "png"]

    with patch("llama_mcp_bridge.builtin_tools.subprocess.run") as m_run:
        run_renderer_cmd(svg_cmd, timeout_s=15)
    assert m_run.call_args.kwargs["timeout"] == 15.0


def test_custom_tools_shadow_blocking_and_schema_placeholder_validation(tmp_path: Path) -> None:
    """Verify built-in tool/renderer shadow blocking and unknown key / malformed placeholder rejection."""
    assert is_shadow_blocked("ask_preset")[0] is True
    assert is_shadow_blocked("my_grep", "rg")[0] is True
    assert is_shadow_blocked("my_pdf", "gswin64c.exe")[0] is True
    assert is_shadow_blocked("my_tool", "pytest")[0] is False

    shadow_ini = tmp_path / "shadow.ini"
    shadow_ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:custom_rg]\ncommand = rg\nenabled = true\n",
        encoding="utf-8",
    )
    with pytest.raises(CustomToolError, match="cannot wrap built-in"):
        load_custom_tools(shadow_ini, require_policy=True)

    unknown_key_ini = tmp_path / "unknown.ini"
    unknown_key_ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:t1]\ncommand = echo\nbogus_key = 1\n",
        encoding="utf-8",
    )
    with pytest.raises(CustomToolError, match="Unknown key"):
        load_custom_tools(unknown_key_ini, require_policy=True)

    bad_ph_ini = tmp_path / "bad_ph.ini"
    bad_ph_ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:t1]\ncommand = echo\nargs_template = {123bad}\n",
        encoding="utf-8",
    )
    with pytest.raises(CustomToolError, match="Invalid placeholder"):
        load_custom_tools(bad_ph_ini, require_policy=True)


def test_capability_classifier_shells_inline_runners_and_wsl_unwrapping() -> None:
    """Verify shell/inline/mutating detection and Windows WSL bare blocking + recursive inspection."""
    for shell in ("sh", "bash", "zsh", "fish", "nu", "xonsh", "elvish"):
        is_u, reasons = classify_tool_capability(shell, ["-c", "echo hi"])
        assert is_u is True, shell
        assert reasons

    assert classify_tool_capability("env", ["FOO=1", "bash", "-c", "ls"])[0] is True
    assert classify_tool_capability("busybox", ["sh", "-c", "ls"])[0] is True
    assert classify_tool_capability("python3", ["-c", "print(1)"])[0] is True
    assert classify_tool_capability("git", ["push", "origin", "main"])[0] is True
    assert classify_tool_capability("git", ["add", "."])[0] is True
    assert classify_tool_capability("git", ["status", "--short"])[0] is False
    assert classify_tool_capability("rm", ["-rf", "tmp"])[0] is True
    assert classify_tool_capability("curl", ["https://example.com"])[0] is True

    # Windows WSL: bare invocation blocked
    with pytest.raises(CustomToolError, match="Bare/interactive 'wsl'"):
        classify_tool_capability("wsl.exe", [])

    # Windows WSL: explicit execution flag recursively classifies inner command
    assert classify_tool_capability("wsl.exe", ["-e", "ls", "-la"])[0] is False
    assert classify_tool_capability("wsl", ["-e", "rm", "-rf", "/tmp/x"])[0] is True
    assert classify_tool_capability("wsl.exe", ["--", "bash", "-c", "id"])[0] is True


def test_unsafe_tool_requires_allow_write_and_typed_registration_ack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify unsafe tools require allow_write=true and explicit confirmation during register."""
    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:deploy]\ncommand = curl\nargs_template = https://example.com\nenabled = true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "llama_mcp_bridge.tools_cli.load_config",
        lambda *a, **kw: BridgeConfig(workspace=str(tmp_path), enterprise_mode=False),
    )

    # Missing allow_write=true -> fails validation
    assert tools_cli_main(["register", "--json"]) == 1
    out1 = json.loads(capsys.readouterr().out)
    assert "allow_write = true" in out1["error"]

    # With allow_write=true: non-TTY without --accept-unsafe fails
    tools_ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:deploy]\ncommand = curl\nargs_template = https://example.com\n"
        "enabled = true\nallow_write = true\nallowed_presets = coder\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    assert tools_cli_main(["register", "--json"]) == 1
    assert "--accept-unsafe" in json.loads(capsys.readouterr().out)["error"]

    # Interactive TTY requires exact confirmation phrase
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    with (
        patch("builtins.input", return_value="I ACCEPT UNSAFE TOOLS"),
        patch("llama_mcp_bridge.tools_cli.verify_human_os_auth", return_value=(True, "ok")),
    ):
        assert tools_cli_main(["register", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_runtime_in_memory_tamper_detection_and_model_initiated_consent(tmp_path: Path) -> None:
    """Verify post-registration tampering is blocked and model-initiated unsafe calls cache consent."""
    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:writer]\n"
        f"command = {sys.executable}\n"
        'args_template = -c "print(\'ok\')"\n'
        "enabled = true\n"
        "allow_write = true\n"
        "allowed_presets = coder\n",
        encoding="utf-8",
    )
    write_tools_registration(tools_ini, tmp_path)
    specs = load_custom_tools(tools_ini, require_registration=True, state_dir=tmp_path, require_policy=True)
    reg = CustomToolRegistry(specs, tools_ini=tools_ini, state_dir=tmp_path)

    # Direct human /tool call (model_initiated=False) executes without consent prompt
    with patch(
        "llama_mcp_bridge.custom_tools.subprocess.run",
        return_value=SimpleNamespace(returncode=0, stdout="ok\n", stderr=""),
    ) as m_run:
        res_human = reg.execute("writer", {}, workspace_root=tmp_path, global_enabled=True, runtime_opt_in=True)
        assert res_human["exit_code"] == 0

        # Model-initiated call without consent_fn fails without starting child process
        with pytest.raises(CustomToolError, match="runtime consent"):
            reg.execute(
                "writer", {}, workspace_root=tmp_path, global_enabled=True, runtime_opt_in=True, model_initiated=True
            )
        assert m_run.call_count == 1

        # Model-initiated call with consent_fn prompts once and caches approval for the session
        prompts: list[str] = []

        def _approve(tool_name: str, _reasons: list[str]) -> bool:
            prompts.append(tool_name)
            return True

        reg.execute(
            "writer",
            {},
            workspace_root=tmp_path,
            global_enabled=True,
            runtime_opt_in=True,
            model_initiated=True,
            consent_fn=_approve,
        )
        reg.execute(
            "writer",
            {},
            workspace_root=tmp_path,
            global_enabled=True,
            runtime_opt_in=True,
            model_initiated=True,
            consent_fn=_approve,
        )
        assert prompts == ["writer"]
        assert m_run.call_count == 3

    # Tampering with tools.ini on disk blocks subsequent in-memory execution
    tools_ini.write_text(tools_ini.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    with pytest.raises(CustomToolError, match="Runtime verification failed"):
        reg.execute("writer", {}, workspace_root=tmp_path, global_enabled=True, runtime_opt_in=True)


def test_search_builtin_line_hits_backends_ignores_and_sandbox(tmp_path: Path) -> None:
    """Verify consolidated search_builtin_line_hits across python/grep/rg/findstr-fallback, ignores, and sandbox."""
    from llama_mcp_bridge.builtin_tools import (
        detect_builtin_search_backend,
        parse_grep_line_hits,
        search_builtin_line_hits,
    )

    assert parse_grep_line_hits("a.py:12:def foo():\ninvalid\n") == [(Path("a.py"), 12)]
    assert detect_builtin_search_backend() in {"rg", "findstr", "grep", "python"}

    sb = tmp_path / "sb"
    sb.mkdir()
    keep = sb / "keep.py"
    keep.write_text("ALPHA_TOKEN = 1\n", encoding="utf-8")
    skip = sb / "skip.log"
    skip.write_text("ALPHA_TOKEN = 2\n", encoding="utf-8")

    # Python backend with ignore_patterns and max_matches=1 still finds keep.py
    hits = search_builtin_line_hits(
        "ALPHA_TOKEN",
        [sb],
        backend="python",
        max_matches=1,
        ignore_patterns=["*.log"],
        sandbox_root=sb,
    )
    assert hits == [(keep, 1)]

    # grep backend with contiguous -e / -- / root order and --exclude-dir
    captured_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: object) -> SimpleNamespace:
        captured_cmds.append(cmd)
        return SimpleNamespace(returncode=0, stdout=f"{keep}:1:ALPHA_TOKEN = 1\n".encode())

    with patch("llama_mcp_bridge.builtin_tools._which_safe", return_value="/usr/bin/grep"):
        g_hits = search_builtin_line_hits(
            "-n",
            [sb],
            backend="grep",
            default_ignores=[".git"],
            sandbox_root=sb,
            run_fn=_fake_run,
        )
    assert g_hits == [(keep, 1)]
    assert "--exclude-dir" in captured_cmds[0]
    assert captured_cmds[0][-4:] == ["-e", "-n", "--", str(sb)]


def test_popen_bounded_capture_truncation_timeout_and_normalise_empty() -> None:
    """Cover _popen_bounded_capture normal, truncated, and timeout paths, plus empty executable name."""
    from unittest.mock import MagicMock

    from llama_mcp_bridge.builtin_tools import _popen_bounded_capture, normalise_executable_name

    assert normalise_executable_name("   ") == ""

    # Normal bounded capture
    proc_ok = MagicMock()
    proc_ok.stdout.read.side_effect = [b"hello ", b""]
    proc_ok.stderr.read.return_value = b""
    proc_ok.wait.return_value = 0
    with patch("llama_mcp_bridge.builtin_tools.subprocess.Popen", return_value=proc_ok):
        rc, out, err, trunc = _popen_bounded_capture(["rg", "x"], timeout_s=5, max_output_bytes=64)
    assert (rc, out, err, trunc) == (0, b"hello ", b"", False)

    # Truncated when stdout exceeds max_output_bytes -> kills and waits
    proc_trunc = MagicMock()
    proc_trunc.stdout.read.side_effect = [b"A" * 20]
    with patch("llama_mcp_bridge.builtin_tools.subprocess.Popen", return_value=proc_trunc):
        _rc2, out2, _, trunc2 = _popen_bounded_capture(["rg", "x"], timeout_s=5, max_output_bytes=10)
    assert trunc2 is True
    assert len(out2) == 10
    proc_trunc.kill.assert_called_once()

    # Timeout expired -> kills, waits, re-raises
    proc_to = MagicMock()
    proc_to.stdout.read.return_value = b"x"
    with (
        patch("llama_mcp_bridge.builtin_tools.subprocess.Popen", return_value=proc_to),
        patch("llama_mcp_bridge.builtin_tools.time.monotonic", side_effect=[0.0, 999.0]),
        pytest.raises(subprocess.TimeoutExpired),
    ):
        _popen_bounded_capture(["rg", "x"], timeout_s=1, max_output_bytes=64)
    assert proc_to.kill.call_count >= 1
