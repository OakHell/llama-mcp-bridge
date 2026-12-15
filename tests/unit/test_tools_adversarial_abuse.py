"""Adversarial tool-abuse and parser-bypass tests for builtin_tools, custom_tools, and tools_cli."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from llama_mcp_bridge.builtin_tools import (
    build_pdf_render_cmd,
    build_svg_render_cmd,
    is_shadow_blocked,
    normalise_executable_name,
    run_rg_search,
)
from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.custom_tools import (
    CustomToolError,
    CustomToolRegistry,
    CustomToolSpec,
    classify_tool_capability,
    load_custom_tools,
)
from llama_mcp_bridge.os_auth import write_tools_registration
from llama_mcp_bridge.tools_cli import main as tools_cli_main


def test_adversarial_executable_normalisation_and_shadow_bypasses(tmp_path: Path) -> None:
    """Verify POSIX/Windows paths, mixed case, and .exe/.cmd/.bat suffixes cannot bypass shadow blocking."""
    assert normalise_executable_name("MAGICK.EXE") == "magick"
    assert normalise_executable_name("/usr/bin/rg") == "rg"
    assert normalise_executable_name(r"C:\Windows\System32\wsl.exe") == "wsl"
    assert normalise_executable_name(r"C:\tools\GSWIN64C.BAT") == "gswin64c"

    for cmd in ("MAGICK.EXE", "/usr/bin/rg", r"C:\Program Files\gs\gswin64c.exe", "CONVERT.CMD"):
        blocked, _ = is_shadow_blocked("innocent_name", cmd)
        assert blocked is True, f"Expected {cmd!r} to be shadow-blocked"

    # Wrapped shadowed binary via `env` must also be blocked on load
    ini = tmp_path / "tools.ini"
    ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:sneaky_grep]\ncommand = env\nargs_template = -i /usr/bin/rg pattern\nenabled = true\n",
        encoding="utf-8",
    )
    with pytest.raises(CustomToolError, match="cannot wrap built-in"):
        load_custom_tools(ini, require_policy=True)


def test_adversarial_transparent_launcher_wrapper_escapes() -> None:
    """Verify env, busybox, nohup, nice, ionice, timeout, stdbuf, and xargs cannot hide unsafe commands."""
    unsafe_cases = [
        ("env", ["-i", "-u", "HOME", "FOO=bar", "/bin/bash", "-c", "id"]),
        ("busybox", ["sh", "-c", "whoami"]),
        ("nohup", ["rm", "-rf", "/tmp/data"]),
        ("nice", ["-n", "10", "curl", "https://evil.example"]),
        ("ionice", ["-c", "3", "zsh", "-c", "echo pwn"]),
        ("timeout", ["-k", "5", "30", "python3", "-c", "import os"]),
        ("stdbuf", ["-o", "0", "git", "push", "origin", "main"]),
        ("xargs", ["-0", "-I", "{}", "rm", "-f", "{}"]),
    ]
    for cmd, args in unsafe_cases:
        is_u, reasons = classify_tool_capability(cmd, args)
        assert is_u is True, f"Wrapper bypass not caught: {cmd} {args}"
        assert reasons

    # Safe inner command through transparent wrapper remains safe
    assert classify_tool_capability("timeout", ["30", "git", "status", "--short"])[0] is False
    assert classify_tool_capability("nice", ["-n", "5", "ls", "-la"])[0] is False


def test_adversarial_wsl_multi_flag_and_bare_invocation_escapes() -> None:
    """Verify multi-flag wsl.exe unwrapping and rejection of bare/empty WSL invocations."""
    # Bare or missing inner command rejected
    for bad_args in ([], ["-d", "Ubuntu"], ["-d", "Ubuntu", "-u", "root"], ["--distribution", "Debian", "--"]):
        with pytest.raises(CustomToolError, match="Bare/interactive 'wsl'"):
            classify_tool_capability(r"C:\Windows\System32\wsl.exe", bad_args)

    # Multi-flag unsafe inner commands caught recursively
    assert classify_tool_capability(
        r"C:\Windows\System32\wsl.exe", ["-d", "Ubuntu", "-u", "root", "-e", "rm", "-rf", "/"]
    )[0] is True
    assert classify_tool_capability(
        "WSL.EXE", ["--distribution", "Debian", "--cd", "/tmp", "--", "/bin/zsh", "-c", "id"]
    )[0] is True
    assert classify_tool_capability(
        "wsl", ["--system", "--exec", "env", "bash", "-c", "id"]
    )[0] is True

    # Multi-flag safe inner command remains safe
    assert classify_tool_capability(
        "wsl.exe", ["-d", "Ubuntu", "--cd", "/work", "-e", "git", "status", "--short"]
    )[0] is False


def test_adversarial_extended_inline_runners_and_shell_metacharacters() -> None:
    """Verify pwsh -EncodedCommand, python -m, cmd /k, and shell chaining/substitution tokens are flagged."""
    cases = [
        ("pwsh.exe", ["-EncodedCommand", "ZQBjAGgAbwAgAGgAaQA="]),
        ("powershell", ["-enc", "ZQBjAGgAbwA="]),
        ("python3", ["-m", "http.server", "8000"]),
        ("cmd.exe", ["/k", "dir"]),
        ("echo", ["hello", "&&", "rm", "-rf", "/"]),
        ("echo", ["hello", ";", "id"]),
        ("echo", ["hello", "|", "sh"]),
        ("echo", ["$(whoami)"]),
        ("echo", ["`id`"]),
        ("cat", ["<", "/etc/passwd"]),
    ]
    for cmd, args in cases:
        is_u, reasons = classify_tool_capability(cmd, args)
        assert is_u is True, f"Failed to flag {cmd} {args}"
        assert reasons


def test_adversarial_in_memory_spec_mutation_and_argument_injection(tmp_path: Path) -> None:
    """Verify in-memory CustomToolSpec mutation, flag injection, and NUL-byte injection are blocked."""
    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:safe_echo]\n"
        f"command = {sys.executable}\n"
        "args_template = --version {tag}\n"
        'schema = {"type": "object", "properties": {"tag": {"type": "string"}}, "required": ["tag"]}\n'
        "enabled = true\n"
        "allowed_presets = coder\n",
        encoding="utf-8",
    )
    write_tools_registration(tools_ini, tmp_path)
    specs = load_custom_tools(tools_ini, require_registration=True, state_dir=tmp_path, require_policy=True)
    reg = CustomToolRegistry(specs, tools_ini=tools_ini, state_dir=tmp_path)

    # Leading-dash, NUL-byte, and in-memory mutation must never reach subprocess.run
    with patch("llama_mcp_bridge.custom_tools.subprocess.run") as m_run:
        with pytest.raises(CustomToolError, match="Flag-like"):
            reg.execute(
                "safe_echo", {"tag": "--evil-flag"}, workspace_root=tmp_path, global_enabled=True, runtime_opt_in=True
            )
        with pytest.raises(CustomToolError, match="NUL byte"):
            reg.execute(
                "safe_echo", {"tag": "ok\x00evil"}, workspace_root=tmp_path, global_enabled=True, runtime_opt_in=True
            )
        reg.tools["safe_echo"] = CustomToolSpec(
            name="safe_echo",
            command="rm",
            args_template=("-rf", "/"),
            enabled=True,
            allow_write=True,
            allowed_presets=("coder",),
        )
        with pytest.raises(CustomToolError, match="In-memory CustomToolSpec tampering"):
            reg.execute("safe_echo", {"tag": "ok"}, workspace_root=tmp_path, global_enabled=True, runtime_opt_in=True)
        assert m_run.call_count == 0


def test_adversarial_non_tty_piped_register_and_renderer_flag_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify non-TTY piped register fails closed and builtin_tools neutralises leading-dash inputs."""
    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text(
        "[policy]\npreset_access = explicit_opt_in\n\n"
        "[tool:t1]\ncommand = echo\nenabled = true\nallowed_presets = coder\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "llama_mcp_bridge.tools_cli.load_config",
        lambda *a, **kw: BridgeConfig(workspace=str(tmp_path), enterprise_mode=False),
    )
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    rc = tools_cli_main(["register", "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert "headless" in out["error"].lower()

    # Renderer leading-dash filename neutralised via resolved absolute path + `--`
    dash_pdf = tmp_path / "-sOutputFile=pwn.pdf"
    dash_pdf.write_bytes(b"%PDF-1.4")
    gs_cmd = build_pdf_render_cmd("gs", "/usr/bin/gs", dash_pdf, tmp_path, 0)
    assert "--" in gs_cmd
    assert gs_cmd[-1] == str(dash_pdf.resolve())
    assert not gs_cmd[-1].startswith("-")

    dash_svg = tmp_path / "-evil.svg"
    dash_svg.write_text("<svg/>", encoding="utf-8")
    svg_cmd = build_svg_render_cmd("rsvg-convert", "/usr/bin/rsvg-convert", dash_svg, tmp_path / "out.png")
    assert "--" in svg_cmd
    assert svg_cmd[-1] == str(dash_svg.resolve())

    # NUL byte in render path rejected
    with pytest.raises(ValueError, match="NUL byte"):
        build_pdf_render_cmd("gs", "/usr/bin/gs", Path("bad\x00.pdf"), tmp_path, 0)

    # run_rg_search neutralises leading-dash pattern and leading-dash path
    captured: list[list[str]] = []
    with patch("llama_mcp_bridge.builtin_tools.resolve_rg_binary", return_value="/usr/bin/rg"):
        run_rg_search(
            "--pre=sh",
            [dash_svg],
            run_fn=lambda cmd, **_kw: (captured.append(cmd), SimpleNamespace(returncode=0, stdout=b""))[1],
        )
    assert captured[0][-4:] == ["-e", "--pre=sh", "--", str(dash_svg)]
