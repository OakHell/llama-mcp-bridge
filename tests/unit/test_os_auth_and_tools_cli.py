"""Unit tests for OS-level human authentication (os_auth.py) and llama-mcp-tools CLI (tools_cli.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from llama_mcp_bridge.config import BridgeConfig
from llama_mcp_bridge.os_auth import (
    compute_tools_digest,
    verify_human_os_auth,
    verify_tools_registration,
    write_tools_registration,
)
from llama_mcp_bridge.tools_cli import main as tools_cli_main


def _fake_tty(is_tty: bool) -> SimpleNamespace:
    return SimpleNamespace(isatty=lambda: is_tty)


def test_verify_human_os_auth_rejects_headless_non_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", _fake_tty(False))
    ok, msg = verify_human_os_auth(gui_mode=False)
    assert ok is False
    assert "headless" in msg.lower()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS-only OS auth flow")
def test_verify_human_os_auth_macos_touch_id_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", _fake_tty(True))

    # 1. Touch ID succeeds via swift
    with (
        patch("llama_mcp_bridge.os_auth.shutil.which", side_effect=lambda c: "/usr/bin/swift" if c == "swift" else None),
        patch("llama_mcp_bridge.os_auth.subprocess.run", return_value=SimpleNamespace(returncode=0)) as m_run,
    ):
        ok, msg = verify_human_os_auth(gui_mode=True, reason='Test "Auth"')
    assert ok is True
    assert "Touch ID" in msg
    assert m_run.call_args[0][0][0] == "/usr/bin/swift"

    # 2. Touch ID fails, falls back to osascript in gui_mode
    with (
        patch("llama_mcp_bridge.os_auth.shutil.which", side_effect=lambda c: f"/usr/bin/{c}"),
        patch(
            "llama_mcp_bridge.os_auth.subprocess.run",
            side_effect=[SimpleNamespace(returncode=2), SimpleNamespace(returncode=0)],
        ),
    ):
        ok, msg = verify_human_os_auth(gui_mode=True)
    assert ok is True
    assert "administrator dialog" in msg

    # 3. Touch ID fails, gui_mode=False, falls back to sudo -v on TTY
    with (
        patch("llama_mcp_bridge.os_auth.shutil.which", side_effect=lambda c: f"/usr/bin/{c}"),
        patch(
            "llama_mcp_bridge.os_auth.subprocess.run",
            side_effect=[SimpleNamespace(returncode=1), SimpleNamespace(returncode=0)],
        ),
    ):
        ok, msg = verify_human_os_auth(gui_mode=False)
    assert ok is True
    assert "sudo" in msg

    # 4. All macOS helpers fail -> fail closed
    with (
        patch("llama_mcp_bridge.os_auth.shutil.which", side_effect=lambda c: f"/usr/bin/{c}"),
        patch("llama_mcp_bridge.os_auth.subprocess.run", return_value=SimpleNamespace(returncode=1)),
    ):
        ok, msg = verify_human_os_auth(gui_mode=True)
    assert ok is False
    assert "macOS" in msg


@pytest.mark.skipif(sys.platform in {"darwin", "win32"}, reason="Linux/BSD POSIX OS auth flow")
def test_verify_human_os_auth_posix_pkexec_root_sudo_doas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", _fake_tty(True))
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("CI", raising=False)

    # 1. GUI mode with DISPLAY -> pkexec
    with (
        patch("llama_mcp_bridge.os_auth.os.geteuid", return_value=1000, create=True),
        patch("llama_mcp_bridge.os_auth.shutil.which", side_effect=lambda c: "/usr/bin/pkexec" if c == "pkexec" else None),
        patch("llama_mcp_bridge.os_auth.subprocess.run", return_value=SimpleNamespace(returncode=0)),
    ):
        ok, msg = verify_human_os_auth(gui_mode=True)
    assert ok is True
    assert "pkexec" in msg

    # 2. Root euid == 0 does NOT bypass auth; falls through to sudo -k -v
    with (
        patch("llama_mcp_bridge.os_auth.os.geteuid", return_value=0, create=True),
        patch("llama_mcp_bridge.os_auth.shutil.which", side_effect=lambda c: "/usr/bin/sudo" if c == "sudo" else None),
        patch("llama_mcp_bridge.os_auth.subprocess.run", return_value=SimpleNamespace(returncode=0)),
    ):
        ok, msg = verify_human_os_auth(gui_mode=False)
    assert ok is True
    assert "sudo" in msg

    # 3. sudo -v
    with (
        patch("llama_mcp_bridge.os_auth.os.geteuid", return_value=1000, create=True),
        patch("llama_mcp_bridge.os_auth.shutil.which", side_effect=lambda c: "/usr/bin/sudo" if c == "sudo" else None),
        patch("llama_mcp_bridge.os_auth.subprocess.run", return_value=SimpleNamespace(returncode=0)),
    ):
        ok, msg = verify_human_os_auth(gui_mode=False)
    assert ok is True
    assert "sudo" in msg

    # 4. doas true
    with (
        patch("llama_mcp_bridge.os_auth.os.geteuid", return_value=1000, create=True),
        patch("llama_mcp_bridge.os_auth.shutil.which", side_effect=lambda c: "/usr/bin/doas" if c == "doas" else None),
        patch("llama_mcp_bridge.os_auth.subprocess.run", return_value=SimpleNamespace(returncode=0)),
    ):
        ok, msg = verify_human_os_auth(gui_mode=False)
    assert ok is True
    assert "doas" in msg


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only OS auth flow")
def test_verify_human_os_auth_windows_admin_and_credui(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", _fake_tty(True))

    # 1. CredUI + CredUnPackAuthenticationBufferW + LogonUserW succeeds
    import ctypes

    fake_windll = MagicMock()
    buf_mem1 = ctypes.create_string_buffer(16)

    def _credui_ok(_info, _err, _pkg, _in_b, _in_s, out_buf_ptr, out_size_ptr, _save, _flags):
        out_buf_ptr._obj.value = ctypes.addressof(buf_mem1)
        out_size_ptr._obj.value = 16
        return 0

    def _unpack_ok(_flags, _buf, _sz, user_buf, _ul, dom_buf, _dl, pw_buf, _pl):
        user_buf.value = "alice"
        dom_buf.value = "LOCAL"
        pw_buf.value = "secret"
        return 1

    fake_windll.credui.CredUIPromptForWindowsCredentialsW.side_effect = _credui_ok
    fake_windll.credui.CredUnPackAuthenticationBufferW.side_effect = _unpack_ok
    fake_windll.advapi32.LogonUserW.return_value = 1
    with patch("llama_mcp_bridge.os_auth.ctypes.windll", fake_windll, create=True):
        ok, msg = verify_human_os_auth(gui_mode=True)
    assert ok is True
    assert "CredUI" in msg

    # 2. CredUI returns 0 but LogonUserW rejects invalid credentials
    fake_windll_bad = MagicMock()
    buf_mem2 = ctypes.create_string_buffer(16)

    def _credui_ok2(_info, _err, _pkg, _in_b, _in_s, out_buf_ptr, out_size_ptr, _save, _flags):
        out_buf_ptr._obj.value = ctypes.addressof(buf_mem2)
        out_size_ptr._obj.value = 16
        return 0

    fake_windll_bad.credui.CredUIPromptForWindowsCredentialsW.side_effect = _credui_ok2
    fake_windll_bad.credui.CredUnPackAuthenticationBufferW.side_effect = _unpack_ok
    fake_windll_bad.advapi32.LogonUserW.return_value = 0
    with patch("llama_mcp_bridge.os_auth.ctypes.windll", fake_windll_bad, create=True):
        ok_bad, msg_bad = verify_human_os_auth(gui_mode=True)
    assert ok_bad is False
    assert "validation failed" in msg_bad.lower()

    # 3. CredUI cancelled (rc == 1223)
    fake_windll3 = MagicMock()
    fake_windll3.credui.CredUIPromptForWindowsCredentialsW.return_value = 1223
    with patch("llama_mcp_bridge.os_auth.ctypes.windll", fake_windll3, create=True):
        ok, msg = verify_human_os_auth(gui_mode=True)
    assert ok is False
    assert "1223" in msg


def test_verify_human_os_auth_interactive_tty_challenge_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", _fake_tty(True))
    monkeypatch.delenv("CI", raising=False)

    captured: list[str] = []

    def _capture(msg: str) -> None:
        captured.append(msg)

    def _echo_code(_prompt: str) -> str:
        return captured[-1].split(": ")[-1].strip()

    with (
        patch("llama_mcp_bridge.os_auth.os.geteuid", return_value=1000, create=True),
        patch("llama_mcp_bridge.os_auth.shutil.which", return_value=None),
        patch("llama_mcp_bridge.os_auth.ctypes.windll", None, create=True),
    ):
        ok, msg = verify_human_os_auth(gui_mode=False, input_fn=_echo_code, output_fn=_capture)
    assert ok is True
    assert "challenge" in msg.lower()

    # Mismatch fails closed
    with (
        patch("llama_mcp_bridge.os_auth.os.geteuid", return_value=1000, create=True),
        patch("llama_mcp_bridge.os_auth.shutil.which", return_value=None),
        patch("llama_mcp_bridge.os_auth.ctypes.windll", None, create=True),
    ):
        ok_bad, msg_bad = verify_human_os_auth(gui_mode=False, input_fn=lambda _p: "WRONG0", output_fn=_capture)
    assert ok_bad is False
    assert "mismatch" in msg_bad.lower()

    # EOFError cancels cleanly
    with (
        patch("llama_mcp_bridge.os_auth.os.geteuid", return_value=1000, create=True),
        patch("llama_mcp_bridge.os_auth.shutil.which", return_value=None),
        patch("llama_mcp_bridge.os_auth.ctypes.windll", None, create=True),
    ):
        ok_eof, msg_eof = verify_human_os_auth(
            gui_mode=False,
            input_fn=lambda _p: (_ for _ in ()).throw(EOFError()),
            output_fn=lambda _m: None,
        )
    assert ok_eof is False
    assert "cancelled" in msg_eof.lower()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX trusted auth binary check (Linux/macOS/FreeBSD)")
def test_resolve_trusted_auth_binary_rejects_untrusted_posix_path() -> None:
    from llama_mcp_bridge.os_auth import _resolve_trusted_auth_binary

    with patch("llama_mcp_bridge.os_auth.shutil.which", return_value="/tmp/evil/sudo"):
        assert _resolve_trusted_auth_binary("sudo") is None


def test_tools_registration_digest_roundtrip_tamper_and_enterprise_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text("[custom_tools]\nenabled = true\n", encoding="utf-8")
    state_dir = tmp_path / "state"

    # Unregistered fails
    ok0, msg0 = verify_tools_registration(tools_ini, state_dir)
    assert ok0 is False
    assert "No tools registration" in msg0

    # Local key round-trip
    reg_path = write_tools_registration(tools_ini, state_dir, enterprise_mode=False)
    assert reg_path.is_file()
    ok1, msg1 = verify_tools_registration(tools_ini, state_dir, enterprise_mode=False)
    assert ok1 is True
    assert "verified" in msg1.lower()

    # compute_tools_digest determinism
    d1 = compute_tools_digest(tools_ini, b"test-key")
    d2 = compute_tools_digest(tools_ini, b"test-key")
    assert d1 == d2 and len(d1) == 64

    # Tampering fails verification
    tools_ini.write_text("[custom_tools]\nenabled = true\n# tampered\n", encoding="utf-8")
    ok2, msg2 = verify_tools_registration(tools_ini, state_dir, enterprise_mode=False)
    assert ok2 is False
    assert "mismatch" in msg2.lower()

    # Enterprise mode requires LLAMA_MCP_SIGNING_KEY
    monkeypatch.delenv("LLAMA_MCP_SIGNING_KEY", raising=False)
    with pytest.raises(ValueError, match="LLAMA_MCP_SIGNING_KEY"):
        write_tools_registration(tools_ini, state_dir, enterprise_mode=True)

    monkeypatch.setenv("LLAMA_MCP_SIGNING_KEY", "enterprise-secret-key")
    write_tools_registration(tools_ini, state_dir, enterprise_mode=True)
    ok3, _ = verify_tools_registration(tools_ini, state_dir, enterprise_mode=True)
    assert ok3 is True


def test_tools_cli_register_verify_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text("[custom_tools]\nenabled = true\n", encoding="utf-8")
    bridge_ini = tmp_path / "bridge.ini"
    bridge_ini.write_text("[bridge]\nport = 8080\n", encoding="utf-8")

    monkeypatch.setattr(
        "llama_mcp_bridge.tools_cli.load_config",
        lambda *a, **kw: BridgeConfig(workspace=str(tmp_path), enterprise_mode=False),
    )

    # Register fails when OS auth fails
    with patch("llama_mcp_bridge.tools_cli.verify_human_os_auth", return_value=(False, "denied")):
        rc = tools_cli_main(["register", "--preset-access", "safe_by_default", "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False

    # Register succeeds when OS auth succeeds and updates bridge.ini
    with patch("llama_mcp_bridge.tools_cli.verify_human_os_auth", return_value=(True, "Authenticated via sudo.")):
        rc = tools_cli_main(["register", "--gui-auth", "--preset-access", "safe_by_default", "--json"])
    assert rc == 0
    out_reg = json.loads(capsys.readouterr().out)
    assert out_reg["ok"] is True
    assert "custom_tools_enabled = true" in bridge_ini.read_text(encoding="utf-8")

    # Verify passes
    rc_v = tools_cli_main(["verify", "--json"])
    assert rc_v == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    # Status reports registered + enabled
    rc_s = tools_cli_main(["status", "--json"])
    assert rc_s == 0
    status_data = json.loads(capsys.readouterr().out)
    assert status_data["registered"] is True
    assert status_data["custom_tools_enabled"] is True

    # Tamper tools.ini -> verify returns 1
    tools_ini.write_text("[custom_tools]\nenabled = false\n", encoding="utf-8")
    rc_v2 = tools_cli_main(["verify"])
    assert rc_v2 == 1
    capsys.readouterr()


def test_tools_cli_missing_files_and_registration_error_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "llama_mcp_bridge.tools_cli.load_config",
        lambda *a, **kw: BridgeConfig(workspace=str(tmp_path), enterprise_mode=False),
    )

    # Missing tools.ini -> register returns 1
    assert tools_cli_main(["register"]) == 1
    assert "not found" in capsys.readouterr().out

    # Status when bridge.ini and tools.ini are absent
    assert tools_cli_main(["status", "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["registered"] is False
    assert st["custom_tools_enabled"] is False

    # Create tools.ini, simulate write_tools_registration raising ValueError
    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text("[policy]\npreset_access = safe_by_default\n\n[custom_tools]\nenabled = true\n", encoding="utf-8")
    with (
        patch("llama_mcp_bridge.tools_cli.verify_human_os_auth", return_value=(True, "ok")),
        patch("llama_mcp_bridge.tools_cli.write_tools_registration", side_effect=ValueError("missing key")),
    ):
        assert tools_cli_main(["register", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # Register when bridge.ini does not exist yet creates bridge.ini with [tools]
    with patch("llama_mcp_bridge.tools_cli.verify_human_os_auth", return_value=(True, "ok")):
        assert tools_cli_main(["register"]) == 0
    assert (tmp_path / "bridge.ini").is_file()
    assert "custom_tools_enabled = true" in (tmp_path / "bridge.ini").read_text(encoding="utf-8")
    capsys.readouterr()


def test_os_auth_error_and_fallback_edge_branches(tmp_path: Path) -> None:
    """Cover OS-agnostic subprocess errors, chmod errors, and corrupt/missing registration records."""
    from llama_mcp_bridge.os_auth import (
        _REGISTRATION_FILENAME,
        _resolve_registration_key,
        _run_auth_cmd,
        _write_private_bytes,
    )

    # _run_auth_cmd catches OSError
    with patch("llama_mcp_bridge.os_auth.subprocess.run", side_effect=OSError("no exec")):
        assert _run_auth_cmd(["true"]) is False

    # _write_private_bytes ignores chmod OSError
    priv_file = tmp_path / "priv.bin"
    with patch("llama_mcp_bridge.os_auth.os.chmod", side_effect=OSError("no chmod")):
        _write_private_bytes(priv_file, b"abc")
    assert priv_file.read_bytes() == b"abc"

    # write_tools_registration missing tools.ini -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        write_tools_registration(tmp_path / "missing.ini", tmp_path)

    # verify_tools_registration: missing tools.ini, corrupt JSON, missing digest, missing key
    ok_m, _ = verify_tools_registration(tmp_path / "missing.ini", tmp_path)
    assert ok_m is False

    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text("[custom_tools]\nenabled = true\n", encoding="utf-8")
    reg_file = tmp_path / _REGISTRATION_FILENAME
    reg_file.write_text("{bad json", encoding="utf-8")
    ok_j, msg_j = verify_tools_registration(tools_ini, tmp_path)
    assert ok_j is False
    assert "Invalid" in msg_j

    reg_file.write_text('{"digest": ""}', encoding="utf-8")
    ok_d, msg_d = verify_tools_registration(tools_ini, tmp_path)
    assert ok_d is False
    assert "malformed digest" in msg_d

    reg_file.write_text("[]", encoding="utf-8")
    ok_arr, msg_arr = verify_tools_registration(tools_ini, tmp_path)
    assert ok_arr is False
    assert "expected JSON object" in msg_arr

    reg_file.write_text('{"digest": "' + ("a" * 64) + '"}', encoding="utf-8")
    ok_k, msg_k = verify_tools_registration(tools_ini, tmp_path)
    assert ok_k is False
    assert "not found" in msg_k

    # Single-writer key race (FileExistsError -> reads existing key)
    race_dir = tmp_path / "race_state"
    race_dir.mkdir()
    (race_dir / ".tools.hmac.key").write_bytes(b"existing-race-key")
    with (
        patch("pathlib.Path.is_file", return_value=False),
        patch("llama_mcp_bridge.os_auth.os.open", side_effect=FileExistsError()),
    ):
        assert _resolve_registration_key(race_dir, create=True) == b"existing-race-key"

    with pytest.raises(ValueError, match="changed on disk"):
        write_tools_registration(tools_ini, tmp_path, expected_bytes=b"stale-bytes")


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS-only OS auth fallback")
def test_os_auth_macos_missing_helpers_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", _fake_tty(True))
    monkeypatch.setenv("CI", "1")
    with patch("llama_mcp_bridge.os_auth.shutil.which", return_value=None):
        ok, _ = verify_human_os_auth(gui_mode=False)
    assert ok is False


@pytest.mark.skipif(sys.platform in {"darwin", "win32"}, reason="Linux/BSD POSIX OS auth edge branches")
def test_os_auth_posix_error_and_untrusted_binary_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    from llama_mcp_bridge.os_auth import _resolve_trusted_auth_binary

    monkeypatch.setattr(sys, "stdin", _fake_tty(True))
    monkeypatch.setenv("CI", "1")
    monkeypatch.setenv("DISPLAY", ":0")
    with (
        patch("llama_mcp_bridge.os_auth.os.geteuid", return_value=1000, create=True),
        patch("llama_mcp_bridge.os_auth.shutil.which", side_effect=lambda c: f"/usr/bin/{c}"),
        patch("llama_mcp_bridge.os_auth.subprocess.run", return_value=SimpleNamespace(returncode=1)),
    ):
        ok_p, _ = verify_human_os_auth(gui_mode=True)
    assert ok_p is False

    # TTY challenge EOFError
    monkeypatch.delenv("CI", raising=False)
    with (
        patch("llama_mcp_bridge.os_auth.os.geteuid", return_value=1000, create=True),
        patch("llama_mcp_bridge.os_auth.shutil.which", return_value=None),
    ):
        ok_eof, msg_eof = verify_human_os_auth(
            gui_mode=False,
            input_fn=lambda _p: (_ for _ in ()).throw(EOFError()),
            output_fn=lambda _m: None,
        )
    assert ok_eof is False
    assert "cancelled" in msg_eof.lower()

    # Untrusted POSIX auth binary rejected
    with patch("llama_mcp_bridge.os_auth.shutil.which", return_value="/tmp/evil/sudo"):
        assert _resolve_trusted_auth_binary("sudo") is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only CredUI and icacls edge branches")
def test_os_auth_windows_credui_and_acl_error_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ctypes

    from llama_mcp_bridge.os_auth import _resolve_trusted_auth_binary, _restrict_windows_acl

    monkeypatch.setattr(sys, "stdin", _fake_tty(True))
    monkeypatch.setenv("CI", "1")
    with patch("llama_mcp_bridge.os_auth.ctypes.windll", None, create=True):
        ok_w0, _ = verify_human_os_auth(gui_mode=True)
    assert ok_w0 is False

    # Windows: CredUI sets out_buf, clears it with memset, and CoTaskMemFree raises OSError
    fake_windll = MagicMock()
    buf_mem = ctypes.create_string_buffer(16)

    def _credui_with_buf(_info, _err, _pkg, _in_b, _in_s, out_buf_ptr, out_size_ptr, _save, _flags):
        out_buf_ptr._obj.value = ctypes.addressof(buf_mem)
        out_size_ptr._obj.value = 16
        return 0

    def _unpack_with_buf(_flags, _buf, _sz, user_buf, _ul, dom_buf, _dl, pw_buf, _pl):
        user_buf.value = "alice"
        dom_buf.value = ""
        pw_buf.value = "secret"
        return 1

    def _logon_ok(_u, _d, _p, _lt, _lp, tok_ptr):
        tok_ptr._obj.value = 1
        return 1

    fake_windll.credui.CredUIPromptForWindowsCredentialsW.side_effect = _credui_with_buf
    fake_windll.credui.CredUnPackAuthenticationBufferW.side_effect = _unpack_with_buf
    fake_windll.advapi32.LogonUserW.side_effect = _logon_ok
    fake_windll.ole32.CoTaskMemFree.side_effect = OSError("free failed")
    with patch("llama_mcp_bridge.os_auth.ctypes.windll", fake_windll, create=True):
        ok_w1, _ = verify_human_os_auth(gui_mode=True)
    assert ok_w1 is True
    assert buf_mem.raw == b"\x00" * 16

    # Windows: CredUI raises OSError
    fake_windll2 = MagicMock()
    fake_windll2.credui.CredUIPromptForWindowsCredentialsW.side_effect = OSError("credui unavailable")
    with patch("llama_mcp_bridge.os_auth.ctypes.windll", fake_windll2, create=True):
        ok_w2, msg_w2 = verify_human_os_auth(gui_mode=True)
    assert ok_w2 is False
    assert "unavailable" in msg_w2.lower()

    with patch("llama_mcp_bridge.os_auth.shutil.which", return_value="/tmp/evil/sudo"):
        assert _resolve_trusted_auth_binary("sudo") == "/tmp/evil/sudo"

    tools_ini = tmp_path / "tools.ini"
    tools_ini.write_text("[custom_tools]\nenabled = true\n", encoding="utf-8")
    monkeypatch.delenv("USERNAME", raising=False)
    with pytest.raises(OSError, match="USERNAME"):
        _restrict_windows_acl(tools_ini)
    monkeypatch.setenv("USERNAME", "alice")
    with (
        patch("llama_mcp_bridge.os_auth.subprocess.run", return_value=SimpleNamespace(returncode=1)),
        pytest.raises(OSError, match="icacls failed"),
    ):
        _restrict_windows_acl(tools_ini)
    with patch("llama_mcp_bridge.os_auth.subprocess.run", return_value=SimpleNamespace(returncode=0)):
        _restrict_windows_acl(tools_ini)

    # Windows CredUI: unpacked=False, out_size=0
    fake_w = MagicMock()
    buf_zero = ctypes.create_string_buffer(8)

    def _credui_no_sz(_info, _err, _pkg, _in_b, _in_s, out_buf_ptr, out_size_ptr, _save, _flags):
        out_buf_ptr._obj.value = ctypes.addressof(buf_zero)
        out_size_ptr._obj.value = 0
        return 0

    fake_w.credui.CredUIPromptForWindowsCredentialsW.side_effect = _credui_no_sz
    with patch("llama_mcp_bridge.os_auth.ctypes.windll", fake_w, create=True):
        assert verify_human_os_auth(gui_mode=True)[0] is False

    def _credui_sz(_info, _err, _pkg, _in_b, _in_s, out_buf_ptr, out_size_ptr, _save, _flags):
        out_buf_ptr._obj.value = ctypes.addressof(buf_zero)
        out_size_ptr._obj.value = 8
        return 0

    fake_w.credui.CredUIPromptForWindowsCredentialsW.side_effect = _credui_sz
    fake_w.credui.CredUnPackAuthenticationBufferW.return_value = 0
    with patch("llama_mcp_bridge.os_auth.ctypes.windll", fake_w, create=True):
        assert verify_human_os_auth(gui_mode=True)[0] is False
