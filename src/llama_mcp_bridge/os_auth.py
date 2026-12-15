"""OS-level human authentication and opaque HMAC-SHA256 tool registration helpers.

Designed as a zero-internal-dependency leaf module so ``tools_cli.py``,
``enterprise/admin_cli.py``, and ``signing.py`` can import it without circular
dependencies.
"""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import json
import os
import secrets
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

_REGISTRATION_FILENAME = ".tools.reg.json"
_LOCAL_KEY_FILENAME = ".tools.hmac.key"
_CHALLENGE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_CHALLENGE_LEN = 6


def _resolve_trusted_auth_binary(name: str) -> str | None:
    """Resolve *name* on PATH and verify it lives in a trusted system directory on POSIX."""
    exe = shutil.which(name)
    if not exe:
        return None
    if os.name == "posix":
        trusted_prefixes = (
            "/usr/bin/",
            "/bin/",
            "/usr/sbin/",
            "/sbin/",
            "/usr/local/bin/",
            "/opt/homebrew/bin/",
            "/run/wrappers/bin/",
        )
        if not exe.startswith(trusted_prefixes):
            return None
    return exe


def _sanitised_auth_env() -> dict[str, str]:
    """Build a minimal environment for OS authentication helpers."""
    keep = ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS", "TERM", "USER", "HOME", "LANG")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin"
    return env


def _run_auth_cmd(cmd: list[str], *, timeout: int = 120) -> bool:
    """Execute an OS authentication command and return True iff exit code is 0."""
    try:
        res = subprocess.run(cmd, check=False, timeout=timeout, env=_sanitised_auth_env())
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _verify_macos_auth(*, gui_mode: bool, reason: str, has_tty: bool) -> tuple[bool, str, bool]:
    """Authenticate on macOS via Touch ID (LocalAuthentication), osascript, or sudo.

    Returns ``(ok, message, tool_attempted)``.
    """
    attempted = False
    safe_reason = reason.replace("\\", "\\\\").replace('"', '\\"')

    swift_exe = _resolve_trusted_auth_binary("swift")
    if swift_exe:
        attempted = True
        swift_src = (
            "import Foundation; import LocalAuthentication; "
            "let ctx = LAContext(); var err: NSError?; "
            "guard ctx.canEvaluatePolicy(.deviceOwnerAuthenticationWithBiometrics, error: &err) else { exit(2) }; "
            "let sem = DispatchSemaphore(value: 0); var ok = false; "
            f'ctx.evaluatePolicy(.deviceOwnerAuthenticationWithBiometrics, localizedReason: "{safe_reason}") '
            "{ s, _ in ok = s; sem.signal() }; "
            "sem.wait(); exit(ok ? 0 : 1)"
        )
        if _run_auth_cmd([swift_exe, "-e", swift_src]):
            return True, "Authenticated via macOS Touch ID.", True

    osa_exe = _resolve_trusted_auth_binary("osascript") if gui_mode else None
    if gui_mode and osa_exe:
        attempted = True
        script = f'do shell script "true" with prompt "{safe_reason}" with administrator privileges'
        if _run_auth_cmd([osa_exe, "-e", script]):
            return True, "Authenticated via macOS administrator dialog.", True

    sudo_exe = _resolve_trusted_auth_binary("sudo") if has_tty else None
    if has_tty and sudo_exe:
        attempted = True
        if _run_auth_cmd([sudo_exe, "-k", "-v"]):
            return True, "Authenticated via sudo.", True

    return False, "macOS OS authentication failed or was cancelled.", attempted


def _verify_posix_auth(*, gui_mode: bool, has_tty: bool) -> tuple[bool, str, bool]:
    """Authenticate on Linux/FreeBSD via pkexec (GUI), root euid, sudo, or doas.

    Returns ``(ok, message, tool_attempted)``.
    """
    attempted = False
    pkexec_exe = (
        _resolve_trusted_auth_binary("pkexec")
        if gui_mode and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        else None
    )
    if pkexec_exe:
        attempted = True
        if _run_auth_cmd([pkexec_exe, "true"]):
            return True, "Authenticated via pkexec.", True

    sudo_exe = _resolve_trusted_auth_binary("sudo") if has_tty else None
    if has_tty and sudo_exe:
        attempted = True
        if _run_auth_cmd([sudo_exe, "-k", "-v"]):
            return True, "Authenticated via sudo.", True

    doas_exe = _resolve_trusted_auth_binary("doas") if has_tty else None
    if has_tty and doas_exe:
        attempted = True
        if _run_auth_cmd([doas_exe, "true"]):
            return True, "Authenticated via doas.", True

    return False, "POSIX OS authentication failed or no privilege helper succeeded.", attempted


def _verify_windows_auth(*, reason: str) -> tuple[bool, str, bool]:
    """Authenticate on Windows via administrator check or CredUI prompt.

    Returns ``(ok, message, tool_attempted)``.
    """
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return False, "Windows ctypes.windll unavailable.", False

    try:
        credui = windll.credui

        class _CREDUI_INFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", ctypes.c_uint32),
                ("hwndParent", ctypes.c_void_p),
                ("pszMessageText", ctypes.c_wchar_p),
                ("pszCaptionText", ctypes.c_wchar_p),
                ("hbmBanner", ctypes.c_void_p),
            ]

        info = _CREDUI_INFO(
            cbSize=ctypes.sizeof(_CREDUI_INFO),
            hwndParent=None,
            pszMessageText=reason,
            pszCaptionText="llama-mcp-bridge Authorisation",
            hbmBanner=None,
        )
        auth_pkg = ctypes.c_uint32(0)
        out_buf = ctypes.c_void_p()
        out_size = ctypes.c_uint32(0)
        save = ctypes.c_int(0)
        rc = int(
            credui.CredUIPromptForWindowsCredentialsW(
                ctypes.byref(info),
                0,
                ctypes.byref(auth_pkg),
                None,
                0,
                ctypes.byref(out_buf),
                ctypes.byref(out_size),
                ctypes.byref(save),
                0x1,  # CREDUIWIN_GENERIC
            )
        )
        validated = False
        if rc == 0 and out_buf.value and out_size.value:
            user_buf = ctypes.create_unicode_buffer(256)
            dom_buf = ctypes.create_unicode_buffer(256)
            pw_buf = ctypes.create_unicode_buffer(256)
            u_len = ctypes.c_uint32(len(user_buf))
            d_len = ctypes.c_uint32(len(dom_buf))
            p_len = ctypes.c_uint32(len(pw_buf))
            unpacked = bool(
                credui.CredUnPackAuthenticationBufferW(
                    0,
                    out_buf,
                    out_size,
                    user_buf,
                    ctypes.byref(u_len),
                    dom_buf,
                    ctypes.byref(d_len),
                    pw_buf,
                    ctypes.byref(p_len),
                )
            )
            if unpacked and user_buf.value:
                token_handle = ctypes.c_void_p()
                validated = bool(
                    windll.advapi32.LogonUserW(
                        user_buf.value,
                        dom_buf.value or None,
                        pw_buf.value,
                        2,  # LOGON32_LOGON_INTERACTIVE
                        0,  # LOGON32_PROVIDER_DEFAULT
                        ctypes.byref(token_handle),
                    )
                )
                if token_handle.value:
                    windll.kernel32.CloseHandle(token_handle)
            ctypes.memset(ctypes.addressof(pw_buf), 0, ctypes.sizeof(pw_buf))
        if out_buf.value:
            try:
                if out_size.value:
                    ctypes.memset(out_buf.value, 0, out_size.value)
                windll.ole32.CoTaskMemFree(out_buf)
            except (AttributeError, OSError, TypeError):
                pass
        if rc == 0 and validated:
            return True, "Authenticated via Windows Security (CredUI).", True
        if rc == 0:
            return False, "Windows CredUI credential validation failed.", True
        return False, f"Windows CredUI authentication cancelled or failed (code={rc}).", True
    except (AttributeError, OSError) as exc:
        return False, f"Windows CredUI unavailable: {exc}", False


def _verify_tty_challenge(
    *,
    reason: str,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], Any],
) -> tuple[bool, str]:
    """Require an interactive TTY user to transcribe a fresh 6-character challenge code."""
    code = "".join(secrets.choice(_CHALLENGE_ALPHABET) for _ in range(_CHALLENGE_LEN))
    output_fn(f"{reason}\nEnter verification code to continue: {code}")
    try:
        entered = input_fn("Verification code: ").strip().upper()
    except (EOFError, KeyboardInterrupt):
        return False, "Interactive challenge cancelled."
    if entered.isascii() and hmac.compare_digest(entered, code):
        return True, "Authenticated via interactive TTY challenge."
    return False, "Interactive TTY challenge code mismatch."


def verify_human_os_auth(
    *,
    gui_mode: bool = False,
    reason: str = "Authorize llama-mcp-bridge operation",
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], Any] = print,
) -> tuple[bool, str]:
    """Verify live human presence using native OS authentication or interactive TTY challenge.

    Fails closed when ``sys.stdin`` is not a TTY and ``gui_mode`` is False so headless
    agent subprocesses cannot self-authorise.
    """
    has_tty = bool(getattr(sys.stdin, "isatty", lambda: False)())
    if not has_tty and not gui_mode:
        return False, "Refusing headless authorisation: stdin is not a TTY and gui_mode is False."

    if sys.platform == "darwin":
        ok, msg, attempted = _verify_macos_auth(gui_mode=gui_mode, reason=reason, has_tty=has_tty)
    elif os.name == "nt":
        ok, msg, attempted = _verify_windows_auth(reason=reason)
    else:
        ok, msg, attempted = _verify_posix_auth(gui_mode=gui_mode, has_tty=has_tty)

    if ok:
        return True, msg

    if not attempted and has_tty and not os.environ.get("CI"):
        return _verify_tty_challenge(reason=reason, input_fn=input_fn, output_fn=output_fn)

    return False, msg


def _restrict_windows_acl(path: Path) -> None:
    """Restrict *path* ACL on Windows to the current user only."""
    if os.name != "nt":
        return
    user = os.environ.get("USERNAME", "").strip()
    if not user:
        raise OSError("Cannot restrict Windows file ACL: USERNAME is unset.")
    res = subprocess.run(
        ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:(R,W)"],
        check=False,
        capture_output=True,
    )
    if res.returncode != 0:
        raise OSError(f"icacls failed for {path} (code={res.returncode}).")


def _write_private_bytes(path: Path, data: bytes) -> None:
    """Atomically write *data* to *path* with owner-only (0600 / Windows ACL) permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(str(tmp), flags, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    _restrict_windows_acl(tmp)
    os.replace(tmp, path)


def _resolve_registration_key(
    state_dir: Path,
    *,
    enterprise_mode: bool = False,
    create: bool = False,
) -> bytes:
    """Resolve the HMAC key for tool registration digests (single-writer creation)."""
    if enterprise_mode:
        env_key = os.environ.get("LLAMA_MCP_SIGNING_KEY", "").strip()
        if not env_key:
            raise ValueError("LLAMA_MCP_SIGNING_KEY is required when enterprise_mode is enabled.")
        return env_key.encode("utf-8")

    key_path = state_dir / _LOCAL_KEY_FILENAME
    if key_path.is_file():
        return key_path.read_bytes().strip()
    if not create:
        raise FileNotFoundError(f"Installation HMAC key not found: {key_path}")
    state_dir.mkdir(parents=True, exist_ok=True)
    raw_key = secrets.token_hex(32).encode("ascii")
    try:
        fd = os.open(str(key_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return key_path.read_bytes().strip()
    try:
        os.write(fd, raw_key)
    finally:
        os.close(fd)
    _restrict_windows_acl(key_path)
    return raw_key


def compute_tools_digest(tools_ini: Path, key: bytes) -> str:
    """Compute a keyed HMAC-SHA256 hex digest over the raw bytes of *tools_ini*."""
    raw = Path(tools_ini).read_bytes()
    return hmac.new(key, raw, hashlib.sha256).hexdigest()


def write_tools_registration(
    tools_ini: Path,
    state_dir: Path,
    *,
    enterprise_mode: bool = False,
    expected_bytes: bytes | None = None,
) -> Path:
    """Compute and persist an opaque HMAC-SHA256 registration record for *tools_ini*."""
    tools_path = Path(tools_ini).expanduser().resolve()
    if not tools_path.is_file():
        raise FileNotFoundError(f"tools.ini not found: {tools_path}")
    raw = tools_path.read_bytes()
    if expected_bytes is not None and raw != expected_bytes:
        raise ValueError("tools.ini changed on disk after validation; aborting registration.")
    state_root = Path(state_dir).expanduser()
    key = _resolve_registration_key(state_root, enterprise_mode=enterprise_mode, create=True)
    digest = hmac.new(key, raw, hashlib.sha256).hexdigest()
    record = {
        "schema_version": 1,
        "tools_ini": str(tools_path),
        "digest": digest,
        "enterprise_mode": enterprise_mode,
    }
    reg_path = state_root / _REGISTRATION_FILENAME
    _write_private_bytes(reg_path, (json.dumps(record, indent=2) + "\n").encode("utf-8"))
    return reg_path


def verify_and_read_tools_registration(
    tools_ini: Path,
    state_dir: Path,
    *,
    enterprise_mode: bool = False,
) -> tuple[bool, str, bytes | None]:
    """Verify *tools_ini* against its registration record and return ``(ok, msg, verified_bytes)``."""
    tools_path = Path(tools_ini).expanduser().resolve()
    if not tools_path.is_file():
        return False, f"tools.ini not found: {tools_path}", None
    state_root = Path(state_dir).expanduser()
    reg_path = state_root / _REGISTRATION_FILENAME
    if not reg_path.is_file():
        return False, f"No tools registration record found at {reg_path}.", None
    try:
        record = json.loads(reg_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, f"Invalid tools registration record: {exc}", None
    if not isinstance(record, dict):
        return False, "Invalid tools registration record: expected JSON object.", None
    expected_digest = str(record.get("digest", "")).strip().lower()
    if len(expected_digest) != 64 or not expected_digest.isascii() or any(
        c not in "0123456789abcdef" for c in expected_digest
    ):
        return False, "Tools registration record has a missing or malformed digest.", None
    if enterprise_mode and not bool(record.get("enterprise_mode", False)):
        return False, "Enterprise mode requires an enterprise-signed tools.ini registration record.", None
    try:
        key = _resolve_registration_key(state_root, enterprise_mode=enterprise_mode, create=False)
        raw = tools_path.read_bytes()
    except (FileNotFoundError, ValueError, OSError) as exc:
        return False, str(exc), None
    actual_digest = hmac.new(key, raw, hashlib.sha256).hexdigest()
    if hmac.compare_digest(expected_digest, actual_digest):
        return True, "tools.ini registration digest verified.", raw
    return False, "tools.ini digest mismatch: file was modified after registration.", None


def verify_tools_registration(
    tools_ini: Path,
    state_dir: Path,
    *,
    enterprise_mode: bool = False,
) -> tuple[bool, str]:
    """Verify *tools_ini* against its stored opaque HMAC-SHA256 registration record."""
    ok, msg, _ = verify_and_read_tools_registration(
        tools_ini,
        state_dir,
        enterprise_mode=enterprise_mode,
    )
    return ok, msg
