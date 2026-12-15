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


def _run_auth_cmd(cmd: list[str], *, timeout: int = 120) -> bool:
    """Execute an OS authentication command and return True iff exit code is 0."""
    try:
        res = subprocess.run(cmd, check=False, timeout=timeout)
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _verify_macos_auth(*, gui_mode: bool, reason: str, has_tty: bool) -> tuple[bool, str, bool]:
    """Authenticate on macOS via Touch ID (LocalAuthentication), osascript, or sudo.

    Returns ``(ok, message, tool_attempted)``.
    """
    attempted = False
    safe_reason = reason.replace("\\", "\\\\").replace('"', '\\"')

    if shutil.which("swift"):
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
        if _run_auth_cmd(["swift", "-e", swift_src]):
            return True, "Authenticated via macOS Touch ID.", True

    if gui_mode and shutil.which("osascript"):
        attempted = True
        script = f'do shell script "true" with prompt "{safe_reason}" with administrator privileges'
        if _run_auth_cmd(["osascript", "-e", script]):
            return True, "Authenticated via macOS administrator dialog.", True

    if has_tty and shutil.which("sudo"):
        attempted = True
        if _run_auth_cmd(["sudo", "-v"]):
            return True, "Authenticated via sudo.", True

    return False, "macOS OS authentication failed or was cancelled.", attempted


def _verify_posix_auth(*, gui_mode: bool, has_tty: bool) -> tuple[bool, str, bool]:
    """Authenticate on Linux/FreeBSD via pkexec (GUI), root euid, sudo, or doas.

    Returns ``(ok, message, tool_attempted)``.
    """
    attempted = False
    if (
        gui_mode
        and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        and shutil.which("pkexec")
    ):
        attempted = True
        if _run_auth_cmd(["pkexec", "true"]):
            return True, "Authenticated via pkexec.", True

    geteuid = getattr(os, "geteuid", None)
    if callable(geteuid) and geteuid() == 0:
        return True, "Authenticated as root (euid == 0).", True

    if has_tty and shutil.which("sudo"):
        attempted = True
        if _run_auth_cmd(["sudo", "-v"]):
            return True, "Authenticated via sudo.", True

    if has_tty and shutil.which("doas"):
        attempted = True
        if _run_auth_cmd(["doas", "true"]):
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
        if bool(windll.shell32.IsUserAnAdmin()):
            return True, "Authenticated as Windows Administrator.", True
    except (AttributeError, OSError):
        pass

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
        if out_buf.value:
            try:
                windll.ole32.CoTaskMemFree(out_buf)
            except (AttributeError, OSError):
                pass
        if rc == 0:
            return True, "Authenticated via Windows Security (CredUI).", True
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
    if hmac.compare_digest(entered, code):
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


def _write_private_bytes(path: Path, data: bytes) -> None:
    """Atomically write *data* to *path* with owner-only (0600) permissions."""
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
    os.replace(tmp, path)


def _resolve_registration_key(
    state_dir: Path,
    *,
    enterprise_mode: bool = False,
    create: bool = False,
) -> bytes:
    """Resolve the HMAC key for tool registration digests."""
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
    raw_key = secrets.token_hex(32).encode("ascii")
    _write_private_bytes(key_path, raw_key)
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
) -> Path:
    """Compute and persist an opaque HMAC-SHA256 registration record for *tools_ini*."""
    tools_path = Path(tools_ini).expanduser().resolve()
    if not tools_path.is_file():
        raise FileNotFoundError(f"tools.ini not found: {tools_path}")
    state_root = Path(state_dir).expanduser()
    key = _resolve_registration_key(state_root, enterprise_mode=enterprise_mode, create=True)
    digest = compute_tools_digest(tools_path, key)
    record = {
        "schema_version": 1,
        "tools_ini": str(tools_path),
        "digest": digest,
        "enterprise_mode": enterprise_mode,
    }
    reg_path = state_root / _REGISTRATION_FILENAME
    _write_private_bytes(reg_path, (json.dumps(record, indent=2) + "\n").encode("utf-8"))
    return reg_path


def verify_tools_registration(
    tools_ini: Path,
    state_dir: Path,
    *,
    enterprise_mode: bool = False,
) -> tuple[bool, str]:
    """Verify *tools_ini* against its stored opaque HMAC-SHA256 registration record."""
    tools_path = Path(tools_ini).expanduser().resolve()
    if not tools_path.is_file():
        return False, f"tools.ini not found: {tools_path}"
    state_root = Path(state_dir).expanduser()
    reg_path = state_root / _REGISTRATION_FILENAME
    if not reg_path.is_file():
        return False, f"No tools registration record found at {reg_path}."
    try:
        record = json.loads(reg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"Invalid tools registration record: {exc}"
    expected_digest = str(record.get("digest", "")).strip()
    if not expected_digest:
        return False, "Tools registration record is missing its digest."
    if enterprise_mode and not bool(record.get("enterprise_mode", False)):
        return False, "Enterprise mode requires an enterprise-signed tools.ini registration record."
    try:
        key = _resolve_registration_key(state_root, enterprise_mode=enterprise_mode, create=False)
    except (FileNotFoundError, ValueError) as exc:
        return False, str(exc)
    actual_digest = compute_tools_digest(tools_path, key)
    if hmac.compare_digest(expected_digest, actual_digest):
        return True, "tools.ini registration digest verified."
    return False, "tools.ini digest mismatch: file was modified after registration."
