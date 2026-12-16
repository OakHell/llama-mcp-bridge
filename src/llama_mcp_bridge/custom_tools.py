"""Sandboxed declarative custom tool runner with three-gate security."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import shlex
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from llama_mcp_bridge.builtin_tools import is_shadow_blocked, normalise_executable_name
from llama_mcp_bridge.config import read_ini_safely
from llama_mcp_bridge.hygiene import clean_mcp_output
from llama_mcp_bridge.os_auth import verify_and_read_tools_registration

_LOGGER = logging.getLogger("llama_mcp_bridge.custom_tools")
VALID_PRESET_ACCESS_MODES = frozenset({"safe_by_default", "explicit_opt_in"})
_ALLOWED_TOOL_INI_KEYS = frozenset(
    {
        "command",
        "args_template",
        "description",
        "schema",
        "timeout_sec",
        "max_output_bytes",
        "enabled",
        "allow_write",
        "allowed_presets",
    }
)
_SHELL_BINARIES = frozenset(
    {
        "sh", "bash", "zsh", "fish", "dash", "ash", "ksh", "mksh", "csh", "tcsh",
        "nu", "xonsh", "elvish", "ion", "oil", "osh", "ysh",
        "cmd", "powershell", "pwsh",
    }
)
_UNSAFE_BINARIES = frozenset(
    {
        "rm", "mv", "cp", "dd", "tee", "truncate", "chmod", "chown",
        "sudo", "doas", "pkexec",
        "curl", "wget", "nc", "ncat", "ssh", "scp", "rsync",
    }
)
_SAFE_GIT_SUBCOMMANDS = frozenset(
    {"status", "diff", "log", "show", "rev-parse", "ls-files", "grep", "describe", "blame"}
)
_INLINE_RUNNER_FLAGS: dict[str, frozenset[str]] = {
    "python": frozenset({"-c", "-m"}),
    "python3": frozenset({"-c", "-m"}),
    "node": frozenset({"-e", "--eval", "-p", "--print"}),
    "ruby": frozenset({"-e"}),
    "perl": frozenset({"-e"}),
    "pwsh": frozenset({"-c", "-command", "-enc", "-encodedcommand", "-e"}),
    "powershell": frozenset({"-c", "-command", "-enc", "-encodedcommand", "-e"}),
    "cmd": frozenset({"/c", "/k"}),
}
_SHELL_META_TOKENS = frozenset({";", "&&", "||", "|", "<", ">", ">>"})
_WSL_VALUE_FLAGS = frozenset({"-d", "--distribution", "-u", "--user", "--cd", "--shell-type"})
_ENV_VALUE_FLAGS = frozenset({"-u", "--unset", "-C", "--chdir"})
_XARGS_VALUE_FLAGS = frozenset({"-I", "-n", "-P", "-L", "-s", "-d", "-E"})
_PLACEHOLDER_RE = re.compile(r"\{([^{}]*)\}")
_VALID_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_HARD_MAX_TIMEOUT_SEC = 60.0
_HARD_MAX_OUTPUT_BYTES = 131072
_SENSITIVE_ENV_SUBSTRINGS = (
    "API_KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PRIVATE_KEY",
    "CREDENTIAL",
    "AUTH",
)
_SENSITIVE_ENV_PREFIXES = ("AWS_", "GITHUB_", "OPENAI_", "ANTHROPIC_", "HF_")
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_BLOCKED_INTERNAL_PARTS = frozenset({".env"})


class CustomToolError(ValueError):
    """Raised when a custom tool invocation violates security gates."""


@dataclass(frozen=True)
class CustomToolSpec:
    """Declarative specification for a ``[tool:<name>]`` entry in ``tools.ini``."""

    name: str
    command: str
    args_template: tuple[str, ...] = ()
    description: str = ""
    schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    timeout_sec: float = 15.0
    max_output_bytes: int = 32768
    enabled: bool = False
    allow_write: bool = False
    allowed_presets: tuple[str, ...] = ()


def resolve_custom_tool_path(raw_path: str, workspace_root: Path) -> Path:
    """Resolve *raw_path* inside *workspace_root*, blocking traversal, symlinks, and secrets."""
    if "\x00" in raw_path:
        raise CustomToolError("Path contains NUL byte.")
    cleaned = raw_path.strip()
    if not cleaned:
        raise CustomToolError("Path cannot be empty.")
    stem = Path(cleaned).name.split(".")[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        raise CustomToolError(f"Blocked reserved device name: {cleaned}")

    root_resolved = workspace_root.resolve()
    candidate = Path(cleaned)
    target = (root_resolved / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
    try:
        rel = target.relative_to(root_resolved)
    except ValueError as exc:
        raise CustomToolError(f"Path '{raw_path}' escapes workspace_root '{root_resolved}'.") from exc

    rel_parts = rel.parts
    if any(part.lower() in _BLOCKED_INTERNAL_PARTS or part.lower().startswith(".env") for part in rel_parts):
        raise CustomToolError(f"Access to sensitive internal path '{raw_path}' is blocked.")
    if len(rel_parts) >= 2 and rel_parts[0] == ".git" and rel_parts[1] == "hooks":
        raise CustomToolError("Access to .git/hooks is blocked.")
    return target


resolve_sandbox_path = resolve_custom_tool_path


def sanitize_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of *base_env* with secret/credential environment variables stripped."""
    src = os.environ if base_env is None else base_env
    clean: dict[str, str] = {}
    for k, v in src.items():
        upper = k.upper()
        if any(sub in upper for sub in _SENSITIVE_ENV_SUBSTRINGS):
            continue
        if upper.startswith(_SENSITIVE_ENV_PREFIXES) or upper in {
            "LD_PRELOAD",
            "LD_LIBRARY_PATH",
            "DYLD_INSERT_LIBRARIES",
            "PYTHONPATH",
            "NODE_OPTIONS",
            "LLAMA_MCP_SIGNING_KEY",
        }:
            continue
        clean[k] = v
    return clean


def validate_tool_arguments(
    spec: CustomToolSpec,
    arguments: dict[str, Any],
    workspace_root: Path,
) -> dict[str, str]:
    """Validate *arguments* against *spec.schema*, blocking flag injection and path escapes."""
    props: dict[str, Any] = dict(spec.schema.get("properties", {}))
    required: list[str] = list(spec.schema.get("required", []))

    for req in required:
        if req not in arguments:
            raise CustomToolError(f"Missing required argument: '{req}'.")

    unknown = [k for k in arguments if k not in props]
    if unknown:
        raise CustomToolError(f"Unknown argument(s): {', '.join(unknown)}.")

    resolved_args: dict[str, str] = {}
    for key, val in arguments.items():
        prop = props.get(key, {})
        expected_type = str(prop.get("type", "string")).lower()
        if expected_type == "integer":
            if isinstance(val, bool) or not isinstance(val, int):
                raise CustomToolError(f"Argument '{key}' must be an integer.")
        elif expected_type == "number":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise CustomToolError(f"Argument '{key}' must be a number.")
        elif expected_type == "boolean":
            if not isinstance(val, bool):
                raise CustomToolError(f"Argument '{key}' must be a boolean.")
        else:
            if not isinstance(val, str):
                raise CustomToolError(f"Argument '{key}' must be a string.")

        sval = str(val)
        if "\x00" in sval:
            raise CustomToolError(f"Argument '{key}' contains NUL byte.")
        allowed_enum = prop.get("enum")
        if allowed_enum is not None and val not in allowed_enum:
            raise CustomToolError(f"Argument '{key}' must be one of {allowed_enum}.")

        pattern = prop.get("pattern")
        if pattern is not None and not re.fullmatch(str(pattern), sval):
            raise CustomToolError(f"Argument '{key}' does not match required pattern.")

        if expected_type == "string" and sval.startswith("-") and (allowed_enum is None or val not in allowed_enum):
            raise CustomToolError(f"Flag-like argument '{key}={sval}' is blocked.")

        if prop.get("format") == "path" or expected_type == "path":
            safe_path = resolve_sandbox_path(sval, workspace_root)
            resolved_args[key] = str(safe_path)
        else:
            resolved_args[key] = sval

    return resolved_args


def is_custom_tools_enabled(bridge_ini: Path) -> bool:
    """Return True if ``[tools] custom_tools_enabled`` is truthy in *bridge_ini*."""
    if not bridge_ini.is_file():
        return False
    cp = read_ini_safely(bridge_ini)
    if not cp.has_section("tools"):
        return False
    raw = cp.get("tools", "custom_tools_enabled", fallback="").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def parse_tools_policy(tools_ini: Path, *, require_explicit: bool = True) -> str:
    """Return the validated ``[policy] preset_access`` mode from *tools_ini*."""
    if not tools_ini.is_file():
        if require_explicit:
            raise CustomToolError(f"tools.ini not found: {tools_ini}")
        return "explicit_opt_in"
    cp = read_ini_safely(tools_ini)
    raw = cp.get("policy", "preset_access", fallback="").strip().lower()
    if raw in VALID_PRESET_ACCESS_MODES:
        return raw
    if not raw and not require_explicit:
        return "explicit_opt_in"
    raise CustomToolError(
        "Invalid or missing [policy] preset_access in tools.ini; "
        "expected 'safe_by_default' or 'explicit_opt_in'."
    )


def _parse_allowed_presets(raw_value: str, tool_name: str) -> tuple[str, ...]:
    """Parse a comma-separated ``allowed_presets`` list, rejecting wildcard ``*``."""
    if not raw_value.strip():
        return ()
    presets: list[str] = []
    seen: set[str] = set()
    for part in raw_value.split(","):
        token = part.strip()
        if not token:
            continue
        if token == "*":
            raise CustomToolError(
                f"Wildcard '*' is forbidden in allowed_presets for tool '{tool_name}'."
            )
        if token not in seen:
            seen.add(token)
            presets.append(token)
    if not presets:
        raise CustomToolError(
            f"Invalid allowed_presets '{raw_value}' for tool '{tool_name}': no preset names found."
        )
    return tuple(presets)


def _validate_placeholders(args_template: Sequence[str], tool_name: str) -> None:
    """Validate ``{placeholder}`` syntax across *args_template*."""
    for token in args_template:
        stripped = _PLACEHOLDER_RE.sub("", token)
        if "{" in stripped or "}" in stripped:
            raise CustomToolError(f"Malformed placeholder brace in tool '{tool_name}': {token!r}")
        for match in _PLACEHOLDER_RE.finditer(token):
            ident = match.group(1)
            if not _VALID_IDENT_RE.match(ident):
                raise CustomToolError(f"Invalid placeholder '{{{ident}}}' in tool '{tool_name}'.")


def _unwrap_launcher(command: str, args_template: Sequence[str]) -> tuple[str, list[str]]:
    """Unwrap transparent command launchers (env, busybox, nohup, nice, ionice, timeout, stdbuf, xargs)."""
    cmd_base = normalise_executable_name(command)
    args = list(args_template)

    if cmd_base == "env":
        idx = 0
        while idx < len(args):
            tok = args[idx]
            if tok in _ENV_VALUE_FLAGS:
                idx += 2
            elif tok.startswith("-") or "=" in tok:
                idx += 1
            else:
                break
        if idx < len(args):
            return _unwrap_launcher(args[idx], args[idx + 1 :])
        return command, args

    if cmd_base == "busybox" and args:
        return _unwrap_launcher(args[0], args[1:])

    if cmd_base == "nohup" and args:
        return _unwrap_launcher(args[0], args[1:])

    if cmd_base in ("nice", "ionice", "stdbuf"):
        idx = 0
        while idx < len(args) and args[idx].startswith("-"):
            if args[idx] in ("-n", "-c", "-i", "-o", "-e") and idx + 1 < len(args):
                idx += 2
            else:
                idx += 1
        if idx < len(args):
            return _unwrap_launcher(args[idx], args[idx + 1 :])
        return command, args

    if cmd_base == "timeout":
        idx = 0
        while idx < len(args) and args[idx].startswith("-"):
            if args[idx] in ("-k", "-s", "--signal", "--kill-after") and idx + 1 < len(args):
                idx += 2
            else:
                idx += 1
        # Skip duration token
        if idx + 1 < len(args):
            return _unwrap_launcher(args[idx + 1], args[idx + 2 :])
        return command, args

    if cmd_base == "xargs":
        idx = 0
        while idx < len(args) and args[idx].startswith("-"):
            if args[idx] in _XARGS_VALUE_FLAGS and idx + 1 < len(args):
                idx += 2
            else:
                idx += 1
        if idx < len(args):
            return _unwrap_launcher(args[idx], args[idx + 1 :])
        return command, args

    return command, args


def classify_tool_capability(command: str, args_template: Sequence[str] = ()) -> tuple[bool, list[str]]:
    """Classify whether ``command`` + ``args_template`` is unsafe/write-capable.

    Normalises POSIX/Windows paths and ``.exe``/``.cmd``/``.bat`` suffixes, unwraps
    transparent launchers (``env``, ``busybox``, ``nohup``, ``nice``, ``ionice``,
    ``timeout``, ``stdbuf``, ``xargs``), and parses Windows ``wsl`` / ``wsl.exe``
    global flags before recursively inspecting the inner command.
    """
    unwrapped_cmd, args = _unwrap_launcher(command, args_template)
    cmd_base = normalise_executable_name(unwrapped_cmd)
    reasons: list[str] = []

    if cmd_base == "env":
        return True, ["Bare 'env' invocation without target command."]

    # Unwrap Windows `wsl` / `wsl.exe` with accurate global option parsing
    if cmd_base == "wsl":
        idx = 0
        exec_idx: int | None = None
        while idx < len(args):
            tok = args[idx]
            if tok in ("-e", "--exec", "--"):
                exec_idx = idx
                break
            if tok in _WSL_VALUE_FLAGS:
                idx += 2
            else:
                idx += 1
        if exec_idx is None or exec_idx + 1 >= len(args):
            raise CustomToolError(
                "Bare/interactive 'wsl' invocation is blocked; specify an explicit execution flag "
                "(-e, --exec, or --) followed by the inner command."
            )
        inner_cmd = args[exec_idx + 1]
        inner_args = args[exec_idx + 2 :]
        return classify_tool_capability(inner_cmd, inner_args)

    if cmd_base in _SHELL_BINARIES:
        reasons.append(f"Invokes shell '{cmd_base}'")

    runner_flags = _INLINE_RUNNER_FLAGS.get(cmd_base)
    if runner_flags:
        for tok in args:
            if tok.lower() in runner_flags:
                reasons.append(f"Invokes inline code runner '{cmd_base} {tok}'")
                break

    if cmd_base in _UNSAFE_BINARIES:
        reasons.append(f"Invokes mutating/network/privilege binary '{cmd_base}'")

    if cmd_base == "git":
        subcmd: str | None = None
        for tok in args:
            if not tok.startswith("-"):
                subcmd = tok.lower()
                break
        if subcmd is None or subcmd not in _SAFE_GIT_SUBCOMMANDS:
            reasons.append(f"Invokes non-read-only git subcommand 'git {subcmd or ''}'".strip())

    for tok in args:
        if tok in _SHELL_META_TOKENS or tok.startswith((">", ">>", "<")) or "$(" in tok or "`" in tok:
            reasons.append(f"Contains shell metacharacter/chaining token ({tok!r})")
            break

    return bool(reasons), reasons


def _emit_audit_event(audit_ledger: Any | None, event: str, payload: dict[str, Any]) -> None:
    """Append *event* to *audit_ledger* when configured."""
    if audit_ledger is not None:
        audit_ledger.append(event, payload)


def load_custom_tools(
    tools_ini: Path,
    *,
    integrity_mode: str | None = None,
    require_registration: bool = False,
    state_dir: Path | None = None,
    enterprise_mode: bool = False,
    require_policy: bool = False,
    enforce_capability: bool = False,
    enterprise_tool_policy: Any | None = None,
    audit_ledger: Any | None = None,
) -> dict[str, CustomToolSpec]:
    """Load ``[tool:<name>]`` definitions from *tools_ini*."""
    if not tools_ini.is_file():
        return {}
    if enterprise_tool_policy is not None and getattr(enterprise_tool_policy, "tool_policy", "inherit") == "disabled":
        reason = "Custom tools are disabled org-wide by enterprise tool_policy=disabled."
        _emit_audit_event(audit_ledger, "tools_policy_denied", {"reason": reason, "tools_ini": str(tools_ini)})
        raise CustomToolError(reason)
    verified_reg_bytes: bytes | None = None
    if require_registration:
        reg_ok, reg_msg, verified_reg_bytes = verify_and_read_tools_registration(
            tools_ini,
            state_dir or tools_ini.parent,
            enterprise_mode=enterprise_mode,
        )
        if not reg_ok or verified_reg_bytes is None:
            reason = f"Custom tools disabled: {reg_msg} Run 'llama-mcp-tools register' to authorise tools.ini."
            _emit_audit_event(audit_ledger, "tools_policy_denied", {"reason": reason, "tools_ini": str(tools_ini)})
            raise CustomToolError(reason)
    eff_mode = (
        integrity_mode
        if integrity_mode is not None
        else os.environ.get("LLAMA_MCP_INTEGRITY_MODE", "none")
    ).strip().lower()
    if eff_mode in ("static", "chained"):
        import configparser

        from llama_mcp_bridge.signing import read_and_verify_raw_bytes

        key = os.environ.get("LLAMA_MCP_SIGNING_KEY", "").strip().encode("utf-8")
        if not key:
            raise CustomToolError("LLAMA_MCP_SIGNING_KEY is required when integrity_mode is static/chained.")
        sig_path = tools_ini.with_suffix(tools_ini.suffix + ".sig")
        try:
            verified_bytes = read_and_verify_raw_bytes(tools_ini, sig_path, key)
        except (OSError, ValueError) as exc:
            raise CustomToolError(f"tools.ini signature verification failed: {exc}") from exc
        if verified_reg_bytes is not None and verified_bytes != verified_reg_bytes:
            raise CustomToolError("tools.ini changed between registration and signature verification.")
        cp = configparser.ConfigParser(interpolation=None)
        cp.read_string(verified_bytes.decode("utf-8"))
    elif verified_reg_bytes is not None:
        import configparser

        cp = configparser.ConfigParser(interpolation=None)
        cp.read_string(verified_reg_bytes.decode("utf-8"))
    else:
        cp = read_ini_safely(tools_ini)
    if require_policy or cp.has_section("policy"):
        raw_policy = cp.get("policy", "preset_access", fallback="").strip().lower()
        if raw_policy not in VALID_PRESET_ACCESS_MODES:
            raise CustomToolError(
                "Invalid or missing [policy] preset_access in tools.ini; "
                "expected 'safe_by_default' or 'explicit_opt_in'."
            )
    tools: dict[str, CustomToolSpec] = {}
    for section in cp.sections():
        if not section.startswith("tool:"):
            continue
        name = section[5:].strip()
        if not name:
            continue
        if enforce_capability or require_policy:
            unknown_keys = [k for k in cp.options(section) if k.lower() not in _ALLOWED_TOOL_INI_KEYS]
            if unknown_keys:
                raise CustomToolError(
                    f"Unknown key(s) in [tool:{name}]: {', '.join(sorted(unknown_keys))}."
                )
        raw_cmd = cp.get(section, "command", fallback="").strip()
        if not raw_cmd:
            continue
        blocked, block_reason = is_shadow_blocked(name, raw_cmd)
        if blocked:
            _emit_audit_event(audit_ledger, "tools_policy_denied", {"tool": name, "reason": block_reason})
            raise CustomToolError(block_reason)
        raw_args = cp.get(section, "args_template", fallback="").strip()
        args_tpl = tuple(shlex.split(raw_args)) if raw_args else ()
        unwrapped_cmd, _ = _unwrap_launcher(raw_cmd, args_tpl)
        blocked_u, block_reason_u = is_shadow_blocked(name, unwrapped_cmd)
        if blocked_u:
            _emit_audit_event(audit_ledger, "tools_policy_denied", {"tool": name, "reason": block_reason_u})
            raise CustomToolError(block_reason_u)
        if enterprise_tool_policy is not None:
            from llama_mcp_bridge.enterprise.policy import evaluate_enterprise_tool_policy

            ep_ok, _, ep_reason = evaluate_enterprise_tool_policy(enterprise_tool_policy, unwrapped_cmd)
            if not ep_ok:
                _emit_audit_event(audit_ledger, "tools_policy_denied", {"tool": name, "reason": ep_reason})
                raise CustomToolError(ep_reason)
        _validate_placeholders(args_tpl, name)
        raw_schema = cp.get(section, "schema", fallback="{}").strip()
        try:
            schema = json.loads(raw_schema) if raw_schema else {}
        except ValueError:
            schema = {}
        timeout_sec = min(_HARD_MAX_TIMEOUT_SEC, max(1.0, cp.getfloat(section, "timeout_sec", fallback=15.0)))
        max_bytes = min(_HARD_MAX_OUTPUT_BYTES, max(256, cp.getint(section, "max_output_bytes", fallback=32768)))
        allowed_presets = _parse_allowed_presets(cp.get(section, "allowed_presets", fallback=""), name)
        allow_write = cp.getboolean(section, "allow_write", fallback=False)
        if enforce_capability or require_policy:
            is_unsafe, unsafe_reasons = classify_tool_capability(raw_cmd, args_tpl)
            if is_unsafe and not allow_write:
                raise CustomToolError(
                    f"Tool '{name}' is classified as unsafe/write-capable "
                    f"({'; '.join(unsafe_reasons)}) and requires 'allow_write = true'."
                )
        tools[name] = CustomToolSpec(
            name=name,
            command=raw_cmd,
            args_template=args_tpl,
            description=cp.get(section, "description", fallback="").strip(),
            schema=schema if isinstance(schema, dict) else {},
            timeout_sec=timeout_sec,
            max_output_bytes=max_bytes,
            enabled=cp.getboolean(section, "enabled", fallback=False),
            allow_write=allow_write,
            allowed_presets=allowed_presets,
        )
    return tools


def resolve_tools_for_preset(
    preset: str,
    tools: Mapping[str, CustomToolSpec],
    *,
    preset_access: str = "explicit_opt_in",
    models_ini: Path | None = None,
    warn_fn: Callable[[str], Any] | None = None,
    enterprise_tool_policy: Any | None = None,
    audit_ledger: Any | None = None,
) -> dict[str, CustomToolSpec]:
    """Resolve enabled custom tools accessible to *preset* under *preset_access*.

    ``tools.ini`` ``allowed_presets`` is the sole authority. If *models_ini* still
    contains a legacy ``tools = ...`` key for *preset* that disagrees with the
    resolved tool set, it is ignored and a clear warning is emitted.
    """
    mode = preset_access.strip().lower()
    if mode not in VALID_PRESET_ACCESS_MODES:
        raise CustomToolError(
            f"Invalid preset_access mode '{preset_access}'; expected 'safe_by_default' or 'explicit_opt_in'."
        )
    if enterprise_tool_policy is not None:
        ent_mode = getattr(enterprise_tool_policy, "tool_policy", "inherit")
        if ent_mode == "disabled":
            _emit_audit_event(
                audit_ledger,
                "tools_policy_denied",
                {"preset": preset, "reason": "enterprise tool_policy=disabled"},
            )
            return {}
        if ent_mode == "explicit_only":
            mode = "explicit_opt_in"
    resolved: dict[str, CustomToolSpec] = {}
    for name, spec in tools.items():
        if not spec.enabled:
            continue
        if mode == "explicit_opt_in":
            if preset in spec.allowed_presets:
                resolved[name] = spec
        else:  # safe_by_default
            if spec.allow_write:
                if preset in spec.allowed_presets:
                    resolved[name] = spec
            else:
                if not spec.allowed_presets or preset in spec.allowed_presets:
                    resolved[name] = spec

    if models_ini is not None and models_ini.is_file():
        cp = read_ini_safely(models_ini)
        if cp.has_section(preset) and cp.has_option(preset, "tools"):
            legacy_raw = cp.get(preset, "tools", fallback="").strip()
            legacy_set = {t.strip() for t in legacy_raw.split(",") if t.strip()}
            if legacy_set != set(resolved.keys()):
                msg = (
                    f"Warning: models.ini [{preset}] defines legacy 'tools = {legacy_raw}' "
                    f"which disagrees with authoritative tools.ini policy ({sorted(resolved.keys())}); "
                    "ignoring models.ini. Run 'llama-mcp-tools register' to migrate."
                )
                if warn_fn is not None:
                    warn_fn(msg)
                else:
                    _LOGGER.warning("%s", msg)
    return resolved


def _truncate_utf8(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text, False
    truncated = encoded[:max_bytes].decode("utf-8", errors="ignore")
    return truncated, True


def _spec_fingerprint(spec: CustomToolSpec) -> str:
    """Compute an in-memory integrity fingerprint for *spec* (including schema, timeout, and output limit)."""
    payload = json.dumps(
        {
            "name": spec.name,
            "command": spec.command,
            "args_template": list(spec.args_template),
            "schema": spec.schema,
            "timeout_sec": spec.timeout_sec,
            "max_output_bytes": spec.max_output_bytes,
            "enabled": spec.enabled,
            "allow_write": spec.allow_write,
            "allowed_presets": list(spec.allowed_presets),
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class CustomToolRegistry:
    """Three-gate default-deny registry and sandboxed executor for custom tools."""

    def __init__(
        self,
        tools: Mapping[str, CustomToolSpec] | None = None,
        *,
        tools_ini: Path | None = None,
        state_dir: Path | None = None,
        enterprise_mode: bool = False,
        audit_ledger: Any | None = None,
    ) -> None:
        self.tools: dict[str, CustomToolSpec] = {
            k: replace(v, schema=copy.deepcopy(v.schema)) for k, v in (tools or {}).items()
        }
        self._spec_fingerprints: dict[str, str] = {
            k: _spec_fingerprint(v) for k, v in self.tools.items()
        }
        self._tools_ini = tools_ini
        self._state_dir = state_dir
        self._enterprise_mode = enterprise_mode
        self._audit_ledger = audit_ledger
        self._loaded_tools_sha256: str | None = (
            hashlib.sha256(tools_ini.read_bytes()).hexdigest()
            if (tools_ini is not None and tools_ini.is_file())
            else None
        )
        self._approved_unsafe_tools: set[str] = set()

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        workspace_root: Path,
        global_enabled: bool = False,
        runtime_opt_in: bool = False,
        model_initiated: bool = False,
        consent_fn: Callable[[str, list[str]], bool] | None = None,
    ) -> dict[str, Any]:
        """Execute *name* under three-gate default-deny and ``shell=False`` isolation."""
        if name not in self.tools:
            raise CustomToolError(f"Unknown custom tool: '{name}'.")
        spec = self.tools[name]

        # In-memory spec integrity check (detects post-registration mutation of loaded CustomToolSpec)
        if self._spec_fingerprints.get(name) != _spec_fingerprint(spec):
            raise CustomToolError(
                f"In-memory CustomToolSpec tampering detected for '{name}'; execution blocked."
            )

        # Gate 1: Three-gate default-deny
        if not global_enabled or not spec.enabled or not runtime_opt_in:
            raise CustomToolError(
                f"Custom tool '{name}' is disabled (requires global_enabled=True, tool enabled=True, and runtime_opt_in=True)."
            )

        # In-memory runtime verification against registered tools.ini digest + structural check
        if self._tools_ini is not None:
            reg_ok, reg_msg, live_bytes = verify_and_read_tools_registration(
                self._tools_ini,
                self._state_dir or self._tools_ini.parent,
                enterprise_mode=self._enterprise_mode,
            )
            if not reg_ok or live_bytes is None:
                raise CustomToolError(
                    f"Runtime verification failed for '{name}': {reg_msg} "
                    "Run 'llama-mcp-tools register' to re-authorise tools.ini."
                )
            if (
                self._loaded_tools_sha256 is not None
                and hashlib.sha256(live_bytes).hexdigest() != self._loaded_tools_sha256
            ):
                self._approved_unsafe_tools.clear()
                raise CustomToolError(
                    f"tools.ini changed since registry was loaded for '{name}'; reload required."
                )
        _validate_placeholders(spec.args_template, name)
        is_unsafe, unsafe_reasons = classify_tool_capability(spec.command, spec.args_template)
        if is_unsafe and not spec.allow_write:
            raise CustomToolError(
                f"Custom tool '{name}' is unsafe/write-capable ({'; '.join(unsafe_reasons)}) "
                "and lacks 'allow_write = true'."
            )
        if model_initiated and (spec.allow_write or is_unsafe) and name not in self._approved_unsafe_tools:
            approved = bool(consent_fn is not None and consent_fn(name, unsafe_reasons))
            _emit_audit_event(
                self._audit_ledger,
                "custom_tool_consent",
                {"tool": name, "approved": approved, "reasons": list(unsafe_reasons)},
            )
            if not approved:
                raise CustomToolError(
                    f"Model-initiated execution of unsafe/write-capable tool '{name}' "
                    "requires explicit runtime consent."
                )
            self._approved_unsafe_tools.add(name)

        # Gate 3: Schema, path containment & flag-injection validation
        safe_args = validate_tool_arguments(spec, arguments, workspace_root)
        from collections import defaultdict

        fmt_args = defaultdict(str, safe_args)
        argv = [spec.command] + [arg.format_map(fmt_args) for arg in spec.args_template]

        # Gate 2: Execution isolation (shell=False, cwd=workspace_root, sanitized env)
        proc = subprocess.run(
            argv,
            shell=False,
            cwd=str(workspace_root.resolve()),
            env=sanitize_env(),
            timeout=spec.timeout_sec,
            capture_output=True,
            text=True,
            check=False,
        )
        combined = proc.stdout or ""
        if proc.stderr:
            combined = f"{combined}\n{proc.stderr}" if combined else proc.stderr
        cleaned = clean_mcp_output(combined, include_audit_notice=False)
        output, truncated = _truncate_utf8(cleaned, spec.max_output_bytes)
        audit_error: str | None = None
        if self._audit_ledger is not None:
            from llama_mcp_bridge.secrets import SecretVault

            vault = SecretVault()
            redacted_args: dict[str, str] = {}
            for ak, av in safe_args.items():
                if av:
                    vault.register_value(av)
                    redacted_args[ak] = vault.redact(av)
                else:
                    redacted_args[ak] = ""
            try:
                _emit_audit_event(
                    self._audit_ledger,
                    "custom_tool_executed",
                    {"tool": name, "exit_code": proc.returncode, "arguments": redacted_args},
                )
            except OSError as exc:
                audit_error = str(exc)
        result: dict[str, Any] = {
            "tool": name,
            "exit_code": proc.returncode,
            "output": output,
            "truncated": truncated,
        }
        if audit_error is not None:
            result["audit_error"] = audit_error
        return result
