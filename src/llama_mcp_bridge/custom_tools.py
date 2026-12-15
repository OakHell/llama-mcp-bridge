"""Sandboxed declarative custom tool runner with three-gate security."""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llama_mcp_bridge.builtin_tools import is_shadow_blocked
from llama_mcp_bridge.config import read_ini_safely
from llama_mcp_bridge.hygiene import clean_mcp_output
from llama_mcp_bridge.os_auth import verify_tools_registration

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
_UNSAFE_GIT_SUBCOMMANDS = frozenset({"push", "reset", "clean"})
_INLINE_RUNNER_FLAGS: dict[str, frozenset[str]] = {
    "python": frozenset({"-c"}),
    "python3": frozenset({"-c"}),
    "node": frozenset({"-e", "--eval"}),
    "ruby": frozenset({"-e"}),
    "perl": frozenset({"-e"}),
    "pwsh": frozenset({"-c", "-command"}),
    "powershell": frozenset({"-c", "-command"}),
    "cmd": frozenset({"/c"}),
}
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


def resolve_sandbox_path(raw_path: str, workspace_root: Path) -> Path:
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


def classify_tool_capability(command: str, args_template: Sequence[str] = ()) -> tuple[bool, list[str]]:
    """Classify whether ``command`` + ``args_template`` is unsafe/write-capable.

    Unwraps ``env``, ``busybox``, and Windows ``wsl`` / ``wsl.exe`` (blocking bare
    interactive ``wsl`` without ``-e``/``--exec``/``--`` and recursively inspecting
    the inner command).
    """
    reasons: list[str] = []
    cmd_base = Path(command.strip()).name.lower().removesuffix(".exe")
    args = list(args_template)

    # Unwrap `env [KEY=VAL ...] <real_cmd> ...`
    if cmd_base == "env":
        idx = 0
        while idx < len(args) and (args[idx].startswith("-") or "=" in args[idx]):
            idx += 1
        if idx < len(args):
            return classify_tool_capability(args[idx], args[idx + 1 :])
        return True, ["Bare 'env' invocation without target command."]

    # Unwrap `busybox <applet> ...`
    if cmd_base == "busybox" and args:
        return classify_tool_capability(args[0], args[1:])

    # Unwrap Windows `wsl` / `wsl.exe`
    if cmd_base == "wsl":
        exec_idx: int | None = None
        for i, tok in enumerate(args):
            if tok in ("-e", "--exec", "--"):
                exec_idx = i
                break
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
        for tok in args:
            if not tok.startswith("-"):
                if tok.lower() in _UNSAFE_GIT_SUBCOMMANDS:
                    reasons.append(f"Invokes mutating git subcommand 'git {tok.lower()}'")
                break

    if any(tok in (">", ">>") or tok.startswith((">", ">>")) for tok in args):
        reasons.append("Contains shell redirection operator ('>' / '>>')")

    return bool(reasons), reasons


def load_custom_tools(
    tools_ini: Path,
    *,
    integrity_mode: str | None = None,
    require_registration: bool = False,
    state_dir: Path | None = None,
    enterprise_mode: bool = False,
    require_policy: bool = False,
    enforce_capability: bool = False,
) -> dict[str, CustomToolSpec]:
    """Load ``[tool:<name>]`` definitions from *tools_ini*."""
    if not tools_ini.is_file():
        return {}
    if require_registration:
        reg_ok, reg_msg = verify_tools_registration(
            tools_ini,
            state_dir or tools_ini.parent,
            enterprise_mode=enterprise_mode,
        )
        if not reg_ok:
            raise CustomToolError(
                f"Custom tools disabled: {reg_msg} Run 'llama-mcp-tools register' to authorise tools.ini."
            )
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
        cp = configparser.ConfigParser(interpolation=None)
        cp.read_string(verified_bytes.decode("utf-8"))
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
            raise CustomToolError(block_reason)
        raw_args = cp.get(section, "args_template", fallback="").strip()
        args_tpl = tuple(shlex.split(raw_args)) if raw_args else ()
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


class CustomToolRegistry:
    """Three-gate default-deny registry and sandboxed executor for custom tools."""

    def __init__(
        self,
        tools: Mapping[str, CustomToolSpec] | None = None,
        *,
        tools_ini: Path | None = None,
        state_dir: Path | None = None,
        enterprise_mode: bool = False,
    ) -> None:
        self.tools: dict[str, CustomToolSpec] = dict(tools or {})
        self._tools_ini = tools_ini
        self._state_dir = state_dir
        self._enterprise_mode = enterprise_mode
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

        # Gate 1: Three-gate default-deny
        if not global_enabled or not spec.enabled or not runtime_opt_in:
            raise CustomToolError(
                f"Custom tool '{name}' is disabled (requires global_enabled=True, tool enabled=True, and runtime_opt_in=True)."
            )

        # In-memory runtime verification against registered tools.ini digest + structural check
        if self._tools_ini is not None:
            reg_ok, reg_msg = verify_tools_registration(
                self._tools_ini,
                self._state_dir or self._tools_ini.parent,
                enterprise_mode=self._enterprise_mode,
            )
            if not reg_ok:
                raise CustomToolError(
                    f"Runtime verification failed for '{name}': {reg_msg} "
                    "Run 'llama-mcp-tools register' to re-authorise tools.ini."
                )
        _validate_placeholders(spec.args_template, name)
        is_unsafe, unsafe_reasons = classify_tool_capability(spec.command, spec.args_template)
        if is_unsafe and not spec.allow_write:
            raise CustomToolError(
                f"Custom tool '{name}' is unsafe/write-capable ({'; '.join(unsafe_reasons)}) "
                "and lacks 'allow_write = true'."
            )
        if model_initiated and (spec.allow_write or is_unsafe) and name not in self._approved_unsafe_tools:
            if consent_fn is None or not consent_fn(name, unsafe_reasons):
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
        return {
            "tool": name,
            "exit_code": proc.returncode,
            "output": output,
            "truncated": truncated,
        }
