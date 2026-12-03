"""Diagnostics, benchmarking, update checking, and config introspection for llama-mcp-bridge."""

from __future__ import annotations

import configparser
import difflib
import importlib.metadata
import json
import re
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import requests

from llama_mcp_bridge.config import BridgeConfig, load_config, migrate_bridge_ini
from llama_mcp_bridge.gguf_header import parse_gguf_header
from llama_mcp_bridge.hardware import SystemProfile, detect_hardware
from llama_mcp_bridge.presets import generate_models_ini, migrate_models_ini
from llama_mcp_bridge.supervisor import LlamaSupervisor, materialize_server_models_ini

__all__ = [
    "check_for_update",
    "diff_config_against_defaults",
    "export_merged_config",
    "get_model_info",
    "run_profile_benchmark",
    "run_selftest",
]

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def _parse_semver(tag: str) -> tuple[int, int, int] | None:
    m = _SEMVER_RE.match(tag.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def check_for_update(
    repo_url: str = "https://github.com/OakHell/llama-mcp-bridge",
    timeout: float = 10.0,
) -> tuple[str, str | None, bool]:
    """Compare installed version against SemVer tags on the remote Git repository."""
    current = importlib.metadata.version("llama-mcp-bridge")
    cur_tuple = _parse_semver(current.split(".post")[0]) or (0, 0, 0)
    try:
        res = subprocess.run(
            ["git", "ls-remote", "--tags", repo_url],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"git ls-remote unavailable or timed out: {exc}") from exc
    if res.returncode != 0:
        raise RuntimeError(f"git ls-remote failed (exit {res.returncode}): {res.stderr.strip()}")

    best_tag: str | None = None
    best_tuple: tuple[int, int, int] = cur_tuple
    for line in res.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        ref = parts[1]
        if ref.endswith("^{}"):
            continue
        tag = ref.removeprefix("refs/tags/")
        parsed = _parse_semver(tag)
        if parsed and parsed > best_tuple:
            best_tuple = parsed
            best_tag = tag

    return current, best_tag, best_tag is not None


def export_merged_config(models_ini: Path) -> str:
    """Return effective merged [*] + [preset] INI configuration."""
    if not models_ini.is_file():
        raise FileNotFoundError(f"models.ini not found at {models_ini}")
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(models_ini, encoding="utf-8")
    defaults = dict(cp.items("*")) if cp.has_section("*") else {}

    lines: list[str] = []
    for sec in cp.sections():
        if sec == "*":
            continue
        merged = {**defaults, **dict(cp.items(sec))}
        lines.append(f"[{sec}]")
        for key, val in merged.items():
            lines.append(f"{key} = {val}")
        lines.append("")
    return "\n".join(lines)


def diff_config_against_defaults(
    models_ini: Path,
    profile: SystemProfile,
    models_dir: str,
    residency: str,
) -> str:
    """Return a unified diff comparing current models.ini against fresh tier defaults."""
    if not models_ini.is_file():
        raise FileNotFoundError(f"models.ini not found at {models_ini}")
    current_lines = models_ini.read_text(encoding="utf-8").splitlines(keepends=True)
    fresh_lines = generate_models_ini(
        profile, models_dir=models_dir, residency=residency
    ).splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            fresh_lines,
            current_lines,
            fromfile="defaults/models.ini",
            tofile=str(models_ini),
        )
    )


def get_model_info(models_ini: Path, preset: str) -> dict[str, Any]:
    """Return effective merged llama-server flags and parsed GGUF metadata for a preset."""
    if not models_ini.is_file():
        raise FileNotFoundError(f"models.ini not found at {models_ini}")
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(models_ini, encoding="utf-8")
    if not cp.has_section(preset):
        raise KeyError(f"Preset '{preset}' not found in {models_ini}")
    defaults = dict(cp.items("*")) if cp.has_section("*") else {}
    flags = {**defaults, **dict(cp.items(preset))}
    gguf_meta: dict[str, Any] | None = None
    model_path = flags.get("model")
    if model_path and Path(model_path).is_file():
        try:
            meta = parse_gguf_header(model_path)
            gguf_meta = asdict(meta)
        except (ValueError, OSError):
            gguf_meta = None
    return {"preset": preset, "flags": flags, "gguf": gguf_meta}


def _select_selftest_preset(models_ini: Path) -> str | None:
    """Select an on-disk text-output preset from models.ini for --selftest."""
    if not models_ini.is_file():
        return None
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(models_ini, encoding="utf-8")

    candidates: list[tuple[str, int]] = []
    for section in cp.sections():
        if section == "*":
            continue
        embeddings_flag = cp.get(section, "embeddings", fallback="").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if embeddings_flag:
            continue
        modalities_out = cp.get(section, "modalities_out", fallback="text").strip().lower()
        out_tokens = {tok.strip() for tok in modalities_out.split(",") if tok.strip()}
        if "embedding" in out_tokens or "text" not in out_tokens:
            continue
        model_raw = cp.get(section, "model", fallback="").strip()
        if not model_raw:
            continue
        model_path = Path(model_raw).expanduser()
        if not model_path.is_file():
            continue
        candidates.append((section, model_path.stat().st_size))

    if not candidates:
        return None
    for name, _size in candidates:
        if name == "digest":
            return "digest"
    return min(candidates, key=lambda item: item[1])[0]


def _describe_selftest_missing_cause(models_ini: Path) -> str:
    """Return a clear explanation for why no valid text-output preset was found."""
    if not models_ini.is_file():
        return f"models.ini was not found at {models_ini}."
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(models_ini, encoding="utf-8")
    missing_paths: list[str] = []
    text_presets = 0
    for section in cp.sections():
        if section == "*":
            continue
        embeddings_flag = cp.get(section, "embeddings", fallback="").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if embeddings_flag:
            continue
        modalities_out = cp.get(section, "modalities_out", fallback="text").strip().lower()
        out_tokens = {tok.strip() for tok in modalities_out.split(",") if tok.strip()}
        if "embedding" in out_tokens or "text" not in out_tokens:
            continue
        text_presets += 1
        model_raw = cp.get(section, "model", fallback="").strip()
        if not model_raw:
            missing_paths.append(f"[{section}] (no model path configured)")
        else:
            model_path = Path(model_raw).expanduser()
            if not model_path.is_file():
                missing_paths.append(f"[{section}] {model_path}")
    if text_presets == 0:
        return f"No text-output presets are defined in {models_ini}."
    return f"Configured GGUF model files do not exist on disk: {', '.join(missing_paths)}."


def _format_selftest_log_locations(cfg: BridgeConfig) -> str:
    """Format resolved server and optional audit log paths with on-disk existence."""
    workspace = Path(cfg.workspace)
    server_log = Path(cfg.server_log) if cfg.server_log else workspace / "llama-server.log"
    server_state = "exists" if server_log.is_file() else "missing"
    parts = [f"llama-server={server_log} ({server_state})"]
    if cfg.audit_log:
        audit_path = Path(cfg.audit_log)
        if not audit_path.is_absolute():
            audit_path = workspace / audit_path
        audit_state = "exists" if audit_path.is_file() else "missing"
        parts.append(f"audit={audit_path} ({audit_state})")
    return f"Logs: {', '.join(parts)}"


def _check_selftest_configs(cfg: BridgeConfig, fix: bool = False, json_output: bool = False) -> bool:
    """Pre-flight check for bridge.ini and models.ini before selftest model scanning."""
    workspace = Path(cfg.workspace)
    bridge_ini = workspace / "bridge.ini"
    models_ini = Path(cfg.models_ini)

    issues: list[tuple[str, str, str]] = []  # (target, kind, detail)

    if not bridge_ini.is_file():
        issues.append(("bridge", "missing", f"bridge.ini not found at {bridge_ini}"))
    else:
        b_cp = configparser.ConfigParser(interpolation=None)
        try:
            b_cp.read(bridge_ini, encoding="utf-8")
        except configparser.Error as exc:
            issues.append(("bridge", "damaged", f"bridge.ini is damaged/unparseable ({exc})"))
        else:
            try:
                schema_ver = int(b_cp.get("bridge", "schema_version", fallback="1") or "1")
            except ValueError:
                schema_ver = 1
            if not b_cp.has_section("search") or schema_ver < 3:
                issues.append(("bridge", "outdated", "bridge.ini schema is outdated (missing [search] or schema_version < 3)"))

    if not models_ini.is_file():
        issues.append(("models", "missing", f"models.ini not found at {models_ini}"))
    else:
        m_cp = configparser.ConfigParser(interpolation=None)
        try:
            m_cp.read(models_ini, encoding="utf-8")
        except configparser.Error as exc:
            issues.append(("models", "damaged", f"models.ini is damaged/unparseable ({exc})"))
        else:
            preset_sections = [s for s in m_cp.sections() if s != "*"]
            missing_modalities = any(
                not m_cp.has_option(s, "modalities_in") or not m_cp.has_option(s, "modalities_out")
                for s in preset_sections
            )
            if not m_cp.has_section("*") or missing_modalities:
                issues.append(("models", "outdated", "models.ini schema is outdated (missing [*] or modalities_in/modalities_out)"))

    if not issues:
        return True

    if not fix:
        if json_output:
            print(
                json.dumps(
                    {
                        "passed": False,
                        "elapsed_s": 0.0,
                        "reply": "; ".join(detail for _, _, detail in issues),
                    },
                    indent=2,
                )
            )
        else:
            print("Selftest FAIL: Configuration pre-flight check failed.")
            for _, kind, detail in issues:
                print(f"  - {detail}")
                if kind == "outdated":
                    print("    Fix with: llama-mcp-install --migrate-config (or --regenerate-config)")
                else:
                    print("    Fix with: llama-mcp-install --selftest --fix (or --regenerate-config)")
            print(_format_selftest_log_locations(cfg))
        return False

    # fix=True: apply safe repairs
    fixed_actions: list[str] = []
    for target, kind, _ in issues:
        if target == "bridge":
            if kind in {"missing", "damaged"}:
                if kind == "damaged" and bridge_ini.is_file():
                    backup = bridge_ini.with_suffix(".ini.bak")
                    backup.write_text(bridge_ini.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
                    fixed_actions.append(f"Backed up damaged bridge.ini to {backup}")
                bridge_ini.parent.mkdir(parents=True, exist_ok=True)
                bridge_ini.write_text(
                    f"[bridge]\nworkspace = {workspace}\nschema_version = 3\n\n[search]\nsearch_backend = auto\n",
                    encoding="utf-8",
                )
                migrate_bridge_ini(bridge_ini)
                fixed_actions.append(f"Generated baseline bridge.ini at {bridge_ini}")
            elif kind == "outdated":
                changed, msg = migrate_bridge_ini(bridge_ini)
                fixed_actions.append(msg if changed else f"Migrated bridge.ini at {bridge_ini}")
        elif target == "models":
            if kind in {"missing", "damaged"}:
                if kind == "damaged" and models_ini.is_file():
                    backup = models_ini.with_suffix(".ini.bak")
                    backup.write_text(models_ini.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
                    fixed_actions.append(f"Backed up damaged models.ini to {backup}")
                models_ini.parent.mkdir(parents=True, exist_ok=True)
                models_ini.write_text(
                    generate_models_ini(detect_hardware(), str(cfg.models_dir), residency=cfg.residency),
                    encoding="utf-8",
                )
                fixed_actions.append(f"Generated baseline models.ini at {models_ini}")
            elif kind == "outdated":
                migrate_models_ini(models_ini)
                fixed_actions.append(f"Migrated models.ini at {models_ini}")

    if models_ini.is_file():
        materialize_server_models_ini(models_ini)
        fixed_actions.append("Materialised .cache/models.server.ini")

    if not json_output:
        print("Applied configuration repairs:")
        for act in fixed_actions:
            print(f"  - {act}")
        print("Note: If GGUF weights are missing on disk, download them with: llama-mcp-models --sync")
    return True


def run_selftest(json_output: bool = False, fix: bool = False) -> int:
    """Run an end-to-end live smoke test against llama-server using an available text-output preset."""
    from llama_mcp_bridge.bridge import ask_preset
    from llama_mcp_bridge.installer import _run_doctor

    cfg = load_config()
    if not _check_selftest_configs(cfg, fix=fix, json_output=json_output):
        return 1

    if not json_output:
        print("Searching for a valid configured text model in models.ini...")
    models_ini = Path(cfg.models_ini)
    selftest_preset = _select_selftest_preset(models_ini)
    if selftest_preset is None:
        cause = _describe_selftest_missing_cause(models_ini)
        if json_output:
            print(
                json.dumps(
                    {
                        "passed": False,
                        "elapsed_s": 0.0,
                        "reply": f"No valid configured text-generation model found. {cause}",
                    },
                    indent=2,
                )
            )
        else:
            print("Selftest FAIL: No valid configured text-generation model found.")
            print(f"Cause: {cause}")
            print(_format_selftest_log_locations(cfg))
            _run_doctor(json_output=False)
        return 1

    if not json_output:
        print(f"Sending test prompt to '{selftest_preset}'...")
    t0 = time.perf_counter()
    reply = ask_preset(preset=selftest_preset, prompt="Reply with exactly: PONG")
    elapsed = time.perf_counter() - t0
    passed = bool(reply and reply.strip() and not reply.startswith("Error:"))
    if json_output:
        print(
            json.dumps(
                {"passed": passed, "preset": selftest_preset, "elapsed_s": round(elapsed, 3), "reply": reply[:200]},
                indent=2,
            )
        )
    else:
        status = "PASS" if passed else "FAIL"
        print(f"Selftest {status} [{selftest_preset}] ({elapsed:.2f}s): {reply[:160]}")
        if not passed:
            print(_format_selftest_log_locations(cfg))
    return 0 if passed else 1


def run_profile_benchmark(cfg: BridgeConfig, json_output: bool = False) -> int:
    """Benchmark configured presets against a live llama-server and report tokens/s & latency."""
    models_ini = Path(cfg.models_ini)
    if not models_ini.is_file():
        raise FileNotFoundError(f"models.ini not found at {models_ini}")
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(models_ini, encoding="utf-8")
    presets = [s for s in cp.sections() if s != "*"]
    if not presets:
        print("No presets configured in models.ini.")
        return 1

    profile = detect_hardware()
    supervisor = LlamaSupervisor(cfg)
    if not supervisor.ensure_running():
        print("Error: llama-server is not running and failed to start.")
        return 1

    url = f"http://{cfg.host}:{cfg.port}/v1/chat/completions"
    req_headers: dict[str, str] = {}
    if cfg.api_key:
        req_headers["Authorization"] = f"Bearer {cfg.api_key}"
    results: list[dict[str, Any]] = []
    for preset in presets:
        payload = {
            "model": preset,
            "messages": [{"role": "user", "content": "Reply with exactly three words: local benchmark ready."}],
            "max_tokens": 32,
            "stream": False,
        }
        t0 = time.perf_counter()
        try:
            resp = requests.post(
                url,
                json=payload,
                headers=req_headers or None,
                timeout=cfg.request_timeout_s,
            )
            elapsed = max(1e-6, time.perf_counter() - t0)
            if resp.status_code != 200:
                results.append(
                    {"preset": preset, "ok": False, "latency_s": round(elapsed, 3), "tokens_per_s": 0.0, "error": f"HTTP {resp.status_code}"}
                )
                continue
            data = resp.json()
            usage = data.get("usage") or {}
            comp_tokens = int(usage.get("completion_tokens") or 0)
            if comp_tokens <= 0:
                text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
                comp_tokens = max(1, len(text.split()))
            tps = comp_tokens / elapsed
            results.append(
                {
                    "preset": preset,
                    "ok": True,
                    "latency_s": round(elapsed, 3),
                    "completion_tokens": comp_tokens,
                    "tokens_per_s": round(tps, 2),
                }
            )
        except (requests.RequestException, ValueError) as exc:
            elapsed = max(1e-6, time.perf_counter() - t0)
            results.append(
                {"preset": preset, "ok": False, "latency_s": round(elapsed, 3), "tokens_per_s": 0.0, "error": str(exc)}
            )

    if json_output:
        print(
            json.dumps(
                {"tier": profile.tier, "vram_gb": profile.vram_gb, "results": results},
                indent=2,
            )
        )
    else:
        print(f"Benchmark (tier={profile.tier}, vram={profile.vram_gb:.1f} GB):")
        for r in results:
            if r["ok"]:
                print(f"  {r['preset']}: {r['tokens_per_s']} tok/s ({r['latency_s']}s)")
            else:
                print(f"  {r['preset']}: FAIL ({r.get('error', 'unknown')})")
    return 0 if any(r["ok"] for r in results) else 1
