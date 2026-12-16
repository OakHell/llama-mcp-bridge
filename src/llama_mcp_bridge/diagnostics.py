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

from llama_mcp_bridge.config import (
    BridgeConfig,
    get_models_ini_snapshot,
    invalidate_models_ini_snapshot,
    load_config,
    load_ini,
    migrate_bridge_ini,
    parse_schema_version,
)
from llama_mcp_bridge.gguf_header import parse_gguf_header
from llama_mcp_bridge.hardware import SystemProfile, detect_hardware
from llama_mcp_bridge.presets import (
    generate_models_ini,
    migrate_models_ini,
)
from llama_mcp_bridge.presets import (
    get_selftest_preset as _select_selftest_preset,
)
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
    cp = load_ini(models_ini)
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
    cp = load_ini(models_ini)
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


def _describe_selftest_missing_cause(models_ini: Path) -> str:
    """Return a clear explanation for why no valid text-output preset was found."""
    if not models_ini.is_file():
        return f"models.ini was not found at {models_ini}."
    snap = get_models_ini_snapshot(models_ini)
    missing_paths: list[str] = []
    text_presets = 0
    for section, spec in snap.presets.items():
        if spec.is_embedding_only or "text" not in spec.modalities_out:
            continue
        text_presets += 1
        if not spec.model_path:
            missing_paths.append(f"[{section}] (no model path configured)")
        else:
            model_path = Path(spec.model_path).expanduser()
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
    from llama_mcp_bridge.paths import resolve_workspace

    config_home = resolve_workspace()
    bridge_ini = config_home / "bridge.ini"
    if not bridge_ini.is_file():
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
            schema_ver = parse_schema_version(b_cp, default=1)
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
        invalidate_models_ini_snapshot(models_ini)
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
    from llama_mcp_bridge.hygiene import clean_mcp_output
    from llama_mcp_bridge.secrets import SecretVault

    safe_reply = clean_mcp_output(reply or "", secret_vault=SecretVault())
    reply_len = len(safe_reply)
    if json_output:
        print(
            json.dumps(
                {
                    "passed": passed,
                    "preset": selftest_preset,
                    "elapsed_s": round(elapsed, 3),
                    "reply_elided": True,
                    "reply_len": reply_len,
                },
                indent=2,
            )
        )
    else:
        status = "PASS" if passed else "FAIL"
        print(f"Selftest {status} [{selftest_preset}] ({elapsed:.2f}s) [reply elided; len={reply_len}]")
        if not passed:
            print(_format_selftest_log_locations(cfg))
    return 0 if passed else 1


def _make_synthetic_png_b64() -> str:
    """Generate a minimal 16x16 RGB PNG encoded as base64 using stdlib struct + zlib."""
    import base64
    import struct
    import zlib

    width, height = 16, 16
    raw = b"".join(b"\x00" + (b"\x20\x80\xc0" * width) for _ in range(height))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def _make_synthetic_wav_b64() -> str:
    """Generate a 1.0 s 16 kHz mono WAV encoded as base64 using stdlib wave + struct + math."""
    import base64
    import io
    import math
    import struct
    import wave

    sample_rate = 16000
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(sample_rate):
            val = int(16000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def expand_modality_permutations(modalities_in: list[str], modalities_out: list[str]) -> list[tuple[str, str]]:
    """Return the Cartesian product of supported (mod_in, mod_out) pairs."""
    ins = [m.strip().lower() for m in modalities_in if m.strip()] or ["text"]
    outs = [m.strip().lower() for m in modalities_out if m.strip()] or ["text"]
    return [(mi, mo) for mi in ins for mo in outs]


def _render_sparkline(values: list[float]) -> str:
    """Render a compact Unicode sparkline for pass-to-pass throughput."""
    if not values:
        return ""
    blocks = "▁▂▃▄▅▆▇█"
    lo, hi = min(values), max(values)
    span = hi - lo
    if span <= 1e-9:
        return blocks[3] * len(values)
    return "".join(blocks[min(7, max(0, int((v - lo) / span * 7)))] for v in values)


def _render_bar(value: float, max_val: float, width: int = 16) -> str:
    """Render a horizontal Unicode bar."""
    if max_val <= 0:
        return "░" * width
    filled = min(width, max(0, round((value / max_val) * width)))
    return "█" * filled + "░" * (width - filled)


def _wait_with_idle_countdown(timeout_s: float = 15.0) -> bool:
    """Wait up to ``timeout_s`` for any keypress; returns True if cancelled by keypress, False on timeout."""
    import os
    import sys

    if not sys.stdin.isatty():
        return False
    if os.name == "nt":
        import msvcrt

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if msvcrt.kbhit():  # type: ignore[attr-defined]  # -- dynamic runtime/platform-specific attribute
                msvcrt.getch()  # type: ignore[attr-defined]  # -- dynamic runtime/platform-specific attribute
                return True
            time.sleep(0.1)
        return False

    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    old_attrs = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        rlist, _, _ = select.select([fd], [], [], max(0.0, timeout_s))
        if rlist:
            os.read(fd, 32)
            return True
        return False
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)


def run_profile_benchmark(
    cfg: BridgeConfig,
    json_output: bool = False,
    cooldown_s: float = 3.0,
    presets_filter: list[str] | None = None,
    quick: bool = False,
    no_prompt: bool = False,
) -> int:
    """Benchmark configured presets across modality permutations with 5-pass cold-load isolation."""
    import sys

    from llama_mcp_bridge.profiler import TelemetryStore

    models_ini = Path(cfg.models_ini)
    if not models_ini.is_file():
        raise FileNotFoundError(f"models.ini not found at {models_ini}")
    cp = load_ini(models_ini)
    presets = [s for s in cp.sections() if s != "*"]
    if presets_filter:
        allowed = {p.strip() for p in presets_filter if p.strip()}
        presets = [p for p in presets if p in allowed]
    if not presets:
        print("No presets configured in models.ini.")
        return 1

    profile = detect_hardware()
    supervisor = LlamaSupervisor(cfg)
    if not supervisor.ensure_running():
        print("Error: llama-server is not running and failed to start.")
        return 1

    passes = 3 if quick else 5
    eff_cooldown = 0.0 if (no_prompt or json_output) else max(0.0, float(cooldown_s))

    cells: list[tuple[str, str, str]] = []
    for preset in presets:
        m_in = [x.strip() for x in cp.get(preset, "modalities_in", fallback="text").split(",") if x.strip()]
        m_out = [x.strip() for x in cp.get(preset, "modalities_out", fallback="text").split(",") if x.strip()]
        for mi, mo in expand_modality_permutations(m_in, m_out):
            cells.append((preset, mi, mo))

    if not json_output:
        total_passes = len(cells) * passes
        est_min = round(total_passes * 0.5 + max(0, len(presets) - 1) * eff_cooldown, 1)
        est_max = round(total_passes * 2.5 + max(0, len(presets) - 1) * eff_cooldown, 1)
        print(
            f"Profiling {len(presets)} preset(s), {len(cells)} permutation cell(s), "
            f"{total_passes} total passes (cooldown={eff_cooldown:.1f}s, est. {est_min}s–{est_max}s)..."
        )

    chat_url = f"http://{cfg.host}:{cfg.port}/v1/chat/completions"
    embed_url = f"http://{cfg.host}:{cfg.port}/v1/embeddings"
    speech_url = f"http://{cfg.host}:{cfg.port}/v1/audio/speech"
    req_headers: dict[str, str] = {}
    if cfg.api_key:
        req_headers["Authorization"] = f"Bearer {cfg.api_key}"

    store = TelemetryStore(models_ini.parent / "telemetry.json")
    results: list[dict[str, Any]] = []
    png_b64: str | None = None
    wav_b64: str | None = None
    prev_preset: str | None = None

    for preset, mod_in, mod_out in cells:
        if prev_preset is not None and prev_preset != preset and eff_cooldown > 0:
            time.sleep(eff_cooldown)
        prev_preset = preset

        cold_load_s = 0.0
        detected_runs: list[float] = []
        engine_runs: list[float] = []
        last_err = ""

        for pass_idx in range(passes):
            nonce = f"[{preset}:{mod_in}->{mod_out}:p{pass_idx}:{time.monotonic_ns()}]"
            t0 = time.perf_counter()
            try:
                if mod_out == "embedding":
                    resp = requests.post(
                        embed_url,
                        json={"model": preset, "input": f"{nonce} benchmark embedding chunk"},
                        headers=req_headers or None,
                        timeout=cfg.request_timeout_s,
                    )
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    if resp.status_code != 200:
                        last_err = f"HTTP {resp.status_code}"
                        continue
                    rate = 1.0 / elapsed
                    eng_rate = rate
                elif mod_out == "audio":
                    resp = requests.post(
                        speech_url,
                        json={"model": preset, "input": f"{nonce} ready"},
                        headers=req_headers or None,
                        timeout=cfg.request_timeout_s,
                    )
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    if resp.status_code != 200:
                        last_err = f"HTTP {resp.status_code}"
                        continue
                    rate = max(1.0, len(resp.content) / 1024.0) / elapsed
                    eng_rate = rate
                else:
                    content: Any = f"{nonce} Reply with exactly three words: local benchmark ready."
                    if mod_in == "image":
                        if png_b64 is None:
                            png_b64 = _make_synthetic_png_b64()
                        content = [
                            {"type": "text", "text": f"{nonce} Describe this image in three words."},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                        ]
                    elif mod_in == "audio":
                        if wav_b64 is None:
                            wav_b64 = _make_synthetic_wav_b64()
                        content = [
                            {"type": "text", "text": f"{nonce} Transcribe this audio."},
                            {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                        ]
                    resp = requests.post(
                        chat_url,
                        json={"model": preset, "messages": [{"role": "user", "content": content}], "max_tokens": 32, "stream": False},
                        headers=req_headers or None,
                        timeout=cfg.request_timeout_s,
                    )
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    if resp.status_code != 200:
                        last_err = f"HTTP {resp.status_code}"
                        continue
                    data = resp.json()
                    usage = data.get("usage") or {}
                    comp_tokens = int(usage.get("completion_tokens") or 0)
                    if comp_tokens <= 0:
                        text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
                        comp_tokens = max(1, len(text.split()))
                    rate = comp_tokens / elapsed
                    timings = data.get("timings") or {}
                    eng_rate = float(timings.get("predicted_per_second") or rate)
                    if pass_idx > 0 and timings:
                        store.record_timings(preset, timings)

                if pass_idx == 0:
                    cold_load_s = round(elapsed, 3)
                else:
                    detected_runs.append(rate)
                    engine_runs.append(eng_rate)
            except (requests.RequestException, ValueError) as exc:
                last_err = str(exc)

        ok = len(detected_runs) > 0
        avg_det = round(sum(detected_runs) / len(detected_runs), 2) if detected_runs else 0.0
        avg_eng = round(sum(engine_runs) / len(engine_runs), 2) if engine_runs else 0.0
        spark = _render_sparkline(detected_runs)
        results.append(
            {
                "preset": preset,
                "modality": f"{mod_in}->{mod_out}",
                "ok": ok,
                "cold_load_s": cold_load_s,
                "tokens_per_s": avg_det,
                "llama_cpp_tok_s": avg_eng,
                "sparkline": spark,
                "error": "" if ok else (last_err or "no steady-state passes"),
            }
        )

    if json_output:
        print(json.dumps({"tier": profile.tier, "vram_gb": profile.vram_gb, "passes": passes, "results": results}, indent=2))
    else:
        print(
            f"Benchmark (tier={profile.tier}, vram={profile.vram_gb:.1f} GB, passes={passes}) — "
            "streaming to stdout (scrollable terminal history):"
        )
        max_rate = max([max(r["tokens_per_s"], r["llama_cpp_tok_s"]) for r in results] or [1.0])
        p_w = max([len(str(r["preset"])) for r in results] or [12])
        m_w = max([len(str(r["modality"])) for r in results] or [11])
        spilled: list[tuple[str, str]] = []
        for r in results:
            p_lbl = f"{r['preset']:<{p_w}}"
            m_lbl = f"[{r['modality']}]".ljust(m_w + 2)
            if r["ok"]:
                bar_eng = _render_bar(r["llama_cpp_tok_s"], max_rate)
                bar_det = _render_bar(r["tokens_per_s"], max_rate)
                eng_v = float(r["llama_cpp_tok_s"])
                det_v = float(r["tokens_per_s"])
                delta_pct = ((det_v - eng_v) / eng_v * 100.0) if eng_v > 0 else 0.0
                is_spill = float(r["cold_load_s"]) > 15.0 or (eng_v > 0 and det_v < 5.0)
                status_tag = "[RAM-SPILL]" if is_spill else "[VRAM]"
                if is_spill:
                    reason = (
                        f"cold_load={r['cold_load_s']}s > 15s"
                        if float(r["cold_load_s"]) > 15.0
                        else f"detected={det_v:.2f} tok/s < 5.0"
                    )
                    spilled.append((str(r["preset"]), reason))
                print(
                    f"  {p_lbl} {m_lbl} cold={r['cold_load_s']:5.2f}s | "
                    f"llama.cpp {bar_eng} {eng_v:6.2f} | detected {bar_det} {det_v:6.2f} "
                    f"({delta_pct:+5.1f}%) {r['sparkline']} {status_tag}",
                    flush=True,
                )
            else:
                print(f"  {p_lbl} {m_lbl}: FAIL ({r.get('error', 'unknown')})", flush=True)

        alerts = store.evaluate_spillover_alerts()
        if spilled or alerts:
            print("\nSystem-RAM spill diagnostic summary:", flush=True)
            for p_name, reason in spilled:
                print(f"  - {p_name}: {reason}", flush=True)
            if sys.stdin.isatty() and not no_prompt:
                try:
                    ans = input("\nApply recommended models.ini tuning for spilled presets? [y/N]: ").strip().lower()
                except (EOFError, OSError):
                    ans = "n"
                if ans in ("y", "yes"):
                    backup = models_ini.with_suffix(".ini.bak")
                    backup.write_text(models_ini.read_text(encoding="utf-8"), encoding="utf-8")
                    for rec in store.generate_tuning_recommendations():
                        print(f"  -> {rec.get('preset')}: suggested_ngl={rec.get('suggested_ngl')} ({rec.get('reason')})")

    return 0 if any(r["ok"] for r in results) else 1
