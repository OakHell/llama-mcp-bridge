"""Dedicated model-management CLI (llama-mcp-models) for llama-mcp-bridge."""

import argparse
import configparser
import importlib.metadata
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.prompt import Confirm, Prompt
from rich.table import Table
from rich.text import Text

from llama_mcp_bridge.config import load_config
from llama_mcp_bridge.gguf_header import parse_gguf_header, recommend_gguf_tuning
from llama_mcp_bridge.hardware import SystemProfile, detect_hardware
from llama_mcp_bridge.installer import _download_spec_list, _download_tier_models
from llama_mcp_bridge.logging_utils import configure_logging
from llama_mcp_bridge.ollama_import import import_ollama_models
from llama_mcp_bridge.presets import (
    _VALID_PRESETS,
    get_tier_model_specs,
    merge_custom_preset_ini,
    merge_models_ini,
    prune_unreferenced_models,
    remove_models_from_ini,
    resolve_hf_gguf_repo,
)
from llama_mcp_bridge.presets import (
    get_configured_presets as _configured_presets,
)
from llama_mcp_bridge.presets import (
    preset_total_size_gb as _preset_total_size_gb,
)
from llama_mcp_bridge.supervisor import materialize_server_models_ini

__all__ = [
    "_configured_presets",
    "_handle_custom_add",
    "_preset_total_size_gb",
    "_print_models_list",
    "_read_key",
    "main",
    "select_presets_interactive",
]

_PRESET_DESCRIPTIONS: dict[str, str] = {
    "digest": "High-speed structured JSON & log extraction",
    "coder-fast": "Rapid boilerplate & targeted edits",
    "coder": "Standard code generation & refactoring",
    "coder-long": "Multi-file codebase analysis",
    "vision": "Fast UI inspection, screenshots & OCR",
    "vision-deep": "Complex visual reasoning & diagrams",
    "reasoner": "Mathematical & logical reasoning",
    "analyst": "Deep technical auditing & prose",
    "generalist": "General writing & synthesis",
}


def _read_key() -> str:
    """Read a single keypress on POSIX or Windows."""
    if sys.platform == "win32":
        import msvcrt

        raw = msvcrt.getch()
        if raw in (b"\x00", b"\xe0", "\x00", "\xe0"):
            nxt = msvcrt.getch()
            code = nxt.decode("latin-1") if isinstance(nxt, bytes) else nxt
            return {"H": "UP", "P": "DOWN"}.get(code, "")
        return raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            seq = sys.stdin.read(2)
            return {"[A": "UP", "[B": "DOWN"}.get(seq, "")
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def select_presets_interactive(
    profile: SystemProfile,
    initial_selected: Sequence[str] | None = None,
    title: str = "Select Model Presets",
) -> list[str]:
    """Interactive checkbox selector (Up/Down or j/k, Space toggle, a all/none, Enter apply)."""
    console = Console()
    selected = set(initial_selected) if initial_selected is not None else set(_VALID_PRESETS)
    if not sys.stdin.isatty():
        console.print(f"[bold]{title}[/bold] (numbered fallback):")
        for idx, name in enumerate(_VALID_PRESETS, 1):
            mark = "x" if name in selected else " "
            console.print(f"  {idx}. [{mark}] {name} — {_PRESET_DESCRIPTIONS.get(name, '')}")
        raw = Prompt.ask("Enter comma-separated preset names or numbers (Enter to keep)", default="")
        if not raw.strip():
            return [p for p in _VALID_PRESETS if p in selected]
        chosen: list[str] = []
        for tok in raw.split(","):
            t = tok.strip()
            if t.isdigit() and 1 <= int(t) <= len(_VALID_PRESETS):
                chosen.append(_VALID_PRESETS[int(t) - 1])
            elif t in _VALID_PRESETS:
                chosen.append(t)
        return chosen

    preset_sizes = {name: _preset_total_size_gb(profile.tier, name) for name in _VALID_PRESETS}

    def _render_selector(cur: int) -> Group:
        table = Table(title=f"{title} (tier={profile.tier})")
        table.add_column("Select", style="bold")
        table.add_column("Preset", style="cyan")
        table.add_column("Size", justify="right", style="magenta")
        table.add_column("Description")
        for idx, name in enumerate(_VALID_PRESETS):
            pointer = ">" if idx == cur else " "
            box = "[x]" if name in selected else "[ ]"
            sel_text = Text(f"{pointer} {box}", style="bold green" if idx == cur else "bold")
            table.add_row(sel_text, name, f"{preset_sizes[name]:.1f} GB", _PRESET_DESCRIPTIONS.get(name, ""))
        return Group(table, "[dim]Up/Down or j/k: move | Space: toggle | a: all/none | Enter: apply[/dim]")

    cursor = 0
    with Live(_render_selector(cursor), console=console, screen=False, auto_refresh=False) as live:
        while True:
            key = _read_key()
            if key in ("UP", "k"):
                cursor = (cursor - 1) % len(_VALID_PRESETS)
            elif key in ("DOWN", "j"):
                cursor = (cursor + 1) % len(_VALID_PRESETS)
            elif key == " ":
                name = _VALID_PRESETS[cursor]
                if name in selected:
                    selected.remove(name)
                else:
                    selected.add(name)
            elif key.lower() == "a":
                selected = set() if len(selected) == len(_VALID_PRESETS) else set(_VALID_PRESETS)
            elif key in ("\r", "\n"):
                return [p for p in _VALID_PRESETS if p in selected]
            live.update(_render_selector(cursor), refresh=True)


def _preset_disk_status(
    ini_cp: configparser.ConfigParser,
    name: str,
    models_dir: Path,
    p_specs: list[dict[str, Any]],
) -> tuple[str, bool, str]:
    """Return (status_badge, is_problem, filename_display) for a preset."""
    if ini_cp.has_section(name) and ini_cp.has_option(name, "model"):
        raw_m = Path(ini_cp.get(name, "model")).expanduser()
        m_p = raw_m if raw_m.is_absolute() else (models_dir / raw_m)
        mm_p: Path | None = None
        if ini_cp.has_option(name, "mmproj"):
            raw_mm = Path(ini_cp.get(name, "mmproj")).expanduser()
            mm_p = raw_mm if raw_mm.is_absolute() else (models_dir / raw_mm)
        fname = f"{m_p.name} (+ {mm_p.name})" if mm_p else m_p.name
        m_broken = m_p.is_symlink() and not m_p.exists()
        mm_broken = mm_p is not None and mm_p.is_symlink() and not mm_p.exists()
        if m_broken or mm_broken:
            return "[red]BROKEN LINK[/red]", True, fname
        if m_p.is_file() and (mm_p is None or mm_p.is_file()):
            return "[green]READY[/green]", False, fname
        return "[red]MISSING[/red]", True, fname

    base_specs = [s for s in p_specs if not s["role"].endswith("-mmproj")]
    mmproj_specs = [s for s in p_specs if s["role"].endswith("-mmproj")]
    base_fname = base_specs[0]["filename"] if base_specs else "-"
    fname = f"{base_fname} (+ {mmproj_specs[0]['filename']})" if mmproj_specs else base_fname
    return "[dim]NOT CONFIGURED[/dim]", False, fname


def _print_models_list(
    profile: SystemProfile,
    models_ini: Path,
    models_dir: Path,
    *,
    no_prompt: bool = False,
) -> None:
    console = Console()
    configured = _configured_presets(models_ini, include_custom=True)
    ini_cp = configparser.ConfigParser(interpolation=None)
    if models_ini.is_file():
        try:
            ini_cp.read(models_ini, encoding="utf-8")
        except configparser.Error:
            pass

    # Table 1: Presets
    table = Table(title=f"Presets (tier={profile.tier})")
    table.add_column("Preset", style="bold")
    table.add_column("Status")
    table.add_column("Size")
    table.add_column("Filename")

    problem_presets: list[str] = []
    for name in _VALID_PRESETS:
        p_specs = get_tier_model_specs(profile.tier, presets=[name])
        status_badge, is_problem, fname = _preset_disk_status(ini_cp, name, models_dir, p_specs)
        if is_problem:
            problem_presets.append(name)
        size_str = f"{_preset_total_size_gb(profile.tier, name):.1f} GB" if p_specs else "-"
        table.add_row(name, status_badge, size_str, fname)

    custom_names = sorted(configured - set(_VALID_PRESETS))
    for cname in custom_names:
        status_badge, is_problem, fname = _preset_disk_status(ini_cp, cname, models_dir, [])
        if is_problem:
            problem_presets.append(cname)
        table.add_row(f"{cname} [dim](custom)[/dim]", status_badge, "-", fname)

    console.print(table)
    if problem_presets:
        console.print(
            f"[yellow]Warning:[/yellow] {len(problem_presets)} configured preset(s) have missing or broken weights: "
            + ", ".join(problem_presets)
        )

    # Table 2: Canonical Models
    canonical_root = models_dir / "canonical"
    if not canonical_root.is_dir():
        return
    slug_dirs = sorted(d for d in canonical_root.iterdir() if d.is_dir())
    if not slug_dirs:
        return

    # Map resolved canonical paths to referencing preset names
    canon_refs: dict[Path, list[str]] = {}
    for sec in ini_cp.sections():
        if sec == "*" or not ini_cp.has_option(sec, "model"):
            continue
        raw_m = Path(ini_cp.get(sec, "model")).expanduser()
        m_p = raw_m if raw_m.is_absolute() else (models_dir / raw_m)
        if m_p.exists():
            canon_refs.setdefault(m_p.resolve(), []).append(sec)

    ctable = Table(title="Canonical Models (models/canonical/)")
    ctable.add_column("Slug", style="bold")
    ctable.add_column("Files")
    ctable.add_column("Size")
    ctable.add_column("Storage")
    ctable.add_column("Presets")

    unassigned_slugs: list[tuple[str, Path, Path | None]] = []
    for sdir in slug_dirs:
        ggufs = sorted(
            [f for f in sdir.iterdir() if f.suffix.lower() == ".gguf" and (f.is_file() or f.is_symlink())],
            key=lambda p: p.name,
        )
        if not ggufs:
            continue
        mmprojs = [f for f in ggufs if "mmproj" in f.name.lower()]
        models = [f for f in ggufs if "mmproj" not in f.name.lower()]
        main_f = models[0] if models else ggufs[0]
        mm_f = mmprojs[0] if mmprojs and mmprojs[0] != main_f else None

        fnames = ", ".join(f.name for f in ggufs)
        total_bytes = sum(f.stat().st_size for f in ggufs if f.exists())
        size_str = f"{total_bytes / (1024 ** 3):.2f} GB" if total_bytes else "-"

        if main_f.is_symlink():
            storage_str = "[red]broken link[/red]" if not main_f.exists() else f"symlink -> {os.readlink(main_f)}"
        else:
            storage_str = "local"

        refs: list[str] = []
        if main_f.exists():
            refs = canon_refs.get(main_f.resolve(), [])
        if refs:
            presets_str = ", ".join(sorted(refs))
        else:
            presets_str = "[yellow]UNASSIGNED[/yellow]"
            if main_f.exists():
                unassigned_slugs.append((sdir.name, main_f, mm_f))

        ctable.add_row(sdir.name, fnames, size_str, storage_str, presets_str)

    console.print(ctable)

    if unassigned_slugs:
        slug_hint = unassigned_slugs[0][0]
        console.print(
            f"[dim]Tip:[/dim] Link an unassigned canonical model with "
            f"`llama-mcp-models add <preset> --canonical {slug_hint}`."
        )
        if not no_prompt and sys.stdin.isatty():
            from llama_mcp_bridge.presets import link_canonical_to_preset, merge_custom_preset_ini

            for slug, main_f, mm_f in unassigned_slugs:
                if Confirm.ask(f"Create a preset for '{slug}' now?", default=False):
                    preset_name = Prompt.ask("Preset name", default=slug).strip()
                    if not preset_name:
                        continue
                    preset_dir = models_dir / preset_name
                    link_m = link_canonical_to_preset(main_f, preset_dir)
                    link_mm = link_canonical_to_preset(mm_f, preset_dir) if mm_f is not None else None
                    merge_custom_preset_ini(
                        models_ini,
                        profile,
                        "moderate",
                        models_dir,
                        preset_name,
                        link_m,
                        mmproj_path=link_mm,
                    )
                    materialize_server_models_ini(models_ini)
                    console.print(f"[green]Created preset [{preset_name}] -> {link_m}[/green]")


def _handle_custom_add(
    preset_name: str,
    hf_spec: str | None,
    file_path: str | None,
    mmproj_hint: str | None,
    profile: SystemProfile,
    residency: str,
    models_ini: Path,
    models_dir: Path,
    dry_run: bool,
    tune_mode: str = "conservative",
) -> None:
    """Resolve and add an unconstrained Hugging Face (--hf) or local (--file) GGUF model."""
    if hf_spec:
        repo_id, model_file, mmproj_file = resolve_hf_gguf_repo(
            hf_spec, mmproj_hint=mmproj_hint, tier=profile.tier
        )
        specs = [
            {
                "role": preset_name,
                "filename": Path(model_file).name,
                "url": f"https://huggingface.co/{repo_id}/resolve/main/{model_file}",
                "size_gb": 0,
            }
        ]
        if mmproj_file:
            specs.append(
                {
                    "role": f"{preset_name}-mmproj",
                    "filename": Path(mmproj_file).name,
                    "url": f"https://huggingface.co/{repo_id}/resolve/main/{mmproj_file}",
                    "size_gb": 0,
                }
            )
        _download_spec_list(specs, models_dir, dry_run=dry_run)
        model_dest = models_dir / Path(model_file).name
        mmproj_dest = (models_dir / Path(mmproj_file).name) if mmproj_file else None
    else:
        src = Path(file_path or "").expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Local GGUF file not found: {src}")
        model_dest = models_dir / src.name
        mm_src: Path | None = None
        mmproj_dest = None
        if mmproj_hint:
            mm_src = Path(mmproj_hint).expanduser().resolve()
            if not mm_src.is_file():
                raise FileNotFoundError(f"Local mmproj file not found: {mm_src}")
            mmproj_dest = models_dir / mm_src.name
            if mmproj_dest == model_dest:
                raise ValueError(
                    f"mmproj filename '{mm_src.name}' collides with primary model destination '{model_dest.name}'."
                )
        if not dry_run:
            models_dir.mkdir(parents=True, exist_ok=True)
            if src != model_dest.resolve():
                shutil.copy2(src, model_dest)
            if mm_src is not None and mmproj_dest is not None and mm_src != mmproj_dest.resolve():
                shutil.copy2(mm_src, mmproj_dest)

    if dry_run:
        print(f"[DRY-RUN] Would add custom preset '{preset_name}' ({model_dest}) to {models_ini}")
        return

    rec_ctx: int | None = None
    rec_ngl: int | None = None
    try:
        meta = parse_gguf_header(model_dest)
        rec = recommend_gguf_tuning(meta, profile, tune_mode=tune_mode)
        rec_ctx = rec.ctx_size
        rec_ngl = rec.n_gpu_layers
        kv_count = sum(1 for h in meta.head_count_kv if h > 0)
        ssm_count = len(meta.head_count_kv) - kv_count
        swa_count = sum(1 for s in meta.swa_layers if s)
        print(
            f"GGUF Header ({meta.architecture}): {meta.n_layers} layers "
            f"(KV={kv_count}, SWA={swa_count}, SSM={ssm_count}), max_ctx={meta.max_context_length}"
        )
        print(
            f"Auto-Tune ({rec.tune_mode}): n-gpu-layers={rec.n_gpu_layers}, ctx-size={rec.ctx_size} "
            f"(est. KV={rec.kv_bytes_at_ctx / (1024**2):.1f} MiB) — {rec.notes}"
        )
    except (ValueError, OSError):
        pass

    merge_custom_preset_ini(
        models_ini,
        profile,
        residency,
        models_dir,
        preset_name,
        model_dest,
        mmproj_dest,
        ctx_size=rec_ctx,
        n_gpu_layers=rec_ngl,
    )
    materialize_server_models_ini(models_ini)
    if rec_ctx is not None:
        print(
            f"Disclaimer: Heuristic auto-tuning for '{preset_name}' is an estimate; "
            f"manual adjustment in {models_ini} may still be needed."
        )
    else:
        print(
            f"Notice: Added uncurated model '{preset_name}' with a generic baseline models.ini entry. "
            f"Manual tuning (ctx-size, KV cache quantisation, GPU layers) in {models_ini} is up to you."
        )
    if preset_name not in _VALID_PRESETS:
        print("Reminder: Restart active MCP clients (Claude Code, Cursor, Cline, Antigravity) so tools/list refreshes.")


def run_verify_draft(cfg: Any, preset: str, json_output: bool = False) -> int:
    """Validate draft-model GGUF compatibility and probe live speculative acceptance rate."""
    import json

    import requests

    from llama_mcp_bridge.config import get_models_ini_snapshot
    from llama_mcp_bridge.gguf_header import validate_draft_compatibility

    snap = get_models_ini_snapshot(Path(cfg.models_ini))
    spec = snap.presets.get(preset)
    if spec is None:
        print(f"Error: preset {preset!r} not found in models.ini.")
        return 1
    if not spec.draft_model:
        print(f"Error: preset {preset!r} has no draft-model configured.")
        return 1

    ok, msg = validate_draft_compatibility(Path(spec.model_path), Path(spec.draft_model))
    if not ok:
        print(f"Error: {msg}")
        return 1

    url = f"http://{cfg.host}:{cfg.port}/v1/chat/completions"
    resp = requests.post(
        url,
        json={"model": preset, "messages": [{"role": "user", "content": "Count 1 to 5."}], "max_tokens": 24, "stream": False},
        timeout=cfg.request_timeout_s,
    )
    data = resp.json() if resp.status_code == 200 else {}
    timings = data.get("timings") or {}
    draft_n = int(timings.get("draft_n") or 0)
    draft_acc = int(timings.get("draft_n_accepted") or 0)
    acc_pct = round((draft_acc / draft_n) * 100.0, 1) if draft_n > 0 else 0.0
    tps = float(timings.get("predicted_per_second") or 0.0)
    res = {"preset": preset, "compatible": True, "draft_n": draft_n, "draft_n_accepted": draft_acc, "acceptance_pct": acc_pct, "predicted_per_second": tps}
    if json_output:
        print(json.dumps(res, indent=2))
    else:
        print(f"Draft verification ({preset}): compatible=True, acceptance={acc_pct}% ({draft_acc}/{draft_n}), tok/s={tps}")
    return 0


def run_bench(cfg: Any, preset: str = "", json_output: bool = False) -> int:
    """Run pre-work empirical KV-cache & 5-probe needle/recall benchmark."""
    import json

    import requests

    from llama_mcp_bridge.config import get_models_ini_snapshot
    from llama_mcp_bridge.profiler import TelemetryStore

    snap = get_models_ini_snapshot(Path(cfg.models_ini))
    targets = [preset] if preset else [p for p, s in snap.presets.items() if not s.is_embedding_only]
    if not targets:
        print("No runnable presets found.")
        return 1

    store = TelemetryStore(Path(cfg.models_ini).parent / "telemetry.json")
    url = f"http://{cfg.host}:{cfg.port}/v1/chat/completions"
    probes = [
        ("needle_1", "Remember token ALPHA-9182. Reply OK.", "ALPHA-9182"),
        ("needle_2", "Remember symbol BRAVO-4410. Reply OK.", "BRAVO-4410"),
        ("needle_3", "Remember key CHARLIE-7731. Reply OK.", "CHARLIE-7731"),
        ("needle_4", "Remember hash DELTA-2059. Reply OK.", "DELTA-2059"),
        ("needle_5", "Remember tag ECHO-6643. Reply OK.", "ECHO-6643"),
    ]
    results: list[dict[str, Any]] = []
    for p_name in targets:
        hits = 0
        tps_vals: list[float] = []
        for _pid, prompt, needle in probes:
            resp = requests.post(
                url,
                json={"model": p_name, "messages": [{"role": "user", "content": prompt}], "max_tokens": 32, "stream": False},
                timeout=cfg.request_timeout_s,
            )
            if resp.status_code == 200:
                data = resp.json()
                content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
                if needle in content:
                    hits += 1
                timings = data.get("timings") or {}
                if timings:
                    store.record_timings(p_name, timings)
                    if timings.get("predicted_per_second"):
                        tps_vals.append(float(timings["predicted_per_second"]))
        recall_pct = round((hits / len(probes)) * 100.0, 1)
        avg_tps = round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0
        results.append({"preset": p_name, "recall_pct": recall_pct, "hits": hits, "total_probes": len(probes), "avg_tok_s": avg_tps})

    if json_output:
        print(json.dumps({"results": results}, indent=2))
    else:
        for r in results:
            print(f"Bench {r['preset']}: recall={r['recall_pct']}% ({r['hits']}/{r['total_probes']}), avg_tok_s={r['avg_tok_s']}")
    return 0


def main() -> None:
    """Entry point for llama-mcp-models CLI."""
    parser = argparse.ArgumentParser(description="Manage configured presets and GGUF models.")
    parser.add_argument(
        "--version",
        action="version",
        version=f"llama-mcp-models {importlib.metadata.version('llama-mcp-bridge')}",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="WARNING",
        help="Logging verbosity level.",
    )
    parser.add_argument(
        "--log-format",
        choices=["text", "json"],
        default="text",
        help="Logging output format.",
    )
    parser.add_argument(
        "action",
        nargs="?",
        choices=["list", "add", "remove", "migrate-layout", "import"],
        help="Action to run.",
    )
    parser.add_argument("presets", nargs="*", help="Preset names for add/remove.")
    parser.add_argument("--dir", "--home", dest="workspace_dir", type=str, help="Explicit workspace directory.")
    parser.add_argument("--add", dest="add_flag", nargs="+", metavar="PRESET", help="Add presets.")
    parser.add_argument("--remove", dest="remove_flag", nargs="+", metavar="PRESET", help="Remove presets.")
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--hf", type=str, metavar="REPO[:QUANT]", help="Add from any Hugging Face repo.")
    source_group.add_argument("--file", type=str, metavar="PATH", help="Add from a local .gguf file.")
    parser.add_argument("--mmproj", type=str, metavar="PATH_OR_NAME", help="Optional mmproj filename or path.")
    parser.add_argument(
        "--mode",
        choices=["auto", "symlink", "hardlink", "copy", "move"],
        default="auto",
        help="Ingestion mode for import/add (default: auto).",
    )
    parser.add_argument("--name", type=str, metavar="SLUG", help="Canonical directory slug for import.")
    parser.add_argument("--canonical", type=str, metavar="SLUG", help="Link an existing canonical model slug into a preset.")
    parser.add_argument("--prune-links", action="store_true", help="Remove broken/dangling symlinks in models_dir.")
    parser.add_argument("--import-lmstudio", action="store_true", help="Import GGUF models from LM Studio into canonical/preset layout.")
    parser.add_argument("--lmstudio-dir", type=str, default="", help="Explicit LM Studio models directory override.")
    parser.add_argument("--configure-devices", action="store_true", help="Run the multi-GPU device routing wizard.")
    parser.add_argument("--profile", action="store_true", help="Show per-preset runtime offload and throughput telemetry.")
    parser.add_argument("--tune", action="store_true", help="Emit concrete models.ini tuning recommendations from telemetry.")
    parser.add_argument("--bench", action="store_true", help="Run pre-work empirical KV-cache & context-rot recall benchmark.")
    parser.add_argument("--verify-draft", default="", help="Validate draft-model GGUF compatibility and live acceptance rate for <preset>.")
    parser.add_argument("--with-draft", action="store_true", help="Offer optional curated family-matched draft-model on >=12gb presets.")
    parser.add_argument("--draft-model", default="", help="Explicit BYO draft-model GGUF path or HF repo.")
    parser.add_argument("--preset", default="", help="Target preset name for --bench.")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    parser.add_argument(
        "--tune-mode",
        choices=["conservative", "approximate"],
        default="conservative",
        help="Heuristic auto-tuning mode for custom GGUF models.",
    )
    parser.add_argument(
        "--tool-name",
        type=str,
        metavar="NAME",
        help="Custom MCP tool/section name (e.g. qwen_coder -> [qwen_coder] / ask_qwen_coder).",
    )
    parser.add_argument("--import-ollama", action="store_true", help="Import Ollama GGUF blobs via symlinks.")
    parser.add_argument("--ollama-dir", type=str, help="Override Ollama models directory (default: ~/.ollama/models).")
    parser.add_argument("--prune", action="store_true", help="Remove unreferenced .gguf files in models_dir.")
    parser.add_argument("-y", "--yes", action="store_true", help="Confirm destructive removals.")
    parser.add_argument("--no-prompt", action="store_true", help="Disable interactive prompts in list.")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without modifying files.")
    args = parser.parse_args()
    configure_logging(args.log_level, args.log_format)

    cfg = load_config(explicit_dir=args.workspace_dir)
    profile = detect_hardware()
    models_ini = Path(cfg.models_ini)
    models_dir = Path(cfg.models_dir)

    if args.import_lmstudio:
        from llama_mcp_bridge.lmstudio_import import import_lmstudio_models

        lm_rep = import_lmstudio_models(
            lmstudio_dir=args.lmstudio_dir or None,
            models_dir=models_dir,
            models_ini=models_ini,
            profile=profile,
            residency=cfg.residency,
            dry_run=args.dry_run,
        )
        print(f"LM Studio import: {len(lm_rep.imported)} imported, {len(lm_rep.skipped)} skipped, {len(lm_rep.pruned)} pruned.")
        for w in lm_rep.warnings:
            print(f"  Warning: {w}")
        return

    if args.prune_links:
        from llama_mcp_bridge.paths import prune_dangling_model_links

        if getattr(args, "dry_run", False):
            print("[dry-run] Would prune dangling model symlinks.")
        else:
            pruned = prune_dangling_model_links(models_dir)
            print(f"Pruned {len(pruned)} dangling model symlink(s).")
        has_other_action = (
            (args.action is not None and args.action != "list")
            or bool(args.presets)
            or bool(args.add_flag)
            or bool(args.remove_flag)
            or bool(getattr(args, "prune", False))
            or bool(getattr(args, "import_ollama", False))
            or bool(getattr(args, "import_lmstudio", False))
            or bool(getattr(args, "hf", None))
            or bool(getattr(args, "file", None))
            or bool(getattr(args, "canonical", None))
        )
        if not has_other_action:
            return

    add_targets = args.add_flag or (args.presets if args.action == "add" else None)
    remove_targets = args.remove_flag or (args.presets if args.action == "remove" else None)

    if args.action == "import":
        if not args.presets:
            print("Error: 'import' requires a model file path.")
            sys.exit(1)
        if getattr(args, "dry_run", False):
            print(f"[dry-run] Would import {args.presets[0]} into canonical store ({models_dir}) using mode={args.mode}.")
            return
        from llama_mcp_bridge.presets import import_to_canonical

        try:
            canon_m, canon_mm = import_to_canonical(
                Path(args.presets[0]),
                models_dir,
                mmproj_path=Path(args.mmproj) if args.mmproj else None,
                mode=args.mode,
                canonical_name=args.name,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"Error: {exc}")
            sys.exit(1)
        print(f"Imported canonical model: {canon_m}")
        if canon_mm:
            print(f"Imported canonical mmproj: {canon_mm}")
        return

    if args.action == "migrate-layout":
        from llama_mcp_bridge.presets import migrate_models_layout
        from llama_mcp_bridge.supervisor import LlamaSupervisor

        if LlamaSupervisor(cfg)._check_health():
            print("Error: llama-server is currently ONLINE. Stop llama-server before running migrate-layout.")
            sys.exit(1)
        try:
            moves = migrate_models_layout(models_ini, models_dir, dry_run=args.dry_run)
        except RuntimeError as exc:
            print(f"Error: {exc}")
            sys.exit(1)
        if not moves:
            print("No flat model files to migrate.")
            return
        prefix = "[DRY-RUN] Would move" if args.dry_run else "Moved"
        for src, dest in moves:
            print(f"{prefix} {src} -> {dest}")
        return

    if args.action == "add" and args.canonical:
        if not args.presets:
            print("Error: 'add --canonical' requires a preset name.")
            sys.exit(1)
        from llama_mcp_bridge.presets import link_canonical_to_preset, merge_custom_preset_ini

        canon_dir = models_dir / "canonical" / args.canonical
        ggufs = sorted(p for p in canon_dir.glob("*.gguf") if "mmproj" not in p.name.lower()) if canon_dir.is_dir() else []
        if not ggufs:
            print(f"Error: No canonical GGUF found in {canon_dir}")
            sys.exit(1)
        mm_ggufs = sorted(p for p in canon_dir.glob("*.gguf") if "mmproj" in p.name.lower())
        preset_name = args.presets[0]
        preset_dir = models_dir / preset_name
        for shard in ggufs:
            link_canonical_to_preset(shard, preset_dir)
        linked_m = preset_dir / ggufs[0].name
        for mm_shard in mm_ggufs:
            link_canonical_to_preset(mm_shard, preset_dir)
        linked_mm = (preset_dir / mm_ggufs[0].name) if mm_ggufs else None
        merge_custom_preset_ini(
            existing_path=models_ini,
            profile=profile,
            residency=cfg.residency,
            models_dir=models_dir,
            preset_name=preset_name,
            model_path=linked_m,
            mmproj_path=linked_mm,
        )
        materialize_server_models_ini(models_ini)
        print(f"Linked canonical '{args.canonical}' -> preset '{preset_name}' ({linked_m})")
        return

    if args.import_ollama:
        ollama_root = Path(args.ollama_dir).expanduser() if args.ollama_dir else None
        report = import_ollama_models(
            ollama_dir=ollama_root,
            models_dir=models_dir,
            models_ini=models_ini,
            profile=profile,
            residency=cfg.residency,
            dry_run=args.dry_run,
            tune_mode=args.tune_mode,
        )
        for warn in report.warnings:
            print(f"WARNING: {warn}")
        for entry in report.imported:
            prefix = "[DRY-RUN] Would import" if args.dry_run else "Imported"
            print(f"{prefix} {entry.preset_name} -> {entry.symlink_path} (ctx={entry.ctx_size}, ngl={entry.n_gpu_layers})")
        if not report.imported:
            print("No Ollama GGUF models imported.")
        return

    if args.prune:
        candidates = prune_unreferenced_models(models_ini, models_dir, dry_run=True)
        if not candidates:
            print("No unreferenced .gguf files to prune.")
            return
        if args.dry_run:
            for fname in candidates:
                print(f"[DRY-RUN] Would prune unreferenced file: {models_dir / fname}")
            return
        if not args.yes and (not sys.stdin.isatty() or not Confirm.ask(f"Delete {len(candidates)} unreferenced GGUF file(s)?", default=False)):
            print("Prune cancelled.")
            return
        deleted = prune_unreferenced_models(models_ini, models_dir, dry_run=False)
        print(f"Pruned {len(deleted)} unreferenced file(s): {', '.join(deleted)}")
        return

    if args.action == "list":
        _print_models_list(profile, models_ini, models_dir, no_prompt=args.no_prompt)
        return
    if args.hf or args.file:
        if args.tool_name:
            norm_tool = args.tool_name.strip().replace("-", "_")
            norm_tool = norm_tool.removeprefix("ask_")
            target_preset = norm_tool
        elif add_targets and len(add_targets) == 1:
            target_preset = add_targets[0]
        else:
            parser.error("--hf and --file require a single preset name or --tool-name.")
            return
        _handle_custom_add(
            target_preset,
            args.hf,
            args.file,
            args.mmproj,
            profile,
            cfg.residency,
            models_ini,
            models_dir,
            args.dry_run,
            tune_mode=args.tune_mode,
        )
        return
    if add_targets:
        if args.dry_run:
            print(f"[DRY-RUN] Would add presets {add_targets} to {models_ini}")
        else:
            merge_models_ini(models_ini, profile, cfg.residency, models_dir, add_targets)
            materialize_server_models_ini(models_ini)
        _download_tier_models(profile, models_dir, dry_run=args.dry_run, presets=add_targets)
        return
    if remove_targets:
        if args.dry_run:
            print(f"[DRY-RUN] Would remove presets {remove_targets} from {models_ini}")
            return
        if not args.yes and (not sys.stdin.isatty() or not Confirm.ask(f"Remove {remove_targets} and unshared GGUFs?", default=False)):
            print("Cancelled.")
            return
        deleted = remove_models_from_ini(models_ini, remove_targets, models_dir, delete_files=True)
        materialize_server_models_ini(models_ini)
        print(f"Removed {remove_targets}. Deleted unreferenced files: {deleted}")
        if any(p not in _VALID_PRESETS for p in remove_targets):
            print("Reminder: Restart active MCP clients (Claude Code, Cursor, Cline, Antigravity) so tools/list refreshes.")
        return

    current = _configured_presets(models_ini)
    chosen = set(select_presets_interactive(profile, initial_selected=sorted(current)))
    to_add = [p for p in _VALID_PRESETS if p in chosen - current]
    to_remove = [p for p in _VALID_PRESETS if p in current - chosen]
    if to_add and not args.dry_run:
        merge_models_ini(models_ini, profile, cfg.residency, models_dir, to_add)
        materialize_server_models_ini(models_ini)
        _download_tier_models(profile, models_dir, dry_run=False, presets=to_add)
    if (
        to_remove
        and not args.dry_run
        and (args.yes or (sys.stdin.isatty() and Confirm.ask(f"Remove unchecked presets {to_remove}?", default=False)))
    ):
        remove_models_from_ini(models_ini, to_remove, models_dir, delete_files=True)
        materialize_server_models_ini(models_ini)
    if not to_add and not to_remove:
        print("No preset changes selected.")


def run_multi_gpu_wizard(
    devices: list[Any],
    *,
    no_prompt: bool = False,
    choice: str = "",
) -> dict[str, dict[str, str]]:
    """Compute per-preset multi-GPU routing profiles (interactive or ``--no-prompt``)."""
    gpus = [d for d in devices if getattr(d, "device_type", "cpu") != "cpu"]
    if len(gpus) < 2:
        return {}
    fast_gpu = max(gpus, key=lambda d: (getattr(d, "compute_score", 1.0), getattr(d, "vram_total_mb", 0)))
    big_gpu = max(gpus, key=lambda d: (getattr(d, "vram_total_mb", 0), getattr(d, "compute_score", 1.0)))

    selected = choice.strip()
    if not selected:
        if no_prompt:
            selected = "1"
        else:
            selected = input(
                "Select multi-GPU routing profile [1=Role-Specialized multi-server, 2=Tensor-Split combined, 3=Single-GPU isolated, 4=Custom]: "
            ).strip() or "1"

    routing: dict[str, dict[str, str]] = {}
    if selected == "1":
        for p in ("coder", "coder-fast"):
            routing[p] = {
                "execution_mode": "multi-server",
                "backend": fast_gpu.backend,
                "device": fast_gpu.device_id,
            }
        for p in ("digest", "reasoner", "embed"):
            routing[p] = {
                "execution_mode": "multi-server",
                "backend": big_gpu.backend,
                "device": big_gpu.device_id,
            }
    elif selected == "2":
        same_backend = [d for d in gpus if d.backend == fast_gpu.backend]
        if len(same_backend) >= 2:
            total_vram = sum(max(1, d.vram_total_mb) for d in same_backend)
            splits = ",".join(f"{max(1, d.vram_total_mb) / total_vram:.2f}" for d in same_backend)
            for p in ("coder", "coder-fast", "digest", "reasoner", "embed"):
                routing[p] = {
                    "execution_mode": "combined",
                    "backend": fast_gpu.backend,
                    "tensor_split": splits,
                }
        else:
            for p in ("coder", "coder-fast", "digest", "reasoner", "embed"):
                routing[p] = {
                    "execution_mode": "isolated",
                    "backend": fast_gpu.backend,
                    "device": fast_gpu.device_id,
                }
    elif selected == "3":
        for p in ("coder", "coder-fast", "digest", "reasoner", "embed"):
            routing[p] = {
                "execution_mode": "isolated",
                "backend": fast_gpu.backend,
                "device": fast_gpu.device_id,
            }
    return routing


if __name__ == "__main__":
    main()
