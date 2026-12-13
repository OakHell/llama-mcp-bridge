"""Import LM Studio GGUF models into canonical/preset layout without duplicating weights."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llama_mcp_bridge.gguf_header import parse_gguf_header, recommend_gguf_tuning
from llama_mcp_bridge.paths import link_or_copy_file, prune_dangling_model_links
from llama_mcp_bridge.presets import merge_custom_preset_ini

_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


@dataclass
class LmStudioImportReport:
    """Summary of an LM Studio model import run."""

    imported: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    pruned: list[str] = field(default_factory=list)


def resolve_lmstudio_models_dir(explicit: str | Path | None = None) -> Path | None:
    """Resolve LM Studio's models root cross-platform."""
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.is_dir() else None
    env_dir = os.environ.get("LMSTUDIO_MODELS_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser()
        if p.is_dir():
            return p
    candidates = [
        Path.home() / ".lmstudio" / "models",
        Path.home() / ".cache" / "lm-studio" / "models",
    ]
    userprofile = os.environ.get("USERPROFILE", "").strip()
    if userprofile:
        candidates.append(Path(userprofile) / ".lmstudio" / "models")
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _group_repo_ggufs(repo_dir: Path) -> tuple[dict[str, list[Path]], list[Path]]:
    """Group GGUFs in a repo folder into {logical_stem: sorted_shards} and mmproj list."""
    groups: dict[str, list[Path]] = {}
    mmprojs: list[Path] = []
    for fpath in sorted(repo_dir.glob("*.gguf")):
        if not fpath.is_file():
            continue
        if fpath.name.lower().startswith("mmproj-"):
            mmprojs.append(fpath)
            continue
        m = _SHARD_RE.match(fpath.name)
        stem = m.group("stem") if m else fpath.stem
        groups.setdefault(stem, []).append(fpath)
    for shards in groups.values():
        shards.sort(key=lambda p: p.name)
    return groups, mmprojs


def import_lmstudio_models(
    *,
    lmstudio_dir: str | Path | None = None,
    models_dir: Path,
    models_ini: Path,
    profile: Any,
    residency: str = "moderate",
    tune_mode: str = "conservative",
    dry_run: bool = False,
) -> LmStudioImportReport:
    """Scan LM Studio <publisher>/<repo>/*.gguf, co-locate into canonical/, and link presets."""
    report = LmStudioImportReport()
    root = resolve_lmstudio_models_dir(lmstudio_dir)
    if root is None:
        report.warnings.append("LM Studio models directory not found.")
        return report

    if not dry_run:
        pruned = prune_dangling_model_links(models_dir)
        report.pruned.extend(str(p) for p in pruned)

    repo_dirs = sorted(
        d
        for pub in root.iterdir()
        if pub.is_dir()
        for d in pub.iterdir()
        if d.is_dir()
    )
    reserved_presets: set[str] = set()
    for _rd in repo_dirs:
        _groups, _ = _group_repo_ggufs(_rd)
        for _stem in _groups:
            reserved_presets.add(re.sub(r"[^a-zA-Z0-9_.-]", "_", _stem))
    seen_presets: set[str] = set()
    for repo_dir in repo_dirs:
        groups, mmprojs = _group_repo_ggufs(repo_dir)
        if not groups and mmprojs:
            for mm in mmprojs:
                report.warnings.append(f"Skipping orphan mmproj without base GGUF: {mm.name}")
                report.skipped.append((mm.name, "orphan mmproj"))
            continue

        for stem, shards in groups.items():
            # Validate shard completeness when shard suffix is present
            shard_matches = [_SHARD_RE.match(s.name) for s in shards]
            if any(m is not None for m in shard_matches):
                if not all(m is not None for m in shard_matches):
                    report.warnings.append(f"Skipping '{stem}': mixed sharded and non-sharded files.")
                    report.skipped.append((stem, "incomplete shards"))
                    continue
                totals = {int(m.group("total")) for m in shard_matches if m is not None}
                indices = sorted(int(m.group("idx")) for m in shard_matches if m is not None)
                if len(totals) != 1 or indices != list(range(1, next(iter(totals)) + 1)):
                    report.warnings.append(f"Skipping '{stem}': incomplete shard sequence {indices}.")
                    report.skipped.append((stem, "incomplete shards"))
                    continue

            # Select projector per model (match stem if multiple projectors exist)
            mmproj_src: Path | None = None
            if len(mmprojs) == 1:
                mmproj_src = mmprojs[0]
            elif len(mmprojs) > 1:
                stem_low = stem.lower()
                matched = [mm for mm in mmprojs if stem_low in mm.name.lower()]
                if len(matched) == 1:
                    mmproj_src = matched[0]
                else:
                    report.warnings.append(f"Ambiguous mmproj match for '{stem}'; skipping projector pairing.")

            primary = shards[0]
            try:
                meta = parse_gguf_header(primary)
            except (OSError, ValueError) as exc:
                report.warnings.append(f"Skipping '{stem}' ({primary.name}): {exc}")
                report.skipped.append((stem, str(exc)))
                continue

            rec = recommend_gguf_tuning(meta, profile, tune_mode=tune_mode)
            preset_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", stem)
            if preset_name in seen_presets:
                pub = re.sub(r"[^a-zA-Z0-9_.-]", "_", repo_dir.parent.name)
                base_pref = f"{pub}_{preset_name}"
                cand = base_pref
                suffix = 2
                while cand in seen_presets or cand in reserved_presets:
                    cand = f"{base_pref}_{suffix}"
                    suffix += 1
                preset_name = cand
            seen_presets.add(preset_name)
            canon_dir = models_dir / "canonical" / preset_name
            preset_dir = models_dir / preset_name
            linked_primary = preset_dir / primary.name
            linked_mmproj: Path | None = (preset_dir / mmproj_src.name) if mmproj_src else None

            mod_in = ["text"]
            if meta.has_vision_encoder or mmproj_src is not None:
                mod_in.append("image")
            if meta.has_audio_encoder:
                mod_in.append("audio")
            mod_out = ["audio"] if meta.is_tts else ["text"]

            if not dry_run:
                canon_dir.mkdir(parents=True, exist_ok=True)
                preset_dir.mkdir(parents=True, exist_ok=True)
                for shard in shards:
                    canon_shard = canon_dir / shard.name
                    link_or_copy_file(shard, canon_shard)
                    link_or_copy_file(canon_shard, preset_dir / shard.name)
                if mmproj_src is not None and linked_mmproj is not None:
                    canon_mm = canon_dir / mmproj_src.name
                    link_or_copy_file(mmproj_src, canon_mm)
                    link_or_copy_file(canon_mm, linked_mmproj)
                merge_custom_preset_ini(
                    existing_path=models_ini,
                    profile=profile,
                    residency=residency,
                    models_dir=models_dir,
                    preset_name=preset_name,
                    model_path=linked_primary,
                    mmproj_path=linked_mmproj,
                    ctx_size=rec.ctx_size,
                    n_gpu_layers=rec.n_gpu_layers,
                    modalities_in=",".join(mod_in),
                    modalities_out=",".join(mod_out),
                )
            report.imported.append(preset_name)

    return report
