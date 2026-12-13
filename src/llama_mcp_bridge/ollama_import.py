"""Ollama manifest parser and zero-copy GGUF blob symlinker for llama-mcp-bridge."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llama_mcp_bridge.gguf_header import parse_gguf_header, recommend_gguf_tuning
from llama_mcp_bridge.hardware import SystemProfile
from llama_mcp_bridge.presets import merge_custom_preset_ini

__all__ = [
    "OllamaImportEntry",
    "OllamaImportReport",
    "import_ollama_models",
]

_MODEL_MEDIA_TYPE = "application/vnd.ollama.image.model"
_PROJECTOR_MEDIA_TYPE = "application/vnd.ollama.image.projector"
_SYSTEM_MEDIA_TYPE = "application/vnd.ollama.image.system"


@dataclass(frozen=True)
class OllamaImportEntry:
    """Represents a single imported Ollama model symlinked into the bridge workspace."""

    name: str
    preset_name: str
    model_blob: Path
    mmproj_blob: Path | None
    symlink_path: Path
    mmproj_symlink: Path | None
    ctx_size: int
    n_gpu_layers: int


@dataclass
class OllamaImportReport:
    """Summary of an --import-ollama run."""

    imported: list[OllamaImportEntry] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _sanitise_token(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw.strip()).strip("-")
    return cleaned or "model"


def _digest_to_blob_path(ollama_dir: Path, digest: str) -> Path | None:
    """Convert an OCI/Ollama digest ('sha256:<64-hex>') to blobs/sha256-<hex> safely inside blobs/."""
    norm = digest.strip().lower()
    if ":" not in norm:
        return None
    algo, hex_part = norm.split(":", 1)
    if algo != "sha256" or not re.fullmatch(r"[0-9a-z_-]{1,128}", hex_part):
        return None
    blobs_root = (ollama_dir / "blobs").resolve()
    candidate = (blobs_root / f"{algo}-{hex_part}").resolve()
    try:
        candidate.relative_to(blobs_root)
    except ValueError:
        return None
    return candidate


def _manifest_model_and_tag(manifest_path: Path, manifests_root: Path) -> tuple[str, str]:
    """Derive (model, tag) from <manifests_root>/<registry>/<ns>/<model>/<tag>."""
    rel = manifest_path.relative_to(manifests_root)
    parts = rel.parts
    if len(parts) >= 2:
        return _sanitise_token(parts[-2]), _sanitise_token(parts[-1])
    return _sanitise_token(manifest_path.name), "latest"


def _create_symlink(target_blob: Path, link_path: Path) -> None:
    """Create a symlink at link_path pointing to target_blob (never copies)."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        if link_path.resolve() == target_blob.resolve():
            return
        link_path.unlink()
    elif link_path.exists():
        raise FileExistsError(f"Refusing to overwrite non-symlink file at {link_path}")
    try:
        os.symlink(target_blob, link_path)
    except OSError as exc:
        raise RuntimeError(
            f"Failed to create symlink {link_path} -> {target_blob}: {exc}. "
            "Symlinks are required for zero-copy Ollama import."
        ) from exc


def import_ollama_models(
    ollama_dir: Path | None,
    models_dir: Path,
    models_ini: Path,
    profile: SystemProfile,
    residency: str = "moderate",
    dry_run: bool = False,
    tune_mode: str = "conservative",
) -> OllamaImportReport:
    """Walk Ollama manifests, symlink GGUF blobs into models_dir, and auto-tune models.ini."""
    root = (ollama_dir or (Path.home() / ".ollama" / "models")).expanduser().resolve()
    manifests_root = root / "manifests"
    report = OllamaImportReport()

    if not manifests_root.is_dir():
        report.warnings.append(f"Ollama manifests directory not found: {manifests_root}")
        return report

    manifest_files = sorted(p for p in manifests_root.rglob("*") if p.is_file())
    reserved_labels: set[str] = {
        f"{m}-{t}" for m, t in (_manifest_model_and_tag(p, manifests_root) for p in manifest_files)
    }
    seen_labels: set[str] = set()
    for manifest_path in manifest_files:
        model_name, tag = _manifest_model_and_tag(manifest_path, manifests_root)
        label = f"{model_name}-{tag}"
        if label in seen_labels:
            rel_parts = manifest_path.relative_to(manifests_root).parts
            ns = _sanitise_token(rel_parts[-3]) if len(rel_parts) >= 3 else "ns"
            base_lbl = f"{ns}-{label}"
            cand_lbl = base_lbl
            suffix = 2
            while cand_lbl in seen_labels or cand_lbl in reserved_labels:
                cand_lbl = f"{base_lbl}-{suffix}"
                suffix += 1
            label = cand_lbl
        seen_labels.add(label)
        try:
            payload: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            msg = f"Skipping unreadable manifest {manifest_path}: {exc}"
            report.warnings.append(msg)
            report.skipped.append((label, "invalid JSON manifest"))
            continue

        layers = payload.get("layers") if isinstance(payload, dict) else None
        if not isinstance(layers, list):
            report.skipped.append((label, "missing layers array"))
            continue

        model_layers = [
            layer
            for layer in layers
            if isinstance(layer, dict) and layer.get("mediaType") == _MODEL_MEDIA_TYPE
        ]
        if not model_layers:
            report.skipped.append((label, "no model layer"))
            continue
        if len(model_layers) > 1:
            msg = f"Rejecting split multi-blob Ollama model '{label}' ({len(model_layers)} model layers)."
            report.warnings.append(msg)
            report.skipped.append((label, "split multi-blob model unsupported"))
            continue

        blob_path = _digest_to_blob_path(root, str(model_layers[0].get("digest", "")))
        if blob_path is None or not blob_path.is_file():
            msg = f"Missing Ollama blob for '{label}': {blob_path}"
            report.warnings.append(msg)
            report.skipped.append((label, "missing model blob"))
            continue

        try:
            meta = parse_gguf_header(blob_path)
        except ValueError as exc:
            # Safetensors-backed Ollama models fail GGUF magic validation; warn and skip cleanly.
            msg = f"Skipping non-GGUF / safetensors-backed Ollama model '{label}' ({blob_path.name}): {exc}"
            report.warnings.append(msg)
            report.skipped.append((label, str(exc)))
            continue
        except OSError as exc:
            msg = f"Failed reading GGUF header for '{label}': {exc}"
            report.warnings.append(msg)
            report.skipped.append((label, str(exc)))
            continue

        rec = recommend_gguf_tuning(meta, profile, tune_mode=tune_mode)
        preset_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", label)
        canon_dir = models_dir / "canonical" / preset_name
        canon_model = canon_dir / f"{label}.gguf"
        preset_dir = models_dir / preset_name
        symlink_path = preset_dir / f"{label}.gguf"

        proj_layers = [
            layer
            for layer in layers
            if isinstance(layer, dict) and layer.get("mediaType") == _PROJECTOR_MEDIA_TYPE
        ]
        mmproj_blob: Path | None = None
        mmproj_canon: Path | None = None
        mmproj_symlink: Path | None = None
        if proj_layers:
            cand_proj = _digest_to_blob_path(root, str(proj_layers[0].get("digest", "")))
            if cand_proj is not None and cand_proj.is_file():
                mmproj_blob = cand_proj
                mmproj_canon = canon_dir / f"mmproj-{label}.gguf"
                mmproj_symlink = preset_dir / f"mmproj-{label}.gguf"
            else:
                report.warnings.append(f"Skipped missing projector blob for {label}.")

        sys_layers = [
            layer
            for layer in layers
            if isinstance(layer, dict) and layer.get("mediaType") == _SYSTEM_MEDIA_TYPE
        ]
        system_prompt: str | None = None
        if sys_layers:
            cand_sys = _digest_to_blob_path(root, str(sys_layers[0].get("digest", "")))
            if cand_sys is not None and cand_sys.is_file():
                try:
                    txt = cand_sys.read_text(encoding="utf-8", errors="replace").strip()
                    if txt:
                        system_prompt = txt
                except OSError:
                    pass

        mmproj_has_vision = False
        mmproj_has_audio = False
        if mmproj_blob is not None:
            try:
                mm_meta = parse_gguf_header(mmproj_blob)
                mmproj_has_vision = mm_meta.has_vision_encoder
                mmproj_has_audio = mm_meta.has_audio_encoder
            except (OSError, ValueError):
                pass

        mod_in_list = ["text"]
        if meta.has_vision_encoder or mmproj_has_vision or mmproj_blob is not None:
            mod_in_list.append("image")
        if meta.has_audio_encoder or mmproj_has_audio:
            mod_in_list.append("audio")
        mod_out_list = ["audio"] if meta.is_tts else ["text"]

        if not dry_run:
            canon_dir.mkdir(parents=True, exist_ok=True)
            preset_dir.mkdir(parents=True, exist_ok=True)
            _create_symlink(blob_path, canon_model)
            _create_symlink(canon_model, symlink_path)
            if mmproj_blob is not None and mmproj_canon is not None and mmproj_symlink is not None:
                _create_symlink(mmproj_blob, mmproj_canon)
                _create_symlink(mmproj_canon, mmproj_symlink)
            merge_custom_preset_ini(
                existing_path=models_ini,
                profile=profile,
                residency=residency,
                models_dir=models_dir,
                preset_name=preset_name,
                model_path=symlink_path,
                mmproj_path=mmproj_symlink,
                ctx_size=rec.ctx_size,
                n_gpu_layers=rec.n_gpu_layers,
                system_prompt=system_prompt,
                modalities_in=",".join(mod_in_list),
                modalities_out=",".join(mod_out_list),
            )

        report.imported.append(
            OllamaImportEntry(
                name=label,
                preset_name=preset_name,
                model_blob=blob_path,
                mmproj_blob=mmproj_blob,
                symlink_path=symlink_path,
                mmproj_symlink=mmproj_symlink,
                ctx_size=rec.ctx_size,
                n_gpu_layers=rec.n_gpu_layers,
            )
        )

    return report
