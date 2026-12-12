"""Model downloading, .part resume, and SHA-256 verification for llama-mcp-bridge."""

from __future__ import annotations

import hashlib
import logging
import re
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rich.progress import Progress

from llama_mcp_bridge.hardware import SystemProfile
from llama_mcp_bridge.http_resilience import (
    DEFAULT_HTTP_CLIENT,
    classify_resource_error,
    ensure_disk_space,
)
from llama_mcp_bridge.presets import (
    get_tier_model_specs,
    probe_model_metadata,
    search_hf_gguf_models,
)

__all__ = [
    "_compute_sha256",
    "_download_spec_list",
    "_download_tier_models",
    "_verify_and_finalize_part",
]


from llama_mcp_bridge.config import _inst_attr


def _compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in 1 MiB streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_and_finalize_part(part: Path, target: Path, filename: str, expected_sha256: str | None) -> None:
    """Verify .part SHA-256 when expected_sha256 is present, then atomically rename."""
    if expected_sha256:
        actual = _compute_sha256(part)
        if actual.lower() != expected_sha256.lower():
            corrupt_path = part.with_name(f"{part.name}.corrupt")
            part.replace(corrupt_path)
            raise RuntimeError(
                f"SHA-256 mismatch for {filename}: expected {expected_sha256}, got {actual} "
                f"(preserved corrupt partial at {corrupt_path})"
            )
        print(f"Verified SHA-256: {actual[:12]}...")
    part.replace(target)


def _download_spec_list(
    specs: Sequence[dict[str, Any]],
    models_dir: Path,
    dry_run: bool = False,
) -> None:
    """Download a list of model specs into models_dir with .part resume and SHA-256 verification."""
    from llama_mcp_bridge.presets import link_canonical_to_preset

    def _canon_slug(filename: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", Path(filename).stem.lower()).strip("-") or "model"

    if not dry_run:
        models_dir.mkdir(parents=True, exist_ok=True)

    role_to_slug: dict[str, str] = {}
    for spec in specs:
        subdir = str(spec.get("subdir") or "").strip()
        role = str(spec.get("role") or "")
        if subdir:
            if role.endswith("-mmproj"):
                parent_role = role[: -len("-mmproj")]
                canon_slug = role_to_slug.get(parent_role) or _canon_slug(spec["filename"])
            else:
                canon_slug = _canon_slug(spec["filename"])
                if role:
                    role_to_slug[role] = canon_slug
            dest_dir = models_dir / "canonical" / canon_slug
            preset_dir: Path | None = models_dir / subdir
        else:
            dest_dir = models_dir
            preset_dir = None

        if not dry_run and subdir:
            dest_dir.mkdir(parents=True, exist_ok=True)
        target = dest_dir / spec["filename"]
        if target.exists() and target.stat().st_size > 0:
            if not dry_run and preset_dir is not None:
                link_canonical_to_preset(target, preset_dir)
            print(f"Skipping existing model: {target.name}")
            continue
        if dry_run:
            size_label = f"{spec['size_gb']} GB" if spec.get("size_gb") else "unknown size"
            print(f"[DRY-RUN] Would download {spec['filename']} ({size_label}) from {spec['url']}")
            continue

        ok, head_size_bytes, expected_sha256 = _inst_attr("probe_model_metadata", probe_model_metadata)(spec["url"])
        if not ok:
            print(f"WARNING: {spec['filename']} not found at {spec['url']}; skipping.")
            stem = spec["filename"].replace(".gguf", "").split("-")[0]
            alts = _inst_attr("search_hf_gguf_models", search_hf_gguf_models)(stem, limit=3)
            if alts:
                print(f"  Suggested HF GGUF alternatives: {', '.join(a['id'] for a in alts)}")
            continue

        part = dest_dir / f"{spec['filename']}.part"
        offset = part.stat().st_size if part.exists() else 0
        size_gb = float(spec.get("size_gb") or 0)
        if head_size_bytes is not None and head_size_bytes > 0:
            required_bytes = max(0, head_size_bytes - offset)
        elif size_gb > 0:
            required_bytes = max(0, int(size_gb * (1024**3)) - offset)
        else:
            logging.getLogger(__name__).warning("Unknown size for %s; skipping disk space preflight.", spec["filename"])
            required_bytes = 0
        if required_bytes > 0:
            ensure_disk_space(models_dir, required_bytes, spec["filename"])

        max_chunk_retries = DEFAULT_HTTP_CLIENT.max_retries
        for attempt in range(max_chunk_retries + 1):
            offset = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(spec["url"])
            if offset > 0:
                req.add_header("Range", f"bytes={offset}-")

            try:
                with DEFAULT_HTTP_CLIENT.urlopen(req, timeout=60) as resp:
                    status = getattr(resp, "status", 200)
                    mode = "ab" if status == 206 and offset > 0 else "wb"
                    total = int(resp.headers.get("Content-Length", "0") or 0)
                    is_resume = status == 206 and offset > 0
                    full_total = (offset + total) if (is_resume and total > 0) else (total or None)
                    completed = offset if is_resume else 0
                    progress_cls = _inst_attr("Progress", Progress)
                    with progress_cls() as progress:
                        task = progress.add_task(
                            f"Downloading {spec['filename']}", total=full_total, completed=completed
                        )
                        with part.open(mode) as fh:
                            while True:
                                chunk = resp.read(1024 * 1024)
                                if not chunk:
                                    break
                                fh.write(chunk)
                                progress.update(task, advance=len(chunk))
                if full_total is not None and part.stat().st_size != full_total:
                    raise RuntimeError(
                        f"Incomplete download for {spec['filename']}: "
                        f"expected {full_total} bytes, got {part.stat().st_size} bytes."
                    )
                _verify_and_finalize_part(part, target, spec["filename"], expected_sha256)
                break
            except urllib.error.HTTPError as err:
                if err.code == 416 and part.exists():
                    cr = err.headers.get("Content-Range", "") if err.headers else ""
                    m = re.search(r"bytes\s+\*/(\d+)", cr)
                    if m and offset == int(m.group(1)):
                        _verify_and_finalize_part(part, target, spec["filename"], expected_sha256)
                        break
                    raise RuntimeError(
                        f"HTTP 416 Range Not Satisfiable for {spec['filename']} "
                        f"(offset={offset}, Content-Range={cr!r})"
                    ) from err
                raise
            except (OSError, TimeoutError, urllib.error.URLError) as err:
                classified = classify_resource_error(err, f"downloading {spec['filename']}")
                if classified is not None:
                    raise classified from err
                if attempt < max_chunk_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise
        if preset_dir is not None and target.exists():
            link_canonical_to_preset(target, preset_dir)


def _download_tier_models(
    profile: SystemProfile,
    models_dir: Path,
    dry_run: bool = False,
    presets: Sequence[str] | None = None,
) -> None:
    """Download curated GGUF models for the detected tier with .part resume support."""
    specs = get_tier_model_specs(profile.tier, presets=presets)
    _download_spec_list(specs, models_dir, dry_run=dry_run)
