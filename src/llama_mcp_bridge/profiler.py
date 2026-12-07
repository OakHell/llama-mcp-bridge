"""Runtime preset profiling, spillover watchdog, and tuning advisor (F42-F44)."""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_OFFLOAD_RE = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", re.IGNORECASE)
_CPU_MAPPED_RE = re.compile(r"CPU_Mapped[^\d]*([\d.]+)\s*(?:MiB|MB)", re.IGNORECASE)
_EMA_ALPHA = 0.3


@dataclass(frozen=True)
class OffloadObservation:
    """Parsed GPU layer offload and CPU_Mapped host RAM spillover metrics."""

    offloaded_layers: int = 0
    total_layers: int = 0
    cpu_mapped_mb: float = 0.0
    device_id: str = ""

    @property
    def offload_ratio(self) -> float:
        if self.total_layers <= 0:
            return 1.0
        return round(self.offloaded_layers / self.total_layers, 4)


def parse_stderr_offload(stderr_text: str, *, device_id: str = "") -> OffloadObservation:
    """Parse ``llama-server`` stderr for GPU layer offload and ``CPU_Mapped`` spillover."""
    offloaded = 0
    total = 0
    cpu_mapped = 0.0
    for line in stderr_text.splitlines():
        m_off = _OFFLOAD_RE.search(line)
        if m_off:
            offloaded = int(m_off.group(1))
            total = int(m_off.group(2))
        m_cpu = _CPU_MAPPED_RE.search(line)
        if m_cpu:
            cpu_mapped += float(m_cpu.group(1))
    return OffloadObservation(
        offloaded_layers=offloaded,
        total_layers=total,
        cpu_mapped_mb=round(cpu_mapped, 2),
        device_id=device_id,
    )


@dataclass
class PresetTelemetry:
    """Rolling per-preset telemetry and EMA metrics."""

    preset: str
    completions: int = 0
    offloaded_layers: int = 0
    total_layers: int = 0
    offload_ratio: float = 1.0
    cpu_mapped_ema_mb: float = 0.0
    prompt_tps_ema: float = 0.0
    predicted_tps_ema: float = 0.0
    prompt_n_total: int = 0
    predicted_n_total: int = 0


def _ema(prev: float, new_val: float, count: int) -> float:
    if count <= 1 or prev <= 0.0:
        return round(new_val, 3)
    return round(_EMA_ALPHA * new_val + (1.0 - _EMA_ALPHA) * prev, 3)


class TelemetryStore:
    """Atomic rolling store for ``LLAMA_MCP_HOME/telemetry.json``."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.presets: dict[str, PresetTelemetry] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for name, entry in raw.get("presets", {}).items():
            if isinstance(entry, dict):
                self.presets[name] = PresetTelemetry(
                    preset=name,
                    completions=int(entry.get("completions", 0)),
                    offloaded_layers=int(entry.get("offloaded_layers", 0)),
                    total_layers=int(entry.get("total_layers", 0)),
                    offload_ratio=float(entry.get("offload_ratio", 1.0)),
                    cpu_mapped_ema_mb=float(entry.get("cpu_mapped_ema_mb", 0.0)),
                    prompt_tps_ema=float(entry.get("prompt_tps_ema", 0.0)),
                    predicted_tps_ema=float(entry.get("predicted_tps_ema", 0.0)),
                    prompt_n_total=int(entry.get("prompt_n_total", 0)),
                    predicted_n_total=int(entry.get("predicted_n_total", 0)),
                )

    def save(self) -> None:
        """Atomically persist telemetry.json via temp file + os.replace."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"presets": {k: asdict(v) for k, v in self.presets.items()}}
        fd, tmp_name = tempfile.mkstemp(dir=str(self.path.parent), prefix=".telemetry-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            os.replace(tmp_name, self.path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def record_offload(self, preset: str, obs: OffloadObservation) -> PresetTelemetry:
        entry = self.presets.setdefault(preset, PresetTelemetry(preset=preset))
        if obs.total_layers > 0:
            entry.offloaded_layers = obs.offloaded_layers
            entry.total_layers = obs.total_layers
            entry.offload_ratio = obs.offload_ratio
        if obs.cpu_mapped_mb > 0.0:
            entry.cpu_mapped_ema_mb = _ema(entry.cpu_mapped_ema_mb, obs.cpu_mapped_mb, max(1, entry.completions))
        self.save()
        return entry

    def record_timings(self, preset: str, timings: dict[str, Any]) -> PresetTelemetry:
        entry = self.presets.setdefault(preset, PresetTelemetry(preset=preset))
        entry.completions += 1
        p_tps = float(timings.get("prompt_per_second", 0.0) or 0.0)
        g_tps = float(timings.get("predicted_per_second", 0.0) or 0.0)
        if p_tps > 0.0:
            entry.prompt_tps_ema = _ema(entry.prompt_tps_ema, p_tps, entry.completions)
        if g_tps > 0.0:
            entry.predicted_tps_ema = _ema(entry.predicted_tps_ema, g_tps, entry.completions)
        entry.prompt_n_total += int(timings.get("prompt_n", 0) or 0)
        entry.predicted_n_total += int(timings.get("predicted_n", 0) or 0)
        self.save()
        return entry

    def evaluate_spillover_alerts(
        self,
        presets_meta: dict[str, dict[str, Any]] | None = None,
        *,
        min_completions: int = 3,
    ) -> list[dict[str, Any]]:
        """Return chronic spillover alerts gated by ``min_completions`` hysteresis."""
        alerts: list[dict[str, Any]] = []
        meta = presets_meta or {}
        for name, entry in self.presets.items():
            if entry.completions < min_completions:
                continue
            p_meta = meta.get(name, {})
            exec_mode = str(p_meta.get("execution_mode", "isolated")).lower()
            backend = str(p_meta.get("backend", "")).lower()
            dev_type = str(p_meta.get("device_type", "")).lower()
            if exec_mode == "isolated" and (backend == "cpu" or dev_type == "integrated"):
                continue
            if entry.cpu_mapped_ema_mb > 0.0 or entry.offload_ratio < 1.0:
                alerts.append(
                    {
                        "preset": name,
                        "completions": entry.completions,
                        "offload_ratio": entry.offload_ratio,
                        "cpu_mapped_ema_mb": entry.cpu_mapped_ema_mb,
                        "message": (
                            f"Chronic spillover on '{name}' ({entry.completions} completions): "
                            f"offload={entry.offload_ratio:.0%}, CPU_Mapped EMA={entry.cpu_mapped_ema_mb:.1f} MiB."
                        ),
                    }
                )
        return alerts

    def generate_tuning_recommendations(
        self,
        presets_meta: dict[str, dict[str, Any]] | None = None,
        *,
        min_completions: int = 3,
    ) -> list[dict[str, Any]]:
        """Emit concrete ``models.ini`` ``ngl``/``ctx-size`` adjustments for chronic spillover."""
        recs: list[dict[str, Any]] = []
        for alert in self.evaluate_spillover_alerts(presets_meta, min_completions=min_completions):
            name = alert["preset"]
            entry = self.presets[name]
            rec_ngl = max(0, entry.offloaded_layers) if entry.total_layers > 0 else 0
            recs.append(
                {
                    "preset": name,
                    "suggested_ngl": rec_ngl,
                    "suggested_ctx_size": 4096 if entry.cpu_mapped_ema_mb >= 512.0 else 8192,
                    "advice": (
                        f"[{name}] Set ngl = {rec_ngl} or lower ctx-size to reduce "
                        f"{entry.cpu_mapped_ema_mb:.1f} MiB CPU_Mapped spillover (or route to a higher-VRAM device)."
                    ),
                }
            )
        return recs

    def format_profile_table(self) -> list[dict[str, Any]]:
        """Return tabular per-preset profile rows."""
        return [
            {
                "preset": entry.preset,
                "completions": entry.completions,
                "offload_ratio": entry.offload_ratio,
                "cpu_mapped_ema_mb": entry.cpu_mapped_ema_mb,
                "prompt_tps_ema": entry.prompt_tps_ema,
                "predicted_tps_ema": entry.predicted_tps_ema,
            }
            for entry in sorted(self.presets.values(), key=lambda e: e.preset)
        ]
