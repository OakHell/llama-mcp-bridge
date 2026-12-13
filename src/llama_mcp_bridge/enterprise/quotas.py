"""Per-tenant concurrency, rolling-window token, and VRAM quota enforcement."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

__all__ = [
    "QuotaExceededError",
    "TenantQuotaConfig",
    "TenantQuotaManager",
]


class QuotaExceededError(RuntimeError):
    """Structured error raised when a tenant exceeds concurrency, token, or VRAM quotas."""

    def __init__(
        self,
        quota_type: str,
        tenant: str,
        limit: int,
        current: int,
        requested: int = 1,
    ) -> None:
        self.quota_type = quota_type
        self.tenant = tenant
        self.limit = limit
        self.current = current
        self.requested = requested
        super().__init__(
            f"Tenant '{tenant}' exceeded {quota_type} quota "
            f"(current={current}, requested={requested}, limit={limit})."
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise quota error to a deterministic JSON-compatible dict."""
        return {
            "error": "quota_exceeded",
            "quota_type": self.quota_type,
            "tenant": self.tenant,
            "limit": self.limit,
            "current": self.current,
            "requested": self.requested,
        }


@dataclass(frozen=True)
class TenantQuotaConfig:
    """Per-tenant resource limits (0 means unlimited)."""

    max_concurrent_requests: int = 0
    max_tokens_per_window: int = 0
    window_seconds: float = 60.0
    max_vram_mb: int = 0


class TenantQuotaManager:
    """Thread-safe per-tenant quota manager for concurrency, tokens, and VRAM."""

    def check_and_reserve(self, tenant: str, tokens: int = 0) -> tuple[bool, str]:
        """Admit a tenant request, checking and recording token budget."""
        try:
            if tokens > 0:
                self.consume_tokens(tenant, tokens)
        except QuotaExceededError as exc:
            return False, str(exc)
        return True, "ok"

    def __init__(self, default_quota: TenantQuotaConfig | None = None) -> None:
        self._lock = threading.RLock()
        self._default = default_quota or TenantQuotaConfig()
        self._quotas: dict[str, TenantQuotaConfig] = {}
        self._active_slots: dict[str, int] = {}
        self._token_events: dict[str, deque[tuple[float, int]]] = {}

    def set_quota(self, tenant: str, quota: TenantQuotaConfig) -> None:
        """Configure explicit resource limits for a tenant."""
        with self._lock:
            self._quotas[tenant] = quota

    def get_quota(self, tenant: str) -> TenantQuotaConfig:
        """Return the effective quota configuration for a tenant."""
        with self._lock:
            return self._quotas.get(tenant, self._default)

    @contextmanager
    def acquire_slot(self, tenant: str) -> Iterator[None]:
        """Context-managed concurrency slot acquisition (always releases on exit)."""
        with self._lock:
            quota = self._quotas.get(tenant, self._default)
            current = self._active_slots.get(tenant, 0)
            if quota.max_concurrent_requests > 0 and current >= quota.max_concurrent_requests:
                raise QuotaExceededError(
                    "concurrency",
                    tenant,
                    quota.max_concurrent_requests,
                    current,
                    1,
                )
            self._active_slots[tenant] = current + 1
        try:
            yield
        finally:
            with self._lock:
                rem = self._active_slots.get(tenant, 1) - 1
                if rem <= 0:
                    self._active_slots.pop(tenant, None)
                else:
                    self._active_slots[tenant] = rem

    def _prune_window(self, tenant: str, now: float, window_s: float) -> deque[tuple[float, int]]:
        q = self._token_events.setdefault(tenant, deque())
        cutoff = now - max(0.001, window_s)
        while q and q[0][0] < cutoff:
            q.popleft()
        return q

    def consume_tokens(self, tenant: str, tokens: int, *, now: float | None = None) -> int:
        """Record token usage for a tenant if within the rolling-window budget."""
        ts = time.monotonic() if now is None else now
        amt = max(0, int(tokens))
        with self._lock:
            quota = self._quotas.get(tenant, self._default)
            q = self._prune_window(tenant, ts, quota.window_seconds)
            used = sum(t for _, t in q)
            if quota.max_tokens_per_window > 0 and used + amt > quota.max_tokens_per_window:
                raise QuotaExceededError(
                    "tokens",
                    tenant,
                    quota.max_tokens_per_window,
                    used,
                    amt,
                )
            if amt > 0:
                q.append((ts, amt))
            return used + amt

    def check_vram(self, tenant: str, requested_vram_mb: int, *, active_vram_mb: int = 0) -> None:
        """Verify that loading/routing a model stays within the tenant's VRAM ceiling."""
        with self._lock:
            quota = self._quotas.get(tenant, self._default)
            if quota.max_vram_mb > 0 and active_vram_mb + requested_vram_mb > quota.max_vram_mb:
                raise QuotaExceededError(
                    "vram",
                    tenant,
                    quota.max_vram_mb,
                    active_vram_mb,
                    requested_vram_mb,
                )

    def snapshot(self, tenant: str, *, now: float | None = None) -> dict[str, Any]:
        """Return current concurrency and rolling-window token usage for a tenant."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            quota = self._quotas.get(tenant, self._default)
            q = self._prune_window(tenant, ts, quota.window_seconds)
            return {
                "tenant": tenant,
                "active_requests": self._active_slots.get(tenant, 0),
                "window_tokens": sum(t for _, t in q),
                "max_concurrent_requests": quota.max_concurrent_requests,
                "max_tokens_per_window": quota.max_tokens_per_window,
                "max_vram_mb": quota.max_vram_mb,
            }
