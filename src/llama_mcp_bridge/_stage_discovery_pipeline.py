"""Staged pure scoring/fusion transforms for discovery.py (Staging Pass 4)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TypeVar

_ChunkT = TypeVar("_ChunkT")

__all__ = [
    "_cosine_similarity",
    "fuse_rrf_rankings",
]


def fuse_rrf_rankings(
    bm25_ranked: Sequence[_ChunkT],
    semantic_ranked: Sequence[_ChunkT],
    *,
    k: int = 60,
) -> list[_ChunkT]:
    """Fuse two ranked SectionChunk lists via Reciprocal Rank Fusion: 1/(k+r_bm25) + 1/(k+r_sem)."""
    scores: dict[_ChunkT, float] = {}
    for rank, sec in enumerate(bm25_ranked, start=1):
        scores[sec] = scores.get(sec, 0.0) + 1.0 / (k + rank)
    for rank, sec in enumerate(semantic_ranked, start=1):
        scores[sec] = scores.get(sec, 0.0) + 1.0 / (k + rank)
    return sorted(scores.keys(), key=lambda s: scores[s], reverse=True)


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)
