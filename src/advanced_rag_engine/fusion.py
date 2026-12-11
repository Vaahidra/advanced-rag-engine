"""Rank fusion strategies for combining several retrievers."""

from __future__ import annotations

from collections.abc import Sequence

from .models import Chunk, ScoredChunk


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[ScoredChunk]],
    *,
    k: float = 60.0,
    weights: Sequence[float] | None = None,
    limit: int | None = None,
) -> list[ScoredChunk]:
    """Fuse ranked lists with (weighted) Reciprocal Rank Fusion.

    ``score(d) = sum_i w_i / (k + rank_i(d))`` with 1-based ranks, following
    Cormack, Clarke and Buettcher (SIGIR 2009). Only ranks are used, so the
    input scores may live on incompatible scales (BM25 vs cosine). Ties are
    broken by first appearance, which keeps the output deterministic.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must have one entry per ranking")

    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        seen: set[str] = set()
        rank = 0
        for item in ranking:
            chunk_id = item.chunk.chunk_id
            if chunk_id in seen:  # ignore duplicates inside one ranking
                continue
            seen.add(chunk_id)
            rank += 1
            chunks.setdefault(chunk_id, item.chunk)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + rank)

    order = {chunk_id: position for position, chunk_id in enumerate(chunks)}
    fused = sorted(scores.items(), key=lambda item: (-item[1], order[item[0]]))
    if limit is not None:
        fused = fused[:limit]
    return [ScoredChunk(chunks[chunk_id], score) for chunk_id, score in fused]
