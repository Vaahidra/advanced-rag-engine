"""Second-stage rerankers applied to a small candidate set."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from .models import ScoredChunk
from .text import tokenize


@runtime_checkable
class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: Sequence[ScoredChunk], top_k: int | None = None
    ) -> list[ScoredChunk]: ...


class IdentityReranker:
    """Keeps the first-stage order. Useful as a baseline and a default."""

    def rerank(
        self, query: str, candidates: Sequence[ScoredChunk], top_k: int | None = None
    ) -> list[ScoredChunk]:
        return list(candidates[:top_k] if top_k is not None else candidates)


class LexicalOverlapReranker:
    """Blend query-term coverage with the first-stage rank.

    ``score = alpha * coverage + (1 - alpha) * prior`` where ``coverage`` is the
    fraction of distinct (non-stopword) query terms present in the chunk and
    ``prior = 1 - position / n`` keeps the first-stage order as a tie-breaker.
    Cheap, transparent, and a stand-in for a cross-encoder behind the same
    :class:`Reranker` protocol.
    """

    def __init__(self, alpha: float = 0.7) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.alpha = alpha

    def rerank(
        self, query: str, candidates: Sequence[ScoredChunk], top_k: int | None = None
    ) -> list[ScoredChunk]:
        terms = set(tokenize(query))
        n = len(candidates)
        if not terms or n == 0:
            return IdentityReranker().rerank(query, candidates, top_k)
        rescored = []
        for position, item in enumerate(candidates):
            coverage = len(terms & set(tokenize(item.chunk.indexed_text))) / len(terms)
            prior = 1.0 - position / n
            score = self.alpha * coverage + (1.0 - self.alpha) * prior
            rescored.append((score, position, item.chunk))
        rescored.sort(key=lambda entry: (-entry[0], entry[1]))
        if top_k is not None:
            rescored = rescored[:top_k]
        return [ScoredChunk(chunk, score) for score, _, chunk in rescored]
