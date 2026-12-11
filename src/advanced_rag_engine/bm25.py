"""A small, dependency-free Okapi BM25 index.

Scoring follows the classic formulation with the non-negative IDF used by
Lucene::

    idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    score(q, d) = sum_t idf(t) * tf(t, d) * (k1 + 1)
                         / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

Query terms are de-duplicated; the index supports incremental ``add`` calls.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

from .models import Chunk, ScoredChunk
from .text import tokenize


class BM25Index:
    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Callable[[str], list[str]] = tokenize,
    ) -> None:
        if k1 < 0:
            raise ValueError("k1 must be >= 0")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self._tokenize = tokenizer
        self._chunks: list[Chunk] = []
        self._lengths: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._total_length = 0

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def avgdl(self) -> float:
        return self._total_length / len(self._chunks) if self._chunks else 0.0

    def add(self, chunks: Sequence[Chunk]) -> None:
        for chunk in chunks:
            index = len(self._chunks)
            terms = Counter(self._tokenize(chunk.indexed_text))
            for term, tf in terms.items():
                self._postings[term].append((index, tf))
            length = sum(terms.values())
            self._chunks.append(chunk)
            self._lengths.append(length)
            self._total_length += length

    def idf(self, term: str) -> float:
        n = len(self._chunks)
        df = len(self._postings.get(term, ()))
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> dict[int, float]:
        """Raw BM25 score for every chunk that matches at least one query term."""
        avgdl = self.avgdl
        if not self._chunks or avgdl == 0.0:
            return {}
        scores: dict[int, float] = defaultdict(float)
        for term in dict.fromkeys(self._tokenize(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for index, tf in postings:
                norm = 1.0 - self.b + self.b * self._lengths[index] / avgdl
                scores[index] += idf * tf * (self.k1 + 1.0) / (tf + self.k1 * norm)
        return dict(scores)

    def search(self, query: str, k: int = 10) -> list[ScoredChunk]:
        if k <= 0:
            return []
        ranked = sorted(self.scores(query).items(), key=lambda item: (-item[1], item[0]))
        return [ScoredChunk(self._chunks[i], score) for i, score in ranked[:k] if score > 0.0]
