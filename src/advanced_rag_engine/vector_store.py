"""Vector stores: a protocol plus an exact in-memory cosine implementation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from .embedders import l2_normalize
from .models import Chunk, ScoredChunk


@runtime_checkable
class VectorStore(Protocol):
    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None: ...

    def search(self, vector: np.ndarray, k: int = 10) -> list[ScoredChunk]: ...

    def __len__(self) -> int: ...


def _check_batch(chunks: Sequence[Chunk], vectors: np.ndarray, dim: int) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != dim:
        raise ValueError(f"expected vectors of shape (n, {dim}), got {vectors.shape}")
    if vectors.shape[0] != len(chunks):
        raise ValueError(f"got {len(chunks)} chunks but {vectors.shape[0]} vectors")
    return vectors


class InMemoryVectorStore:
    """Brute-force cosine similarity over a NumPy matrix.

    Exact search, O(n * dim) per query: perfect for tests, notebooks and corpora
    up to a few hundred thousand chunks. Re-adding a ``chunk_id`` replaces it.
    """

    def __init__(self, dim: int) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.dim = dim
        self._chunks: list[Chunk] = []
        self._positions: dict[str, int] = {}
        self._matrix = np.zeros((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        vectors = l2_normalize(_check_batch(chunks, vectors, self.dim))
        new_rows = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            position = self._positions.get(chunk.chunk_id)
            if position is not None:
                self._chunks[position] = chunk
                self._matrix[position] = vector
                continue
            self._positions[chunk.chunk_id] = len(self._chunks)
            self._chunks.append(chunk)
            new_rows.append(vector)
        if new_rows:
            self._matrix = np.vstack([self._matrix, np.stack(new_rows)])

    def search(self, vector: np.ndarray, k: int = 10) -> list[ScoredChunk]:
        query = l2_normalize(np.asarray(vector, dtype=np.float32).reshape(-1))
        if query.shape[0] != self.dim:
            raise ValueError(f"expected a query vector of size {self.dim}, got {query.shape[0]}")
        if k <= 0 or not self._chunks or not query.any():
            return []
        scores = self._matrix @ query
        order = np.argsort(-scores, kind="stable")[:k]
        return [ScoredChunk(self._chunks[i], float(scores[i])) for i in order]
