"""Embedders turn text into L2-normalised dense vectors."""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .text import tokenize


@runtime_checkable
class Embedder(Protocol):
    """Anything that maps a batch of texts to an ``(n, dim)`` float32 matrix."""

    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation; all-zero rows are left untouched."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)


class HashingEmbedder:
    """Deterministic, dependency-free embedder based on the hashing trick.

    Features are word unigrams, word bigrams and character n-grams of each word
    (so ``deploy`` and ``deployment`` share signal). Each feature is hashed with
    BLAKE2b into one of ``dim`` buckets with a pseudo-random sign. It has no
    notion of synonyms, but it is fast, reproducible across processes (unlike
    Python's salted ``hash``) and good enough for tests and offline demos.
    """

    def __init__(self, dim: int = 512, *, char_ngram: int = 4, char_weight: float = 0.5) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        if char_ngram < 0:
            raise ValueError("char_ngram must be >= 0 (0 disables character n-grams)")
        self._dim = dim
        self.char_ngram = char_ngram
        self.char_weight = char_weight

    @property
    def dim(self) -> int:
        return self._dim

    def _features(self, text: str) -> list[tuple[str, float]]:
        words = tokenize(text)
        features: list[tuple[str, float]] = [(f"w:{w}", 1.0) for w in words]
        features += [(f"b:{a}_{b}", 1.0) for a, b in itertools.pairwise(words)]
        n = self.char_ngram
        if n:
            for word in words:
                padded = f"<{word}>"
                features += [
                    (f"c:{padded[i : i + n]}", self.char_weight)
                    for i in range(max(1, len(padded) - n + 1))
                ]
        return features

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
        return digest % self._dim, (1.0 if digest >> 63 else -1.0)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, weight in self._features(text):
                bucket, sign = self._bucket(feature)
                matrix[row, bucket] += sign * weight
        return l2_normalize(matrix)


class SentenceTransformerEmbedder:
    """Adapter for ``sentence-transformers`` models (optional dependency).

    The library is imported lazily so the core package stays lightweight.
    Install with ``pip install 'advanced-rag-engine[embeddings]'``.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        device: str | None = None,
        batch_size: int = 32,
        model: Any | None = None,
    ) -> None:
        if model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise ImportError(
                    "SentenceTransformerEmbedder requires the 'embeddings' extra: "
                    "pip install 'advanced-rag-engine[embeddings]'"
                ) from exc
            model = SentenceTransformer(model_name, device=device)
        self._model = model
        self.batch_size = batch_size
        self._dim = int(model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return l2_normalize(np.asarray(vectors))
