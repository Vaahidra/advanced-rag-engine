"""Retrievers: lexical, dense, hybrid (RRF) and reranking wrappers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from .bm25 import BM25Index
from .embedders import Embedder
from .fusion import reciprocal_rank_fusion
from .models import Chunk, ScoredChunk
from .rerank import Reranker
from .vector_store import InMemoryVectorStore, VectorStore


@runtime_checkable
class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 10) -> list[ScoredChunk]: ...


class BM25Retriever:
    def __init__(self, index: BM25Index | None = None) -> None:
        self.index = index if index is not None else BM25Index()

    def add(self, chunks: Sequence[Chunk]) -> None:
        self.index.add(chunks)

    def retrieve(self, query: str, k: int = 10) -> list[ScoredChunk]:
        return self.index.search(query, k)


class DenseRetriever:
    def __init__(
        self, embedder: Embedder, store: VectorStore | None = None, *, batch_size: int = 64
    ) -> None:
        self.embedder = embedder
        self.store = store if store is not None else InMemoryVectorStore(embedder.dim)
        self.batch_size = batch_size

    def add(self, chunks: Sequence[Chunk]) -> None:
        for start in range(0, len(chunks), self.batch_size):
            batch = list(chunks[start : start + self.batch_size])
            self.store.add(batch, self.embedder.embed([c.indexed_text for c in batch]))

    def retrieve(self, query: str, k: int = 10) -> list[ScoredChunk]:
        return self.store.search(self.embedder.embed([query])[0], k)


class HybridRetriever:
    """Runs several retrievers and fuses their rankings with RRF."""

    def __init__(
        self,
        retrievers: Sequence[Retriever],
        *,
        weights: Sequence[float] | None = None,
        rrf_k: float = 60.0,
        candidate_k: int = 50,
    ) -> None:
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        if weights is not None and len(weights) != len(retrievers):
            raise ValueError("weights must have one entry per retriever")
        self.retrievers = list(retrievers)
        self.weights = list(weights) if weights is not None else None
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def retrieve(self, query: str, k: int = 10) -> list[ScoredChunk]:
        depth = max(k, self.candidate_k)
        rankings = [r.retrieve(query, depth) for r in self.retrievers]
        return reciprocal_rank_fusion(rankings, k=self.rrf_k, weights=self.weights, limit=k)


class RerankingRetriever:
    """Fetches ``candidate_k`` results from ``base`` then reranks them."""

    def __init__(self, base: Retriever, reranker: Reranker, *, candidate_k: int = 30) -> None:
        self.base = base
        self.reranker = reranker
        self.candidate_k = candidate_k

    def retrieve(self, query: str, k: int = 10) -> list[ScoredChunk]:
        candidates = self.base.retrieve(query, max(k, self.candidate_k))
        return self.reranker.rerank(query, candidates, top_k=k)
