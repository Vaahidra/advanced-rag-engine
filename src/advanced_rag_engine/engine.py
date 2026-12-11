"""High-level facade wiring ingestion, indexes, fusion and reranking together."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .bm25 import BM25Index
from .embedders import Embedder, HashingEmbedder
from .ingestion import Chunker, load_documents
from .models import Chunk, Document, ScoredChunk
from .rerank import Reranker
from .retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RerankingRetriever,
    Retriever,
)
from .vector_store import VectorStore

Mode = Literal["bm25", "dense", "hybrid"]
MODES: tuple[Mode, ...] = ("bm25", "dense", "hybrid")


@dataclass(frozen=True, slots=True)
class EngineConfig:
    max_words: int = 120
    overlap_words: int = 20
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: float = 60.0
    candidate_k: int = 30


class RAGEngine:
    """Index documents once, query them with BM25, dense or hybrid retrieval.

    >>> engine = RAGEngine()
    >>> _ = engine.add_documents([Document("faq", "# FAQ\\n\\nRotate keys every 90 days.")])
    >>> engine.search("how often rotate keys", k=1)[0].chunk.doc_id
    'faq'
    """

    def __init__(
        self,
        *,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
        reranker: Reranker | None = None,
        config: EngineConfig | None = None,
    ) -> None:
        self.config = config or EngineConfig()
        self.embedder = embedder or HashingEmbedder()
        self.chunker = Chunker(self.config.max_words, self.config.overlap_words)
        self.reranker = reranker
        self.bm25 = BM25Retriever(BM25Index(k1=self.config.bm25_k1, b=self.config.bm25_b))
        self.dense = DenseRetriever(self.embedder, vector_store)
        self.hybrid = HybridRetriever(
            [self.bm25, self.dense], rrf_k=self.config.rrf_k, candidate_k=self.config.candidate_k
        )
        self.chunks: list[Chunk] = []

    @classmethod
    def from_directory(cls, path: str | Path, **kwargs: object) -> RAGEngine:
        engine = cls(**kwargs)  # type: ignore[arg-type]
        engine.add_documents(load_documents(path))
        return engine

    def add_documents(self, documents: Iterable[Document]) -> list[Chunk]:
        chunks = self.chunker.chunk_all(documents)
        self.add_chunks(chunks)
        return chunks

    def add_chunks(self, chunks: list[Chunk]) -> None:
        self.bm25.add(chunks)
        self.dense.add(chunks)
        self.chunks.extend(chunks)

    def retriever(self, mode: Mode = "hybrid", *, rerank: bool = True) -> Retriever:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        base: Retriever = {"bm25": self.bm25, "dense": self.dense, "hybrid": self.hybrid}[mode]
        if rerank and self.reranker is not None:
            return RerankingRetriever(base, self.reranker, candidate_k=self.config.candidate_k)
        return base

    def search(
        self, query: str, k: int = 5, *, mode: Mode = "hybrid", rerank: bool = True
    ) -> list[ScoredChunk]:
        return self.retriever(mode, rerank=rerank).retrieve(query, k)
