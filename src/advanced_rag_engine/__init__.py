"""advanced-rag-engine: hybrid retrieval for Retrieval-Augmented Generation."""

from .bm25 import BM25Index
from .embedders import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from .engine import EngineConfig, RAGEngine
from .evaluation import (
    EvaluationReport,
    LabeledQuery,
    evaluate,
    format_comparison,
    load_queries,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from .fusion import reciprocal_rank_fusion
from .ingestion import Chunker, load_documents, split_sections
from .models import Chunk, Document, ScoredChunk
from .rerank import IdentityReranker, LexicalOverlapReranker, Reranker
from .retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RerankingRetriever,
    Retriever,
)
from .vector_store import InMemoryVectorStore, VectorStore

__version__ = "0.1.0"

__all__ = [
    "BM25Index",
    "BM25Retriever",
    "Chunk",
    "Chunker",
    "DenseRetriever",
    "Document",
    "Embedder",
    "EngineConfig",
    "EvaluationReport",
    "HashingEmbedder",
    "HybridRetriever",
    "IdentityReranker",
    "InMemoryVectorStore",
    "LabeledQuery",
    "LexicalOverlapReranker",
    "RAGEngine",
    "Reranker",
    "RerankingRetriever",
    "Retriever",
    "ScoredChunk",
    "SentenceTransformerEmbedder",
    "VectorStore",
    "__version__",
    "evaluate",
    "format_comparison",
    "load_documents",
    "load_queries",
    "ndcg_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "reciprocal_rank_fusion",
    "split_sections",
]
