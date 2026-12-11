"""Offline end-to-end demo over the bundled handbook corpus.

Run with:  uv run python examples/demo.py

No network, no model download: dense retrieval uses the deterministic
HashingEmbedder. Swap in SentenceTransformerEmbedder for real semantic search.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

from advanced_rag_engine import (
    LexicalOverlapReranker,
    RAGEngine,
    evaluate,
    format_comparison,
    load_queries,
)

HERE = Path(__file__).resolve().parent
QUESTIONS = [
    "How do I undo a bad release?",
    "A credential leaked, what should I do?",
    "Who coordinates the response during a major outage?",
]


def main() -> None:
    engine = RAGEngine.from_directory(HERE / "corpus", reranker=LexicalOverlapReranker())
    print(f"Indexed {len(engine.chunks)} chunks from {HERE / 'corpus'}\n")

    for question in QUESTIONS:
        print(f"Q: {question}")
        for rank, hit in enumerate(engine.search(question, k=3), start=1):
            print(f"  {rank}. {hit.chunk.section_id:<36} score={hit.score:.3f}")
            print(textwrap.indent(textwrap.shorten(hit.chunk.text, 110), "     "))
        print()

    queries = load_queries(HERE / "queries.json")
    reports = {
        name: evaluate(engine.retriever(mode, rerank=rerank), queries, k=5, key="section_id")
        for name, mode, rerank in [
            ("bm25", "bm25", False),
            ("dense (hashing)", "dense", False),
            ("hybrid (RRF)", "hybrid", False),
            ("hybrid + rerank", "hybrid", True),
        ]
    }
    print(f"Retrieval evaluation on {len(queries)} labelled queries (section level):\n")
    print(format_comparison(reports))


if __name__ == "__main__":
    main()
