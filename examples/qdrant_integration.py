"""Index the bundled corpus into a real Qdrant server and check parity with memory.

Run with (after ``docker compose up -d --wait``):
  QDRANT_URL=http://localhost:6333 uv run --extra qdrant python examples/qdrant_integration.py

Both engines use the deterministic HashingEmbedder over the same chunks, so the
dense and hybrid retrieval metrics must be identical whether vectors live in the
in-memory store or in Qdrant. A mismatch exits with status 1. Use ``--url`` or
``QDRANT_URL``; without either, Qdrant's in-process mode is used (no server).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from advanced_rag_engine import RAGEngine, evaluate, load_queries
from advanced_rag_engine.embedders import HashingEmbedder
from advanced_rag_engine.evaluation import EvaluationReport
from advanced_rag_engine.qdrant_store import QdrantVectorStore

HERE = Path(__file__).resolve().parent
MODES = ("dense", "hybrid")


def run_parity(
    url: str | None = None, *, collection: str = "rag-integration", k: int = 5
) -> dict[str, tuple[EvaluationReport, EvaluationReport]]:
    """Return ``{mode: (in_memory_report, qdrant_report)}`` on the bundled corpus."""
    embedder = HashingEmbedder()
    store = QdrantVectorStore(collection, embedder.dim, url=url, recreate=True)
    memory = RAGEngine.from_directory(HERE / "corpus", embedder=embedder)
    remote = RAGEngine.from_directory(HERE / "corpus", embedder=embedder, vector_store=store)
    if len(store) != len(remote.chunks):
        raise RuntimeError(f"Qdrant holds {len(store)} points for {len(remote.chunks)} chunks")
    queries = load_queries(HERE / "queries.json")
    return {
        mode: tuple(  # type: ignore[misc]
            evaluate(engine.retriever(mode, rerank=False), queries, k=k, key="section_id")
            for engine in (memory, remote)
        )
        for mode in MODES
    }


def mismatches(parity: dict[str, tuple[EvaluationReport, EvaluationReport]]) -> list[str]:
    """Describe every metric that differs between the two stores."""
    problems = []
    for mode, (left, right) in parity.items():
        for name, a, b in [
            ("recall", left.recall, right.recall),
            ("mrr", left.mrr, right.mrr),
            ("ndcg", left.ndcg, right.ndcg),
        ]:
            if not math.isclose(a, b, abs_tol=1e-9):
                problems.append(f"{mode} {name}: memory={a:.4f} qdrant={b:.4f}")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=os.environ.get("QDRANT_URL"))
    parser.add_argument("--collection", default="rag-integration")
    args = parser.parse_args(argv)

    parity = run_parity(args.url, collection=args.collection)
    for mode, (left, right) in parity.items():
        print(f"{mode:<7} memory  recall={left.recall:.3f} mrr={left.mrr:.3f} ndcg={left.ndcg:.3f}")
        print(
            f"{mode:<7} qdrant  recall={right.recall:.3f} mrr={right.mrr:.3f} ndcg={right.ndcg:.3f}"
        )
    problems = mismatches(parity)
    if problems:
        print("PARITY FAILED:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    print(f"OK: Qdrant ({args.url or 'in-process'}) matches the in-memory store.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
