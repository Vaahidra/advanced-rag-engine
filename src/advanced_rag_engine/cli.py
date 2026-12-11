"""Command line interface: ``advanced-rag search`` and ``advanced-rag eval``."""

from __future__ import annotations

import argparse
import sys
import textwrap
from collections.abc import Sequence

from .engine import MODES, RAGEngine
from .evaluation import evaluate, format_comparison, load_queries
from .rerank import LexicalOverlapReranker


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="advanced-rag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    search = sub.add_parser("search", help="query a folder of .md/.txt files")
    search.add_argument("corpus", help="file or directory to index")
    search.add_argument("query", help="natural-language query")
    search.add_argument("-k", type=int, default=5, help="number of results (default: 5)")
    search.add_argument("--mode", choices=MODES, default="hybrid")
    search.add_argument("--rerank", action="store_true", help="apply the lexical reranker")

    ev = sub.add_parser("eval", help="compare retrievers on a labelled query set")
    ev.add_argument("corpus", help="file or directory to index")
    ev.add_argument("queries", help="JSON file of labelled queries")
    ev.add_argument("-k", type=int, default=5, help="cut-off for recall/nDCG (default: 5)")
    ev.add_argument(
        "--key",
        choices=("doc_id", "section_id", "chunk_id"),
        default="section_id",
        help="granularity of the relevance labels (default: section_id)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    engine = RAGEngine.from_directory(args.corpus, reranker=LexicalOverlapReranker())

    if args.command == "search":
        hits = engine.search(args.query, k=args.k, mode=args.mode, rerank=args.rerank)
        if not hits:
            print("No results.")
            return 1
        for rank, hit in enumerate(hits, start=1):
            section = " > ".join(hit.chunk.heading_path) or hit.chunk.doc_id
            print(f"{rank}. [{hit.score:.4f}] {hit.chunk.chunk_id}  ({section})")
            print(textwrap.indent(textwrap.shorten(hit.chunk.text, 220), "   "))
        return 0

    queries = load_queries(args.queries)
    retrievers = {
        "bm25": engine.retriever("bm25", rerank=False),
        "dense (hashing)": engine.retriever("dense", rerank=False),
        "hybrid (RRF)": engine.retriever("hybrid", rerank=False),
        "hybrid + rerank": engine.retriever("hybrid", rerank=True),
    }
    reports = {
        name: evaluate(retriever, queries, k=args.k, key=args.key)
        for name, retriever in retrievers.items()
    }
    print(f"{len(engine.chunks)} chunks, {len(queries)} labelled queries\n")
    print(format_comparison(reports))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
