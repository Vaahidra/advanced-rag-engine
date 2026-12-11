from __future__ import annotations

import pytest

from advanced_rag_engine import (
    Document,
    EngineConfig,
    LexicalOverlapReranker,
    RAGEngine,
    RerankingRetriever,
    evaluate,
    load_queries,
)
from advanced_rag_engine.cli import main


@pytest.fixture(scope="module")
def engine(corpus_dir) -> RAGEngine:
    return RAGEngine.from_directory(corpus_dir, reranker=LexicalOverlapReranker())


def test_engine_indexes_bundled_corpus(engine: RAGEngine) -> None:
    doc_ids = {c.doc_id for c in engine.chunks}
    assert doc_ids == {"code-review", "deployment", "expenses", "oncall", "remote-work", "security"}
    assert len(engine.bm25.index) == len(engine.dense.store) == len(engine.chunks)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_every_mode_finds_the_rollback_section(engine: RAGEngine, mode) -> None:
    hits = engine.search("how to roll back a deployment", k=3, mode=mode)
    assert "deployment#rollback" in {h.chunk.section_id for h in hits}


def test_retriever_wiring(engine: RAGEngine) -> None:
    assert isinstance(engine.retriever("hybrid"), RerankingRetriever)
    assert engine.retriever("bm25", rerank=False) is engine.bm25
    with pytest.raises(ValueError):
        engine.retriever("sparse")  # type: ignore[arg-type]


def test_hybrid_quality_on_labelled_queries(engine: RAGEngine, queries_path) -> None:
    """Regression guard on the bundled benchmark (fully deterministic)."""
    queries = load_queries(queries_path)
    hybrid = evaluate(engine.retriever("hybrid", rerank=False), queries, k=5, key="section_id")
    reranked = evaluate(engine.retriever("hybrid"), queries, k=5, key="section_id")
    dense = evaluate(engine.retriever("dense"), queries, k=5, key="section_id")

    assert hybrid.recall >= 0.95
    assert hybrid.recall >= dense.recall
    assert reranked.mrr >= hybrid.mrr
    assert reranked.ndcg >= 0.85


def test_engine_add_documents_incrementally() -> None:
    engine = RAGEngine(config=EngineConfig(max_words=30, overlap_words=5))
    engine.add_documents([Document("a", "# A\n\nRotate service credentials every 90 days.")])
    engine.add_documents([Document("b", "# B\n\nVacation requests go in the HR tool.")])
    assert engine.search("vacation requests", k=1)[0].chunk.doc_id == "b"
    assert engine.search("rotate credentials", k=1, mode="bm25")[0].chunk.doc_id == "a"


def test_cli_search_and_eval(corpus_dir, queries_path, capsys) -> None:
    assert main(["search", str(corpus_dir), "deploy freeze on friday", "-k", "2"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("1. [")
    assert "deployment#" in out

    assert main(["search", str(corpus_dir), "zzzz qqqq", "--mode", "bm25"]) == 1

    assert main(["eval", str(corpus_dir), str(queries_path), "-k", "3"]) == 0
    out = capsys.readouterr().out
    assert "| hybrid + rerank |" in out
    assert "recall@3" in out
