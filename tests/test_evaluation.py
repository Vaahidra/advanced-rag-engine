from __future__ import annotations

import json
import math

import pytest

from advanced_rag_engine import (
    LabeledQuery,
    ScoredChunk,
    evaluate,
    format_comparison,
    load_queries,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)

from .conftest import make_chunk


def test_recall_at_k() -> None:
    assert recall_at_k(["a", "x", "b"], {"a", "b"}, k=2) == 0.5
    assert recall_at_k(["a", "x", "b"], {"a", "b"}, k=3) == 1.0
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), k=1)


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y", "a"], {"a"}, k=2) == 0.0
    assert reciprocal_rank([], {"a"}) == 0.0


def test_ndcg_binary_and_graded() -> None:
    assert ndcg_at_k(["a", "b"], {"a": 1, "b": 1}, k=2) == pytest.approx(1.0)
    # relevant doc at rank 2 only: (1/log2(3)) / 1
    assert ndcg_at_k(["x", "a"], {"a": 1}, k=2) == pytest.approx(1 / math.log2(3))
    # graded: swapping a grade-2 and a grade-1 item lowers the score
    ideal = ndcg_at_k(["a", "b"], {"a": 2, "b": 1}, k=2)
    swapped = ndcg_at_k(["b", "a"], {"a": 2, "b": 1}, k=2)
    assert ideal == pytest.approx(1.0)
    expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert swapped == pytest.approx(expected)
    assert ndcg_at_k(["a"], {"a": 0}, k=1) == 0.0


def test_load_queries_accepts_lists_and_grades(tmp_path) -> None:
    path = tmp_path / "q.json"
    path.write_text(
        json.dumps(
            [
                {"id": "1", "query": "q1", "relevant": ["a"]},
                {"id": "2", "query": "q2", "relevant": {"a": 2, "b": 0}},
            ]
        ),
        encoding="utf-8",
    )
    queries = load_queries(path)
    assert queries[0].relevance == {"a": 1.0}
    assert queries[1].relevant == {"a"}

    path.write_text(json.dumps([{"query": "q", "relevant": {"a": 0}}]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_queries(path)


class _StubRetriever:
    """Returns chunks of documents a, a, b, c regardless of the query."""

    def retrieve(self, query: str, k: int = 10) -> list[ScoredChunk]:
        chunks = [make_chunk("a#0"), make_chunk("a#1"), make_chunk("b#0"), make_chunk("c#0")]
        return [ScoredChunk(c, 1.0) for c in chunks][:k]


def test_evaluate_dedupes_by_key_and_averages() -> None:
    queries = [
        LabeledQuery("q1", "anything", {"b": 1.0}),
        LabeledQuery("q2", "anything", {"z": 1.0}),
    ]
    report = evaluate(_StubRetriever(), queries, k=2)

    assert report.results[0].retrieved == ["a", "b"]
    assert report.results[0].mrr == 0.5
    assert report.recall == pytest.approx(0.5)
    assert report.mrr == pytest.approx(0.25)
    assert set(report.as_dict()) == {"recall@2", "mrr", "ndcg@2"}

    chunk_report = evaluate(
        _StubRetriever(), [LabeledQuery("q", "x", {"a#1": 1})], k=2, key="chunk_id"
    )
    assert chunk_report.results[0].retrieved == ["a#0", "a#1"]

    table = format_comparison({"stub": report})
    assert "| stub | 0.500 | 0.250 |" in table
    with pytest.raises(ValueError):
        evaluate(_StubRetriever(), queries, k=0)
