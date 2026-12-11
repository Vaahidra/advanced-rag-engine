from __future__ import annotations

import pytest

from advanced_rag_engine import (
    IdentityReranker,
    LexicalOverlapReranker,
    Reranker,
    ScoredChunk,
    reciprocal_rank_fusion,
)

from .conftest import make_chunk, ranking


def ids(results: list[ScoredChunk]) -> list[str]:
    return [r.chunk.chunk_id for r in results]


def test_rrf_scores_match_definition() -> None:
    fused = reciprocal_rank_fusion([ranking("a", "b", "c"), ranking("b", "d")], k=60)
    scores = {r.chunk.chunk_id: r.score for r in fused}

    assert ids(fused) == ["b", "a", "d", "c"]
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["d"] == pytest.approx(1 / 62)
    assert scores["c"] == pytest.approx(1 / 63)


def test_rrf_weights_limit_and_tie_breaking() -> None:
    fused = reciprocal_rank_fusion([ranking("a"), ranking("b")], weights=[1.0, 2.0])
    assert ids(fused) == ["b", "a"]
    tie = reciprocal_rank_fusion([ranking("a"), ranking("b")])
    assert ids(tie) == ["a", "b"]  # first appearance wins ties
    assert ids(reciprocal_rank_fusion([ranking("a", "b", "c")], limit=2)) == ["a", "b"]


def test_rrf_ignores_duplicates_within_a_ranking() -> None:
    fused = reciprocal_rank_fusion([ranking("a", "a", "b")], k=0)
    assert {r.chunk.chunk_id: r.score for r in fused} == {"a": 1.0, "b": 0.5}


def test_rrf_validation() -> None:
    assert reciprocal_rank_fusion([]) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([ranking("a")], weights=[1.0, 1.0])
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([ranking("a")], k=-1)


def _candidates() -> list[ScoredChunk]:
    texts = ["vacation days policy", "rollback the canary deploy", "deploy dashboard"]
    return [ScoredChunk(make_chunk(f"c{i}", t), 1.0) for i, t in enumerate(texts)]


def test_identity_reranker_keeps_order() -> None:
    reranker = IdentityReranker()
    assert isinstance(reranker, Reranker)
    assert ids(reranker.rerank("q", _candidates(), top_k=2)) == ["c0", "c1"]


def test_lexical_overlap_reranker_promotes_term_coverage() -> None:
    reranked = LexicalOverlapReranker(alpha=0.7).rerank("rollback canary deploy", _candidates())
    assert ids(reranked) == ["c1", "c2", "c0"]
    assert reranked[0].score == pytest.approx(0.7 * 1.0 + 0.3 * (1 - 1 / 3))


def test_lexical_overlap_reranker_edge_cases() -> None:
    reranker = LexicalOverlapReranker()
    assert ids(reranker.rerank("the of", _candidates(), top_k=1)) == ["c0"]
    assert reranker.rerank("deploy", []) == []
    assert ids(LexicalOverlapReranker(alpha=0.0).rerank("deploy", _candidates())) == [
        "c0",
        "c1",
        "c2",
    ]
    with pytest.raises(ValueError):
        LexicalOverlapReranker(alpha=2.0)
