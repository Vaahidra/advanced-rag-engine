from __future__ import annotations

import math

import pytest

from advanced_rag_engine import BM25Index

from .conftest import make_chunk


@pytest.fixture
def index() -> BM25Index:
    idx = BM25Index(k1=1.5, b=0.75)
    idx.add(
        [
            make_chunk("d1#0", "apple banana"),
            make_chunk("d2#0", "apple"),
            make_chunk("d3#0", "cherry"),
        ]
    )
    return idx


def test_score_matches_hand_computed_formula(index: BM25Index) -> None:
    n, df, dl, avgdl, tf, k1, b = 3, 1, 2, 4 / 3, 1, 1.5, 0.75
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expected = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))

    hits = index.search("banana")

    assert [h.chunk.chunk_id for h in hits] == ["d1#0"]
    assert hits[0].score == pytest.approx(expected)


def test_shorter_document_wins_on_equal_term_frequency(index: BM25Index) -> None:
    hits = index.search("apple")
    assert [h.chunk.chunk_id for h in hits] == ["d2#0", "d1#0"]
    assert hits[0].score > hits[1].score


def test_rare_terms_have_higher_idf(index: BM25Index) -> None:
    assert index.idf("cherry") > index.idf("apple") > 0
    assert index.idf("unknown") > index.idf("cherry")


def test_unknown_stopword_or_empty_queries_return_nothing(index: BM25Index) -> None:
    assert index.search("durian") == []
    assert index.search("the of and") == []
    assert index.search("apple", k=0) == []
    assert BM25Index().search("apple") == []


def test_duplicate_query_terms_do_not_double_count(index: BM25Index) -> None:
    assert index.search("apple apple")[0].score == pytest.approx(index.search("apple")[0].score)


def test_incremental_add_updates_statistics(index: BM25Index) -> None:
    before = index.idf("apple")
    index.add([make_chunk("d4#0", "apple pie")])
    assert len(index) == 4
    assert index.avgdl == pytest.approx(6 / 4)
    assert index.idf("apple") < before


@pytest.mark.parametrize("kwargs", [{"k1": -1}, {"b": 1.5}])
def test_invalid_parameters(kwargs) -> None:
    with pytest.raises(ValueError):
        BM25Index(**kwargs)
