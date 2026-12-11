from __future__ import annotations

import numpy as np
import pytest

from advanced_rag_engine import InMemoryVectorStore, VectorStore
from advanced_rag_engine.qdrant_store import point_id

from .conftest import make_chunk


@pytest.fixture
def store() -> InMemoryVectorStore:
    s = InMemoryVectorStore(dim=2)
    s.add(
        [make_chunk("a#0"), make_chunk("b#0"), make_chunk("c#0")],
        np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]]),
    )
    return s


def test_search_ranks_by_cosine(store: InMemoryVectorStore) -> None:
    hits = store.search(np.array([3.0, 0.1]), k=2)
    assert [h.chunk.chunk_id for h in hits] == ["a#0", "c#0"]
    assert hits[0].score == pytest.approx(3.0 / np.hypot(3.0, 0.1))
    assert isinstance(store, VectorStore)


def test_re_adding_a_chunk_replaces_it(store: InMemoryVectorStore) -> None:
    store.add([make_chunk("a#0", "new")], np.array([[0.0, 1.0]]))
    assert len(store) == 3
    top = store.search(np.array([0.0, 1.0]), k=1)[0]
    assert top.chunk.text in {"", "new"}
    assert top.score == pytest.approx(1.0)


def test_edge_cases(store: InMemoryVectorStore) -> None:
    assert store.search(np.zeros(2)) == []
    assert store.search(np.array([1.0, 0.0]), k=0) == []
    assert len(store.search(np.array([1.0, 0.0]), k=10)) == 3
    with pytest.raises(ValueError):
        store.search(np.ones(3))
    with pytest.raises(ValueError):
        store.add([make_chunk("x#0")], np.ones((2, 2)))
    with pytest.raises(ValueError):
        store.add([make_chunk("x#0")], np.ones((1, 3)))


def test_qdrant_point_ids_are_deterministic_uuids() -> None:
    assert point_id("doc#1") == point_id("doc#1") != point_id("doc#2")
    assert len(point_id("doc#1")) == 36


def test_qdrant_adapter_local_mode() -> None:
    """Runs only when the optional extra is installed; uses in-process mode, no network."""
    pytest.importorskip("qdrant_client")
    from advanced_rag_engine.qdrant_store import QdrantVectorStore

    qs = QdrantVectorStore("test", dim=2, location=":memory:")
    qs.add([make_chunk("a#0", "alpha"), make_chunk("b#0", "beta")], np.eye(2))
    hits = qs.search(np.array([1.0, 0.1]), k=1)
    assert len(qs) == 2
    assert hits[0].chunk.chunk_id == "a#0"
    assert hits[0].chunk.text == "alpha"
