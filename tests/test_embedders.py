from __future__ import annotations

import numpy as np
import pytest

from advanced_rag_engine import Embedder, HashingEmbedder, SentenceTransformerEmbedder


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    a = HashingEmbedder(dim=64).embed(["roll back the deployment", ""])
    b = HashingEmbedder(dim=64).embed(["roll back the deployment", ""])

    assert a.shape == (2, 64)
    assert a.dtype == np.float32
    np.testing.assert_array_equal(a, b)
    assert np.linalg.norm(a[0]) == pytest.approx(1.0, abs=1e-6)
    assert not a[1].any()  # empty text -> zero vector


def test_hashing_embedder_captures_lexical_and_subword_similarity() -> None:
    emb = HashingEmbedder(dim=1024)
    query, related, morph, unrelated = emb.embed(
        ["deploy rollback", "rollback of a deploy", "deployments rollbacks", "vacation days policy"]
    )
    assert query @ related > query @ morph > query @ unrelated


def test_hashing_embedder_satisfies_protocol_and_validates() -> None:
    assert isinstance(HashingEmbedder(), Embedder)
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)


class _FakeSentenceTransformer:
    def get_sentence_embedding_dimension(self) -> int:
        return 3

    def encode(self, texts, **kwargs):
        assert kwargs["normalize_embeddings"] is True
        return np.array([[float(len(t)), 0.0, 0.0] for t in texts])


def test_sentence_transformer_adapter_with_injected_model() -> None:
    emb = SentenceTransformerEmbedder(model=_FakeSentenceTransformer())
    assert emb.dim == 3
    out = emb.embed(["ab", "abc"])
    np.testing.assert_allclose(out, [[1, 0, 0], [1, 0, 0]])
    assert emb.embed([]).shape == (0, 3)
