"""Qdrant adapter for the :class:`~advanced_rag_engine.vector_store.VectorStore` protocol.

Requires the optional extra: ``pip install 'advanced-rag-engine[qdrant]'``.
The full chunk is stored in the point payload, so search works against a remote
collection without any local state. Point ids are UUIDv5 values derived from
``chunk_id``, which makes re-indexing idempotent (upsert replaces).
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Sequence
from typing import Any

import numpy as np

from .models import Chunk, ScoredChunk
from .vector_store import _check_batch

_NAMESPACE = uuid.UUID("6f1c2d1e-6b7a-4c38-9a0e-5b1f0d9c2a41")


def point_id(chunk_id: str) -> str:
    """Deterministic Qdrant point id for a chunk id."""
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


class QdrantVectorStore:
    """Cosine vector store backed by a Qdrant collection.

    Connection precedence: an explicit ``client``, then ``url`` (with
    ``api_key`` or the ``QDRANT_API_KEY`` environment variable), then
    ``location`` (defaults to Qdrant's local in-process ``":memory:"`` mode).
    """

    def __init__(
        self,
        collection_name: str,
        dim: int,
        *,
        client: Any | None = None,
        url: str | None = None,
        api_key: str | None = None,
        location: str | None = None,
        recreate: bool = False,
        batch_size: int = 256,
    ) -> None:
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "QdrantVectorStore requires the 'qdrant' extra: "
                "pip install 'advanced-rag-engine[qdrant]'"
            ) from exc

        self._models = models
        if client is None:
            if url is not None:
                client = QdrantClient(url=url, api_key=api_key or os.environ.get("QDRANT_API_KEY"))
            else:
                client = QdrantClient(location=location or ":memory:")
        self._client = client
        self.collection_name = collection_name
        self.dim = dim
        self.batch_size = batch_size

        if recreate and client.collection_exists(collection_name):
            client.delete_collection(collection_name)
        if not client.collection_exists(collection_name):
            client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )

    def __len__(self) -> int:
        return int(self._client.count(collection_name=self.collection_name, exact=True).count)

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        vectors = _check_batch(chunks, vectors, self.dim)
        points = [
            self._models.PointStruct(
                id=point_id(chunk.chunk_id), vector=vector.tolist(), payload=chunk.to_dict()
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(points), self.batch_size):
            self._client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + self.batch_size],
                wait=True,
            )

    def search(self, vector: np.ndarray, k: int = 10) -> list[ScoredChunk]:
        if k <= 0:
            return []
        response = self._client.query_points(
            collection_name=self.collection_name,
            query=np.asarray(vector, dtype=np.float32).reshape(-1).tolist(),
            limit=k,
            with_payload=True,
        )
        return [
            ScoredChunk(Chunk.from_dict(point.payload), float(point.score))
            for point in response.points
        ]
