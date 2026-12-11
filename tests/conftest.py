from __future__ import annotations

from pathlib import Path

import pytest

from advanced_rag_engine import Chunk, ScoredChunk

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def make_chunk(chunk_id: str, text: str = "", doc_id: str | None = None) -> Chunk:
    return Chunk(chunk_id=chunk_id, doc_id=doc_id or chunk_id.split("#")[0], text=text)


def ranking(*chunk_ids: str) -> list[ScoredChunk]:
    return [ScoredChunk(make_chunk(cid), 1.0 / (i + 1)) for i, cid in enumerate(chunk_ids)]


@pytest.fixture(scope="session")
def corpus_dir() -> Path:
    return EXAMPLES / "corpus"


@pytest.fixture(scope="session")
def queries_path() -> Path:
    return EXAMPLES / "queries.json"
