# advanced-rag-engine

[![CI](https://github.com/Vaahidra/advanced-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Vaahidra/advanced-rag-engine/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**A small, readable hybrid retrieval engine for Retrieval-Augmented Generation.**
It covers the retrieval half of RAG end to end: heading-aware chunking, a BM25 index
written from scratch, dense retrieval behind a pluggable `Embedder`, Reciprocal Rank
Fusion, a reranking stage and offline evaluation with recall@k, MRR and nDCG@k.

The core depends only on NumPy. Everything runs offline and is fully deterministic,
so the test suite and the demo need no network, GPU or API key. Real embedding models
and Qdrant plug in through optional extras.

## Features

- **Heading-aware ingestion**: `.md` / `.txt` loading, Markdown sections split at
  headings (code fences respected), paragraph-packed chunks with word overlap, and the
  heading path kept as metadata and prepended to the indexed text.
- **BM25 from scratch**: Okapi BM25 with Lucene's non-negative IDF, incremental
  indexing, scoring verified against hand-computed values in the tests.
- **Dense retrieval behind a protocol**: `Embedder` protocol with a deterministic
  `HashingEmbedder` (word, bigram and character n-gram features) and a lazy
  `SentenceTransformerEmbedder` adapter.
- **Vector stores**: exact in-memory cosine store, plus a `QdrantVectorStore`
  adapter with idempotent UUIDv5 point ids and the full chunk in the payload.
- **Hybrid fusion**: weighted Reciprocal Rank Fusion, rank-based so BM25 and cosine
  scores never need to be put on the same scale.
- **Reranking**: `Reranker` protocol with an identity baseline and a lexical-coverage
  reranker, ready for a cross-encoder.
- **Evaluation**: recall@k, MRR and graded nDCG@k, with labels at the document,
  section or chunk level so a labelled set survives re-chunking.
- **CLI**: `advanced-rag search` and `advanced-rag eval`.

## Pipeline

```mermaid
flowchart LR
    subgraph Indexing
        F[".md / .txt files"] --> L[load_documents]
        L --> C["Chunker<br/>heading-aware, overlap"]
        C --> B[("BM25Index")]
        C --> E1["Embedder"]
        E1 --> V[("VectorStore<br/>in-memory or Qdrant")]
    end
    subgraph Query
        Q["query"] --> BR["BM25 top-N"]
        Q --> E2["Embedder"] --> DR["dense top-N"]
        BR --> RRF["Reciprocal Rank Fusion"]
        DR --> RRF
        RRF --> R["Reranker"]
        R --> K["top-k chunks"]
    end
    B -.-> BR
    V -.-> DR
    K --> EV["evaluate: recall@k, MRR, nDCG@k"]
```

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
git clone https://github.com/Vaahidra/advanced-rag-engine.git
cd advanced-rag-engine
uv sync

# Offline demo over the bundled handbook corpus (6 Markdown docs, 18 labelled queries)
uv run python examples/demo.py

# CLI
uv run advanced-rag search examples/corpus "can I deploy on a Friday evening?" -k 3
uv run advanced-rag eval examples/corpus examples/queries.json -k 5
```

### Python API

```python
from advanced_rag_engine import LexicalOverlapReranker, RAGEngine

engine = RAGEngine.from_directory("examples/corpus", reranker=LexicalOverlapReranker())

for hit in engine.search("A credential leaked, what should I do?", k=3):
    print(hit.chunk.section_id, round(hit.score, 3))
# security#secrets-management 0.65
# ...

engine.search("rollback", mode="bm25", rerank=False)  # "bm25" | "dense" | "hybrid"
```

### Real embeddings and Qdrant

```bash
uv sync --extra embeddings --extra qdrant
```

```python
from advanced_rag_engine import RAGEngine, SentenceTransformerEmbedder
from advanced_rag_engine.qdrant_store import QdrantVectorStore

embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
store = QdrantVectorStore("handbook", dim=embedder.dim, url="http://localhost:6333")
engine = RAGEngine(embedder=embedder, vector_store=store)
```

The Qdrant API key, if any, is read from the `QDRANT_API_KEY` environment variable.
Without `url`, the adapter uses Qdrant's in-process `:memory:` mode.

To try a real server, start the pinned image from `docker-compose.yml` and run the
integration check. It indexes the bundled corpus into Qdrant and fails if dense or
hybrid recall, MRR or nDCG differ from the in-memory store:

```bash
docker compose up -d --wait
QDRANT_URL=http://localhost:6333 uv run --extra qdrant python examples/qdrant_integration.py
QDRANT_URL=http://localhost:6333 uv run --extra qdrant pytest -q tests/test_qdrant_integration.py
docker compose down
```

CI runs the same two commands in the `qdrant-integration` job against a Qdrant service container.

## Results on the bundled benchmark

`uv run advanced-rag eval examples/corpus examples/queries.json -k 5`, section-level labels:

| retriever | recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|
| bm25 | 0.963 | 0.972 | 0.926 |
| dense (hashing) | 0.926 | 0.863 | 0.835 |
| hybrid (RRF) | 0.981 | 0.903 | 0.879 |
| hybrid + rerank | 0.981 | 0.931 | 0.900 |

These numbers are honest, not tuned. The hashing embedder is a lexical model in
disguise, so it adds recall (RRF has the best recall@5) but dilutes BM25's very strong
top-1 on a small, keyword-friendly corpus. The reranker wins back part of the
precision. A real embedding model and a cross-encoder are the next steps (see the
[roadmap](ROADMAP.md)). The point of the harness is to make that trade-off measurable.

## Project layout

```
src/advanced_rag_engine/
  models.py        Document, Chunk, ScoredChunk
  ingestion.py     loading, section splitting, chunking
  bm25.py          BM25 index
  embedders.py     Embedder protocol, HashingEmbedder, SentenceTransformerEmbedder
  vector_store.py  VectorStore protocol, InMemoryVectorStore
  qdrant_store.py  QdrantVectorStore (optional extra)
  fusion.py        Reciprocal Rank Fusion
  rerank.py        Reranker protocol, identity and lexical rerankers
  retrievers.py    BM25, dense, hybrid and reranking retrievers
  evaluation.py    recall@k, MRR, nDCG@k, evaluate()
  engine.py        RAGEngine facade
  cli.py           advanced-rag command
examples/          demo.py, corpus/, queries.json
docs/              ARCHITECTURE.md
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design decisions.

## Development

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
uv run --extra qdrant pytest -q tests/test_vector_store.py   # Qdrant adapter, local mode
uv run --extra qdrant pytest -q tests/test_qdrant_integration.py   # parity; real server if QDRANT_URL is set
```

## License

[MIT](LICENSE) © Vaahidra
