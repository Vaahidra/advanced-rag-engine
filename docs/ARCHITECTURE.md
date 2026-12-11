# Architecture

`advanced-rag-engine` is the retrieval half of a RAG system. It turns a folder of
documents into ranked, attributable chunks and measures how good that ranking is.
Generation (calling an LLM with the retrieved context) is deliberately out of scope
for Phase 1.

## Data flow

```mermaid
flowchart TB
    D[Document] -->|Chunker| C[Chunk]
    C -->|indexed_text| BM[BM25Index]
    C -->|Embedder.embed| VS[VectorStore]
    Q[query] --> BMR[BM25Retriever]
    Q --> DR[DenseRetriever]
    BMR --> H[HybridRetriever: RRF]
    DR --> H
    H --> RR[RerankingRetriever]
    RR --> SC[ScoredChunk list]
```

| Layer | Module | Responsibility |
|---|---|---|
| Models | `models.py` | Immutable `Document`, `Chunk`, `ScoredChunk` |
| Ingestion | `ingestion.py` | Load `.md`/`.txt`, split sections, pack chunks |
| Lexical | `bm25.py`, `text.py` | Tokenisation and the BM25 index |
| Dense | `embedders.py`, `vector_store.py`, `qdrant_store.py` | Vectors and nearest-neighbour search |
| Fusion | `fusion.py`, `rerank.py` | RRF and second-stage reranking |
| Composition | `retrievers.py`, `engine.py` | Retriever implementations and the `RAGEngine` facade |
| Measurement | `evaluation.py`, `cli.py` | Metrics, reports, command line |

## Extension points

Every swappable component is a `typing.Protocol`, so third-party implementations need
no inheritance:

- `Embedder`: `dim` and `embed(texts) -> np.ndarray[(n, dim)]`, rows L2-normalised.
- `VectorStore`: `add(chunks, vectors)`, `search(vector, k)`, `__len__`.
- `Retriever`: `retrieve(query, k) -> list[ScoredChunk]`.
- `Reranker`: `rerank(query, candidates, top_k)`.

Retrievers compose: `HybridRetriever` takes any list of retrievers and
`RerankingRetriever` wraps any retriever, so "BM25 + two embedders + cross-encoder" is
configuration, not new code.

## Design decisions

**Chunk at section boundaries first, size second.** Markdown is split at headings,
then paragraphs are packed up to `max_words`. A chunk never straddles two sections, so
its heading path is always accurate. Overlap is carried only within a section, and a
chunk made only of overlap is never emitted.

**Index the heading path with the text.** `Chunk.indexed_text` is
`"Guide > Rollback\n<body>"`. A short paragraph such as "Redeploy the previous tag"
becomes findable by "rollback". This is the cheap version of contextual chunking; the
LLM-generated version is on the roadmap.

**Rank fusion, not score fusion.** BM25 scores are unbounded and corpus-dependent;
cosine similarities live in [-1, 1]. Reciprocal Rank Fusion (`sum w / (k + rank)`,
k = 60 by default) ignores raw scores entirely, so no fragile normalisation is needed.
Ties are broken by first appearance to keep results deterministic.

**Lucene's IDF.** `ln(1 + (N - df + 0.5) / (df + 0.5))` never goes negative, unlike
the original Robertson-Sparck Jones form, so very common terms cannot penalise a
document.

**Labels at section level.** Evaluation maps each retrieved chunk to a key
(`doc_id`, `section_id` or `chunk_id`) and de-duplicates in rank order. Section ids
(`deployment#rollback`) are stable when chunk size or overlap changes, so the labelled
set does not need to be rebuilt when tuning the chunker. nDCG supports graded labels.

**Deterministic by default.** The hashing embedder uses BLAKE2b rather than Python's
salted `hash()`, and every sort has an explicit tie-breaker. The bundled benchmark is a
regression test: a change that degrades hybrid recall fails CI.

**Optional dependencies stay optional.** `sentence-transformers` and `qdrant-client`
are imported inside the adapters' constructors with an actionable error message. The
core installs with NumPy only.

**Qdrant adapter is stateless.** The whole chunk is stored in the point payload and
point ids are UUIDv5 of the `chunk_id`, so re-indexing is an idempotent upsert and a
search against a remote collection needs no local cache. Credentials come from
arguments or `QDRANT_API_KEY`, never from code.

## Testing strategy

- Unit tests pin the maths: BM25 against a hand-computed score, RRF against its
  definition, nDCG against closed-form values.
- Behavioural tests cover chunk boundaries, overlap and heading paths.
- An end-to-end test indexes the bundled corpus and asserts minimum quality.
- The Qdrant test runs in Qdrant's in-process mode and is skipped when the extra is
  not installed; CI runs it in a dedicated job. Nothing in the suite touches the network.

## Known limitations

- Brute-force in-memory search is O(n * dim) per query; use Qdrant beyond a few
  hundred thousand chunks.
- The tokenizer is ASCII-oriented, with no stemming; non-English corpora need a
  custom tokenizer (the BM25 index accepts one).
- The bundled benchmark is tiny (18 queries) and only meant as a smoke test and
  regression guard, not as evidence of general retrieval quality.
