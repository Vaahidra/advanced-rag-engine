# Roadmap

Each item is scoped to roughly one day of work. Priority: P1 = next, P2 = soon, P3 = later.

## Phase 1: Core retrieval engine

- [x] Heading-aware Markdown/text ingestion with overlapping chunks and section metadata (P1)
- [x] BM25 lexical index with scoring checked against hand-computed values (P1)
- [x] Dense retrieval behind an `Embedder` protocol with a deterministic hashing embedder (P1)
- [x] In-memory cosine vector store and optional Qdrant adapter (P1)
- [x] Hybrid retrieval with Reciprocal Rank Fusion and a pluggable `Reranker` (P1)
- [x] Retrieval evaluation (recall@k, MRR, nDCG@k) on a labelled query set, CLI and CI (P1)

## Phase 2: Production-grade retrieval

- [x] Add a `docker-compose.yml` for Qdrant and a CI integration job that indexes the bundled corpus against a real server (P1)
- [ ] Cross-encoder reranker (`sentence-transformers` CrossEncoder) behind the `Reranker` protocol, benchmarked against the lexical reranker (P1)
- [ ] Benchmark `all-MiniLM-L6-v2` against the hashing embedder on the bundled set and publish the results table (P1)
- [ ] PDF ingestion with `pypdf`, keeping page numbers in chunk metadata (P2)
- [ ] On-disk embedding cache keyed by model name and text hash (P2)
- [ ] Save and reload the BM25 index and the in-memory vector store (P2)

## Phase 3: RAG quality and serving

- [ ] Query rewriting and HyDE through an `LLM` protocol, with an offline fake for tests (P2)
- [ ] RAGAS-style answer evaluation: faithfulness and answer relevance with an LLM judge (P2)
- [ ] FastAPI service with `/ingest`, `/search` and `/health`, OpenAPI docs and a Dockerfile (P2)
- [ ] Contextual chunking: LLM-generated chunk context prepended before indexing, measured on the benchmark (P3)
- [ ] Reproducible evaluation on a public BEIR subset (SciFact) with a results table in the README (P3)
