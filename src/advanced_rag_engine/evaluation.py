"""Offline retrieval evaluation: recall@k, MRR and nDCG@k.

Relevance labels are attached to documents (``doc_id``) or to sections
(``section_id``, e.g. ``deployment#rollback``) rather than to chunks, which keeps
the labelled set valid when the chunking parameters change. Retrieved chunks
are mapped to that key and de-duplicated in rank order before scoring.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Literal

from .retrievers import Retriever

RelevanceKey = Literal["doc_id", "section_id", "chunk_id"]


@dataclass(frozen=True, slots=True)
class LabeledQuery:
    query_id: str
    query: str
    relevance: Mapping[str, float]  # id -> graded relevance (> 0 means relevant)

    @property
    def relevant(self) -> set[str]:
        return {key for key, grade in self.relevance.items() if grade > 0}


def load_queries(path: str | Path) -> list[LabeledQuery]:
    """Load a JSON list of ``{"id", "query", "relevant"}`` objects.

    ``relevant`` is either a list of ids (binary relevance) or a mapping of
    id to grade.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    queries = []
    for position, item in enumerate(raw):
        relevant = item["relevant"]
        if isinstance(relevant, Mapping):
            relevance = {str(key): float(grade) for key, grade in relevant.items()}
        else:
            relevance = {str(key): 1.0 for key in relevant}
        if not any(grade > 0 for grade in relevance.values()):
            raise ValueError(f"query {item.get('id', position)!r} has no relevant ids")
        queries.append(LabeledQuery(str(item.get("id", position)), item["query"], relevance))
    return queries


def recall_at_k(retrieved: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Share of the relevant ids found in the top ``k`` results."""
    if not relevant:
        raise ValueError("recall is undefined without relevant ids")
    return len(set(retrieved[:k]) & set(relevant)) / len(set(relevant))


def reciprocal_rank(
    retrieved: Sequence[str], relevant: Collection[str], k: int | None = None
) -> float:
    """``1 / rank`` of the first relevant id (0 if none in the top ``k``)."""
    for rank, item in enumerate(retrieved[:k] if k is not None else retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevance: Mapping[str, float], k: int) -> float:
    """Normalised DCG with exponential gain ``2^rel - 1`` and ``log2(rank + 1)`` discount."""

    def dcg(grades: Sequence[float]) -> float:
        return sum((2.0**g - 1.0) / math.log2(i + 2) for i, g in enumerate(grades))

    ideal = dcg(sorted((g for g in relevance.values() if g > 0), reverse=True)[:k])
    if ideal == 0.0:
        return 0.0
    return dcg([relevance.get(item, 0.0) for item in retrieved[:k]]) / ideal


def dedupe(items: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(items))


@dataclass(frozen=True, slots=True)
class QueryResult:
    query_id: str
    retrieved: list[str]
    recall: float
    mrr: float
    ndcg: float


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    k: int
    results: list[QueryResult] = field(default_factory=list)

    @property
    def recall(self) -> float:
        return fmean(r.recall for r in self.results) if self.results else 0.0

    @property
    def mrr(self) -> float:
        return fmean(r.mrr for r in self.results) if self.results else 0.0

    @property
    def ndcg(self) -> float:
        return fmean(r.ndcg for r in self.results) if self.results else 0.0

    def as_dict(self) -> dict[str, float]:
        return {f"recall@{self.k}": self.recall, "mrr": self.mrr, f"ndcg@{self.k}": self.ndcg}


def evaluate(
    retriever: Retriever,
    queries: Sequence[LabeledQuery],
    *,
    k: int = 5,
    key: RelevanceKey = "doc_id",
    candidate_k: int | None = None,
) -> EvaluationReport:
    """Run every query through ``retriever`` and score the top ``k`` ids.

    With ``key="doc_id"`` or ``"section_id"`` several chunks may map to the same
    id, so the retriever is asked for ``candidate_k`` (default ``4 * k``) chunks
    to fill ``k`` distinct ids.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    depth = candidate_k if candidate_k is not None else (k if key == "chunk_id" else 4 * k)
    results = []
    for query in queries:
        hits = retriever.retrieve(query.query, depth)
        ids = dedupe([getattr(hit.chunk, key) for hit in hits])[:k]
        results.append(
            QueryResult(
                query_id=query.query_id,
                retrieved=ids,
                recall=recall_at_k(ids, query.relevant, k),
                mrr=reciprocal_rank(ids, query.relevant, k),
                ndcg=ndcg_at_k(ids, query.relevance, k),
            )
        )
    return EvaluationReport(k=k, results=results)


def format_comparison(reports: Mapping[str, EvaluationReport]) -> str:
    """Render several reports as a Markdown table."""
    if not reports:
        return ""
    k = next(iter(reports.values())).k
    lines = [
        f"| retriever | recall@{k} | MRR | nDCG@{k} |",
        "|---|---:|---:|---:|",
    ]
    for name, report in reports.items():
        lines.append(f"| {name} | {report.recall:.3f} | {report.mrr:.3f} | {report.ndcg:.3f} |")
    return "\n".join(lines)
