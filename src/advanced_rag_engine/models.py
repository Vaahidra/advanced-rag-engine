"""Core data structures shared by every stage of the pipeline."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str) -> str:
    """``"Canary releases"`` -> ``"canary-releases"``."""
    return _SLUG_RE.sub("-", text.lower()).strip("-")


@dataclass(frozen=True, slots=True)
class Document:
    """A source document before chunking."""

    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable unit of text cut from a :class:`Document`.

    ``heading_path`` holds the Markdown headings the chunk lives under
    (outermost first). It is prepended to the text that gets indexed so that a
    short paragraph keeps the context of its section.
    """

    chunk_id: str
    doc_id: str
    text: str
    heading_path: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def indexed_text(self) -> str:
        """Text fed to the lexical and dense indexes (headings + body)."""
        if not self.heading_path:
            return self.text
        return " > ".join(self.heading_path) + "\n" + self.text

    @property
    def section_id(self) -> str:
        """Stable id of the section the chunk belongs to, e.g. ``deployment#rollback``.

        Independent of chunk size, so relevance labels survive re-chunking.
        """
        if not self.heading_path:
            return self.doc_id
        return f"{self.doc_id}#{slugify(self.heading_path[-1])}"

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation (used as a vector store payload)."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "heading_path": list(self.heading_path),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(
            chunk_id=str(data["chunk_id"]),
            doc_id=str(data["doc_id"]),
            text=str(data["text"]),
            heading_path=tuple(data.get("heading_path") or ()),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """A chunk returned by a retriever, with the score that ranked it."""

    chunk: Chunk
    score: float
