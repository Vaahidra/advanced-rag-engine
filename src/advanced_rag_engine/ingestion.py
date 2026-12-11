"""Document loading and heading-aware chunking.

Markdown documents are split into sections at ATX headings (``#`` to ``######``,
ignoring headings inside fenced code blocks). Each section is then packed into
chunks of at most ``max_words`` words, respecting paragraph boundaries where
possible, with ``overlap_words`` words carried over between consecutive chunks
of the same section. Plain-text files are treated as a single section.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .models import Chunk, Document

SUPPORTED_SUFFIXES: frozenset[str] = frozenset({".md", ".markdown", ".txt"})
_MARKDOWN_SUFFIXES = frozenset({".md", ".markdown"})
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_PREFIXES = ("```", "~~~")


def load_documents(path: str | Path, *, encoding: str = "utf-8") -> list[Document]:
    """Load every supported file under ``path`` (a file or a directory).

    Document ids are the file path relative to ``path`` without its suffix,
    which keeps them stable across machines. Files are returned in sorted order.
    """
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"No such file or directory: {root}")
    if root.is_file():
        if root.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported file type: {root.suffix!r}")
        files, base = [root], root.parent
    else:
        files = sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
        )
        base = root

    documents = []
    for file in files:
        text = file.read_text(encoding=encoding)
        fmt = "markdown" if file.suffix.lower() in _MARKDOWN_SUFFIXES else "text"
        documents.append(
            Document(
                doc_id=file.relative_to(base).with_suffix("").as_posix(),
                text=text,
                metadata={"source": str(file), "format": fmt, "title": _title(text, file, fmt)},
            )
        )
    return documents


def _title(text: str, file: Path, fmt: str) -> str:
    if fmt == "markdown":
        for line in text.splitlines():
            match = _HEADING_RE.match(line)
            if match and len(match.group(1)) == 1:
                return match.group(2).strip()
    return file.stem.replace("-", " ").replace("_", " ").strip().capitalize()


@dataclass(frozen=True, slots=True)
class Section:
    """A run of body text under a given heading path."""

    heading_path: tuple[str, ...]
    text: str


def split_sections(text: str, *, markdown: bool = True) -> list[Section]:
    """Split ``text`` into sections keyed by their heading path."""
    if not markdown:
        body = text.strip()
        return [Section((), body)] if body else []

    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append(Section(tuple(title for _, title in stack), body))
        buffer.clear()

    for line in text.splitlines():
        if line.lstrip().startswith(_FENCE_PREFIXES):
            in_fence = not in_fence
            buffer.append(line)
            continue
        match = None if in_fence else _HEADING_RE.match(line)
        if match is None:
            buffer.append(line)
            continue
        flush()
        level = len(match.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, match.group(2).strip()))
    flush()
    return sections


@dataclass(frozen=True, slots=True)
class Chunker:
    """Heading-aware, paragraph-respecting chunker with word overlap."""

    max_words: int = 120
    overlap_words: int = 20

    def __post_init__(self) -> None:
        if self.max_words < 1:
            raise ValueError("max_words must be >= 1")
        if not 0 <= self.overlap_words < self.max_words:
            raise ValueError("overlap_words must satisfy 0 <= overlap_words < max_words")

    def chunk(self, document: Document) -> list[Chunk]:
        markdown = document.metadata.get("format", "markdown") == "markdown"
        chunks: list[Chunk] = []
        for section_index, section in enumerate(split_sections(document.text, markdown=markdown)):
            for piece in self._pack(section.text):
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.doc_id}#{len(chunks)}",
                        doc_id=document.doc_id,
                        text=piece,
                        heading_path=section.heading_path,
                        metadata={
                            **{k: v for k, v in document.metadata.items() if k != "format"},
                            "section_index": section_index,
                            "chunk_index": len(chunks),
                        },
                    )
                )
        return chunks

    def chunk_all(self, documents: Iterable[Document]) -> list[Chunk]:
        return [chunk for document in documents for chunk in self.chunk(document)]

    def _units(self, text: str) -> list[list[str]]:
        """Paragraphs as word lists.

        Paragraphs longer than ``max_words`` are cut into windows of
        ``max_words - overlap_words`` words, leaving room for the overlap that
        is carried into the next chunk.
        """
        units: list[list[str]] = []
        step = self.max_words - self.overlap_words
        for paragraph in re.split(r"\n\s*\n", text):
            words = paragraph.split()
            if len(words) <= self.max_words:
                units.append(words)
                continue
            for start in range(0, len(words), step):
                units.append(words[start : start + step])
        return [u for u in units if u]

    def _pack(self, text: str) -> list[str]:
        pieces: list[str] = []
        current: list[list[str]] = []  # paragraphs (word lists) of the chunk being built
        carried = 0  # number of leading words in ``current`` that are overlap
        size = 0

        def emit() -> list[str]:
            pieces.append("\n\n".join(" ".join(p) for p in current))
            return [w for p in current for w in p]

        for unit in self._units(text):
            if current and size + len(unit) > self.max_words and size > carried:
                words = emit()
                keep = min(self.overlap_words, self.max_words - len(unit), len(words))
                tail = words[len(words) - keep :] if keep > 0 else []
                current, carried, size = ([tail] if tail else []), len(tail), len(tail)
            current.append(unit)
            size += len(unit)
        if current and size > carried:
            emit()
        return pieces
