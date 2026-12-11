from __future__ import annotations

import itertools

import pytest

from advanced_rag_engine import Chunk, Chunker, Document, load_documents, split_sections
from advanced_rag_engine.text import tokenize

MARKDOWN = """# Guide

Intro paragraph.

## Setup

Install things.

```bash
# not a heading
pip install foo
```

### Linux

Use apt.

## Usage

Run it.
"""


def test_tokenize_lowercases_and_drops_stopwords() -> None:
    assert tokenize("The Quick, brown FOX!") == ["quick", "brown", "fox"]
    assert tokenize("The fox", remove_stopwords=False) == ["the", "fox"]


def test_split_sections_tracks_heading_path_and_ignores_code_fences() -> None:
    sections = split_sections(MARKDOWN)
    assert [s.heading_path for s in sections] == [
        ("Guide",),
        ("Guide", "Setup"),
        ("Guide", "Setup", "Linux"),
        ("Guide", "Usage"),
    ]
    assert "# not a heading" in sections[1].text


def test_split_sections_plain_text_is_one_section() -> None:
    assert split_sections("# not a heading\n\nbody", markdown=False)[0].heading_path == ()
    assert split_sections("   ", markdown=False) == []


def test_chunker_respects_max_words_and_overlap() -> None:
    words = [f"w{i}" for i in range(50)]
    doc = Document("d", "# T\n\n" + " ".join(words), {"format": "markdown"})
    chunks = Chunker(max_words=20, overlap_words=5).chunk(doc)

    assert len(chunks) == 4
    assert all(len(c.text.split()) <= 20 for c in chunks)
    # consecutive chunks share exactly the overlap window
    for previous, current in itertools.pairwise(chunks):
        assert current.text.split()[:5] == previous.text.split()[-5:]
    # every word is covered, in order
    covered = chunks[0].text.split() + [w for c in chunks[1:] for w in c.text.split()[5:]]
    assert covered == words


def test_chunker_packs_paragraphs_and_keeps_metadata() -> None:
    doc = Document("guide", MARKDOWN, {"format": "markdown", "title": "Guide", "source": "x.md"})
    chunks = Chunker(max_words=50, overlap_words=0).chunk(doc)

    assert [c.chunk_id for c in chunks] == [f"guide#{i}" for i in range(4)]
    assert chunks[2].heading_path == ("Guide", "Setup", "Linux")
    assert chunks[2].indexed_text.startswith("Guide > Setup > Linux\n")
    assert chunks[2].section_id == "guide#linux"
    assert chunks[2].metadata["title"] == "Guide"
    assert chunks[2].metadata["section_index"] == 2
    assert "format" not in chunks[2].metadata


def test_chunker_never_emits_overlap_only_chunks() -> None:
    doc = Document("d", "a b c d e f\n\ng h", {"format": "text"})
    chunks = Chunker(max_words=6, overlap_words=3).chunk(doc)
    assert [c.text for c in chunks] == ["a b c d e f", "d e f\n\ng h"]


@pytest.mark.parametrize(("max_words", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_chunker_validates_parameters(max_words: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        Chunker(max_words=max_words, overlap_words=overlap)


def test_load_documents_reads_md_and_txt(tmp_path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.md").write_text("# Alpha Doc\n\nbody", encoding="utf-8")
    (tmp_path / "sub" / "b_notes.txt").write_text("plain body", encoding="utf-8")
    (tmp_path / "ignored.pdf").write_bytes(b"%PDF")

    docs = load_documents(tmp_path)

    assert [d.doc_id for d in docs] == ["a", "sub/b_notes"]
    assert docs[0].metadata["title"] == "Alpha Doc"
    assert docs[0].metadata["format"] == "markdown"
    assert docs[1].metadata["title"] == "B notes"
    assert docs[1].metadata["format"] == "text"


def test_load_documents_errors(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "missing")
    bad = tmp_path / "x.pdf"
    bad.write_bytes(b"")
    with pytest.raises(ValueError):
        load_documents(bad)


def test_chunk_round_trips_through_dict() -> None:
    chunk = Chunk("d#0", "d", "text", ("A", "B"), {"k": 1})
    assert Chunk.from_dict(chunk.to_dict()) == chunk
