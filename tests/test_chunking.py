from __future__ import annotations

from itertools import pairwise

import pytest

from kb.chunking import (
    chunk_blocks,
    chunk_text,
    normalize_text,
    split_paragraphs,
    validate_chunking,
)


def test_rejects_overlap_equal_to_chunk_size():
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("hello world", chunk_size=100, overlap=100)


def test_rejects_overlap_larger_than_chunk_size():
    with pytest.raises(ValueError, match="overlap"):
        validate_chunking(100, 150)


def test_rejects_non_positive_chunk_size():
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_text("hello", chunk_size=0, overlap=0)


def test_rejects_negative_overlap():
    with pytest.raises(ValueError, match="overlap"):
        validate_chunking(100, -1)


def test_empty_text_produces_no_chunks():
    assert chunk_text("   \n\n  ") == []


def test_preserves_newlines_inside_code_blocks():
    code = "def connect():\n    return create_connection()\n\nconnect()"
    chunks = chunk_text(code, chunk_size=500, overlap=0)
    assert chunks == [code]


def test_collapses_horizontal_whitespace_but_keeps_paragraphs():
    text = "First   paragraph.\n\n\n\nSecond\tparagraph."
    assert normalize_text(text) == "First paragraph.\n\nSecond paragraph."
    assert split_paragraphs(text) == ["First paragraph.", "Second paragraph."]


def test_chunks_stay_within_budget():
    text = " ".join(f"Sentence number {index} is here." for index in range(200))
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert chunks
    assert all(len(chunk) <= 300 for chunk in chunks)


def test_chunks_end_at_sentence_boundaries_when_possible():
    text = " ".join(f"This is sentence {index}." for index in range(40))
    chunks = chunk_text(text, chunk_size=200, overlap=20)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.rstrip().endswith(".")


def test_does_not_split_words():
    text = " ".join(["antidisestablishmentarianism"] * 60)
    chunks = chunk_text(text, chunk_size=100, overlap=10)
    for chunk in chunks:
        assert "antidisestablishmentarianism" in chunk or chunk.strip()
        assert all(word == "antidisestablishmentarianism" for word in chunk.split())


def test_merges_tiny_trailing_chunk():
    # 3,099 characters with a 1,500/200 budget leaves a 99-character tail,
    # which must not be embedded on its own.
    text = " ".join(["word"] * 620)
    chunks = chunk_text(text, chunk_size=1500, overlap=200)
    assert len(chunks) == 2
    assert min(len(chunk) for chunk in chunks) > 1500 * 0.25


def test_overlap_is_bounded_and_present():
    paragraphs = [f"Paragraph {index}. " + "Content follows here. " * 5 for index in range(30)]
    chunks = chunk_blocks(paragraphs, chunk_size=200, overlap=60)
    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)
    # Each chunk after the first should share some text with its predecessor.
    for previous, current in pairwise(chunks):
        assert current.split("\n")[0][:20] in previous


def test_oversized_code_block_splits_on_lines():
    code = "\n".join(f"line_{index} = {index}" for index in range(100))
    chunks = chunk_text(code, chunk_size=100, overlap=0)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert all("line_" in chunk for chunk in chunks)


def test_no_infinite_loop_for_single_long_word():
    chunks = chunk_text("x" * 1000, chunk_size=100, overlap=10)
    assert len(chunks) == 10
