from __future__ import annotations

from itertools import pairwise

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from kb.chunking import (
    _merge_tiny_tail,
    _tail,
    chunk_blocks,
    chunk_text,
    normalize_text,
    split_paragraphs,
    validate_chunking,
)

_WORDS = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=12)
_PROSE = st.lists(_WORDS, min_size=1, max_size=40).map(" ".join)


@given(text=_PROSE, chunk_size=st.integers(50, 300), overlap=st.integers(0, 40))
@settings(max_examples=60, deadline=None)
def test_property_every_chunk_fits_the_budget(text, chunk_size, overlap):
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)

    assert all(len(chunk) <= chunk_size for chunk in chunks)


@given(text=_PROSE, chunk_size=st.integers(50, 300), overlap=st.integers(0, 40))
@settings(max_examples=60, deadline=None)
def test_property_chunks_cover_the_input_once_overlap_is_removed(text, chunk_size, overlap):
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)

    reconstructed = [chunks[0]]
    for previous, current in pairwise(chunks):
        prefix = _tail(previous, overlap)
        if prefix and current.startswith(prefix):
            current = current[len(prefix) :]
        reconstructed.append(current)

    assert " ".join(" ".join(reconstructed).split()) == " ".join(text.split())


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
        assert all(word == "antidisestablishmentarianism" for word in chunk.split())


def test_tiny_tail_is_not_merged_past_the_budget():
    chunks = chunk_blocks(["A" * 740, "B" * 740, "C" * 100], chunk_size=1500, overlap=200)

    assert len(chunks) == 2
    assert all(len(chunk) <= 1500 for chunk in chunks)
    assert chunks[-1].endswith("C" * 100)


def test_tiny_tail_is_left_alone_when_merging_would_exceed_the_budget():
    # 3,099 characters with a 1,500/200 budget leaves a 99-character tail.
    # Merging it would produce a 1,600-character chunk, so it stays separate.
    text = " ".join(["word"] * 620)
    chunks = chunk_text(text, chunk_size=1500, overlap=200)

    assert len(chunks) == 3
    assert all(len(chunk) <= 1500 for chunk in chunks)
    assert len(chunks[-1]) < 1500 * 0.25


def test_merge_helper_merges_only_when_the_result_fits():
    chunks = ["A" * 500, "B" * 100]
    _merge_tiny_tail(chunks, 1500, 200, 0.25)

    assert chunks == ["A" * 500 + "\n\n" + "B" * 100]


def test_merge_helper_refuses_an_oversized_result():
    chunks = ["A" * 1400, "B" * 200]
    _merge_tiny_tail(chunks, 1500, 0, 0.25)

    assert chunks == ["A" * 1400, "B" * 200]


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
