from __future__ import annotations

import pytest

from app.rag.chunking import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []


def test_short_text_is_single_chunk():
    text = "AlphaFold predicts protein structure."
    assert chunk_text(text, chunk_size=900, overlap=150) == [text]


def test_long_text_is_split_with_overlap():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_text(text, chunk_size=120, overlap=30)
    assert len(chunks) > 1
    # Consecutive chunks should share overlapping tail/head words.
    first_tail = chunks[0].split()[-1]
    assert first_tail in chunks[1]


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("some text here", chunk_size=50, overlap=50)
