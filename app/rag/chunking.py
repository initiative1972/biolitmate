"""Text chunking utilities."""

from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Split text into overlapping character windows on word boundaries.

    Overlap preserves context across chunk edges, which improves retrieval recall.
    """
    text = " ".join(text.split())  # normalise whitespace
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split(" ")
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        # +1 accounts for the joining space.
        if current_len + len(word) + 1 > chunk_size and current:
            chunks.append(" ".join(current))
            # Build overlap tail from the end of the current chunk.
            tail: list[str] = []
            tail_len = 0
            for w in reversed(current):
                if tail_len + len(w) + 1 > overlap:
                    break
                tail.insert(0, w)
                tail_len += len(w) + 1
            current = tail
            current_len = tail_len
        current.append(word)
        current_len += len(word) + 1

    if current:
        chunks.append(" ".join(current))
    return chunks
