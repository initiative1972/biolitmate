"""In-memory vector store with disk persistence.

This keeps the scaffold runnable with no external services. The `VectorStore`
interface is intentionally small so you can swap in **pgvector** or **Qdrant**
for production (see README "Production upgrade path").
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Document:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class ScoredDocument:
    document: Document
    score: float


class InMemoryVectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._docs: list[Document] = []
        self._matrix: np.ndarray = np.zeros((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, documents: list[Document], embeddings: np.ndarray) -> None:
        if len(documents) != embeddings.shape[0]:
            raise ValueError("documents and embeddings length mismatch")
        if embeddings.shape[0] == 0:
            return
        self._docs.extend(documents)
        self._matrix = (
            embeddings.astype(np.float32)
            if self._matrix.shape[0] == 0
            else np.vstack([self._matrix, embeddings.astype(np.float32)])
        )

    def search(self, query_embedding: np.ndarray, k: int = 4) -> list[ScoredDocument]:
        if len(self._docs) == 0:
            return []
        q = query_embedding.reshape(-1).astype(np.float32)
        # Vectors are L2-normalised on write, so dot product == cosine similarity.
        scores = self._matrix @ q
        top_idx = np.argsort(scores)[::-1][:k]
        return [
            ScoredDocument(document=self._docs[i], score=float(scores[i]))
            for i in top_idx
        ]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self._matrix)
        with open(directory / "documents.json", "w", encoding="utf-8") as fh:
            json.dump([asdict(d) for d in self._docs], fh, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, directory: Path, dim: int) -> "InMemoryVectorStore":
        store = cls(dim=dim)
        emb_path = directory / "embeddings.npy"
        doc_path = directory / "documents.json"
        if emb_path.exists() and doc_path.exists():
            store._matrix = np.load(emb_path)
            with open(doc_path, encoding="utf-8") as fh:
                store._docs = [Document(**d) for d in json.load(fh)]
        return store
