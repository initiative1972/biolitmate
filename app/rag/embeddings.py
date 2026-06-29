"""Pluggable embedding backends.

- `AzureEmbedder`: real embeddings via Azure OpenAI (production).
- `HashingEmbedder`: deterministic, offline bag-of-words hashing embeddings used
  for local dev, tests and CI. Not semantically powerful, but good enough to make
  retrieval demonstrably work end-to-end without any API keys.

`get_embedder()` chooses automatically based on configuration.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

from app.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Deterministic hashing embedder (offline fallback)."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in _tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            idx = int(digest, 16) % self.dim
            sign = 1.0 if int(digest[-1], 16) % 2 == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._embed_one(t) for t in texts])


class AzureEmbedder:
    """Azure OpenAI embeddings (production)."""

    def __init__(self, settings: Settings) -> None:
        from openai import AzureOpenAI

        self._client = AzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
        )
        self._deployment = settings.azure_openai_embedding_deployment
        # text-embedding-3-small is 1536-dim; allow override via settings.
        self.dim = 1536

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        resp = self._client.embeddings.create(model=self._deployment, input=texts)
        vectors = [np.array(item.embedding, dtype=np.float32) for item in resp.data]
        matrix = np.vstack(vectors)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms


def get_embedder(settings: Settings) -> Embedder:
    if settings.azure_configured:
        return AzureEmbedder(settings)
    return HashingEmbedder(dim=settings.embedding_dim)
