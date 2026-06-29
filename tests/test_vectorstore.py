from __future__ import annotations

from app.rag.embeddings import HashingEmbedder
from app.rag.vectorstore import Document, InMemoryVectorStore


def test_search_returns_most_similar_first():
    embedder = HashingEmbedder(dim=256)
    docs = [
        Document(id="1", text="protein structure prediction with deep learning"),
        Document(id="2", text="financial reporting and sales analytics"),
        Document(id="3", text="drug target binding affinity prediction"),
    ]
    embeddings = embedder.embed([d.text for d in docs])
    store = InMemoryVectorStore(dim=256)
    store.add(docs, embeddings)

    query_vec = embedder.embed(["protein structure deep learning"])[0]
    results = store.search(query_vec, k=3)

    assert len(results) == 3
    assert results[0].document.id == "1"
    assert results[0].score >= results[1].score >= results[2].score


def test_persistence_roundtrip(tmp_path):
    embedder = HashingEmbedder(dim=128)
    docs = [Document(id="1", text="alphafold", metadata={"pmid": "1"})]
    store = InMemoryVectorStore(dim=128)
    store.add(docs, embedder.embed([d.text for d in docs]))
    store.save(tmp_path)

    loaded = InMemoryVectorStore.load(tmp_path, dim=128)
    assert len(loaded) == 1
    assert loaded.search(embedder.embed(["alphafold"])[0], k=1)[0].document.id == "1"
