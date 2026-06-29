from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.config import Settings
from app.main import app, get_pipeline
from app.rag.pipeline import RAGPipeline


@pytest.fixture
def client(tmp_path, monkeypatch):
    from app.config import DATA_DIR

    settings = Settings(data_dir=DATA_DIR, index_dir=tmp_path / "index")
    pipeline = RAGPipeline(settings)

    app.dependency_overrides[get_pipeline] = lambda: pipeline

    # Force the deterministic offline path (no live PubMed dependency in CI).
    def _boom(*args, **kwargs):
        raise RuntimeError("network disabled in tests")

    monkeypatch.setattr(main, "search_pubmed", _boom)

    with TestClient(app) as c:
        yield c

    app.dependency_overrides.clear()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_ingest_falls_back_to_sample(client):
    resp = client.post("/ingest", json={"query": "alphafold", "max_results": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["source"] == "sample"
    assert body["chunks_indexed"] > 0


def test_query_returns_citations(client):
    client.post("/ingest", json={"query": "alphafold"})
    resp = client.post("/query", json={"question": "How does AlphaFold work?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"]
    assert len(body["citations"]) > 0
    assert body["used_fallback"] is True


def test_query_rejects_empty(client):
    resp = client.post("/query", json={"question": "   "})
    assert resp.status_code == 422
