from __future__ import annotations

from app.rag.pipeline import RAGPipeline
from app.rag.pubmed import load_sample_corpus


def test_ingest_and_answer_offline(pipeline: RAGPipeline, settings):
    articles = load_sample_corpus(settings.data_dir / "sample_corpus.json")
    n_chunks = pipeline.ingest_articles(articles)
    assert n_chunks > 0
    assert len(pipeline.store) == n_chunks

    result = pipeline.answer("How does AlphaFold predict protein structure?", top_k=3)

    assert result.answer
    assert result.used_fallback is True  # no Azure configured in tests
    assert len(result.citations) > 0
    # The most relevant citation should be the AlphaFold abstract.
    assert any(c.pmid == "30000001" for c in result.citations)
    assert result.disclaimer


def test_pii_redaction_flagged_in_answer(pipeline: RAGPipeline, settings):
    articles = load_sample_corpus(settings.data_dir / "sample_corpus.json")
    pipeline.ingest_articles(articles)

    result = pipeline.answer("email me at test@example.com about protein design")
    assert "EMAIL" in result.guardrail_flags
