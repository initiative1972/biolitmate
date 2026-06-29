"""FastAPI application for BioLitMate."""

from __future__ import annotations

from functools import lru_cache

import httpx
from fastapi import Depends, FastAPI, HTTPException

from app import __version__
from app.config import Settings, get_settings
from app.models import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from app.observability import logger
from app.rag.pipeline import RAGPipeline
from app.rag.pubmed import fetch_articles, load_sample_corpus, search_pubmed

app = FastAPI(
    title="BioLitMate",
    description="A Responsible-AI biomedical research RAG copilot over PubMed.",
    version=__version__,
)


@lru_cache
def get_pipeline() -> RAGPipeline:
    return RAGPipeline(get_settings())


@app.get("/health", response_model=HealthResponse)
def health(
    settings: Settings = Depends(get_settings),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> HealthResponse:
    return HealthResponse(
        version=__version__,
        mode="azure" if settings.azure_configured else "local-fallback",
        indexed_chunks=len(pipeline.store),
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(
    request: IngestRequest,
    settings: Settings = Depends(get_settings),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> IngestResponse:
    source = "pubmed"
    try:
        pmids = search_pubmed(request.query, settings, max_results=request.max_results)
        articles = fetch_articles(pmids, settings)
        if not articles:
            raise RuntimeError("No articles returned from PubMed.")
    except (httpx.HTTPError, RuntimeError) as exc:
        logger.warning("PubMed ingest failed: %s", exc)
        if not request.use_sample_on_failure:
            raise HTTPException(status_code=502, detail=f"PubMed unavailable: {exc}") from exc
        sample_path = settings.data_dir / "sample_corpus.json"
        if not sample_path.exists():
            raise HTTPException(status_code=500, detail="Sample corpus missing.") from exc
        articles = load_sample_corpus(sample_path)
        source = "sample"

    chunks = pipeline.ingest_articles(articles)
    return IngestResponse(
        source=source,
        articles=len(articles),
        chunks_indexed=chunks,
        total_indexed_chunks=len(pipeline.store),
    )


@app.post("/query", response_model=QueryResponse)
def query(
    request: QueryRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> QueryResponse:
    try:
        result = pipeline.answer(request.question, top_k=request.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return QueryResponse(
        answer=result.answer,
        citations=[c.__dict__ for c in result.citations],
        disclaimer=result.disclaimer,
        used_fallback=result.used_fallback,
        guardrail_flags=result.guardrail_flags,
    )
