"""Pydantic request/response schemas for the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    mode: str = Field(description="'azure' (production) or 'local-fallback'.")
    indexed_chunks: int


class IngestRequest(BaseModel):
    query: str = Field(..., description="PubMed search query, e.g. 'AlphaFold protein folding'.")
    max_results: int = Field(10, ge=1, le=50)
    use_sample_on_failure: bool = Field(
        True, description="Fall back to the bundled sample corpus if PubMed is unreachable."
    )


class IngestResponse(BaseModel):
    source: str = Field(description="'pubmed' or 'sample'.")
    articles: int
    chunks_indexed: int
    total_indexed_chunks: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=20)


class CitationModel(BaseModel):
    index: int
    pmid: str
    title: str
    url: str
    snippet: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationModel]
    disclaimer: str
    used_fallback: bool
    guardrail_flags: list[str]
