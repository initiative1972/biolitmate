"""End-to-end RAG pipeline: ingest -> retrieve -> generate (with guardrails)."""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings
from app.guardrails import (
    MEDICAL_DISCLAIMER,
    redact_pii,
    validate_question,
)
from app.observability import trace
from app.rag.chunking import chunk_text
from app.rag.embeddings import get_embedder
from app.rag.llm import get_llm
from app.rag.pubmed import Article
from app.rag.vectorstore import Document, InMemoryVectorStore, ScoredDocument


@dataclass
class Citation:
    index: int
    pmid: str
    title: str
    url: str
    snippet: str
    score: float


@dataclass
class Answer:
    answer: str
    citations: list[Citation]
    disclaimer: str
    used_fallback: bool
    guardrail_flags: list[str]


class RAGPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder = get_embedder(settings)
        self.llm = get_llm(settings)
        self.store = InMemoryVectorStore.load(settings.index_dir, dim=self.embedder.dim)

    # --- Ingestion ---------------------------------------------------------
    def ingest_articles(self, articles: list[Article]) -> int:
        docs: list[Document] = []
        texts: list[str] = []
        for article in articles:
            body = f"{article.title}. {article.abstract}".strip()
            for ci, chunk in enumerate(
                chunk_text(body, self.settings.chunk_size, self.settings.chunk_overlap)
            ):
                docs.append(
                    Document(
                        id=f"{article.pmid}:{ci}",
                        text=chunk,
                        metadata={
                            "pmid": article.pmid,
                            "title": article.title,
                            "url": article.url,
                            "journal": article.journal,
                            "year": article.year,
                        },
                    )
                )
                texts.append(chunk)

        if not docs:
            return 0

        with trace("embed_ingest", chunks=len(docs)):
            embeddings = self.embedder.embed(texts)
        self.store.add(docs, embeddings)
        self.store.save(self.settings.index_dir)
        return len(docs)

    # --- Querying ----------------------------------------------------------
    def answer(self, question: str, top_k: int | None = None) -> Answer:
        question = validate_question(question)
        flags: list[str] = []
        if self.settings.enable_pii_redaction:
            guard = redact_pii(question)
            question = guard.text
            flags = guard.flags

        k = top_k or self.settings.top_k
        with trace("retrieve", k=k) as span:
            query_vec = self.embedder.embed([question])[0]
            results: list[ScoredDocument] = self.store.search(query_vec, k=k)
            span["hits"] = len(results)

        with trace("generate", contexts=len(results)):
            answer_text = self.llm.generate(question, results)

        citations = [
            Citation(
                index=i + 1,
                pmid=str(sc.document.metadata.get("pmid", "")),
                title=str(sc.document.metadata.get("title", "")),
                url=str(sc.document.metadata.get("url", "")),
                snippet=sc.document.text[:240],
                score=round(sc.score, 4),
            )
            for i, sc in enumerate(results)
        ]

        return Answer(
            answer=answer_text,
            citations=citations,
            disclaimer=MEDICAL_DISCLAIMER,
            used_fallback=not self.settings.azure_configured,
            guardrail_flags=flags,
        )
