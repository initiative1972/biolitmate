"""Answer generation with grounded citations.

- `AzureChatLLM`: real generation via Azure OpenAI (production).
- `ExtractiveLLM`: offline fallback that composes an answer from retrieved
  snippets and cites them. Lets the full API work without API keys.
"""

from __future__ import annotations

from typing import Protocol

from app.config import Settings
from app.rag.vectorstore import ScoredDocument

SYSTEM_PROMPT = (
    "You are BioLitMate, a careful biomedical research assistant. "
    "Answer ONLY from the provided context passages. "
    "Cite sources inline using [n] matching the passage numbers. "
    "If the context does not contain the answer, say you cannot find it in the "
    "retrieved literature. Never fabricate citations, statistics, or clinical claims. "
    "You provide research information, not medical advice."
)


def _format_context(contexts: list[ScoredDocument]) -> str:
    blocks = []
    for i, sc in enumerate(contexts, start=1):
        md = sc.document.metadata
        header = f"[{i}] {md.get('title', 'Untitled')} (PMID {md.get('pmid', 'NA')})"
        blocks.append(f"{header}\n{sc.document.text}")
    return "\n\n".join(blocks)


class LLM(Protocol):
    def generate(self, question: str, contexts: list[ScoredDocument]) -> str: ...


class ExtractiveLLM:
    """Deterministic offline fallback (no model call)."""

    def generate(self, question: str, contexts: list[ScoredDocument]) -> str:
        if not contexts:
            return "I could not find relevant passages in the retrieved literature."
        lead = (
            "Based on the retrieved literature, the most relevant findings are "
            "summarised below (offline extractive mode — configure Azure OpenAI "
            "for synthesised answers):"
        )
        bullets = []
        for i, sc in enumerate(contexts, start=1):
            snippet = sc.document.text.strip()
            snippet = snippet[:280] + ("…" if len(snippet) > 280 else "")
            bullets.append(f"- {snippet} [{i}]")
        return lead + "\n" + "\n".join(bullets)


class AzureChatLLM:
    def __init__(self, settings: Settings) -> None:
        from openai import AzureOpenAI

        self._client = AzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
        )
        self._deployment = settings.azure_openai_chat_deployment

    def generate(self, question: str, contexts: list[ScoredDocument]) -> str:
        user_prompt = (
            f"Context passages:\n{_format_context(contexts)}\n\n"
            f"Question: {question}\n\n"
            "Answer with inline [n] citations."
        )
        resp = self._client.chat.completions.create(
            model=self._deployment,
            temperature=0.1,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return resp.choices[0].message.content or ""


def get_llm(settings: Settings) -> LLM:
    if settings.azure_configured:
        return AzureChatLLM(settings)
    return ExtractiveLLM()
