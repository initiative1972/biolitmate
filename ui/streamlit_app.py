"""BioLitMate — Streamlit demo UI.

A self-contained, clickable demo that runs the RAG pipeline in-process so it works
offline and deploys to Streamlit Community Cloud with no backend to host.

Run locally:
    streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Ensure the project root is importable regardless of launch directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app import __version__  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.rag.pipeline import RAGPipeline  # noqa: E402
from app.rag.pubmed import (  # noqa: E402
    fetch_articles,
    load_sample_corpus,
    search_pubmed,
)

st.set_page_config(
    page_title="BioLitMate — Biomedical Research Copilot",
    page_icon="🧬",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_pipeline() -> RAGPipeline:
    return RAGPipeline(get_settings())


def reset_index() -> None:
    settings = get_settings()
    for name in ("embeddings.npy", "documents.json"):
        target = settings.index_dir / name
        if target.exists():
            target.unlink()
    get_pipeline.clear()


settings = get_settings()
pipeline = get_pipeline()
mode = "Azure OpenAI (production)" if settings.azure_configured else "Local fallback (offline)"

# ----------------------------------------------------------------------------
# Sidebar — configuration & ingestion
# ----------------------------------------------------------------------------
with st.sidebar:
    st.title("🧬 BioLitMate")
    st.caption(f"v{__version__} · Responsible-AI RAG over PubMed")

    st.metric("Mode", "Azure" if settings.azure_configured else "Local")
    st.metric("Indexed chunks", len(pipeline.store))
    if not settings.azure_configured:
        st.info(
            "Running in **offline mode** (deterministic local embedder + extractive "
            "answers). Add Azure OpenAI keys in `.env` for synthesised answers.",
            icon="ℹ️",
        )

    st.divider()
    st.subheader("1 · Build the knowledge base")

    top_k = st.slider("Passages to retrieve (top-k)", 1, 10, settings.top_k)

    tab_sample, tab_pubmed = st.tabs(["Sample corpus", "Live PubMed"])

    with tab_sample:
        st.write("Five bundled biomedical abstracts — instant, offline.")
        if st.button("Load sample corpus", use_container_width=True):
            articles = load_sample_corpus(settings.data_dir / "sample_corpus.json")
            with st.spinner("Embedding & indexing…"):
                n = pipeline.ingest_articles(articles)
            st.success(f"Indexed {n} chunks from {len(articles)} abstracts.")

    with tab_pubmed:
        query = st.text_input("PubMed query", "AlphaFold protein structure prediction")
        max_results = st.slider("Max articles", 1, 30, 10)
        if st.button("Search & ingest PubMed", use_container_width=True):
            try:
                with st.spinner("Querying PubMed…"):
                    pmids = search_pubmed(query, settings, max_results=max_results)
                    articles = fetch_articles(pmids, settings)
                if not articles:
                    st.warning("No articles found.")
                else:
                    with st.spinner("Embedding & indexing…"):
                        n = pipeline.ingest_articles(articles)
                    st.success(f"Indexed {n} chunks from {len(articles)} PubMed articles.")
            except Exception as exc:  # noqa: BLE001 - surface any network/parse error in UI
                st.error(f"PubMed unavailable ({exc}). Try the sample corpus instead.")

    st.divider()
    if st.button("Reset index", use_container_width=True):
        reset_index()
        st.rerun()

# ----------------------------------------------------------------------------
# Main — ask & answer
# ----------------------------------------------------------------------------
st.title("Biomedical Research Copilot")
st.caption(
    "Ask a research question and get an answer grounded in retrieved literature, "
    "with citations. Research information — not medical advice."
)

if len(pipeline.store) == 0:
    st.warning("👈 Start by loading the **sample corpus** (or ingesting PubMed) in the sidebar.")

with st.form("ask"):
    question = st.text_input(
        "Your question",
        placeholder="e.g. How does AlphaFold predict protein structure?",
    )
    submitted = st.form_submit_button("Ask", type="primary")

if submitted:
    if len(pipeline.store) == 0:
        st.error("The knowledge base is empty. Load the sample corpus first.")
    elif not question.strip():
        st.error("Please enter a question.")
    else:
        start = time.perf_counter()
        result = pipeline.answer(question, top_k=top_k)
        latency_ms = (time.perf_counter() - start) * 1000

        st.subheader("Answer")
        st.markdown(result.answer)

        c1, c2, c3 = st.columns(3)
        c1.metric("Latency", f"{latency_ms:.0f} ms")
        c2.metric("Citations", len(result.citations))
        c3.metric("Mode", "Fallback" if result.used_fallback else "Azure")

        if result.guardrail_flags:
            st.warning(f"Guardrails triggered: {', '.join(result.guardrail_flags)} redacted.")

        st.subheader("Citations")
        for c in result.citations:
            with st.expander(f"[{c.index}] {c.title or 'Untitled'} · score {c.score:.3f}"):
                st.write(c.snippet + "…")
                if c.pmid:
                    st.markdown(f"**PMID {c.pmid}** — [view on PubMed]({c.url})")

        st.caption("⚠️ " + result.disclaimer)
