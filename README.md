# BioLitMate — Responsible-AI Biomedical Research Copilot

A production-shaped **Retrieval-Augmented Generation (RAG)** service that answers
biomedical research questions over **PubMed** literature with **inline citations**,
built with **governance and risk controls baked in** (PII redaction, model card,
AI risk assessment, evaluation harness).

> **Why this project:** it demonstrates the full AI-engineering loop — retrieval
> architecture, a clean FastAPI service, containerised deployment, CI, *and*
> Responsible-AI controls — in the life-sciences domain.

> **Runs with zero config.** No API keys? It uses a deterministic local embedder +
> extractive answerer so the whole system works offline (and in CI). Add Azure
> OpenAI credentials to switch to production-grade embeddings and generation
> automatically.

---

## Architecture

```mermaid
flowchart LR
    Q[User question] --> G[Guardrails: validate + PII redaction]
    G --> E[Embed query]
    E --> R[Vector store: top-k retrieval]
    subgraph Ingest
        P[PubMed E-utilities] --> C[Chunk] --> EM[Embed] --> VS[(Vector store)]
    end
    R --- VS
    R --> L[LLM: grounded answer with #91;n#93; citations]
    L --> A[Answer + citations + disclaimer]
```

| Concern | Production mode | Local fallback (default) |
|---|---|---|
| Embeddings | Azure OpenAI `text-embedding-3-small` | Deterministic hashing embedder |
| Generation | Azure OpenAI chat (GPT-4o-mini) | Extractive composer |
| Vector store | In-memory → **pgvector/Qdrant** | In-memory (disk-persisted) |

---

## Quickstart

```bash
# 1. Install (dev)
python -m venv .venv && . .venv/Scripts/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

# 2. Run the API
uvicorn app.main:app --reload --port 8000
# open http://localhost:8000/docs
```

### Try it (offline-safe)

```bash
# Ingest (falls back to the bundled sample corpus if PubMed is unreachable)
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"query": "AlphaFold protein structure prediction", "max_results": 10}'

# Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How does AlphaFold predict protein structure?"}'
```

### Enable production mode
Copy `.env.example` to `.env` and fill in your Azure OpenAI values. The app detects
them and switches automatically (`/health` shows `"mode": "azure"`).

---

## Clickable demo (Streamlit)

A self-contained UI that runs the RAG pipeline in-process — no backend to host, works
offline, and deploys to **Streamlit Community Cloud** in one click.

```bash
pip install -r requirements-ui.txt
streamlit run ui/streamlit_app.py     # opens http://localhost:8501
```

In the app: load the **sample corpus** (or ingest live PubMed) in the sidebar, then
ask a question. You'll get a grounded answer, citations (with PubMed links), retrieval
scores, latency, and any triggered guardrails.

**Deploy free:** push to GitHub → [share.streamlit.io](https://share.streamlit.io) →
point it at `ui/streamlit_app.py` with `requirements-ui.txt`. Add Azure keys as Secrets
to enable production mode. *(Tip: record a short GIF of the demo and embed it here.)*

---

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness + mode + indexed chunk count |
| `POST` | `/ingest` | Search PubMed → chunk → embed → index |
| `POST` | `/query` | Retrieve + generate a cited answer |
| `GET` | `/docs` | Interactive OpenAPI UI |

---

## Quality & governance

```bash
make test      # unit + API tests
make eval      # offline RAG evaluation (retrieval hit-rate, grounding, latency)
make lint      # ruff check
make format    # ruff format + autofix
```

- **Evaluation harness:** `evals/` — treat as a regression suite; upgrade to RAGAS/Langfuse.
- **Responsible-AI artifacts:** [`responsible_ai/MODEL_CARD.md`](responsible_ai/MODEL_CARD.md),
  [`AI_RISK_ASSESSMENT.md`](responsible_ai/AI_RISK_ASSESSMENT.md),
  [`DATA_GOVERNANCE.md`](responsible_ai/DATA_GOVERNANCE.md).
- **Guardrails:** input validation, PII redaction, grounding prompt, medical disclaimer.

---

## Deployment

```bash
docker build -t biolitmate .
docker run --rm -p 8000:8000 --env-file .env biolitmate
# or: docker compose up
```

Deploy the container to **Azure Container Apps** (your home cloud). CI is in
`.github/workflows/ci.yml` (lint → test → eval → docker build).

---

## Production upgrade path
1. **Vector store:** swap `InMemoryVectorStore` for **pgvector** (compose profile included) or Qdrant — same interface.
2. **Retrieval:** add hybrid (BM25 + dense) search and a cross-encoder **reranker**.
3. **Evals:** add **RAGAS** faithfulness/relevancy; gate CI on thresholds.
4. **Observability:** wire `app/observability.trace()` into **Langfuse/LangSmith**.
5. **Scale:** caching, rate limiting, autoscaling; secrets via Key Vault.

---

## Project structure
```
app/
  main.py            FastAPI app & routes
  config.py          Settings (auto local/azure mode)
  models.py          Pydantic schemas
  guardrails.py      PII redaction, validation, disclaimer
  observability.py   Tracing/timing seam
  rag/
    embeddings.py    Azure + hashing embedders
    vectorstore.py   In-memory store (pgvector-ready interface)
    chunking.py      Overlapping chunker
    pubmed.py        NCBI E-utilities ingestion
    llm.py           Azure chat + extractive fallback
    pipeline.py      ingest → retrieve → generate
ui/
  streamlit_app.py   Clickable demo (in-process RAG)
responsible_ai/      Model card, risk assessment, data governance
evals/               Offline evaluation harness + dataset
tests/               Unit + API tests
```

## License
MIT (see headers / add a `LICENSE` file).

---
*Built by Henry Yan — AI Engineer & Data Architect. Part of a portfolio demonstrating
production GenAI that is both **built and governed** for regulated domains.*
