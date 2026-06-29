# Model Card — BioLitMate RAG Copilot

> A concise, auditable record of what this AI system is, how it behaves, and its limits.
> Modelled on Google/Hugging Face model card conventions, adapted for a RAG system.

## 1. System overview
- **Name:** BioLitMate
- **Type:** Retrieval-Augmented Generation (RAG) question-answering over biomedical literature (PubMed abstracts).
- **Owner:** Henry Yan
- **Version:** 0.1.0
- **Status:** Portfolio / demonstration (not for clinical use).

## 2. Intended use
- **Primary:** Help researchers and students explore and summarise published biomedical literature with citations.
- **Users:** Technically literate researchers, students, and engineers.
- **Out of scope:** Diagnosis, treatment decisions, patient-specific advice, or any clinical decision-making.

## 3. Architecture & components
| Component | Production | Local fallback |
|---|---|---|
| Embeddings | Azure OpenAI `text-embedding-3-small` | Deterministic hashing embedder |
| Generation | Azure OpenAI chat (e.g. GPT-4o-mini) | Extractive composer (no model) |
| Vector store | In-memory (→ pgvector/Qdrant) | In-memory |
| Retrieval | Cosine similarity, top-k | Same |

## 4. Data
- **Source:** PubMed via NCBI E-utilities (public abstracts) + a bundled synthetic sample corpus for offline demo.
- **No personal/patient data** is ingested by design. User questions are PII-redacted before processing.

## 5. Performance & evaluation
- Evaluated with an offline harness (`evals/run_evals.py`) measuring **retrieval hit-rate**, **citation grounding**, **keyword recall**, and **latency**.
- See the generated report in `evals/reports/` after running evals.

## 6. Limitations
- Answers are only as good as retrieved abstracts; full-text and paywalled nuance are missed.
- The local fallback is **not** semantically powerful (keyword-level) — for demos only.
- LLMs can still misattribute; citations must be verified against primary sources.

## 7. Ethical considerations & guardrails
- Inline citations + grounding prompt to reduce hallucination.
- PII redaction on inputs; medical disclaimer on every response.
- Temperature kept low (0.1) for factual consistency.

## 8. Maintenance
- Re-evaluate after any prompt, model, or retrieval change (regression via eval harness).
- Review this card each release.
