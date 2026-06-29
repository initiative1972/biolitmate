# Data Governance Notes — BioLitMate

> How data is sourced, classified, handled, and retained. Demonstrates data
> stewardship discipline applied to an AI system.

## Data sources & classification
| Dataset | Source | Classification | Notes |
|---|---|---|---|
| PubMed abstracts | NCBI E-utilities (public) | Public | Bibliographic + abstract text only |
| Sample corpus | Bundled (synthetic) | Public | For offline demo/tests |
| User questions | Runtime input | Potentially sensitive | PII-redacted; not persisted by default |
| Vector index | Derived | Public | Embeddings + chunk text + metadata |

## Lineage
`PubMed query → esearch (PMIDs) → efetch (XML) → parse → chunk → embed → vector store → retrieve → generate`.
Each citation carries its PMID + source URL for traceability back to the primary record.

## Handling principles
- **Minimisation:** ingest only abstracts + bibliographic metadata; no full personal data.
- **PII:** user queries pass through regex redaction (`app/guardrails.py`) before embedding/logging.
- **Retention:** index is local and disposable; delete `data/index/` to purge. No query log persistence by default.
- **Access:** single-tenant demo; for multi-user, add authn/authz + per-tenant indexes.
- **Quality:** citations expose journal + year so users can judge recency/credibility.

## Critical Data Elements (CDEs)
- `pmid` (identifier, must be valid), `title`, `abstract`, `url`. These are validated on ingest; records lacking PMID + (title or abstract) are dropped.

## Future controls (production)
- Encrypt index at rest; secrets via key vault.
- Audit log of ingests/queries with retention policy.
- Data quality monitoring on ingest (null/dup rates).
