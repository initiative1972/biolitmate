# Evaluation harness

Run an offline, deterministic evaluation of the RAG pipeline:

```bash
python -m evals.run_evals
```

## Metrics
| Metric | Meaning |
|---|---|
| `retrieval_hit_rate` | Did top-k citations include an expected PMID? |
| `citation_grounding` | Did the answer include at least one citation? |
| `keyword_recall` | Avg fraction of expected keywords present in answer/contexts |
| `avg_latency_ms` | Mean end-to-end latency |

Reports are written to `evals/reports/` (git-ignored).

## Upgrade path
- Add **RAGAS** (faithfulness, answer relevancy, context precision/recall).
- Stream traces to **Langfuse/LangSmith** and attach scores to each run.
- Treat the dataset as a **regression suite**: re-run on every prompt/model/retrieval change and fail CI if metrics drop below a threshold.
