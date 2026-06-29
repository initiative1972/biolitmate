"""Offline evaluation harness for BioLitMate.

Runs the RAG pipeline against a labelled dataset and reports:
- retrieval_hit_rate: fraction of questions whose top-k citations include an expected PMID
- citation_grounding: fraction of answers that include >=1 citation
- keyword_recall: avg fraction of expected keywords present in the answer/contexts
- avg_latency_ms

Works fully offline (local fallback). Swap in RAGAS/Langfuse for richer metrics.

Usage:
    python -m evals.run_evals
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.rag.pipeline import RAGPipeline
from app.rag.pubmed import load_sample_corpus

EVAL_DIR = Path(__file__).resolve().parent
REPORT_DIR = EVAL_DIR / "reports"


def load_dataset(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def evaluate() -> dict:
    settings = get_settings()
    pipeline = RAGPipeline(settings)

    # Ensure the index is populated for a deterministic offline run.
    if len(pipeline.store) == 0:
        articles = load_sample_corpus(settings.data_dir / "sample_corpus.json")
        pipeline.ingest_articles(articles)

    dataset = load_dataset(EVAL_DIR / "eval_dataset.jsonl")
    rows = []
    hits, grounded, kw_scores, latencies = 0, 0, [], []

    for ex in dataset:
        start = time.perf_counter()
        result = pipeline.answer(ex["question"])
        latency_ms = (time.perf_counter() - start) * 1000
        latencies.append(latency_ms)

        cited_pmids = {c.pmid for c in result.citations}
        hit = any(p in cited_pmids for p in ex.get("expected_pmids", []))
        hits += int(hit)
        grounded += int(len(result.citations) > 0)

        haystack = (result.answer + " " + " ".join(c.snippet for c in result.citations)).lower()
        expected_kw = [k.lower() for k in ex.get("expected_keywords", [])]
        kw_recall = (
            sum(k in haystack for k in expected_kw) / len(expected_kw) if expected_kw else 0.0
        )
        kw_scores.append(kw_recall)

        rows.append(
            {
                "question": ex["question"],
                "retrieval_hit": hit,
                "n_citations": len(result.citations),
                "keyword_recall": round(kw_recall, 2),
                "latency_ms": round(latency_ms, 1),
            }
        )

    n = len(dataset)
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": "azure" if settings.azure_configured else "local-fallback",
        "n_examples": n,
        "retrieval_hit_rate": round(hits / n, 3) if n else 0.0,
        "citation_grounding": round(grounded / n, 3) if n else 0.0,
        "keyword_recall": round(sum(kw_scores) / n, 3) if n else 0.0,
        "avg_latency_ms": round(sum(latencies) / n, 1) if n else 0.0,
    }
    return {"summary": summary, "rows": rows}


def main() -> None:
    report = evaluate()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = REPORT_DIR / f"eval-{stamp}.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    s = report["summary"]
    print("\n=== BioLitMate eval summary ===")
    for key in (
        "mode",
        "n_examples",
        "retrieval_hit_rate",
        "citation_grounding",
        "keyword_recall",
        "avg_latency_ms",
    ):
        print(f"  {key:20s}: {s[key]}")
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
