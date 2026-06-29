# AI Risk Assessment — BioLitMate

> A tiered, control-based assessment in the spirit of enterprise AI governance
> (risk = impact × likelihood, with mitigations and residual risk). This is the
> artifact that demonstrates "build **and** govern" — your differentiator.

## Risk tiering
- **Inherent risk tier:** Medium. Domain is health-adjacent (reputational/safety risk if misused), but scope is research information, not clinical decisions, and no patient data is processed.

## Risk register

| # | Risk | Impact | Likelihood | Mitigations (controls) | Residual |
|---|---|---|---|---|---|
| R1 | **Hallucinated facts / fake citations** | High | Medium | Grounding system prompt; answer only from context; inline [n] citations tied to real PMIDs; low temperature; eval harness checks grounding | Low–Med |
| R2 | **Misuse as clinical advice** | High | Medium | Explicit out-of-scope statement; medical disclaimer on every response; "research info, not advice" in system prompt | Low |
| R3 | **PII / sensitive data in user queries** | High | Low | Regex PII redaction before processing; no query persistence by default; no patient data ingested | Low |
| R4 | **Stale / biased literature** | Medium | Medium | Show source, journal, year per citation; user can re-ingest fresh results; document limitation in model card | Medium |
| R5 | **Prompt injection via retrieved text** | Medium | Low | Treat retrieved content as data, not instructions; system prompt precedence; output constrained to Q&A | Medium |
| R6 | **Cost / latency runaway** | Low | Medium | top-k bounded; input length capped; latency traced; (prod) add caching + rate limits | Low |
| R7 | **Provider/API outage** | Low | Medium | Graceful fallback to offline mode; health endpoint exposes mode | Low |

## Human oversight
- Human-in-the-loop: outputs framed as research support; users verify against primary sources.
- Monitoring: structured logs/traces per request; evals re-run on change.

## Compliance touchpoints (Australia)
- **Privacy Act 1988 / APPs:** minimise & redact personal information; no patient data.
- **TGA:** system is **not** a medical device — explicitly excludes clinical/diagnostic use.
- Align with internal AI governance / model-risk frameworks before any real deployment.

## Sign-off
| Role | Name | Date | Decision |
|---|---|---|---|
| Owner | Henry Yan | | Approved for portfolio/demo use |
| Reviewer | | | |
