"""Responsible-AI guardrails: PII redaction, input checks, and disclaimers.

These are intentionally simple and transparent (regex-based) so they are auditable
— a deliberate design choice for a regulated-industry portfolio. For production,
layer in a dedicated PII service (e.g. Presidio) and a safety classifier.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MEDICAL_DISCLAIMER = (
    "This is AI-generated research information grounded in retrieved literature, "
    "not medical advice. Verify against primary sources and consult a qualified "
    "professional for clinical decisions."
)

_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)?\d{3}[\s-]?\d{3,4}\b")
_MRN_RE = re.compile(r"\b(?:MRN|MEDICARE)[:\s#]*\d{4,}\b", re.IGNORECASE)

_MAX_QUESTION_LEN = 2000


@dataclass
class GuardrailResult:
    text: str
    flags: list[str] = field(default_factory=list)

    @property
    def triggered(self) -> bool:
        return bool(self.flags)


def redact_pii(text: str) -> GuardrailResult:
    flags: list[str] = []

    def _sub(pattern: re.Pattern, label: str, value: str) -> str:
        nonlocal flags
        if pattern.search(value):
            flags.append(label)
            return pattern.sub(f"[REDACTED_{label}]", value)
        return value

    redacted = text
    redacted = _sub(_MRN_RE, "ID", redacted)
    redacted = _sub(_EMAIL_RE, "EMAIL", redacted)
    redacted = _sub(_PHONE_RE, "PHONE", redacted)
    return GuardrailResult(text=redacted, flags=flags)


def validate_question(question: str) -> str:
    q = question.strip()
    if not q:
        raise ValueError("Question must not be empty.")
    if len(q) > _MAX_QUESTION_LEN:
        raise ValueError(f"Question exceeds {_MAX_QUESTION_LEN} characters.")
    return q
