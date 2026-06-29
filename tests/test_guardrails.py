from __future__ import annotations

import pytest

from app.guardrails import redact_pii, validate_question


def test_redacts_email():
    result = redact_pii("Contact me at jane.doe@example.com please")
    assert "jane.doe@example.com" not in result.text
    assert "EMAIL" in result.flags
    assert result.triggered


def test_no_pii_is_untouched():
    result = redact_pii("How does AlphaFold predict structure?")
    assert not result.triggered
    assert result.text == "How does AlphaFold predict structure?"


def test_validate_rejects_empty():
    with pytest.raises(ValueError):
        validate_question("   ")


def test_validate_rejects_too_long():
    with pytest.raises(ValueError):
        validate_question("a" * 5000)
