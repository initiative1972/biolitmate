"""Headless smoke test for the Streamlit UI.

Uses Streamlit's AppTest to execute the script in-process and assert it renders
without raising. Skipped automatically if streamlit isn't installed (e.g. the API
CI job), so it never blocks the core pipeline.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP_PATH = Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py"


@pytest.fixture(autouse=True)
def _isolated_index(tmp_path, monkeypatch):
    # Point the app at a fresh, empty index so behaviour is deterministic.
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    from app.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_app_renders_without_error():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert any("Research Copilot" in t.value for t in at.title)


def test_empty_index_prompts_user_to_ingest():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    # With an empty index, the app should warn the user to load a corpus.
    assert at.warning, "Expected a warning prompting the user to load a corpus"
