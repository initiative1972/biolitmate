from __future__ import annotations

import pytest

from app.config import DATA_DIR, Settings
from app.rag.pipeline import RAGPipeline


@pytest.fixture
def settings(tmp_path) -> Settings:
    # Use the real sample corpus (data dir) but an isolated, temp index dir.
    return Settings(data_dir=DATA_DIR, index_dir=tmp_path / "index")


@pytest.fixture
def pipeline(settings: Settings) -> RAGPipeline:
    return RAGPipeline(settings)
