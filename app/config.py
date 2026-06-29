"""Application configuration loaded from environment / .env.

The app is designed to run with ZERO configuration (local fallback mode) so it
works offline and in CI. Provide Azure OpenAI settings to switch to production
mode automatically.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Azure OpenAI (optional — absence triggers local fallback mode)
    azure_openai_endpoint: str | None = None
    azure_openai_api_key: str | None = None
    azure_openai_api_version: str = "2024-06-01"
    azure_openai_chat_deployment: str = "gpt-4o-mini"
    azure_openai_embedding_deployment: str = "text-embedding-3-small"

    # Retrieval
    embedding_dim: int = 512
    top_k: int = 4
    chunk_size: int = 900
    chunk_overlap: int = 150

    # PubMed
    ncbi_email: str | None = None
    ncbi_api_key: str | None = None

    # Responsible AI
    enable_pii_redaction: bool = True

    # Observability (optional)
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str | None = None

    # Paths
    data_dir: Path = DATA_DIR
    index_dir: Path = DATA_DIR / "index"

    @property
    def azure_configured(self) -> bool:
        return bool(self.azure_openai_endpoint and self.azure_openai_api_key)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    return settings
