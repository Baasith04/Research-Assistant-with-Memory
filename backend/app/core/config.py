"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings backed by environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Research Assistant With Memory"
    app_version: str = "0.1.0"
    environment: Literal["development", "staging", "production", "test"] = "development"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])

    # Supabase (configured in Phase 2 & Phase 8)
    supabase_url: str = ""
    supabase_anon_key: str = ""
    supabase_service_role_key: str = ""
    supabase_jwt_secret: str = ""
    supabase_db_url: str = ""

    # Gemini Embeddings & LLM (Phase 4 & Phase 5)
    gemini_api_key: str = ""
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_embedding_dimensions: int = 1536
    gemini_embedding_batch_size: int = 32
    gemini_embedding_timeout_seconds: float = 30.0
    gemini_embedding_max_retries: int = 3
    gemini_model: str = "gemini-2.5-flash"
    gemini_generation_timeout_seconds: float = 30.0
    gemini_generation_max_retries: int = 2
    gemini_generation_temperature: float = 0.2
    gemini_generation_max_output_tokens: int = 1024

    # RAG Retrieval (Phase 5 & Phase 6A)
    rag_match_threshold: float = 0.45
    rag_match_count: int = 12
    rag_history_message_limit: int = 10

    # Personal Memory Extraction & Retrieval (Phase 6C & 6D)
    memory_extraction_enabled: bool = True
    memory_duplicate_threshold: float = 0.92
    memory_conflict_threshold: float = 0.72
    memory_match_threshold: float = 0.55
    memory_match_count: int = 5

    # Internal n8n / Make.com Integration
    n8n_webhook_secret: str = ""
    n8n_ingest_webhook_url: str = ""
    make_ingest_enabled: bool = False
    make_ingest_webhook_url: str = ""
    make_webhook_api_key: str = ""
    make_webhook_secret: str = ""
    make_callback_base_url: str = ""
    make_webhook_timeout_seconds: float = Field(default=10.0, ge=1.0, le=60.0)

    # URL Scraping & Content Chunking (Phase 3)
    scraper_user_agent: str = (
        "ResearchAssistantBot/1.0 (+https://github.com/research-assistant-with-memory)"
    )
    scraper_timeout_seconds: float = 15.0
    scraper_max_redirects: int = 5
    scraper_max_content_bytes: int = 5 * 1024 * 1024  # 5 MB
    scraper_max_url_length: int = 2048
    scraper_respect_robots_txt: bool = True

    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 75
    chunk_min_tokens: int = 40

    # Security & Rate Limiting (Phase 7)
    rate_limit_enabled: bool = True
    rate_limit_requests_per_minute: int = Field(default=60, ge=1, le=10000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)

    @property
    def is_supabase_configured(self) -> bool:
        """Return True when Supabase URL and at least one API key are set."""
        return bool(
            self.supabase_url.strip()
            and (self.supabase_service_role_key.strip() or self.supabase_anon_key.strip())
        )

    def production_warnings(self) -> list[str]:
        """Return configuration warnings relevant when running in production."""
        warnings: list[str] = []
        if self.environment == "production":
            if self.debug:
                warnings.append("DEBUG=true is enabled in production.")
            if "*" in self.cors_origins:
                warnings.append("Wildcard '*' in CORS_ORIGINS is unsafe with credentials.")
            if not self.is_supabase_configured:
                warnings.append("Supabase credentials are not configured.")
            if not self.gemini_api_key.strip():
                warnings.append("GEMINI_API_KEY is not configured.")
        return warnings


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
