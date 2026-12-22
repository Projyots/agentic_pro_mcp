"""
Central configuration — all secrets from environment variables only.
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Azure OpenAI ──────────────────────────────────────────────────────────
    azure_openai_endpoint: str
    azure_openai_api_key: str | None = None        # not needed with Managed Identity
    azure_openai_api_version: str = "2024-08-01-preview"
    azure_openai_chat_deployment: str = "gpt-4o-mini"
    azure_openai_embedding_deployment: str = "text-embedding-3-large"

    # ── Azure AI Search ───────────────────────────────────────────────────────
    azure_search_endpoint: str
    azure_search_api_key: str | None = None        # not needed with Managed Identity
    azure_search_index_name: str = "agentic-rag-index"

    # ── Azure Blob Storage ────────────────────────────────────────────────────
    azure_storage_connection_string: str | None = None  # not needed with Managed Identity
    azure_storage_container: str = "documents"

    # ── Agent behaviour ───────────────────────────────────────────────────────
    agent_max_iterations: int = 8
    agent_verbose: bool = True

    # ── RAG settings ──────────────────────────────────────────────────────────
    rag_chunk_size: int = 800
    rag_chunk_overlap: int = 100
    rag_top_k: int = 5

    # ── Redis session store ───────────────────────────────────────────────────
    redis_url: str | None = None             # e.g. redis://localhost:6379 or rediss://... for TLS
    session_ttl_seconds: int = 1800          # 30 minutes idle expiry
    session_max_history: int = 10            # max conversation turns kept per session

    # ── HITL — confidence escalation ─────────────────────────────────────────
    hitl_confidence_threshold: float = 0.75  # escalate if best RAG score < this
    hitl_approval_ttl_seconds: int = 86400   # approvals expire after 24 hours

    # ── Rate limiting ────────────────────────────────────────────────────────
    rate_limit_tokens_per_hour: int = 100_000  # per session/user, per hour

    # ── App ───────────────────────────────────────────────────────────────────
    app_env: str = "development"
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # pydantic-settings loads fields from env
