from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseSettings):
    database_url: str = Field(default="", alias="DATABASE_URL")
    supabase_url: str = Field(default="", alias="SUPABASE_URL")
    supabase_anon_key: str = Field(default="", alias="SUPABASE_ANON_KEY")
    kb_sqlite_path: str = Field(default="data/db/chatbot.sqlite", alias="KB_SQLITE_PATH")
    frontend_origins: str = Field(default="http://localhost:3000", alias="FRONTEND_ORIGINS")
    evidence_limit: int = Field(default=5, alias="EVIDENCE_LIMIT")
    answer_dry_run: bool = Field(default=False, alias="ANSWER_DRY_RUN")
    claim_operation_retrieval_enabled: bool = Field(default=False, alias="CLAIM_OPERATION_RETRIEVAL_ENABLED")
    claim_operation_batch_id: str = Field(default="", alias="CLAIM_OPERATION_BATCH_ID")
    hybrid_retrieval_enabled: bool = Field(default=False, alias="HYBRID_RETRIEVAL_ENABLED")
    hybrid_retrieval_shadow_enabled: bool = Field(default=False, alias="HYBRID_RETRIEVAL_SHADOW_ENABLED")
    hybrid_retrieval_build_key: str = Field(default="", alias="HYBRID_RETRIEVAL_BUILD_KEY")
    hybrid_rerank_enabled: bool = Field(default=True, alias="HYBRID_RERANK_ENABLED")
    hybrid_shadow_store_question_text: bool = Field(default=False, alias="HYBRID_SHADOW_STORE_QUESTION_TEXT")
    chat_pipeline_mode: str = Field(default="legacy", alias="CHAT_PIPELINE_MODE")
    retrieval_build_key: str = Field(default="", alias="RETRIEVAL_BUILD_KEY")
    retrieval_build_status: str = Field(default="active", alias="RETRIEVAL_BUILD_STATUS")

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-5.4-mini", alias="OPENAI_MODEL")
    openai_router_model: str = Field(default="gpt-5.4-mini", alias="OPENAI_ROUTER_MODEL")
    router_mode: str = Field(default="model_fallback", alias="ROUTER_MODE")
    router_confidence_threshold: float = Field(default=0.65, alias="ROUTER_CONFIDENCE_THRESHOLD")
    openai_max_output_tokens: int = Field(default=700, alias="OPENAI_MAX_OUTPUT_TOKENS")
    openai_temperature: float = Field(default=0.2, alias="OPENAI_TEMPERATURE")
    embedding_model: str = Field(default="text-embedding-3-small", alias="EMBEDDING_MODEL")
    embedding_dimensions: int = Field(default=1536, alias="EMBEDDING_DIMENSIONS")

    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    @model_validator(mode="after")
    def validate_claim_operation_feature(self) -> "Settings":
        if self.claim_operation_retrieval_enabled and not self.claim_operation_batch_id.strip():
            raise ValueError("CLAIM_OPERATION_BATCH_ID is required when CLAIM_OPERATION_RETRIEVAL_ENABLED=true")
        if self.hybrid_retrieval_enabled and self.hybrid_retrieval_shadow_enabled:
            raise ValueError("HYBRID_RETRIEVAL_ENABLED and HYBRID_RETRIEVAL_SHADOW_ENABLED cannot both be true")
        if (self.hybrid_retrieval_enabled or self.hybrid_retrieval_shadow_enabled) and not self.hybrid_retrieval_build_key.strip():
            raise ValueError("HYBRID_RETRIEVAL_BUILD_KEY is required when hybrid retrieval is enabled")
        if self.embedding_model != "text-embedding-3-small" or self.embedding_dimensions != 1536:
            raise ValueError("Hybrid retrieval v1 requires text-embedding-3-small with 1536 dimensions")
        if self.chat_pipeline_mode not in {"legacy", "supabase_v2"}:
            raise ValueError("CHAT_PIPELINE_MODE must be legacy or supabase_v2")
        if self.retrieval_build_status not in {"shadow", "active"}:
            raise ValueError("RETRIEVAL_BUILD_STATUS must be shadow or active")
        if self.chat_pipeline_mode == "supabase_v2" and not self.retrieval_build_key.strip():
            raise ValueError("RETRIEVAL_BUILD_KEY is required when CHAT_PIPELINE_MODE=supabase_v2")
        return self

    @property
    def kb_path(self) -> Path:
        path = Path(self.kb_sqlite_path)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.frontend_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
