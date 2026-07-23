from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = Field(default="sqlite:///data/db/chatbot.sqlite", alias="DATABASE_URL")
    request_sleep_seconds: float = Field(default=1.0, alias="REQUEST_SLEEP_SECONDS")
    max_retries: int = Field(default=3, alias="MAX_RETRIES")
    user_agent: str = Field(default="parkinson_admission_chatbot/0.1", alias="USER_AGENT")
    ncbi_email: str = Field(default="", alias="NCBI_EMAIL")
    ncbi_tool_name: str = Field(default="parkinson_admission_chatbot", alias="NCBI_TOOL_NAME")
    ncbi_api_key: str = Field(default="", alias="NCBI_API_KEY")
    oasis_username: str = Field(default="", alias="OASIS_USERNAME")
    oasis_password: str = Field(default="", alias="OASIS_PASSWORD")
    oasis_base_url: str = Field(default="https://oasis.kiom.re.kr", alias="OASIS_BASE_URL")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-5.4-mini", alias="OPENAI_MODEL")
    openai_router_model: str = Field(default="gpt-5.4-mini", alias="OPENAI_ROUTER_MODEL")
    router_mode: str = Field(default="model_fallback", alias="ROUTER_MODE")
    router_confidence_threshold: float = Field(default=0.65, alias="ROUTER_CONFIDENCE_THRESHOLD")
    openai_max_output_tokens: int = Field(default=700, alias="OPENAI_MAX_OUTPUT_TOKENS")
    openai_temperature: float = Field(default=0.2, alias="OPENAI_TEMPERATURE")

    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)


def load_settings(project_root: Path) -> Settings:
    load_dotenv(project_root / ".env")
    return Settings()
