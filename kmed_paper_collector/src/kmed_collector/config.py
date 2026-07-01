from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    ncbi_email: str = Field(default="", alias="NCBI_EMAIL")
    ncbi_api_key: str | None = Field(default=None, alias="NCBI_API_KEY")
    ncbi_tool_name: str = Field(default="kmed_paper_collector", alias="NCBI_TOOL_NAME")

    unpaywall_email: str | None = Field(default=None, alias="UNPAYWALL_EMAIL")
    crossref_mailto: str | None = Field(default=None, alias="CROSSREF_MAILTO")

    database_url: str = Field(default="sqlite:///data/db/papers.sqlite", alias="DATABASE_URL")
    allow_pdf_download: bool = Field(default=True, alias="ALLOW_PDF_DOWNLOAD")
    allow_only_open_access: bool = Field(default=True, alias="ALLOW_ONLY_OPEN_ACCESS")
    request_sleep_seconds: float = Field(default=0.34, alias="REQUEST_SLEEP_SECONDS")
    max_retries: int = Field(default=3, alias="MAX_RETRIES")

    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    def require_ncbi_email(self) -> None:
        if not self.ncbi_email:
            raise ValueError("NCBI_EMAIL is required for PubMed API calls. Set it in .env.")


def load_settings(project_root: Path | None = None) -> Settings:
    if project_root is None:
        project_root = Path.cwd()
    load_dotenv(project_root / ".env")
    return Settings()


def resolve_project_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return project_root / path
