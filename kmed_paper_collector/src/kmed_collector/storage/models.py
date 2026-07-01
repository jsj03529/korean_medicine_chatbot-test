from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field


class PaperMetadata(BaseModel):
    doi: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    title: str
    abstract: str | None = None
    journal_title: str | None = None
    issn: str | None = None
    eissn: str | None = None
    publication_year: int | None = None
    article_type: str | None = None
    authors: list[str] = Field(default_factory=list)
    source: str
    topics: list[str] = Field(default_factory=list)


class OaLocation(BaseModel):
    is_open_access: bool
    oa_status: str | None = None
    license: str | None = None
    landing_url: str | None = None
    pdf_url: str | None = None
    xml_url: str | None = None
    source: str


class PaperForOaResolution(BaseModel):
    id: int
    doi: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    title: str


class PaperForScieCheck(BaseModel):
    id: int
    journal_title: str | None = None
    issn: str | None = None
    eissn: str | None = None


class JournalIndexResult(BaseModel):
    is_scie: bool
    scie_check_status: str
    matched_journal_title: str | None = None
    matched_issn: str | None = None
    matched_eissn: str | None = None
    matched_index: str | None = None


class FullTextRecord(BaseModel):
    paper_id: int
    source_type: str
    raw_text: str
    section_json: dict[str, Any] | None = None
    references_json: dict[str, Any] | None = None


class ApiLog(BaseModel):
    source: str
    endpoint: str
    url: str
    status_code: int | None = None
    retry_count: int = 0
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
