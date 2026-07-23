from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlencode

import requests


@dataclass(frozen=True)
class PubMedPaper:
    pmid: str | None
    doi: str | None
    pmcid: str | None
    title: str
    abstract: str | None
    journal_title: str | None
    publication_year: int | None
    article_type: str | None
    authors: list[str] = field(default_factory=list)
    source_url: str | None = None


@dataclass(frozen=True)
class MedicalEvidenceLog:
    source: str
    endpoint: str
    url: str
    status_code: int | None
    error: str | None
    retrieved_at: str


class PubMedClient:
    def __init__(
        self,
        email: str,
        tool_name: str = "parkinson_admission_chatbot",
        api_key: str | None = None,
        sleep_seconds: float = 0.34,
        max_retries: int = 3,
        timeout_seconds: float = 30.0,
        base_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils",
    ) -> None:
        if not email:
            raise ValueError("NCBI_EMAIL is required for PubMed requests.")
        self.email = email
        self.tool_name = tool_name
        self.api_key = api_key or None
        self.sleep_seconds = max(0.0, sleep_seconds)
        self.max_retries = max(1, max_retries)
        self.timeout_seconds = timeout_seconds
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": f"{self.tool_name}/0.1 (mailto:{self.email})"})
        self.logs: list[MedicalEvidenceLog] = []

    def search(self, query: str, retmax: int, mindate: str | int | None = None, maxdate: str | int | None = None) -> list[str]:
        params: dict[str, str | int] = {
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "retmax": retmax,
            "tool": self.tool_name,
            "email": self.email,
        }
        if mindate:
            params["mindate"] = mindate
            params["datetype"] = "pdat"
        if maxdate:
            params["maxdate"] = maxdate
            params["datetype"] = "pdat"
        if self.api_key:
            params["api_key"] = self.api_key

        payload = self._get_json("esearch.fcgi", params)
        return [str(pmid) for pmid in payload.get("esearchresult", {}).get("idlist", [])]

    def fetch_details(self, pmids: list[str]) -> list[PubMedPaper]:
        if not pmids:
            return []
        papers: list[PubMedPaper] = []
        for batch in chunked(pmids, 200):
            params: dict[str, str] = {
                "db": "pubmed",
                "id": ",".join(batch),
                "retmode": "xml",
                "tool": self.tool_name,
                "email": self.email,
            }
            if self.api_key:
                params["api_key"] = self.api_key
            xml_text = self._get_text("efetch.fcgi", params)
            papers.extend(parse_pubmed_xml(xml_text))
        return papers

    def _get_json(self, endpoint: str, params: dict[str, str | int]) -> dict[str, Any]:
        return self._request(endpoint, params).json()

    def _get_text(self, endpoint: str, params: dict[str, str | int]) -> str:
        return self._request(endpoint, params).text

    def _request(self, endpoint: str, params: dict[str, str | int]) -> requests.Response:
        url = f"{self.base_url}/{endpoint}?{urlencode(params)}"
        last_error: str | None = None
        status_code: int | None = None
        for attempt in range(self.max_retries):
            if self.sleep_seconds:
                time.sleep(self.sleep_seconds)
            try:
                response = self.session.get(f"{self.base_url}/{endpoint}", params=params, timeout=self.timeout_seconds)
                status_code = response.status_code
                response.raise_for_status()
                self.logs.append(make_log(endpoint, response.url, status_code, None))
                return response
            except requests.RequestException as exc:
                last_error = str(exc)
                if attempt + 1 >= self.max_retries:
                    self.logs.append(make_log(endpoint, url, status_code, last_error))
                    raise
                time.sleep(min(2**attempt, 5))
        raise RuntimeError(last_error or "PubMed request failed.")


def parse_pubmed_xml(xml_text: str) -> list[PubMedPaper]:
    root = ET.fromstring(xml_text)
    papers: list[PubMedPaper] = []
    for article in root.findall(".//PubmedArticle"):
        pmid = text_or_none(article.find(".//MedlineCitation/PMID"))
        title = collect_text(article.find(".//Article/ArticleTitle")) or "Untitled PubMed record"
        abstract_parts = [collect_text(node) for node in article.findall(".//Article/Abstract/AbstractText")]
        abstract = "\n".join(part for part in abstract_parts if part) or None
        journal_title = text_or_none(article.find(".//Article/Journal/Title"))
        publication_year = extract_publication_year(article)
        article_types = [
            collect_text(node)
            for node in article.findall(".//Article/PublicationTypeList/PublicationType")
            if collect_text(node)
        ]
        article_type = "; ".join(article_types) if article_types else None
        doi, pmcid = extract_article_ids(article)
        authors = extract_authors(article)
        papers.append(
            PubMedPaper(
                pmid=pmid,
                doi=doi,
                pmcid=pmcid,
                title=title,
                abstract=abstract,
                journal_title=journal_title,
                publication_year=publication_year,
                article_type=article_type,
                authors=authors,
                source_url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None,
            )
        )
    return papers


def extract_article_ids(article: ET.Element) -> tuple[str | None, str | None]:
    doi = None
    pmcid = None
    for node in article.findall(".//PubmedData/ArticleIdList/ArticleId"):
        id_type = (node.attrib.get("IdType") or "").lower()
        value = collect_text(node)
        if id_type == "doi":
            doi = value
        elif id_type == "pmc":
            pmcid = value
    return doi, pmcid


def extract_publication_year(article: ET.Element) -> int | None:
    for path in (
        ".//Article/ArticleDate/Year",
        ".//Article/Journal/JournalIssue/PubDate/Year",
    ):
        value = text_or_none(article.find(path))
        if value and value.isdigit():
            return int(value)
    medline_date = text_or_none(article.find(".//Article/Journal/JournalIssue/PubDate/MedlineDate"))
    if medline_date:
        for token in medline_date.replace("-", " ").split():
            if token.isdigit() and len(token) == 4:
                return int(token)
    return None


def extract_authors(article: ET.Element) -> list[str]:
    authors: list[str] = []
    for node in article.findall(".//Article/AuthorList/Author"):
        collective = text_or_none(node.find("CollectiveName"))
        if collective:
            authors.append(collective)
            continue
        last = text_or_none(node.find("LastName"))
        fore = text_or_none(node.find("ForeName"))
        name = " ".join(part for part in [fore, last] if part)
        if name:
            authors.append(name)
    return authors


def collect_text(node: ET.Element | None) -> str:
    if node is None:
        return ""
    return " ".join(part.strip() for part in node.itertext() if part and part.strip())


def text_or_none(node: ET.Element | None) -> str | None:
    value = collect_text(node)
    return value or None


def chunked(values: list[str], size: int) -> list[list[str]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def make_log(endpoint: str, url: str, status_code: int | None, error: str | None) -> MedicalEvidenceLog:
    return MedicalEvidenceLog(
        source="pubmed",
        endpoint=endpoint,
        url=url,
        status_code=status_code,
        error=error,
        retrieved_at=datetime.now(UTC).isoformat(),
    )
