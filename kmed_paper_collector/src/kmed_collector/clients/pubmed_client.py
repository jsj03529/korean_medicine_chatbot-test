from __future__ import annotations

import logging
from urllib.parse import urlencode

import requests

from kmed_collector.parsing.metadata_normalizer import parse_pubmed_articles
from kmed_collector.storage.models import ApiLog, PaperMetadata
from kmed_collector.utils.rate_limit import RequestPacer
from kmed_collector.utils.retry import retry_call

logger = logging.getLogger(__name__)


class PubMedClient:
    def __init__(
        self,
        email: str,
        tool_name: str = "kmed_paper_collector",
        api_key: str | None = None,
        sleep_seconds: float = 0.34,
        max_retries: int = 3,
        timeout_seconds: float = 30.0,
        base_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils",
    ) -> None:
        self.email = email
        self.tool_name = tool_name
        self.api_key = api_key
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": f"{self.tool_name}/0.1 (mailto:{self.email})",
            }
        )
        self.pacer = RequestPacer(sleep_seconds)
        self.api_logs: list[ApiLog] = []

    def search(
        self,
        query: str,
        retmax: int,
        mindate: str | int | None = None,
        maxdate: str | int | None = None,
    ) -> list[str]:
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

    def fetch_details(self, pmids: list[str], topics: list[str] | None = None) -> list[PaperMetadata]:
        if not pmids:
            return []
        records: list[PaperMetadata] = []
        for batch in _chunks(pmids, 200):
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
            records.extend(parse_pubmed_articles(xml_text, topics=topics or []))
        return records

    def _get_json(self, endpoint: str, params: dict[str, str | int]) -> dict:
        response = self._request(endpoint, params)
        return response.json()

    def _get_text(self, endpoint: str, params: dict[str, str | int]) -> str:
        response = self._request(endpoint, params)
        return response.text

    def _request(self, endpoint: str, params: dict[str, str | int]) -> requests.Response:
        url = f"{self.base_url}/{endpoint}"
        full_url = f"{url}?{urlencode(params)}"
        retry_count = 0

        def call() -> requests.Response:
            self.pacer.wait()
            response = self.session.get(url, params=params, timeout=self.timeout_seconds)
            response.raise_for_status()
            return response

        try:
            response, retry_count = retry_call(call, self.max_retries)
            self.api_logs.append(
                ApiLog(
                    source="pubmed",
                    endpoint=endpoint,
                    url=full_url,
                    status_code=response.status_code,
                    retry_count=retry_count,
                )
            )
            return response
        except Exception as exc:
            self.api_logs.append(
                ApiLog(
                    source="pubmed",
                    endpoint=endpoint,
                    url=full_url,
                    retry_count=retry_count,
                    error=str(exc),
                )
            )
            logger.exception("PubMed request failed: %s", endpoint)
            raise


def _chunks(values: list[str], size: int) -> list[list[str]]:
    return [values[index : index + size] for index in range(0, len(values), size)]
