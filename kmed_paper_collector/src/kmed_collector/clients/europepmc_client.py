from __future__ import annotations

import logging
from urllib.parse import urlencode

import requests

from kmed_collector.storage.models import ApiLog, OaLocation, PaperForOaResolution
from kmed_collector.utils.rate_limit import RequestPacer
from kmed_collector.utils.retry import retry_call

logger = logging.getLogger(__name__)


class EuropePmcClient:
    def __init__(
        self,
        sleep_seconds: float = 0.34,
        max_retries: int = 3,
        timeout_seconds: float = 30.0,
        base_url: str = "https://www.ebi.ac.uk/europepmc/webservices/rest",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.pacer = RequestPacer(sleep_seconds)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "kmed_paper_collector/0.1"})
        self.api_logs: list[ApiLog] = []

    def resolve_oa(self, paper: PaperForOaResolution) -> list[OaLocation]:
        query = build_europe_pmc_identifier_query(paper)
        if not query:
            return []
        payload = self.search(query=query, page_size=1)
        results = payload.get("resultList", {}).get("result", [])
        if not results:
            return [
                OaLocation(
                    is_open_access=False,
                    oa_status="not_found",
                    source="europe_pmc",
                )
            ]
        return [parse_europe_pmc_result(results[0])]

    def search(self, query: str, page_size: int = 25) -> dict:
        params: dict[str, str | int] = {
            "query": query,
            "format": "json",
            "pageSize": page_size,
            "resultType": "core",
        }
        return self._get_json("search", params)

    def _get_json(self, endpoint: str, params: dict[str, str | int]) -> dict:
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
                    source="europe_pmc",
                    endpoint=endpoint,
                    url=full_url,
                    status_code=response.status_code,
                    retry_count=retry_count,
                )
            )
            return response.json()
        except Exception as exc:
            self.api_logs.append(
                ApiLog(
                    source="europe_pmc",
                    endpoint=endpoint,
                    url=full_url,
                    retry_count=retry_count,
                    error=str(exc),
                )
            )
            logger.exception("Europe PMC request failed: %s", endpoint)
            raise


def build_europe_pmc_identifier_query(paper: PaperForOaResolution) -> str | None:
    if paper.doi:
        escaped = paper.doi.replace('"', "")
        return f'DOI:"{escaped}"'
    if paper.pmid:
        return f"EXT_ID:{paper.pmid} AND SRC:MED"
    if paper.pmcid:
        return f"PMCID:{paper.pmcid}"
    return None


def parse_europe_pmc_result(result: dict) -> OaLocation:
    is_oa = str(result.get("isOpenAccess", "")).upper() == "Y"
    full_text_urls = _full_text_urls(result)
    landing_url = full_text_urls[0].get("url") if full_text_urls else None
    xml_url = None
    pdf_url = None
    for item in full_text_urls:
        style = str(item.get("documentStyle", "")).lower()
        availability = str(item.get("availabilityCode", "")).upper()
        url = item.get("url")
        if not url:
            continue
        if availability in {"OA", "F"}:
            is_oa = True
        if style == "xml" and xml_url is None:
            xml_url = url
        elif style == "pdf" and pdf_url is None:
            pdf_url = url
        elif landing_url is None:
            landing_url = url

    return OaLocation(
        is_open_access=is_oa,
        oa_status="open" if is_oa else "closed",
        license=result.get("license"),
        landing_url=landing_url,
        pdf_url=pdf_url,
        xml_url=xml_url,
        source="europe_pmc",
    )


def _full_text_urls(result: dict) -> list[dict]:
    value = result.get("fullTextUrlList") or {}
    urls = value.get("fullTextUrl") if isinstance(value, dict) else []
    if isinstance(urls, list):
        return [item for item in urls if isinstance(item, dict)]
    if isinstance(urls, dict):
        return [urls]
    return []
