from __future__ import annotations

import logging
from urllib.parse import quote, urlencode

import requests

from kmed_collector.storage.models import ApiLog, OaLocation
from kmed_collector.utils.id_utils import normalize_doi
from kmed_collector.utils.rate_limit import RequestPacer
from kmed_collector.utils.retry import retry_call

logger = logging.getLogger(__name__)


class UnpaywallClient:
    def __init__(
        self,
        email: str,
        sleep_seconds: float = 0.34,
        max_retries: int = 3,
        timeout_seconds: float = 30.0,
        base_url: str = "https://api.unpaywall.org/v2",
    ) -> None:
        if not email:
            raise ValueError("UNPAYWALL_EMAIL is required for Unpaywall API calls.")
        self.email = email
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.pacer = RequestPacer(sleep_seconds)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": f"kmed_paper_collector/0.1 (mailto:{email})"})
        self.api_logs: list[ApiLog] = []

    def resolve_oa(self, doi: str | None) -> list[OaLocation]:
        normalized = normalize_doi(doi)
        if not normalized:
            return []
        payload = self.get_by_doi(normalized)
        return [parse_unpaywall_response(payload)]

    def get_by_doi(self, doi: str) -> dict:
        endpoint = quote(doi, safe="")
        params = {"email": self.email}
        return self._get_json(endpoint, params)

    def _get_json(self, endpoint: str, params: dict[str, str]) -> dict:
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
                    source="unpaywall",
                    endpoint=endpoint,
                    url=full_url,
                    status_code=response.status_code,
                    retry_count=retry_count,
                )
            )
            return response.json()
        except requests.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            if status_code == 404:
                self.api_logs.append(
                    ApiLog(
                        source="unpaywall",
                        endpoint=endpoint,
                        url=full_url,
                        status_code=404,
                        retry_count=retry_count,
                        error="not_found",
                    )
                )
                return {
                    "is_oa": False,
                    "oa_status": "not_found",
                    "best_oa_location": None,
                }
            self.api_logs.append(
                ApiLog(
                    source="unpaywall",
                    endpoint=endpoint,
                    url=full_url,
                    status_code=status_code,
                    retry_count=retry_count,
                    error=str(exc),
                )
            )
            logger.exception("Unpaywall request failed: %s", endpoint)
            raise
        except Exception as exc:
            self.api_logs.append(
                ApiLog(
                    source="unpaywall",
                    endpoint=endpoint,
                    url=full_url,
                    retry_count=retry_count,
                    error=str(exc),
                )
            )
            logger.exception("Unpaywall request failed: %s", endpoint)
            raise


def parse_unpaywall_response(payload: dict) -> OaLocation:
    location = payload.get("best_oa_location") or {}
    return OaLocation(
        is_open_access=bool(payload.get("is_oa")),
        oa_status=payload.get("oa_status"),
        license=location.get("license") or payload.get("license"),
        landing_url=location.get("url_for_landing_page"),
        pdf_url=location.get("url_for_pdf"),
        xml_url=None,
        source="unpaywall",
    )
