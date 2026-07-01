from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

import requests
import yaml
from bs4 import BeautifulSoup

from admission_chatbot.concept_dictionary import MedicalConcept, match_concepts


class OasisProbeError(RuntimeError):
    pass


class OasisCredentialError(OasisProbeError):
    pass


class OasisBlockedError(OasisProbeError):
    pass


@dataclass(frozen=True)
class OasisProbeConfig:
    base_url: str = "https://oasis.kiom.re.kr"
    login_required: bool = False
    login_path: str = "/svcmem/siteLogin.do?srch_menu_nix=05I2d7YX"
    search_path: str = "/oasis/search/search_total.jsp"
    query_param: str = "query"
    search_params: dict[str, str] = field(default_factory=lambda: {"srch_menu_nix": "JI3a9m1H", "collection": "article"})
    search_form_data: dict[str, str] = field(default_factory=lambda: {"totalSearchGubun": "1"})
    detail_link_patterns: list[str] = field(default_factory=lambda: ["detail", "view", "article", "paper"])
    username_field_candidates: list[str] = field(default_factory=lambda: ["username", "userId", "loginId", "id", "mberId"])
    password_field_candidates: list[str] = field(default_factory=lambda: ["password", "userPw", "passwd", "pw"])
    searches: list[str] = field(default_factory=lambda: ["파킨슨", "침", "한약", "약침", "전침"])
    per_query_limit: int = 5
    total_limit: int = 20
    sleep_seconds: float = 1.0
    output_path: str = "data/oasis_probe/oasis_metadata_probe.jsonl"


@dataclass(frozen=True)
class OasisSearchResult:
    oasis_id: str
    title: str
    detail_url: str


@dataclass(frozen=True)
class OasisMetadataRecord:
    source: str
    oasis_id: str | None
    title: str | None
    authors: list[str]
    journal: str | None
    publication_year: int | None
    abstract: str | None
    keywords: list[str]
    doi: str | None
    detail_url: str
    pdf_url_present: bool
    language: str | None
    retrieved_at: str
    raw_metadata: dict[str, str]
    parse_warnings: list[str]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_oasis_probe_config(path: Path) -> OasisProbeConfig:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    defaults = OasisProbeConfig()
    return OasisProbeConfig(
        base_url=str(payload.get("base_url", defaults.base_url)),
        login_required=bool(payload.get("login_required", defaults.login_required)),
        login_path=str(payload.get("login_path", defaults.login_path)),
        search_path=str(payload.get("search_path", defaults.search_path)),
        query_param=str(payload.get("query_param", defaults.query_param)),
        search_params={str(key): str(value) for key, value in (payload.get("search_params") or defaults.search_params).items()},
        search_form_data={
            str(key): str(value) for key, value in (payload.get("search_form_data") or defaults.search_form_data).items()
        },
        detail_link_patterns=[str(value) for value in payload.get("detail_link_patterns", []) or defaults.detail_link_patterns],
        username_field_candidates=[
            str(value) for value in payload.get("username_field_candidates", []) or defaults.username_field_candidates
        ],
        password_field_candidates=[
            str(value) for value in payload.get("password_field_candidates", []) or defaults.password_field_candidates
        ],
        searches=[str(value) for value in payload.get("searches", []) or defaults.searches],
        per_query_limit=int(payload.get("per_query_limit", defaults.per_query_limit)),
        total_limit=int(payload.get("total_limit", defaults.total_limit)),
        sleep_seconds=float(payload.get("sleep_seconds", defaults.sleep_seconds)),
        output_path=str(payload.get("output_path", defaults.output_path)),
    )


class OasisProbeClient:
    def __init__(
        self,
        *,
        config: OasisProbeConfig,
        username: str,
        password: str,
        user_agent: str,
        timeout_seconds: int = 20,
    ) -> None:
        self.config = config
        self.username = username
        self.password = password
        self.timeout_seconds = timeout_seconds
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent})

    def login(self) -> dict[str, Any]:
        if not self.username or not self.password:
            raise OasisCredentialError("OASIS_USERNAME and OASIS_PASSWORD are required for live OASIS probe.")
        login_url = urljoin(self.config.base_url, self.config.login_path)
        response = self.session.get(login_url, timeout=self.timeout_seconds)
        response.raise_for_status()
        detect_blockers(response.text, login_url)
        payload, action_url = build_login_payload(
            response.text,
            login_url,
            username=self.username,
            password=self.password,
            username_field_candidates=self.config.username_field_candidates,
            password_field_candidates=self.config.password_field_candidates,
        )
        post_response = self.session.post(action_url, data=payload, timeout=self.timeout_seconds)
        post_response.raise_for_status()
        detect_blockers(post_response.text, action_url)
        return {
            "login_url": login_url,
            "action_url": action_url,
            "status_code": post_response.status_code,
            "final_url": post_response.url,
            "payload_fields": sorted(payload),
        }

    def search(self, query: str, limit: int) -> list[OasisSearchResult]:
        search_url = urljoin(self.config.base_url, self.config.search_path)
        params = {**self.config.search_params, self.config.query_param: query}
        response = self.session.post(
            search_url,
            params=params,
            data=self.config.search_form_data,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        detect_blockers(response.text, response.url)
        results = parse_search_results(
            response.text,
            base_url=response.url,
            detail_link_patterns=self.config.detail_link_patterns,
        )
        if not results:
            raise OasisProbeError(
                f"No parseable OASIS search results for query={query!r}. "
                "The site may be JS-only or the search_path/query_param in configs/oasis_probe.yaml may need adjustment."
            )
        return results[:limit]

    def fetch_metadata(self, result: OasisSearchResult) -> OasisMetadataRecord:
        response = self.session.get(result.detail_url, timeout=self.timeout_seconds)
        response.raise_for_status()
        detect_blockers(response.text, result.detail_url)
        return parse_detail_metadata(response.text, detail_url=result.detail_url, fallback_id=result.oasis_id, fallback_title=result.title)


def build_login_payload(
    html: str,
    page_url: str,
    *,
    username: str,
    password: str,
    username_field_candidates: list[str],
    password_field_candidates: list[str],
) -> tuple[dict[str, str], str]:
    soup = BeautifulSoup(html, "html.parser")
    form = find_login_form(soup)
    if form is None:
        raise OasisProbeError("Could not find a login form in OASIS login page.")
    payload = extract_form_fields(form)
    username_field = find_input_name(form, username_field_candidates, input_type=None)
    password_field = find_input_name(form, password_field_candidates, input_type="password")
    if not username_field or not password_field:
        raise OasisProbeError("Could not identify username/password input names in OASIS login form.")
    payload[username_field] = username
    payload[password_field] = password
    action = str(form.get("action") or page_url)
    return payload, urljoin(page_url, action)


def find_login_form(soup: BeautifulSoup):
    forms = soup.find_all("form")
    for form in forms:
        if form.find("input", {"type": re.compile("^password$", re.I)}):
            return form
    return forms[0] if forms else None


def extract_form_fields(form) -> dict[str, str]:
    fields: dict[str, str] = {}
    for input_tag in form.find_all("input"):
        name = input_tag.get("name")
        if not name:
            continue
        fields[str(name)] = str(input_tag.get("value") or "")
    return fields


def find_input_name(form, candidates: list[str], input_type: str | None) -> str | None:
    for candidate in candidates:
        if form.find("input", {"name": candidate}):
            return candidate
    if input_type:
        tag = form.find("input", {"type": re.compile(f"^{re.escape(input_type)}$", re.I)})
        if tag and tag.get("name"):
            return str(tag["name"])
    return None


def parse_search_results(html: str, *, base_url: str, detail_link_patterns: list[str]) -> list[OasisSearchResult]:
    soup = BeautifulSoup(html, "html.parser")
    results: list[OasisSearchResult] = []
    seen_urls: set[str] = set()
    patterns = [pattern.lower() for pattern in detail_link_patterns]
    base_netloc = urlparse(base_url).netloc
    for anchor in soup.find_all("a", href=True):
        href = str(anchor.get("href") or "")
        text = clean_text(anchor.get_text(" ", strip=True))
        if not href or not text:
            continue
        detail_url = detail_url_from_href(href, base_url=base_url)
        lowered = href.lower()
        if detail_url is None and "/paper/" not in lowered and not any(pattern in lowered for pattern in patterns):
            continue
        detail_url = detail_url or urljoin(base_url, href)
        if urlparse(detail_url).netloc != base_netloc:
            continue
        if "/oasis/paper/" not in urlparse(detail_url).path:
            continue
        if detail_url in seen_urls:
            continue
        seen_urls.add(detail_url)
        results.append(
            OasisSearchResult(
                oasis_id=extract_oasis_id(detail_url) or extract_oasis_id(href) or stable_url_id(detail_url),
                title=text,
                detail_url=detail_url,
            )
        )
    return results


def detail_url_from_href(href: str, *, base_url: str) -> str | None:
    match = re.search(r"detailView\(\s*['\"]paper['\"]\s*,\s*['\"]?(\d+)['\"]?\s*\)", href)
    if not match:
        return None
    return urljoin(base_url, f"/oasis/paper/pdetailView.jsp?idx={match.group(1)}&srch_menu_nix=JI3a9m1H")


def parse_detail_metadata(
    html: str,
    *,
    detail_url: str,
    fallback_id: str | None = None,
    fallback_title: str | None = None,
) -> OasisMetadataRecord:
    soup = BeautifulSoup(html, "html.parser")
    raw_metadata = extract_label_value_metadata(soup)
    title = first_metadata_value(raw_metadata, ["제목", "논문명", "논문 제목", "title"]) or extract_page_title(soup) or fallback_title
    abstract = (
        first_metadata_value(raw_metadata, ["초록", "국문초록", "영문초록", "요약", "abstract"])
        or extract_oasis_abstract(soup)
    )
    keywords_text = (
        first_metadata_value(raw_metadata, ["키워드", "주제어", "주요어", "중심어", "keyword", "keywords"])
        or extract_oasis_keywords(soup)
    )
    authors_text = (
        first_metadata_value(raw_metadata, ["저자", "저자명", "저자정보", "author", "authors"])
        or extract_oasis_authors(soup)
    )
    journal = first_metadata_value(raw_metadata, ["학술지", "학회지", "간행물", "저널명", "journal", "source"])
    language = first_metadata_value(raw_metadata, ["언어", "language"])
    year = parse_year(first_metadata_value(raw_metadata, ["발행년도", "발행년", "발행일", "출판년도", "year", "publication year"]) or soup.get_text(" "))
    doi = first_metadata_value(raw_metadata, ["doi", "DOI"]) or extract_doi(soup.get_text(" "))
    pdf_url_present = has_pdf_link(soup)
    warnings = []
    for field_name, value in [
        ("title", title),
        ("journal", journal),
        ("publication_year", year),
        ("abstract", abstract),
    ]:
        if not value:
            warnings.append(f"missing_{field_name}")
    return OasisMetadataRecord(
        source="oasis",
        oasis_id=fallback_id or extract_oasis_id(detail_url) or stable_url_id(detail_url),
        title=clean_text(title) if title else None,
        authors=split_people(authors_text or ""),
        journal=clean_text(journal) if journal else None,
        publication_year=year,
        abstract=clean_text(abstract) if abstract else None,
        keywords=split_keywords(keywords_text or ""),
        doi=normalize_doi(doi),
        detail_url=detail_url,
        pdf_url_present=pdf_url_present,
        language=clean_text(language) if language else None,
        retrieved_at=datetime.now(UTC).isoformat(),
        raw_metadata=raw_metadata,
        parse_warnings=warnings,
    )


def extract_label_value_metadata(soup: BeautifulSoup) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for row in soup.find_all("tr"):
        children = [child for child in row.find_all(["th", "td"], recursive=False)]
        if children:
            label: str | None = None
            for child in children:
                if child.name == "th":
                    label = clean_label(child.get_text(" ", strip=True))
                elif child.name == "td" and label:
                    metadata[label] = clean_text(child.get_text(" ", strip=True))
                    label = None
            continue
        headers = row.find_all(["th", "dt"])
        cells = row.find_all(["td", "dd"])
        for header, cell in zip(headers, cells, strict=False):
            metadata[clean_label(header.get_text(" ", strip=True))] = clean_text(cell.get_text(" ", strip=True))
    for dl in soup.find_all("dl"):
        labels = dl.find_all("dt")
        values = dl.find_all("dd")
        for label, value in zip(labels, values, strict=False):
            metadata[clean_label(label.get_text(" ", strip=True))] = clean_text(value.get_text(" ", strip=True))
    return {key: value for key, value in metadata.items() if key and value}


def first_metadata_value(metadata: dict[str, str], labels: list[str]) -> str | None:
    normalized = {clean_label(key).lower(): value for key, value in metadata.items()}
    for label in labels:
        direct = normalized.get(clean_label(label).lower())
        if direct:
            return direct
    for key, value in normalized.items():
        if any(clean_label(label).lower() in key for label in labels):
            return value
    return None


def extract_page_title(soup: BeautifulSoup) -> str | None:
    for selector in [".view .title", ".title", ".tit", "h2", "h1", "title"]:
        tag = soup.select_one(selector)
        if tag:
            text = clean_text(tag.get_text(" ", strip=True))
            if text and text not in {"OASIS 전통의학 정보포털", "OASIS"}:
                return text
    return None


def extract_oasis_abstract(soup: BeautifulSoup) -> str | None:
    container = soup.select_one("#abstract .contents")
    if container is None:
        return None
    parts: list[str] = []
    for box in container.select(".box_gray"):
        text = clean_text(box.get_text(" ", strip=True))
        if text and text != "한글 초록 없음":
            parts.append(text)
    return " ".join(parts) if parts else None


def extract_oasis_keywords(soup: BeautifulSoup) -> str | None:
    container = soup.select_one("#keyword .contents")
    if container is None:
        return None
    text = clean_text(container.get_text(" ", strip=True))
    text = re.sub(r"^키워드\s*", "", text)
    return text or None


def extract_oasis_authors(soup: BeautifulSoup) -> str | None:
    tag = soup.select_one(".view .icon_person")
    return clean_text(tag.get_text(" ", strip=True)) if tag else None


def detect_blockers(html: str, url: str) -> None:
    text = html.lower()
    if any(term in text for term in ["captcha", "recaptcha", "자동입력", "보안문자"]):
        raise OasisBlockedError(f"OASIS page appears to require CAPTCHA or bot verification: {url}")
    if any(term in text for term in ["two-factor", "2fa", "otp", "일회용", "인증번호"]):
        raise OasisBlockedError(f"OASIS page appears to require additional authentication: {url}")


def add_schema_fit(record: OasisMetadataRecord, concepts: list[MedicalConcept]) -> dict[str, Any]:
    text = " ".join(
        [
            record.title or "",
            record.abstract or "",
            " ".join(record.keywords),
            record.journal or "",
        ]
    )
    matches = match_concepts(text, concepts, source="oasis_metadata")
    return {
        **record.as_dict(),
        "concept_matches": [asdict(match) for match in matches],
        "proposed_evidence_card": {
            "study_type": "unknown",
            "ebm_level": "unclassified",
            "evidence_score": 0,
            "use_category": "review_required",
            "answer_allowed": False,
            "quality_flags": ["source_has_no_ebm_metadata"],
            "exclusion_reasons": [],
            "policy_version": "oasis_probe_policy_v1",
        },
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def sleep_between_requests(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)


def extract_oasis_id(url: str) -> str | None:
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    for key in ["id", "idx", "seq", "articleId", "paperId", "oasisId", "CONT_SEQ", "contSeq"]:
        values = query.get(key)
        if values and values[0]:
            return values[0]
    path_bits = [bit for bit in parsed.path.split("/") if bit]
    for bit in reversed(path_bits):
        if re.search(r"\d", bit):
            return bit
    return None


def stable_url_id(url: str) -> str:
    parsed = urlparse(url)
    return re.sub(r"[^0-9A-Za-z_.:-]+", "_", f"{parsed.path}?{parsed.query}").strip("_")[:120]


def has_pdf_link(soup: BeautifulSoup) -> bool:
    for anchor in soup.find_all("a", href=True):
        href = str(anchor.get("href") or "").lower()
        text = anchor.get_text(" ", strip=True).lower()
        if ".pdf" in href or "pdf" in href or "원문" in text or "download" in href:
            return True
    return False


def parse_year(text: str | None) -> int | None:
    if not text:
        return None
    match = re.search(r"(19|20)\d{2}", text)
    return int(match.group(0)) if match else None


def extract_doi(text: str) -> str | None:
    match = re.search(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", text)
    return match.group(0) if match else None


def normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = value.strip().lower()
    cleaned = re.sub(r"^https?://(dx\.)?doi\.org/", "", cleaned)
    return cleaned or None


def split_people(value: str) -> list[str]:
    return [clean_text(part) for part in re.split(r"[;,]|·|\band\b", value) if clean_text(part)]


def split_keywords(value: str) -> list[str]:
    return [clean_text(part) for part in re.split(r"[;,]|·|\|", value) if clean_text(part)]


def clean_label(value: str) -> str:
    return clean_text(value).strip(":：")


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def append_query(url: str, param: str, query: str) -> str:
    separator = "&" if "?" in url else "?"
    return f"{url}{separator}{urlencode({param: query})}"
