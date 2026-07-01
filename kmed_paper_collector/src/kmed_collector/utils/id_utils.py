from __future__ import annotations

import re


_DOI_PREFIX_RE = re.compile(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
_PMCID_RE = re.compile(r"^PMC\d+$", re.IGNORECASE)


def normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = _DOI_PREFIX_RE.sub("", value.strip()).strip().rstrip(".")
    return cleaned.lower() or None


def normalize_pmid(value: str | int | None) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    digits = re.sub(r"\D", "", cleaned)
    return digits or None


def normalize_pmcid(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = value.strip().upper()
    if cleaned.isdigit():
        cleaned = f"PMC{cleaned}"
    return cleaned if _PMCID_RE.match(cleaned) else cleaned or None


def canonical_key(doi: str | None, pmid: str | None, pmcid: str | None) -> tuple[str, str]:
    normalized_doi = normalize_doi(doi)
    if normalized_doi:
        return "doi", normalized_doi
    normalized_pmid = normalize_pmid(pmid)
    if normalized_pmid:
        return "pmid", normalized_pmid
    normalized_pmcid = normalize_pmcid(pmcid)
    if normalized_pmcid:
        return "pmcid", normalized_pmcid
    raise ValueError("At least one of DOI, PMID, or PMCID is required for storage.")
