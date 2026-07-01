from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET

from kmed_collector.storage.models import PaperMetadata
from kmed_collector.utils.id_utils import normalize_doi, normalize_pmcid, normalize_pmid


def element_text(element: ET.Element | None) -> str | None:
    if element is None:
        return None
    text = " ".join(part.strip() for part in element.itertext() if part and part.strip())
    text = html.unescape(re.sub(r"\s+", " ", text)).strip()
    return text or None


def first_text(root: ET.Element, path: str) -> str | None:
    return element_text(root.find(path))


def parse_pubmed_articles(xml_text: str, topics: list[str] | None = None) -> list[PaperMetadata]:
    root = ET.fromstring(xml_text)
    records: list[PaperMetadata] = []
    for article in root.findall(".//PubmedArticle"):
        metadata = parse_pubmed_article(article, topics=topics or [])
        if metadata is not None:
            records.append(metadata)
    return records


def parse_pubmed_article(article: ET.Element, topics: list[str] | None = None) -> PaperMetadata | None:
    pmid = normalize_pmid(first_text(article, ".//MedlineCitation/PMID"))
    article_ids = {
        item.attrib.get("IdType", "").lower(): element_text(item)
        for item in article.findall(".//PubmedData/ArticleIdList/ArticleId")
    }
    doi = normalize_doi(article_ids.get("doi"))
    pmcid = normalize_pmcid(article_ids.get("pmc"))

    title = first_text(article, ".//Article/ArticleTitle")
    if not title:
        title = "(missing title)"

    abstract_parts: list[str] = []
    for abstract_text in article.findall(".//Article/Abstract/AbstractText"):
        text = element_text(abstract_text)
        if not text:
            continue
        label = abstract_text.attrib.get("Label")
        abstract_parts.append(f"{label}: {text}" if label else text)
    abstract = "\n".join(abstract_parts) if abstract_parts else None

    journal_title = first_text(article, ".//Article/Journal/Title")
    issn, eissn = _extract_issns(article)
    publication_year = _extract_publication_year(article)
    article_type = _extract_article_type(article)
    authors = _extract_authors(article)

    if not any([doi, pmid, pmcid]):
        return None

    return PaperMetadata(
        doi=doi,
        pmid=pmid,
        pmcid=pmcid,
        title=title,
        abstract=abstract,
        journal_title=journal_title,
        issn=issn,
        eissn=eissn,
        publication_year=publication_year,
        article_type=article_type,
        authors=authors,
        source="pubmed",
        topics=topics or [],
    )


def _extract_issns(article: ET.Element) -> tuple[str | None, str | None]:
    issn = None
    eissn = None
    for item in article.findall(".//Article/Journal/ISSN"):
        value = element_text(item)
        if not value:
            continue
        issn_type = item.attrib.get("IssnType", "").lower()
        if issn_type == "electronic":
            eissn = value
        elif issn_type == "print":
            issn = value
        elif issn is None:
            issn = value
    return issn, eissn


def _extract_publication_year(article: ET.Element) -> int | None:
    for path in (
        ".//Article/Journal/JournalIssue/PubDate/Year",
        ".//Article/ArticleDate/Year",
        ".//PubmedData/History/PubMedPubDate[@PubStatus='pubmed']/Year",
    ):
        value = first_text(article, path)
        if value and value.isdigit():
            return int(value)

    medline_date = first_text(article, ".//Article/Journal/JournalIssue/PubDate/MedlineDate")
    if medline_date:
        match = re.search(r"(19|20)\d{2}", medline_date)
        if match:
            return int(match.group(0))
    return None


def _extract_article_type(article: ET.Element) -> str | None:
    values = [
        element_text(item)
        for item in article.findall(".//Article/PublicationTypeList/PublicationType")
    ]
    values = [value for value in values if value]
    return "; ".join(values) if values else None


def _extract_authors(article: ET.Element) -> list[str]:
    authors: list[str] = []
    for author in article.findall(".//Article/AuthorList/Author"):
        collective = first_text(author, "CollectiveName")
        if collective:
            authors.append(collective)
            continue
        last_name = first_text(author, "LastName")
        fore_name = first_text(author, "ForeName")
        initials = first_text(author, "Initials")
        if last_name and fore_name:
            authors.append(f"{fore_name} {last_name}")
        elif last_name and initials:
            authors.append(f"{initials} {last_name}")
        elif last_name:
            authors.append(last_name)
    return authors
