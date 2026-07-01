from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

from kmed_collector.clients.pubmed_client import PubMedClient
from kmed_collector.storage.repository import PaperRepository

logger = logging.getLogger(__name__)


ARTICLE_TYPE_FILTER = (
    '"journal article"[pt] OR "clinical trial"[pt] OR '
    '"randomized controlled trial"[pt] OR review[pt]'
)

MESH_TERMS = {
    "acupuncture": '"Acupuncture Therapy"[Mesh]',
    "cupping": '"Cupping Therapy"[Mesh]',
    "herbal_medicine": '"Herbal Medicine"[Mesh]',
}


@dataclass(frozen=True)
class TopicConfig:
    name: str
    korean: str
    terms: list[str]


@dataclass(frozen=True)
class SearchResult:
    topic: str
    pmid_count: int
    saved_count: int


def load_topics(path: Path) -> dict[str, TopicConfig]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    topics = payload.get("topics", {})
    return {
        name: TopicConfig(
            name=name,
            korean=str(config.get("korean", "")),
            terms=[str(term) for term in config.get("terms", [])],
        )
        for name, config in topics.items()
    }


def build_pubmed_query(topic: TopicConfig, oa_only: bool = False) -> str:
    term_parts: list[str] = []
    mesh = MESH_TERMS.get(topic.name)
    if mesh:
        term_parts.append(mesh)
    for term in topic.terms:
        if " " in term:
            term_parts.append(f'"{term}"[tiab]')
        else:
            term_parts.append(f"{term}[tiab]")

    query = f"({' OR '.join(term_parts)}) AND ({ARTICLE_TYPE_FILTER})"
    if oa_only:
        query = f'{query} AND "pubmed pmc open access"[filter]'
    return query


class SearchPipeline:
    def __init__(self, client: PubMedClient, repository: PaperRepository) -> None:
        self.client = client
        self.repository = repository

    def run_topic(
        self,
        topic: TopicConfig,
        retmax: int,
        mindate: str | int | None,
        maxdate: str | int | None,
        oa_only: bool = False,
    ) -> SearchResult:
        query = build_pubmed_query(topic, oa_only=oa_only)
        logger.info("Searching PubMed topic=%s retmax=%s", topic.name, retmax)
        pmids = self.client.search(query=query, retmax=retmax, mindate=mindate, maxdate=maxdate)
        papers = self.client.fetch_details(pmids, topics=[topic.name])
        saved = 0
        for paper in papers:
            self.repository.upsert_paper(paper)
            saved += 1
        self.repository.save_api_logs(self.client.api_logs)
        self.client.api_logs.clear()
        return SearchResult(topic=topic.name, pmid_count=len(pmids), saved_count=saved)
