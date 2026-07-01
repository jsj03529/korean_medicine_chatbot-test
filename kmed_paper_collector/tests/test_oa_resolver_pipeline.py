from __future__ import annotations

import sqlite3

from kmed_collector.pipeline.oa_resolver_pipeline import OaResolverPipeline
from kmed_collector.storage.models import ApiLog, OaLocation, PaperForOaResolution, PaperMetadata
from kmed_collector.storage.repository import PaperRepository


class FakeEuropePmcClient:
    def __init__(self) -> None:
        self.api_logs: list[ApiLog] = []

    def resolve_oa(self, paper: PaperForOaResolution) -> list[OaLocation]:
        return [
            OaLocation(
                is_open_access=True,
                oa_status="open",
                xml_url=f"https://example.org/{paper.pmid}.xml",
                source="europe_pmc",
            )
        ]


class FakeUnpaywallClient:
    def __init__(self) -> None:
        self.api_logs: list[ApiLog] = []

    def resolve_oa(self, doi: str | None) -> list[OaLocation]:
        return [
            OaLocation(
                is_open_access=True,
                oa_status="gold",
                pdf_url=f"https://example.org/{doi}.pdf",
                source="unpaywall",
            )
        ]


def make_repo() -> PaperRepository:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    repo = PaperRepository(conn)
    repo.initialize_schema()
    return repo


def test_oa_resolver_pipeline_saves_locations_and_updates_summary() -> None:
    repo = make_repo()
    paper_id = repo.upsert_paper(
        PaperMetadata(doi="10.1/open", pmid="123", title="Open", source="pubmed")
    )
    pipeline = OaResolverPipeline(
        repository=repo,
        europe_pmc_client=FakeEuropePmcClient(),  # type: ignore[arg-type]
        unpaywall_client=FakeUnpaywallClient(),  # type: ignore[arg-type]
    )

    result = pipeline.run()

    assert result.checked_count == 1
    assert result.open_access_count == 1
    assert result.europe_pmc_count == 1
    assert result.unpaywall_count == 1
    assert repo.conn.execute("SELECT COUNT(*) FROM oa_locations").fetchone()[0] == 2
    row = repo.conn.execute(
        "SELECT is_open_access, oa_source, xml_url, pdf_url FROM papers WHERE id = ?",
        (paper_id,),
    ).fetchone()
    assert row["is_open_access"] == 1
    assert row["oa_source"] == "europe_pmc"
    assert row["xml_url"] == "https://example.org/123.xml"
    assert row["pdf_url"] is None
