from __future__ import annotations

import sqlite3

from kmed_collector.storage.models import OaLocation, PaperMetadata
from kmed_collector.storage.repository import PaperRepository, choose_best_oa_location


def make_repo() -> PaperRepository:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    repo = PaperRepository(conn)
    repo.initialize_schema()
    return repo


def test_non_oa_locations_do_not_mark_paper_open_access() -> None:
    repo = make_repo()
    paper_id = repo.upsert_paper(
        PaperMetadata(doi="10.1/closed", pmid="1", title="Closed", source="pubmed")
    )

    repo.replace_oa_locations(
        paper_id,
        "unpaywall",
        [OaLocation(is_open_access=False, oa_status="closed", source="unpaywall")],
    )
    repo.update_paper_oa_summary(paper_id)

    row = repo.conn.execute(
        "SELECT is_open_access, pdf_url, xml_url FROM papers WHERE id = ?",
        (paper_id,),
    ).fetchone()
    assert row["is_open_access"] == 0
    assert row["pdf_url"] is None
    assert row["xml_url"] is None


def test_xml_location_is_preferred_over_pdf_location() -> None:
    best = choose_best_oa_location(
        [
            OaLocation(
                is_open_access=True,
                oa_status="gold",
                pdf_url="https://example.org/paper.pdf",
                source="unpaywall",
            ),
            OaLocation(
                is_open_access=True,
                oa_status="open",
                xml_url="https://example.org/paper.xml",
                source="europe_pmc",
            ),
        ]
    )

    assert best is not None
    assert best.source == "europe_pmc"
    assert best.xml_url == "https://example.org/paper.xml"


def test_oa_location_rerun_replaces_source_rows() -> None:
    repo = make_repo()
    paper_id = repo.upsert_paper(
        PaperMetadata(doi="10.1/open", pmid="2", title="Open", source="pubmed")
    )
    repo.replace_oa_locations(
        paper_id,
        "unpaywall",
        [
            OaLocation(
                is_open_access=True,
                oa_status="gold",
                pdf_url="https://example.org/old.pdf",
                source="unpaywall",
            )
        ],
    )
    repo.replace_oa_locations(
        paper_id,
        "unpaywall",
        [
            OaLocation(
                is_open_access=True,
                oa_status="gold",
                pdf_url="https://example.org/new.pdf",
                source="unpaywall",
            )
        ],
    )

    rows = repo.conn.execute(
        "SELECT pdf_url FROM oa_locations WHERE paper_id = ? AND source = 'unpaywall'",
        (paper_id,),
    ).fetchall()
    assert [row["pdf_url"] for row in rows] == ["https://example.org/new.pdf"]
