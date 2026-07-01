from __future__ import annotations

import sqlite3

from kmed_collector.storage.models import PaperMetadata
from kmed_collector.storage.repository import PaperRepository


def make_repo() -> PaperRepository:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    repo = PaperRepository(conn)
    repo.initialize_schema()
    return repo


def test_upsert_uses_doi_as_primary_dedup_key() -> None:
    repo = make_repo()
    first_id = repo.upsert_paper(
        PaperMetadata(
            doi="https://doi.org/10.1000/ABC",
            pmid="111",
            title="First",
            source="pubmed",
            topics=["acupuncture"],
        )
    )
    second_id = repo.upsert_paper(
        PaperMetadata(
            doi="10.1000/abc",
            pmid="222",
            title="Second",
            abstract="Updated abstract",
            source="pubmed",
            topics=["moxibustion"],
        )
    )

    assert first_id == second_id
    conn = repo.conn
    assert conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 1
    topics = {
        row["topic"]
        for row in conn.execute("SELECT topic FROM paper_topics WHERE paper_id = ?", (first_id,))
    }
    assert topics == {"acupuncture", "moxibustion"}
    row = conn.execute("SELECT doi, abstract FROM papers WHERE id = ?", (first_id,)).fetchone()
    assert row["doi"] == "10.1000/abc"
    assert row["abstract"] == "Updated abstract"


def test_upsert_falls_back_to_pmid_then_adds_pmcid() -> None:
    repo = make_repo()
    first_id = repo.upsert_paper(
        PaperMetadata(pmid="PMID: 333", title="PMID only", source="pubmed", topics=["chuna"])
    )
    second_id = repo.upsert_paper(
        PaperMetadata(pmid="333", pmcid="PMC999", title="PMCID added", source="pubmed", topics=["tbt"])
    )

    assert first_id == second_id
    row = repo.conn.execute("SELECT pmid, pmcid FROM papers WHERE id = ?", (first_id,)).fetchone()
    assert row["pmid"] == "333"
    assert row["pmcid"] == "PMC999"


def test_upsert_promotes_canonical_key_when_doi_is_added() -> None:
    repo = make_repo()
    paper_id = repo.upsert_paper(
        PaperMetadata(pmid="444", title="PMID only", source="pubmed", topics=["cupping"])
    )
    same_id = repo.upsert_paper(
        PaperMetadata(
            doi="10.2000/new",
            pmid="444",
            title="DOI added",
            source="pubmed",
            topics=["cupping"],
        )
    )

    assert paper_id == same_id
    row = repo.conn.execute(
        "SELECT canonical_id_type, canonical_id_value, doi FROM papers WHERE id = ?",
        (paper_id,),
    ).fetchone()
    assert row["canonical_id_type"] == "doi"
    assert row["canonical_id_value"] == "10.2000/new"
    assert row["doi"] == "10.2000/new"
