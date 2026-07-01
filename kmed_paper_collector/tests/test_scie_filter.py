from __future__ import annotations

import sqlite3
from pathlib import Path

from kmed_collector.pipeline.scie_filter_pipeline import (
    CsvJournalIndexChecker,
    ScieFilterPipeline,
    normalize_issn,
    normalize_journal_title,
)
from kmed_collector.storage.models import PaperMetadata
from kmed_collector.storage.repository import PaperRepository


def make_repo() -> PaperRepository:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    repo = PaperRepository(conn)
    repo.initialize_schema()
    return repo


def sample_scie_csv() -> Path:
    return Path("configs/scie_journals_sample.csv")


def test_normalize_issn_and_title() -> None:
    assert normalize_issn("09645284") == "0964-5284"
    assert normalize_issn("1759-9873") == "1759-9873"
    assert normalize_journal_title("Acupuncture in Medicine!") == "acupuncture in medicine"


def test_csv_checker_matches_by_issn() -> None:
    checker = CsvJournalIndexChecker.from_csv(sample_scie_csv())

    result = checker.check(
        journal_title="Different Title",
        issn="09645284",
        eissn=None,
    )

    assert result.is_scie is True
    assert result.scie_check_status == "matched"
    assert result.matched_journal_title == "Acupuncture in Medicine"


def test_csv_checker_does_not_mark_title_only_match_as_scie_when_issn_missing() -> None:
    checker = CsvJournalIndexChecker.from_csv(sample_scie_csv())

    result = checker.check(
        journal_title="Acupuncture in Medicine",
        issn=None,
        eissn=None,
    )

    assert result.is_scie is False
    assert result.scie_check_status == "missing_issn"
    assert result.matched_journal_title == "Acupuncture in Medicine"


def test_csv_checker_marks_title_match_with_conflicting_issn_as_ambiguous() -> None:
    checker = CsvJournalIndexChecker.from_csv(sample_scie_csv())

    result = checker.check(
        journal_title="Acupuncture in Medicine",
        issn="0000-0000",
        eissn=None,
    )

    assert result.is_scie is False
    assert result.scie_check_status == "ambiguous"


def test_scie_filter_pipeline_updates_papers() -> None:
    repo = make_repo()
    matched_id = repo.upsert_paper(
        PaperMetadata(
            doi="10.1/matched",
            title="Matched",
            journal_title="Some title",
            issn="0964-5284",
            source="pubmed",
        )
    )
    missing_id = repo.upsert_paper(
        PaperMetadata(
            doi="10.1/missing",
            title="Missing ISSN",
            journal_title="Unknown",
            source="pubmed",
        )
    )

    result = ScieFilterPipeline(
        repository=repo,
        checker=CsvJournalIndexChecker.from_csv(sample_scie_csv()),
    ).run()

    assert result.checked_count == 2
    assert result.matched_count == 1
    assert result.missing_issn_count == 1
    matched = repo.conn.execute(
        "SELECT is_scie, scie_check_status FROM papers WHERE id = ?",
        (matched_id,),
    ).fetchone()
    missing = repo.conn.execute(
        "SELECT is_scie, scie_check_status FROM papers WHERE id = ?",
        (missing_id,),
    ).fetchone()
    assert matched["is_scie"] == 1
    assert matched["scie_check_status"] == "matched"
    assert missing["is_scie"] == 0
    assert missing["scie_check_status"] == "missing_issn"
