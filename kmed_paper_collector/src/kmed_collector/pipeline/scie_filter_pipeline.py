from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path


from kmed_collector.storage.models import JournalIndexResult, PaperForScieCheck
from kmed_collector.storage.repository import PaperRepository


class JournalIndexChecker:
    def check(self, journal_title: str | None, issn: str | None, eissn: str | None):
        raise NotImplementedError


@dataclass(frozen=True)
class JournalIndexEntry:
    journal_title: str
    issn: str | None
    eissn: str | None
    index: str


@dataclass(frozen=True)
class ScieFilterResult:
    checked_count: int
    matched_count: int
    not_matched_count: int
    missing_issn_count: int
    ambiguous_count: int


class CsvJournalIndexChecker(JournalIndexChecker):
    def __init__(self, entries: list[JournalIndexEntry]) -> None:
        self.entries = entries
        self.by_issn: dict[str, list[JournalIndexEntry]] = {}
        self.by_title: dict[str, list[JournalIndexEntry]] = {}
        for entry in entries:
            for value in (entry.issn, entry.eissn):
                normalized = normalize_issn(value)
                if normalized:
                    self.by_issn.setdefault(normalized, []).append(entry)
            normalized_title = normalize_journal_title(entry.journal_title)
            if normalized_title:
                self.by_title.setdefault(normalized_title, []).append(entry)

    @classmethod
    def from_csv(cls, path: Path) -> "CsvJournalIndexChecker":
        entries: list[JournalIndexEntry] = []
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"journal_title", "issn", "eissn", "index"}
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(f"SCIE CSV is missing columns: {', '.join(sorted(missing))}")
            for row in reader:
                title = (row.get("journal_title") or "").strip()
                if not title:
                    continue
                entries.append(
                    JournalIndexEntry(
                        journal_title=title,
                        issn=empty_to_none(row.get("issn")),
                        eissn=empty_to_none(row.get("eissn")),
                        index=(row.get("index") or "").strip() or "SCIE",
                    )
                )
        return cls(entries)

    def check(
        self,
        journal_title: str | None,
        issn: str | None,
        eissn: str | None,
    ) -> JournalIndexResult:
        normalized_issns = [value for value in (normalize_issn(issn), normalize_issn(eissn)) if value]
        if normalized_issns:
            issn_matches: list[JournalIndexEntry] = []
            for value in normalized_issns:
                issn_matches.extend(self.by_issn.get(value, []))
            unique_matches = unique_entries(issn_matches)
            if len(unique_matches) == 1:
                return result_from_entry(unique_matches[0], "matched")
            if len(unique_matches) > 1:
                return JournalIndexResult(
                    is_scie=False,
                    scie_check_status="ambiguous",
                    matched_journal_title="; ".join(entry.journal_title for entry in unique_matches),
                )

        normalized_title = normalize_journal_title(journal_title)
        title_matches = self.by_title.get(normalized_title, []) if normalized_title else []
        if title_matches and normalized_issns:
            # Title matched, but ISSN did not. Do not mark SCIE automatically.
            return JournalIndexResult(
                is_scie=False,
                scie_check_status="ambiguous",
                matched_journal_title="; ".join(entry.journal_title for entry in title_matches),
            )
        if title_matches and not normalized_issns:
            return JournalIndexResult(
                is_scie=False,
                scie_check_status="missing_issn",
                matched_journal_title="; ".join(entry.journal_title for entry in title_matches),
            )
        if not normalized_issns:
            return JournalIndexResult(is_scie=False, scie_check_status="missing_issn")
        return JournalIndexResult(is_scie=False, scie_check_status="not_matched")


class ScieFilterPipeline:
    def __init__(self, repository: PaperRepository, checker: JournalIndexChecker) -> None:
        self.repository = repository
        self.checker = checker

    def run(self, limit: int | None = None) -> ScieFilterResult:
        papers = self.repository.list_papers_for_scie_check(limit=limit)
        counts = {
            "matched": 0,
            "not_matched": 0,
            "missing_issn": 0,
            "ambiguous": 0,
        }
        for paper in papers:
            result = self.checker.check(
                journal_title=paper.journal_title,
                issn=paper.issn,
                eissn=paper.eissn,
            )
            self.repository.update_scie_result(paper.id, result)
            counts[result.scie_check_status] = counts.get(result.scie_check_status, 0) + 1

        return ScieFilterResult(
            checked_count=len(papers),
            matched_count=counts["matched"],
            not_matched_count=counts["not_matched"],
            missing_issn_count=counts["missing_issn"],
            ambiguous_count=counts["ambiguous"],
        )


def normalize_issn(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = re.sub(r"[^0-9Xx]", "", value.strip()).upper()
    if len(cleaned) != 8:
        return cleaned or None
    return f"{cleaned[:4]}-{cleaned[4:]}"


def normalize_journal_title(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
    return re.sub(r"\s+", " ", cleaned) or None


def empty_to_none(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def unique_entries(entries: list[JournalIndexEntry]) -> list[JournalIndexEntry]:
    seen: set[tuple[str, str | None, str | None, str]] = set()
    unique: list[JournalIndexEntry] = []
    for entry in entries:
        key = (entry.journal_title, entry.issn, entry.eissn, entry.index)
        if key in seen:
            continue
        seen.add(key)
        unique.append(entry)
    return unique


def result_from_entry(entry: JournalIndexEntry, status: str) -> JournalIndexResult:
    return JournalIndexResult(
        is_scie=True,
        scie_check_status=status,
        matched_journal_title=entry.journal_title,
        matched_issn=entry.issn,
        matched_eissn=entry.eissn,
        matched_index=entry.index,
    )
