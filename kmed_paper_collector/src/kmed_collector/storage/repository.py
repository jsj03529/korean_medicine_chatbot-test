from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime

from kmed_collector.storage.models import (
    ApiLog,
    JournalIndexResult,
    OaLocation,
    PaperForOaResolution,
    PaperForScieCheck,
    PaperMetadata,
)
from kmed_collector.utils.id_utils import canonical_key, normalize_doi, normalize_pmcid, normalize_pmid


class PaperRepository:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def initialize_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS papers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                canonical_id_type TEXT NOT NULL,
                canonical_id_value TEXT NOT NULL,
                doi TEXT,
                pmid TEXT,
                pmcid TEXT,
                title TEXT NOT NULL,
                abstract TEXT,
                journal_title TEXT,
                issn TEXT,
                eissn TEXT,
                publication_year INTEGER,
                article_type TEXT,
                authors_json TEXT NOT NULL DEFAULT '[]',
                source TEXT NOT NULL,
                is_scie INTEGER,
                scie_check_status TEXT,
                is_open_access INTEGER,
                oa_source TEXT,
                license TEXT,
                landing_url TEXT,
                pdf_url TEXT,
                xml_url TEXT,
                local_file_path TEXT,
                extracted_text TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(canonical_id_type, canonical_id_value)
            );

            CREATE UNIQUE INDEX IF NOT EXISTS idx_papers_doi
                ON papers(doi)
                WHERE doi IS NOT NULL;

            CREATE UNIQUE INDEX IF NOT EXISTS idx_papers_pmid
                ON papers(pmid)
                WHERE pmid IS NOT NULL;

            CREATE UNIQUE INDEX IF NOT EXISTS idx_papers_pmcid
                ON papers(pmcid)
                WHERE pmcid IS NOT NULL;

            CREATE TABLE IF NOT EXISTS paper_topics (
                paper_id INTEGER NOT NULL,
                topic TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (paper_id, topic),
                FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS oa_locations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id INTEGER NOT NULL,
                is_open_access INTEGER NOT NULL,
                oa_status TEXT,
                license TEXT,
                landing_url TEXT,
                pdf_url TEXT,
                xml_url TEXT,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS fulltext_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id INTEGER NOT NULL,
                source_type TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                section_json TEXT,
                references_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS api_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                url TEXT NOT NULL,
                status_code INTEGER,
                retry_count INTEGER NOT NULL DEFAULT 0,
                error TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def upsert_paper(self, paper: PaperMetadata) -> int:
        doi = normalize_doi(paper.doi)
        pmid = normalize_pmid(paper.pmid)
        pmcid = normalize_pmcid(paper.pmcid)
        canonical_type, canonical_value = canonical_key(doi, pmid, pmcid)
        now = datetime.now(UTC).isoformat()

        existing_id = self.find_existing_paper_id(doi=doi, pmid=pmid, pmcid=pmcid)
        if existing_id is None:
            cursor = self.conn.execute(
                """
                INSERT INTO papers (
                    canonical_id_type, canonical_id_value, doi, pmid, pmcid, title,
                    abstract, journal_title, issn, eissn, publication_year, article_type,
                    authors_json, source, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    canonical_type,
                    canonical_value,
                    doi,
                    pmid,
                    pmcid,
                    paper.title,
                    paper.abstract,
                    paper.journal_title,
                    paper.issn,
                    paper.eissn,
                    paper.publication_year,
                    paper.article_type,
                    json.dumps(paper.authors, ensure_ascii=False),
                    paper.source,
                    now,
                    now,
                ),
            )
            paper_id = int(cursor.lastrowid)
        else:
            paper_id = existing_id
            existing = self.conn.execute(
                "SELECT doi, pmid, pmcid FROM papers WHERE id = ?", (paper_id,)
            ).fetchone()
            merged_doi = doi or existing["doi"]
            merged_pmid = pmid or existing["pmid"]
            merged_pmcid = pmcid or existing["pmcid"]
            merged_canonical_type, merged_canonical_value = canonical_key(
                merged_doi,
                merged_pmid,
                merged_pmcid,
            )
            self.conn.execute(
                """
                UPDATE papers
                SET
                    canonical_id_type = ?,
                    canonical_id_value = ?,
                    doi = COALESCE(?, doi),
                    pmid = COALESCE(?, pmid),
                    pmcid = COALESCE(?, pmcid),
                    title = COALESCE(NULLIF(?, ''), title),
                    abstract = COALESCE(?, abstract),
                    journal_title = COALESCE(?, journal_title),
                    issn = COALESCE(?, issn),
                    eissn = COALESCE(?, eissn),
                    publication_year = COALESCE(?, publication_year),
                    article_type = COALESCE(?, article_type),
                    authors_json = CASE WHEN ? != '[]' THEN ? ELSE authors_json END,
                    source = COALESCE(?, source),
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    merged_canonical_type,
                    merged_canonical_value,
                    doi,
                    pmid,
                    pmcid,
                    paper.title,
                    paper.abstract,
                    paper.journal_title,
                    paper.issn,
                    paper.eissn,
                    paper.publication_year,
                    paper.article_type,
                    json.dumps(paper.authors, ensure_ascii=False),
                    json.dumps(paper.authors, ensure_ascii=False),
                    paper.source,
                    now,
                    paper_id,
                ),
            )

        for topic in paper.topics:
            self.add_topic(paper_id, topic)
        self.conn.commit()
        return paper_id

    def find_existing_paper_id(
        self,
        doi: str | None = None,
        pmid: str | None = None,
        pmcid: str | None = None,
    ) -> int | None:
        candidates = [
            ("doi", normalize_doi(doi)),
            ("pmid", normalize_pmid(pmid)),
            ("pmcid", normalize_pmcid(pmcid)),
        ]
        for column, value in candidates:
            if not value:
                continue
            row = self.conn.execute(f"SELECT id FROM papers WHERE {column} = ?", (value,)).fetchone()
            if row:
                return int(row["id"])
        return None

    def add_topic(self, paper_id: int, topic: str) -> None:
        self.conn.execute(
            """
            INSERT OR IGNORE INTO paper_topics (paper_id, topic, created_at)
            VALUES (?, ?, ?)
            """,
            (paper_id, topic, datetime.now(UTC).isoformat()),
        )

    def list_papers_for_oa_resolution(
        self,
        only_scie: bool = False,
        limit: int | None = None,
    ) -> list[PaperForOaResolution]:
        query = "SELECT id, doi, pmid, pmcid, title FROM papers"
        params: list[object] = []
        where: list[str] = []
        if only_scie:
            where.append("is_scie = 1")
        if where:
            query += " WHERE " + " AND ".join(where)
        query += " ORDER BY id"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        return [
            PaperForOaResolution(
                id=int(row["id"]),
                doi=row["doi"],
                pmid=row["pmid"],
                pmcid=row["pmcid"],
                title=row["title"],
            )
            for row in self.conn.execute(query, params).fetchall()
        ]

    def list_papers_for_scie_check(self, limit: int | None = None) -> list[PaperForScieCheck]:
        query = "SELECT id, journal_title, issn, eissn FROM papers ORDER BY id"
        params: list[object] = []
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        return [
            PaperForScieCheck(
                id=int(row["id"]),
                journal_title=row["journal_title"],
                issn=row["issn"],
                eissn=row["eissn"],
            )
            for row in self.conn.execute(query, params).fetchall()
        ]

    def update_scie_result(self, paper_id: int, result: JournalIndexResult) -> None:
        self.conn.execute(
            """
            UPDATE papers
            SET is_scie = ?,
                scie_check_status = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                1 if result.is_scie else 0,
                result.scie_check_status,
                datetime.now(UTC).isoformat(),
                paper_id,
            ),
        )
        self.conn.commit()

    def replace_oa_locations(
        self,
        paper_id: int,
        source: str,
        locations: list[OaLocation],
    ) -> None:
        now = datetime.now(UTC).isoformat()
        self.conn.execute(
            "DELETE FROM oa_locations WHERE paper_id = ? AND source = ?",
            (paper_id, source),
        )
        for location in locations:
            self.conn.execute(
                """
                INSERT INTO oa_locations (
                    paper_id, is_open_access, oa_status, license, landing_url,
                    pdf_url, xml_url, source, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    paper_id,
                    1 if location.is_open_access else 0,
                    location.oa_status,
                    location.license,
                    location.landing_url,
                    location.pdf_url,
                    location.xml_url,
                    location.source,
                    now,
                ),
            )
        self.conn.commit()

    def update_paper_oa_summary(self, paper_id: int) -> None:
        locations = [
            OaLocation(
                is_open_access=bool(row["is_open_access"]),
                oa_status=row["oa_status"],
                license=row["license"],
                landing_url=row["landing_url"],
                pdf_url=row["pdf_url"],
                xml_url=row["xml_url"],
                source=row["source"],
            )
            for row in self.conn.execute(
                """
                SELECT is_open_access, oa_status, license, landing_url, pdf_url, xml_url, source
                FROM oa_locations
                WHERE paper_id = ?
                ORDER BY id
                """,
                (paper_id,),
            ).fetchall()
        ]
        best = choose_best_oa_location(locations)
        now = datetime.now(UTC).isoformat()
        if best is None:
            self.conn.execute(
                """
                UPDATE papers
                SET is_open_access = 0,
                    oa_source = NULL,
                    license = NULL,
                    landing_url = NULL,
                    pdf_url = NULL,
                    xml_url = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (now, paper_id),
            )
        else:
            self.conn.execute(
                """
                UPDATE papers
                SET is_open_access = ?,
                    oa_source = ?,
                    license = ?,
                    landing_url = ?,
                    pdf_url = ?,
                    xml_url = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    1 if best.is_open_access else 0,
                    best.source,
                    best.license,
                    best.landing_url,
                    best.pdf_url,
                    best.xml_url,
                    now,
                    paper_id,
                ),
            )
        self.conn.commit()

    def save_api_logs(self, logs: list[ApiLog]) -> None:
        if not logs:
            return
        self.conn.executemany(
            """
            INSERT INTO api_logs (source, endpoint, url, status_code, retry_count, error, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    log.source,
                    log.endpoint,
                    log.url,
                    log.status_code,
                    log.retry_count,
                    log.error,
                    log.created_at.isoformat(),
                )
                for log in logs
            ],
        )
        self.conn.commit()


def choose_best_oa_location(locations: list[OaLocation]) -> OaLocation | None:
    open_locations = [location for location in locations if location.is_open_access]
    if not open_locations:
        return None
    xml_locations = [location for location in open_locations if location.xml_url]
    if xml_locations:
        return _prefer_source(xml_locations)
    pdf_locations = [location for location in open_locations if location.pdf_url]
    if pdf_locations:
        return _prefer_source(pdf_locations)
    landing_locations = [location for location in open_locations if location.landing_url]
    if landing_locations:
        return _prefer_source(landing_locations)
    return _prefer_source(open_locations)


def _prefer_source(locations: list[OaLocation]) -> OaLocation:
    source_rank = {"europe_pmc": 0, "unpaywall": 1}
    return sorted(locations, key=lambda location: source_rank.get(location.source, 99))[0]
