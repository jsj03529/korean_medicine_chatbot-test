from __future__ import annotations

import sqlite3
from pathlib import Path
from urllib.parse import urlparse


def sqlite_path_from_url(database_url: str, project_root: Path) -> Path:
    if not database_url.startswith("sqlite:///"):
        raise ValueError("Only sqlite:/// DATABASE_URL is supported in this MVP.")
    parsed = urlparse(database_url)
    path = Path(parsed.path.lstrip("/"))
    if not path.is_absolute():
        path = project_root / path
    return path


def connect(database_url: str, project_root: Path) -> sqlite3.Connection:
    db_path = sqlite_path_from_url(database_url, project_root)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def initialize_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS source_documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT NOT NULL,
            source_url TEXT NOT NULL,
            content_type TEXT NOT NULL,
            title TEXT,
            raw_text TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            retrieved_at TEXT NOT NULL,
            patient_answer_allowed INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(source_id, content_hash)
        );

        CREATE TABLE IF NOT EXISTS document_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            char_start INTEGER NOT NULL,
            char_end INTEGER NOT NULL,
            source_url TEXT NOT NULL,
            content_type TEXT NOT NULL,
            patient_answer_allowed INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES source_documents(id) ON DELETE CASCADE,
            UNIQUE(document_id, chunk_index)
        );

        CREATE TABLE IF NOT EXISTS ingestion_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT NOT NULL,
            source_url TEXT NOT NULL,
            status TEXT NOT NULL,
            status_code INTEGER,
            error TEXT,
            retrieved_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS hospital_faqs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            source_url TEXT NOT NULL,
            retrieved_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(question, source_url)
        );

        CREATE TABLE IF NOT EXISTS hospital_staff_schedules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doctor_name TEXT NOT NULL,
            center TEXT,
            department TEXT,
            room TEXT,
            phone TEXT,
            schedule_text TEXT,
            notice_text TEXT,
            source_url TEXT NOT NULL,
            retrieved_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(doctor_name, source_url)
        );

        CREATE TABLE IF NOT EXISTS hospital_service_lines (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            center TEXT NOT NULL,
            clinic_name TEXT NOT NULL,
            condition_terms TEXT,
            body TEXT NOT NULL,
            treatment_summary TEXT,
            source_url TEXT NOT NULL,
            retrieved_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(center, clinic_name, source_url)
        );

        CREATE TABLE IF NOT EXISTS hospital_staff_profiles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doctor_name TEXT NOT NULL,
            center TEXT,
            department TEXT,
            room TEXT,
            phone TEXT,
            specialty_terms TEXT,
            profile_text TEXT NOT NULL,
            source_url TEXT NOT NULL,
            retrieved_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(doctor_name, source_url)
        );

        CREATE TABLE IF NOT EXISTS hospital_admin_sections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            section_title TEXT NOT NULL,
            body TEXT NOT NULL,
            content_type TEXT NOT NULL,
            source_url TEXT NOT NULL,
            retrieved_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(section_title, content_type, source_url)
        );

        CREATE TABLE IF NOT EXISTS hospital_fee_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT,
            subcategory TEXT,
            code TEXT,
            item_name TEXT NOT NULL,
            price_text TEXT,
            min_price INTEGER,
            max_price INTEGER,
            note TEXT,
            source_url TEXT NOT NULL,
            retrieved_at TEXT NOT NULL,
            needs_review INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            UNIQUE(item_name, code, source_url)
        );

        CREATE TABLE IF NOT EXISTS medical_papers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            canonical_id_type TEXT NOT NULL,
            canonical_id_value TEXT NOT NULL,
            doi TEXT,
            pmid TEXT,
            pmcid TEXT,
            title TEXT NOT NULL,
            abstract TEXT,
            journal_title TEXT,
            publication_year INTEGER,
            article_type TEXT,
            authors_json TEXT NOT NULL DEFAULT '[]',
            source_url TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(canonical_id_type, canonical_id_value)
        );

        CREATE TABLE IF NOT EXISTS medical_concepts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            concept_id TEXT NOT NULL UNIQUE,
            concept_type TEXT NOT NULL,
            preferred_label_ko TEXT NOT NULL,
            preferred_label_en TEXT NOT NULL,
            pubmed_terms_json TEXT NOT NULL DEFAULT '[]',
            patient_terms_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS concept_aliases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            concept_id TEXT NOT NULL,
            alias TEXT NOT NULL,
            normalized_alias TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (concept_id) REFERENCES medical_concepts(concept_id) ON DELETE CASCADE,
            UNIQUE(concept_id, normalized_alias)
        );

        CREATE TABLE IF NOT EXISTS concept_codes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            concept_id TEXT NOT NULL,
            system TEXT NOT NULL,
            version TEXT,
            code TEXT,
            label TEXT,
            source_url TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (concept_id) REFERENCES medical_concepts(concept_id) ON DELETE CASCADE,
            UNIQUE(concept_id, system, version, code, label)
        );

        CREATE UNIQUE INDEX IF NOT EXISTS idx_medical_papers_doi
            ON medical_papers(doi)
            WHERE doi IS NOT NULL;

        CREATE UNIQUE INDEX IF NOT EXISTS idx_medical_papers_pmid
            ON medical_papers(pmid)
            WHERE pmid IS NOT NULL;

        CREATE UNIQUE INDEX IF NOT EXISTS idx_medical_papers_pmcid
            ON medical_papers(pmcid)
            WHERE pmcid IS NOT NULL;

        CREATE TABLE IF NOT EXISTS evidence_cards (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            paper_id INTEGER NOT NULL,
            condition TEXT NOT NULL,
            intervention TEXT NOT NULL,
            study_type TEXT NOT NULL,
            ebm_level TEXT NOT NULL,
            evidence_score INTEGER NOT NULL,
            summary TEXT NOT NULL,
            limitations TEXT NOT NULL,
            answer_allowed INTEGER NOT NULL,
            use_category TEXT NOT NULL DEFAULT 'excluded',
            quality_flags_json TEXT NOT NULL DEFAULT '[]',
            exclusion_reasons_json TEXT NOT NULL DEFAULT '[]',
            policy_version TEXT NOT NULL DEFAULT 'medical_evidence_policy_v1',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (paper_id) REFERENCES medical_papers(id) ON DELETE CASCADE,
            UNIQUE(paper_id, condition, intervention)
        );

        CREATE TABLE IF NOT EXISTS evidence_card_concepts (
            evidence_card_id INTEGER NOT NULL,
            concept_id TEXT NOT NULL,
            role TEXT NOT NULL,
            match_source TEXT NOT NULL,
            matched_text TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (evidence_card_id, concept_id, role),
            FOREIGN KEY (evidence_card_id) REFERENCES evidence_cards(id) ON DELETE CASCADE,
            FOREIGN KEY (concept_id) REFERENCES medical_concepts(concept_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS medical_evidence_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            endpoint TEXT NOT NULL,
            url TEXT NOT NULL,
            status_code INTEGER,
            error TEXT,
            retrieved_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS knowledge_sources (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT NOT NULL UNIQUE,
            source_type TEXT NOT NULL,
            display_name TEXT NOT NULL,
            priority INTEGER NOT NULL,
            base_url TEXT,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS knowledge_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT NOT NULL,
            item_type TEXT NOT NULL,
            source_record_id TEXT NOT NULL,
            title TEXT NOT NULL,
            body TEXT,
            source_url TEXT,
            source_priority INTEGER NOT NULL,
            patient_answer_allowed INTEGER NOT NULL DEFAULT 0,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (source_id) REFERENCES knowledge_sources(source_id) ON DELETE CASCADE,
            UNIQUE(source_id, item_type, source_record_id)
        );

        CREATE TABLE IF NOT EXISTS knowledge_item_concepts (
            item_id INTEGER NOT NULL,
            concept_id TEXT NOT NULL,
            role TEXT NOT NULL,
            match_source TEXT NOT NULL,
            weight INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            PRIMARY KEY (item_id, concept_id, role),
            FOREIGN KEY (item_id) REFERENCES knowledge_items(id) ON DELETE CASCADE,
            FOREIGN KEY (concept_id) REFERENCES medical_concepts(concept_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS knowledge_relationships (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject_type TEXT NOT NULL,
            subject_id TEXT NOT NULL,
            predicate TEXT NOT NULL,
            object_type TEXT NOT NULL,
            object_id TEXT NOT NULL,
            evidence_item_id INTEGER,
            confidence REAL NOT NULL DEFAULT 1.0,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            FOREIGN KEY (evidence_item_id) REFERENCES knowledge_items(id) ON DELETE SET NULL,
            UNIQUE(subject_type, subject_id, predicate, object_type, object_id, evidence_item_id)
        );

        CREATE INDEX IF NOT EXISTS idx_knowledge_items_source_priority
            ON knowledge_items(patient_answer_allowed, source_priority, item_type);

        CREATE INDEX IF NOT EXISTS idx_knowledge_item_concepts_concept
            ON knowledge_item_concepts(concept_id, role);
        """
    )
    ensure_evidence_card_policy_columns(conn)
    conn.commit()


def ensure_evidence_card_policy_columns(conn: sqlite3.Connection) -> None:
    columns = {
        row["name"] if isinstance(row, sqlite3.Row) else row[1]
        for row in conn.execute("PRAGMA table_info(evidence_cards)").fetchall()
    }
    additions = {
        "use_category": "TEXT NOT NULL DEFAULT 'excluded'",
        "quality_flags_json": "TEXT NOT NULL DEFAULT '[]'",
        "exclusion_reasons_json": "TEXT NOT NULL DEFAULT '[]'",
        "policy_version": "TEXT NOT NULL DEFAULT 'medical_evidence_policy_v1'",
    }
    for column, definition in additions.items():
        if column not in columns:
            conn.execute(f"ALTER TABLE evidence_cards ADD COLUMN {column} {definition}")
