from __future__ import annotations

import sqlite3
from pathlib import Path

from admission_chatbot.concept_dictionary import load_medical_concepts
from admission_chatbot.internal_import import (
    InternalKnowledgeRow,
    import_internal_knowledge,
    load_internal_knowledge_rows,
)
from admission_chatbot.knowledge_graph import search_knowledge_candidates, sync_concepts_to_kg
from admission_chatbot.storage import initialize_schema


def make_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    initialize_schema(conn)
    sync_concepts_to_kg(conn, load_medical_concepts())
    return conn


def base_row(**overrides: str) -> InternalKnowledgeRow:
    values = {
        "source_id": "neuro_parkinson_program_2026",
        "document_type": "hospital_program",
        "title": "Parkinson inpatient program overview",
        "body": "The Parkinson inpatient program includes acupuncture for Parkinson disease motor symptoms.",
        "patient_answer_allowed": "true",
        "needs_review": "false",
        "internal_only": "false",
        "source_file": "parkinson_program.pdf",
        "last_updated": "2026-06-29",
        "department": "Neuro Center",
        "doctor_name": "",
        "program_name": "Parkinson inpatient program",
        "approved_by": "medical_director",
        "approved_at": "2026-06-29",
        "condition_concepts": "parkinson_disease",
        "symptom_concepts": "motor_symptoms",
        "intervention_concepts": "acupuncture",
        "source_url": "",
        "notes": "",
    }
    values.update(overrides)
    return InternalKnowledgeRow(row_number=2, values=values)


def test_import_internal_knowledge_creates_patient_answer_candidate() -> None:
    conn = make_conn()

    result = import_internal_knowledge(conn, [base_row()], dry_run=False)
    candidates = search_knowledge_candidates(conn, "Parkinson disease acupuncture evidence", limit=5)

    assert result.as_dict()["imported_items"] == 1
    assert result.as_dict()["patient_answer_allowed_count"] == 1
    assert candidates
    assert candidates[0].source_type == "hospital_program"
    assert candidates[0].patient_answer_allowed is True


def test_needs_review_or_internal_only_rows_are_not_patient_answer_candidates() -> None:
    conn = make_conn()
    rows = [
        base_row(title="Needs review program", needs_review="true"),
        base_row(title="Internal only program", internal_only="true"),
    ]

    result = import_internal_knowledge(conn, rows, dry_run=False)
    candidates = search_knowledge_candidates(conn, "Parkinson disease acupuncture evidence", limit=5)
    review_candidates = search_knowledge_candidates(
        conn,
        "Parkinson disease acupuncture evidence",
        limit=5,
        patient_answer_only=False,
    )

    assert result.imported_items == 2
    assert result.needs_review_count == 1
    assert result.patient_answer_allowed_count == 0
    assert candidates == []
    assert len(review_candidates) == 2
    assert all(not candidate.patient_answer_allowed for candidate in review_candidates)


def test_missing_approval_keeps_row_out_of_patient_answers() -> None:
    conn = make_conn()

    result = import_internal_knowledge(conn, [base_row(approved_by="", approved_at="")], dry_run=False)
    candidates = search_knowledge_candidates(conn, "Parkinson disease acupuncture evidence", limit=5)

    assert result.imported_items == 1
    assert result.patient_answer_allowed_count == 0
    assert candidates == []


def test_unknown_concept_skips_row_and_records_error() -> None:
    conn = make_conn()

    result = import_internal_knowledge(conn, [base_row(intervention_concepts="unknown_intervention")], dry_run=False)

    assert result.imported_items == 0
    assert result.skipped_rows == 1
    assert result.errors == [{"row": 2, "error": "unknown_concept:unknown_intervention"}]
    assert conn.execute("SELECT COUNT(*) AS count FROM knowledge_items WHERE item_type = 'hospital_program'").fetchone()["count"] == 0


def test_reimport_same_source_type_and_title_does_not_duplicate_items() -> None:
    conn = make_conn()
    row = base_row()

    first = import_internal_knowledge(conn, [row], dry_run=False)
    second = import_internal_knowledge(conn, [row], dry_run=False)

    assert first.imported_items == 1
    assert second.imported_items == 1
    assert conn.execute("SELECT COUNT(*) AS count FROM knowledge_items WHERE item_type = 'hospital_program'").fetchone()["count"] == 1


def test_load_internal_knowledge_rows_reads_csv() -> None:
    path = Path("data/imports/.test_internal_loader.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_text(
            "source_id,document_type,title,body,patient_answer_allowed,needs_review,internal_only,source_file,last_updated\n"
            "s1,hospital_internal,T,B,true,true,false,file.md,2026-06-29\n",
            encoding="utf-8",
        )

        rows = load_internal_knowledge_rows(path)

        assert len(rows) == 1
        assert rows[0].row_number == 2
        assert rows[0].values["source_id"] == "s1"
    finally:
        path.unlink(missing_ok=True)
