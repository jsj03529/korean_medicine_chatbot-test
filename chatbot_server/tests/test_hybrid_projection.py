from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from admission_chatbot.concept_dictionary import load_medical_concepts
from admission_chatbot.internal_import import InternalKnowledgeRow
from admission_chatbot.retrieval_contract import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from admission_chatbot.storage import initialize_schema
from oneoff_db_batch.claim_poc import ensure_claim_schema, stable_claim_hash
from oneoff_db_batch.hybrid_projection import (
    embed_bundle,
    new_bundle,
    project_curated_answers,
    project_operation_rows,
    project_sqlite_claims,
    projection_report,
)


def test_hybrid_migration_fixes_embedding_contract_and_atomic_activation() -> None:
    migration = (Path(__file__).resolve().parents[1] / "migrations" / "002_hybrid_retrieval.sql").read_text(encoding="utf-8")

    assert "create extension if not exists vector" in migration
    assert "create extension if not exists pg_trgm" in migration
    assert "embedding extensions.vector(1536)" in migration
    assert "where status = 'active'" in migration
    assert "create table if not exists retrieval_shadow_runs" in migration
    assert "create or replace function activate_retrieval_build" in migration
    assert migration.index("set status = 'retired'") < migration.index("set status = 'active'")


def test_v2_migration_adds_guidance_facets_and_curated_overlay() -> None:
    migration = (Path(__file__).resolve().parents[1] / "migrations" / "003_supabase_v2_pipeline.sql").read_text(encoding="utf-8")

    assert "patient_guidance" in migration
    assert "create table if not exists retrieval_unit_facets" in migration
    assert "create table if not exists curated_answer_units" in migration
    assert "embedding extensions.vector(1536) not null" in migration
    assert "target_status not in ('shadow', 'retired')" in migration


def test_projection_is_deterministic_and_keeps_sources_typed() -> None:
    first = fixture_bundle()
    second = fixture_bundle()
    known_ids = {concept.concept_id for concept in load_medical_concepts()}
    first_report = projection_report(first, known_concept_ids=known_ids, require_embeddings=False)
    second_report = projection_report(second, known_concept_ids=known_ids, require_embeddings=False)

    assert first_report["integrity"]["ok"] is True
    assert first_report == second_report
    assert [unit.id for unit in first.units] == [unit.id for unit in second.units]
    assert [unit.content_hash for unit in first.units] == [unit.content_hash for unit in second.units]
    assert first_report["statistics"]["documents"] == 3
    assert first_report["statistics"]["unit_types"] == {
        "curated_answer": 1,
        "patient_guidance": 2,
        "research_claim": 1,
    }
    assert {unit.unit_type for unit in first.units if unit.active} == {
        "curated_answer",
        "patient_guidance",
        "research_claim",
    }
    assert all(unit.answer_mode != "exclude" for unit in first.units)
    assert not any("claim-exclude" in unit.external_key for unit in first.units)


def test_operation_projection_uses_parent_child_units_and_stable_topics() -> None:
    bundle = fixture_bundle()
    operation_units = [unit for unit in bundle.units if unit.unit_type == "patient_guidance"]
    parent = next(unit for unit in operation_units if not unit.active)
    children = [unit for unit in operation_units if unit.active]

    assert parent.operation_topic == "nutrition_education"
    assert parent.patient_answer_allowed is False
    assert len(children) == 2
    assert {unit.parent_unit_id for unit in children} == {parent.id}
    assert all(unit.answer_text == parent.answer_text for unit in children)


def test_content_change_keeps_unit_identity_but_changes_hash() -> None:
    original = fixture_bundle(curated_answer="현재 모범답안입니다.")
    changed = fixture_bundle(curated_answer="수정된 모범답안입니다.")
    original_unit = next(unit for unit in original.units if unit.external_key.endswith(":question"))
    changed_unit = next(unit for unit in changed.units if unit.external_key.endswith(":question"))

    assert original_unit.id == changed_unit.id
    assert original_unit.content_hash != changed_unit.content_hash


def test_embedding_projection_embeds_only_active_patient_units() -> None:
    bundle = fixture_bundle()
    embedded = embed_bundle(bundle, FakeEmbeddingProvider(), batch_size=2)
    known_ids = {concept.concept_id for concept in load_medical_concepts()}
    report = projection_report(embedded, known_concept_ids=known_ids, require_embeddings=True)

    assert report["integrity"]["ok"] is True
    assert report["statistics"]["units_embedded"] == report["statistics"]["units_active"]
    assert report["statistics"]["facet_links"] == len(set(embedded.facets))
    assert all(
        (unit.embedding is not None) == (unit.active and unit.patient_answer_allowed)
        for unit in embedded.units
    )


def test_claim_projection_infers_named_intervention_from_claim_text() -> None:
    conn = fixture_sqlite()
    row = conn.execute("select id from medical_papers limit 1").fetchone()
    insert_claim(
        conn,
        int(row[0]),
        "봉침 치료가 파킨슨병의 운동 증상 개선과 관련되었습니다.",
        "supportive",
        "claim-bee-venom",
        intervention_concept_id="acupuncture",
    )
    conn.commit()
    bundle = new_bundle("hybrid-bee-venom-test")

    project_sqlite_claims(bundle, conn, batch_id="claim-batch-1", concepts=load_medical_concepts())

    unit = next(item for item in bundle.units if item.external_key.endswith("claim-bee-venom"))
    unit_concepts = {
        link.concept_id
        for link in bundle.concepts
        if link.unit_id == unit.id and link.role == "intervention"
    }
    assert "acupuncture" in unit_concepts
    assert "bee_venom_acupuncture" in unit_concepts
    assert "bee_venom_acupuncture" in unit.metadata["intervention_concept_ids"]


def test_claim_projection_does_not_treat_motor_function_as_exercise_intervention() -> None:
    conn = fixture_sqlite()
    row = conn.execute("select id from medical_papers limit 1").fetchone()
    insert_claim(
        conn,
        int(row[0]),
        "침 치료 후 파킨슨병 환자의 운동 기능이 개선되었습니다.",
        "supportive",
        "claim-acupuncture-motor-function",
        intervention_concept_id="acupuncture",
    )
    conn.commit()
    bundle = new_bundle("hybrid-motor-function-test")

    project_sqlite_claims(bundle, conn, batch_id="claim-batch-1", concepts=load_medical_concepts())

    unit = next(item for item in bundle.units if item.external_key.endswith("claim-acupuncture-motor-function"))
    interventions = {
        link.concept_id
        for link in bundle.concepts
        if link.unit_id == unit.id and link.role == "intervention"
    }
    assert "acupuncture" in interventions
    assert "exercise_therapy" not in interventions


def test_claim_projection_infers_specific_electroacupuncture_intervention() -> None:
    conn = fixture_sqlite()
    row = conn.execute("select id from medical_papers limit 1").fetchone()
    insert_claim(
        conn,
        int(row[0]),
        "전침 치료가 파킨슨병의 운동 증상 개선과 관련되었습니다.",
        "supportive",
        "claim-electroacupuncture",
        intervention_concept_id="acupuncture",
    )
    conn.commit()
    bundle = new_bundle("hybrid-electroacupuncture-test")

    project_sqlite_claims(bundle, conn, batch_id="claim-batch-1", concepts=load_medical_concepts())

    unit = next(item for item in bundle.units if item.external_key.endswith("claim-electroacupuncture"))
    interventions = {
        link.concept_id
        for link in bundle.concepts
        if link.unit_id == unit.id and link.role == "intervention"
    }
    assert "electroacupuncture" in interventions


class FakeEmbeddingProvider:
    model = EMBEDDING_MODEL
    dimensions = EMBEDDING_DIMENSIONS

    def embed(self, texts):
        return [
            [float((index + 1) % 7) / 7.0] * EMBEDDING_DIMENSIONS
            for index, _ in enumerate(texts)
        ]


def fixture_bundle(*, curated_answer: str = "현재 모범답안입니다."):
    conn = fixture_sqlite()
    bundle = new_bundle("hybrid-test-v1")
    concepts = load_medical_concepts()
    project_sqlite_claims(bundle, conn, batch_id="claim-batch-1", concepts=concepts)
    project_operation_rows(bundle, [operation_row()])
    project_curated_answers(
        bundle,
        [
            {
                "id": "11111111-1111-1111-1111-111111111111",
                "question_id": "22222222-2222-2222-2222-222222222222",
                "generalized_question": "파킨슨 환자는 어떤 운동을 하나요?",
                "generalized_answer": curated_answer,
                "alternative_questions": ["운동 뭐가 좋아요?"],
                "approved_by": "33333333-3333-3333-3333-333333333333",
                "approved_at": "2026-07-23T00:00:00+00:00",
                "original_question": "운동은요?",
                "category": "parkinson",
            }
        ],
        concepts=concepts,
    )
    conn.close()
    return bundle


def fixture_sqlite() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    initialize_schema(conn)
    ensure_claim_schema(conn)
    now = datetime.now(UTC).isoformat()
    cursor = conn.execute(
        """
        INSERT INTO medical_papers (
            canonical_id_type, canonical_id_value, pmid, title, abstract,
            authors_json, source_url, publication_year, created_at, updated_at
        ) VALUES ('pmid', '99999999', '99999999', '파킨슨 운동 연구', '운동 연구 초록',
                  '[]', 'https://pubmed.ncbi.nlm.nih.gov/99999999/', 2025, ?, ?)
        """,
        (now, now),
    )
    paper_id = int(cursor.lastrowid)
    insert_claim(conn, paper_id, "운동이 운동기능 개선과 관련되었습니다.", "direct", "claim-direct")
    insert_claim(conn, paper_id, "답변에 사용하지 않는 동물연구입니다.", "exclude", "claim-exclude")
    conn.commit()
    return conn


def insert_claim(
    conn: sqlite3.Connection,
    paper_id: int,
    text: str,
    answer_mode: str,
    source_row_id: str,
    *,
    intervention_concept_id: str = "exercise_therapy",
) -> None:
    now = datetime.now(UTC).isoformat()
    conn.execute(
        """
        INSERT INTO evidence_claims (
            paper_id, claim_type, claim_text, condition_concept_id, intervention_concept_id,
            answer_mode, source_table, source_row_id, generated_by, patient_answer_allowed,
            confidence, metadata_json, claim_hash, batch_id, created_at, updated_at
        ) VALUES (?, 'clinical_effect', ?, 'parkinson_disease', ?, ?,
                  'SCI_Paper', ?, 'rule', ?, 1.0, ?, ?, 'claim-batch-1', ?, ?)
        """,
        (
            paper_id,
            text,
            intervention_concept_id,
            answer_mode,
            source_row_id,
            0 if answer_mode == "exclude" else 1,
            json.dumps(
                {
                    "condition_concept_ids": ["parkinson_disease"],
                    "intervention_concept_ids": [intervention_concept_id],
                    "original_intervention": "봉침" if "봉침" in text else "운동",
                },
                ensure_ascii=False,
            ),
            stable_claim_hash(text, 0, "clinical_effect", answer_mode),
            now,
            now,
        ),
    )


def operation_row() -> InternalKnowledgeRow:
    return InternalKnowledgeRow(
        row_number=2,
        values={
            "source_id": "operator_test",
            "document_type": "hospital_patient_education",
            "title": "파킨슨 식이 및 영양교육",
            "body": "식이섬유 섭취를 안내합니다. 영양교육은 입원 문의 시 확인합니다.",
            "patient_answer_allowed": "true",
            "needs_review": "false",
            "internal_only": "false",
            "source_file": "confirmed.md",
            "last_updated": "2026-07-23",
            "department": "영양팀",
            "doctor_name": "",
            "program_name": "파킨슨 프로그램",
            "approved_by": "operator",
            "approved_at": "2026-07-23",
            "current_status": "active",
            "status_checked_by": "operator",
            "status_checked_at": "2026-07-23",
            "evidence_source_type": "operator_confirmed",
            "source_section": "식이/영양교육",
            "source_page": "",
            "answer_caution": "개별 식단을 처방하지 말 것",
            "condition_concepts": "parkinson_disease",
            "symptom_concepts": "",
            "intervention_concepts": "nutrition_education",
            "source_url": "",
            "notes": "test",
        },
    )
