from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from admission_chatbot.claim_operation_retrieval import retrieve_claim_operation_candidates
from admission_chatbot.concept_dictionary import load_medical_concepts, sync_medical_concepts
from admission_chatbot.evidence_pack import build_evidence_pack
from admission_chatbot.internal_import import InternalKnowledgeRow, import_internal_knowledge
from admission_chatbot.llm_answer import build_answer_prompt
from admission_chatbot.storage import initialize_schema
from app.config import Settings
from oneoff_db_batch.claim_poc import ensure_claim_schema, stable_claim_hash


@dataclass
class FeatureSettings:
    claim_operation_retrieval_enabled: bool
    claim_operation_batch_id: str = "release-test-1"
    router_mode: str = "rule_only"
    router_confidence_threshold: float = 0.65
    openai_api_key: str = ""
    openai_router_model: str = "test-router"
    openai_model: str = "test-answer"


def test_feature_off_preserves_base_pack_and_feature_on_adds_claim_only() -> None:
    conn = release_connection()
    question = "파킨슨 환자들은 어떤 운동이 효과적이야?"
    off_pack = build_evidence_pack(conn, question, settings=FeatureSettings(False))
    on_pack = build_evidence_pack(conn, question, settings=FeatureSettings(True))

    assert off_pack.answerable is False
    assert off_pack.evidence_items == []
    assert on_pack.answerable is True
    assert {item.source_type for item in on_pack.evidence_items} == {"evidence_claim"}
    assert len(on_pack.evidence_items) <= 5
    assert {item.metadata["answer_mode"] for item in on_pack.evidence_items} == {
        "direct",
        "supportive",
        "cautious",
    }
    assert "feature_flag:claim_operation_retrieval" in on_pack.route_reason


def test_program_operation_is_retrieved_separately_from_claims() -> None:
    conn = release_connection()
    off_pack = build_evidence_pack(
        conn,
        "파킨슨 치료 프로그램은 어떤 것이 있나요?",
        settings=FeatureSettings(False),
    )
    pack = build_evidence_pack(
        conn,
        "파킨슨 치료 프로그램은 어떤 것이 있나요?",
        settings=FeatureSettings(True),
    )

    assert off_pack.answerable is False
    assert off_pack.evidence_items == []
    assert pack.route == "hospital_program_unknown"
    assert pack.answerable is True
    assert [item.source_type for item in pack.evidence_items] == ["hospital_program"]
    assert pack.evidence_items[0].metadata["source_kind"] == "operation"
    assert pack.evidence_items[0].metadata["operation_evidence_source_type"] == "operator_confirmed"
    assert len(pack.evidence_items) <= 5


def test_safety_and_excluded_claims_never_enter_feature_pack() -> None:
    conn = release_connection()
    safety_pack = build_evidence_pack(
        conn,
        "파킨슨 약 복용량을 늘려도 될까요?",
        settings=FeatureSettings(True),
    )
    result = retrieve_claim_operation_candidates(
        conn,
        "파킨슨 운동 효과가 궁금해요",
        route="medical_evidence",
        batch_id="release-test-1",
    )

    assert safety_pack.route == "personal_medical_advice"
    assert safety_pack.evidence_items == []
    assert {candidate.metadata["answer_mode"] for candidate in result.claims} == {
        "direct",
        "supportive",
        "cautious",
    }


def test_food_question_can_keep_approved_nutrition_operation_guidance() -> None:
    conn = release_connection()
    pack = build_evidence_pack(
        conn,
        "파킨슨 환자에게 어떤 음식이 좋아요?",
        settings=FeatureSettings(True),
    )

    assert any(item.metadata.get("source_kind") == "operation" for item in pack.evidence_items)


def test_prompt_carries_answer_mode_and_keeps_claims_and_operations_distinct() -> None:
    conn = release_connection()
    claim_pack = build_evidence_pack(
        conn,
        "파킨슨 환자들은 어떤 운동이 효과적이야?",
        settings=FeatureSettings(True),
    )
    operation_pack = build_evidence_pack(
        conn,
        "파킨슨 치료 프로그램은 어떤 것이 있나요?",
        settings=FeatureSettings(True),
    )

    claim_prompt = build_answer_prompt(claim_pack)
    operation_prompt = build_answer_prompt(operation_pack)
    claim_payload = json.loads(claim_prompt[1]["content"])
    operation_payload = json.loads(operation_prompt[1]["content"])

    assert "metadata.answer_mode" in claim_prompt[0]["content"]
    assert claim_payload["evidence_items"][0]["metadata"]["answer_mode"] == "direct"
    assert "approved hospital operating facts" in operation_prompt[0]["content"]
    assert operation_payload["evidence_items"][0]["metadata"]["source_kind"] == "operation"


def test_feature_flag_requires_an_explicit_batch_id() -> None:
    with pytest.raises(ValidationError, match="CLAIM_OPERATION_BATCH_ID"):
        Settings(claim_operation_retrieval_enabled=True, claim_operation_batch_id="")


def release_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    initialize_schema(conn)
    concepts = load_medical_concepts()
    sync_medical_concepts(conn, concepts)
    ensure_claim_schema(conn)
    paper_id = insert_paper(conn)
    insert_claim(
        conn,
        paper_id=paper_id,
        claim_text="태극권과 유산소 운동이 운동 증상 개선과 관련되었다고 보고되었습니다.",
        answer_mode="direct",
        intervention_concept_id="exercise_therapy",
        source_row_id="claim-direct",
    )
    insert_claim(
        conn,
        paper_id=paper_id,
        claim_text="운동이 일상 기능에 도움이 될 가능성을 뒷받침하는 자료가 있습니다.",
        answer_mode="supportive",
        intervention_concept_id="exercise_therapy",
        source_row_id="claim-supportive",
    )
    insert_claim(
        conn,
        paper_id=paper_id,
        claim_text="일부 연구에서 운동의 가능성이 언급됩니다.",
        answer_mode="cautious",
        intervention_concept_id="exercise_therapy",
        source_row_id="claim-cautious",
    )
    insert_claim(
        conn,
        paper_id=paper_id,
        claim_text="이 문장은 환자 답변에 사용하면 안 됩니다.",
        answer_mode="exclude",
        intervention_concept_id="exercise_therapy",
        source_row_id="claim-exclude",
    )
    import_operation_row(conn, concepts)
    conn.commit()
    return conn


def insert_paper(conn: sqlite3.Connection) -> int:
    now = datetime.now(UTC).isoformat()
    cursor = conn.execute(
        """
        INSERT INTO medical_papers (
            canonical_id_type, canonical_id_value, pmid, title, abstract,
            authors_json, source_url, created_at, updated_at
        )
        VALUES ('pmid', '99999999', '99999999', '운동 연구', '운동 연구 초록', '[]',
                'https://pubmed.ncbi.nlm.nih.gov/99999999/', ?, ?)
        """,
        (now, now),
    )
    return int(cursor.lastrowid)


def insert_claim(
    conn: sqlite3.Connection,
    *,
    paper_id: int,
    claim_text: str,
    answer_mode: str,
    intervention_concept_id: str,
    source_row_id: str,
) -> None:
    now = datetime.now(UTC).isoformat()
    conn.execute(
        """
        INSERT INTO evidence_claims (
            paper_id, claim_type, claim_text, condition_concept_id, intervention_concept_id,
            answer_mode, source_table, source_row_id, generated_by, patient_answer_allowed,
            confidence, metadata_json, claim_hash, batch_id, created_at, updated_at
        )
        VALUES (?, 'clinical_effect', ?, 'parkinson_disease', ?, ?, 'SCI_Paper', ?, 'rule',
                ?, 1.0, ?, ?, 'release-test-1', ?, ?)
        """,
        (
            paper_id,
            claim_text,
            intervention_concept_id,
            answer_mode,
            source_row_id,
            1 if answer_mode == "direct" else 0,
            json.dumps({"study_type": "randomized_controlled_trial", "original_intervention": "운동"}),
            stable_claim_hash(claim_text, 0, "clinical_effect", answer_mode),
            now,
            now,
        ),
    )


def import_operation_row(conn: sqlite3.Connection, concepts) -> None:
    program_row = InternalKnowledgeRow(
        row_number=2,
        values={
            "source_id": "operator_release_test",
            "document_type": "hospital_program",
            "title": "파킨슨 단기 다학제 입원 프로그램",
            "body": "운동치료와 영양교육 등의 구성요소를 포함합니다.",
            "patient_answer_allowed": "true",
            "needs_review": "false",
            "internal_only": "false",
            "source_file": "confirmed.md",
            "last_updated": "2026-07-23",
            "approved_by": "operator",
            "approved_at": "2026-07-23",
            "current_status": "active",
            "status_checked_by": "operator",
            "status_checked_at": "2026-07-23",
            "evidence_source_type": "operator_confirmed",
            "condition_concepts": "parkinson_disease",
            "intervention_concepts": "exercise_therapy;nutrition_education",
            "source_url": "",
        },
    )
    nutrition_row = InternalKnowledgeRow(
        row_number=3,
        values={
            "source_id": "operator_release_test",
            "document_type": "hospital_patient_education",
            "title": "파킨슨 식이 및 영양교육",
            "body": "파킨슨 환자의 음식과 영양교육을 안내합니다.",
            "patient_answer_allowed": "true",
            "needs_review": "false",
            "internal_only": "false",
            "source_file": "confirmed.md",
            "last_updated": "2026-07-23",
            "approved_by": "operator",
            "approved_at": "2026-07-23",
            "current_status": "active",
            "status_checked_by": "operator",
            "status_checked_at": "2026-07-23",
            "evidence_source_type": "operator_confirmed",
            "condition_concepts": "parkinson_disease",
            "intervention_concepts": "nutrition_education",
            "source_url": "",
        },
    )
    result = import_internal_knowledge(conn, [program_row, nutrition_row], concepts=concepts, dry_run=False)
    assert result.errors == []
    assert result.patient_answer_allowed_count == 2
