from __future__ import annotations

from pathlib import Path

import yaml

from admission_chatbot.concept_dictionary import load_medical_concepts
from admission_chatbot.internal_import import (
    InternalKnowledgeRow,
    import_internal_knowledge,
    load_internal_knowledge_rows,
    validate_internal_row,
)


ROOT = Path(__file__).resolve().parents[1]


def test_public_web_seed_is_valid_and_patient_answer_eligible() -> None:
    concepts = load_medical_concepts()
    rows = load_internal_knowledge_rows(
        ROOT / "data" / "imports" / "templates" / "patient_operation_public_web_seed.csv"
    )
    result = import_internal_knowledge(None, rows, concepts=concepts, dry_run=True)
    assert result.read_rows == 6
    assert result.imported_items == 6
    assert result.errors == []
    assert result.patient_answer_allowed_count == 6
    assert all(row.values["source_url"].startswith("https://") for row in rows)
    assert all("공개 페이지 확인일" in row.values["notes"] for row in rows)


def test_operator_confirmed_seed_is_patient_answer_eligible() -> None:
    concepts = load_medical_concepts()
    rows = load_internal_knowledge_rows(
        ROOT / "data" / "imports" / "templates" / "patient_operation_operator_seed.csv"
    )
    result = import_internal_knowledge(None, rows, concepts=concepts, dry_run=True)
    assert result.read_rows == 6
    assert result.imported_items == 6
    assert result.errors == []
    assert result.patient_answer_allowed_count == 6
    assert result.needs_review_count == 0
    by_title = {row.values["title"]: row.values for row in rows}
    assert by_title["파킨슨 단기 다학제 입원 프로그램"]["intervention_concepts"] == (
        "exercise_therapy;art_therapy;psychotherapy;nutrition_education"
    )
    assert by_title["입원 중 맨발걷기 및 외부 시설 이용"]["intervention_concepts"] == "exercise_therapy"
    assert by_title["파킨슨 식이 및 영양교육"]["intervention_concepts"] == "nutrition_education"
    assert all(not row.values["source_url"] for row in rows)


def test_operation_template_keeps_concepts_out_of_source_url() -> None:
    rows = load_internal_knowledge_rows(
        ROOT / "data" / "imports" / "templates" / "patient_operation_knowledge_template.csv"
    )
    by_title = {row.values["title"]: row.values for row in rows}
    assert by_title["시설 이용 및 맨발걷기 정책 [근거 필요]"]["intervention_concepts"] == "exercise_therapy"
    assert by_title["파킨슨 식이 및 영양교육 안내 [근거 필요]"]["intervention_concepts"] == "nutrition_education"
    assert by_title["파킨슨 프로그램 구성요소 [근거 필요]"]["intervention_concepts"] == (
        "mars_pd_exercise;nutrition_education"
    )
    assert all(not row.values["source_url"] for row in rows)


def test_import_validation_rejects_concept_id_list_in_source_url() -> None:
    concepts = load_medical_concepts()
    source = load_internal_knowledge_rows(
        ROOT / "data" / "imports" / "templates" / "patient_operation_operator_seed.csv"
    )[1]
    invalid_values = dict(source.values)
    invalid_values["intervention_concepts"] = ""
    invalid_values["source_url"] = "exercise_therapy;art_therapy;psychotherapy;nutrition_education"
    errors = validate_internal_row(
        InternalKnowledgeRow(row_number=source.row_number, values=invalid_values),
        concepts,
    )
    assert "invalid_source_url" in errors


def test_service_term_mapping_only_targets_known_concepts() -> None:
    payload = yaml.safe_load(
        (ROOT / "configs" / "hospital_service_term_mappings.yaml").read_text(encoding="utf-8")
    )
    known_ids = {concept.concept_id for concept in load_medical_concepts()}
    mapped_ids = {row["concept_id"] for row in payload["exact_mappings"]}
    assert mapped_ids.issubset(known_ids)
    assert "기억력 저하" in payload["needs_concept_or_policy"]
