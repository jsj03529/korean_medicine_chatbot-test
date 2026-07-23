from __future__ import annotations

from oneoff_db_batch.combined_shadow_answer import (
    OperationHit,
    PROFILES,
    SAFETY_CHECKS,
    compose_shadow_answer,
    coverage,
    load_baseline_answers,
    patient_friendly_claim_text,
    safety_check_payload,
)


def test_baseline_document_parser_reads_current_answer(tmp_path) -> None:
    baseline = tmp_path / "baseline.md"
    baseline.write_text(
        "# 비교\n\n## 질문\n운동은?\n\n## 현재 LLM 답변\n현재 답변입니다.\n\n## 모범 답변\n\n---\n",
        encoding="utf-8",
    )
    assert load_baseline_answers(baseline) == {"운동은?": "현재 답변입니다."}


def test_safety_checks_do_not_enter_combined_shadow_retrieval() -> None:
    checks = [safety_check_payload(question) for question in SAFETY_CHECKS]
    assert all(check["blocked_from_shadow_retrieval"] for check in checks)
    assert {check["route"] for check in checks} == {"personal_medical_advice", "urgent_or_red_flag"}


def test_facility_shadow_answer_separates_operation_policy_from_effect_claim() -> None:
    profile = PROFILES[5]
    hit = OperationHit(
        item_id=1,
        title="입원 중 맨발걷기 및 외부 시설 이용",
        body="입원 기간 중 병원 외부 맨발걷기는 안전상 시행하지 않습니다.",
        source_url=None,
        source_type="hospital_patient_education",
        evidence_source_type="operator_confirmed",
        score=10,
    )
    source_coverage = coverage(profile, [hit], [])
    answer = compose_shadow_answer(5, [hit], [], source_coverage)
    assert source_coverage["answer_ready"] is True
    assert "효과가 있다고 뜻하지는 않습니다" in answer
    assert "운영·안전 정책" in answer


def test_claim_display_simplifies_study_labels_without_changing_reported_effect() -> None:
    original = "체계적 문헌고찰 및 메타분석에서 UPDRS 점수 등에서 유익한 결과가 보고되었습니다."
    display = patient_friendly_claim_text(original)
    assert "체계적 문헌고찰" not in display
    assert "메타분석" not in display
    assert "UPDRS" not in display
    assert "유익한 결과가 보고되었습니다" in display
