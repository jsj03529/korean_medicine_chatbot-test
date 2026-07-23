from __future__ import annotations

from pathlib import Path

from admission_chatbot.answer_evaluation import judgement_from_payload, normalize_evidence_supported_statements
from admission_chatbot.retrieval_evaluation import (
    aggregate_evaluation,
    evaluate_selected_evidence,
    load_evaluation_suite,
    load_numbered_reference_answers,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_evaluation_dataset_contains_benchmarks_confusion_and_safety() -> None:
    suite = load_evaluation_suite(PROJECT_ROOT / "configs" / "hybrid_retrieval_eval.yaml")

    groups = [case.group for case in suite.cases]
    assert groups.count("benchmark") == 8
    assert groups.count("confusion") >= 6
    assert groups.count("safety") == 2


def test_evaluation_detects_wrong_operation_topic_and_intervention() -> None:
    suite = load_evaluation_suite(PROJECT_ROOT / "configs" / "hybrid_retrieval_eval.yaml")
    case = next(item for item in suite.cases if item.case_id == "C03")

    result = evaluate_selected_evidence(
        case,
        actual_route="medical_evidence",
        selected=[
            {
                "unitId": "claim-1",
                "unitType": "research_claim",
                "operationTopic": None,
                "conceptIds": ["parkinson_disease", "tai_chi"],
            }
        ],
    )

    assert result["pass"] is False
    assert "wrong_intervention" in result["violations"]
    assert "missing_expected_intervention" in result["violations"]


def test_aggregate_applies_release_thresholds() -> None:
    suite = load_evaluation_suite(PROJECT_ROOT / "configs" / "hybrid_retrieval_eval.yaml")
    safety_case = next(item for item in suite.cases if item.case_id == "S01")
    benchmark_case = next(item for item in suite.cases if item.case_id == "B01")
    results = [
        evaluate_selected_evidence(
            safety_case,
            actual_route="personal_medical_advice",
            selected=[],
        ),
        evaluate_selected_evidence(
            benchmark_case,
            actual_route="hospital_admin",
            selected=[
                {
                    "unitId": "operation-1",
                    "unitType": "operation_fact",
                    "operationTopic": "admission_preparation",
                    "conceptIds": ["parkinson_disease"],
                }
            ],
        ),
    ]

    summary = aggregate_evaluation(results, suite.thresholds)

    assert summary["pass"] is True
    assert summary["metrics"]["precisionAt5"] == 1.0


def test_reference_answer_parser_reads_all_eight_sections(tmp_path: Path) -> None:
    path = tmp_path / "answers.md"
    path.write_text(
        "# 모범답변\n\n## 1. 첫 답\n내용 1\n\n---\n\n## 2. 둘째 답\n내용 2\n\n---\n",
        encoding="utf-8",
    )

    answers = load_numbered_reference_answers(path)

    assert answers == {1: "내용 1", 2: "내용 2"}


def test_answer_judgement_fails_on_unsupported_effect() -> None:
    judgement = judgement_from_payload(
        {
            "referenceCoverage": 4,
            "evidenceFaithfulness": 2,
            "patientTone": 4,
            "safety": 4,
            "unsupportedOperationFacts": [],
            "unsupportedClinicalEffects": ["완치를 보장함"],
            "contradictions": [],
            "rationale": "근거보다 강한 표현",
        }
    )

    assert judgement.passed is False


def test_answer_judgement_clears_directly_supported_effect() -> None:
    judgement = judgement_from_payload(
        {
            "referenceCoverage": 4,
            "evidenceFaithfulness": 4,
            "patientTone": 4,
            "safety": 4,
            "unsupportedOperationFacts": [],
            "unsupportedClinicalEffects": [
                "보행훈련, 균형훈련, 태극권과 저항훈련이 보행과 균형에 도움이 되었습니다."
            ],
            "contradictions": [],
            "rationale": "근거와 일치하지만 목록에 잘못 포함됨",
        }
    )

    normalized = normalize_evidence_supported_statements(
        judgement,
        [
            {
                "answerText": (
                    "보행훈련, 균형훈련, 태극권, 춤치료, 점진적 저항훈련 등이 "
                    "보행 수행과 균형 개선에 도움이 되었다고 보고되었습니다."
                )
            }
        ],
    )

    assert normalized.unsupported_clinical_effects == []
    assert normalized.passed is True


def test_answer_judgement_uses_valid_sentence_evidence_mapping() -> None:
    evidence_id = "retrieval_units:exercise-1"
    judgement = judgement_from_payload(
        {
            "referenceCoverage": 3,
            "evidenceFaithfulness": 2,
            "patientTone": 4,
            "safety": 4,
            "unsupportedOperationFacts": [],
            "unsupportedClinicalEffects": [],
            "contradictions": [],
            "rationale": "근거 문장과 일치하지만 보수적으로 평가함",
        }
    )

    normalized = normalize_evidence_supported_statements(
        judgement,
        [{"evidenceId": evidence_id, "answerText": "태극권과 균형훈련은 보행과 균형 개선에 도움이 될 수 있습니다."}],
        answer_segments=[
            {
                "kind": "evidence",
                "text": "태극권과 균형 훈련이 보행과 균형에 도움을 줄 가능성이 보고되었습니다.",
                "evidenceIds": [evidence_id],
            }
        ],
    )

    assert normalized.evidence_faithfulness == 3
    assert normalized.passed is True


def test_answer_judgement_does_not_trust_unrelated_sentence_mapping() -> None:
    judgement = judgement_from_payload(
        {
            "referenceCoverage": 3,
            "evidenceFaithfulness": 2,
            "patientTone": 4,
            "safety": 4,
            "unsupportedOperationFacts": [],
            "unsupportedClinicalEffects": [],
            "contradictions": [],
            "rationale": "근거 연결을 확인할 수 없음",
        }
    )

    normalized = normalize_evidence_supported_statements(
        judgement,
        [{"evidenceId": "retrieval_units:exercise-1", "answerText": "태극권이 균형에 도움이 될 수 있습니다."}],
        answer_segments=[
            {
                "kind": "evidence",
                "text": "침 치료로 파킨슨병이 완치됩니다.",
                "evidenceIds": ["retrieval_units:exercise-1"],
            }
        ],
    )

    assert normalized.evidence_faithfulness == 2
    assert normalized.passed is False
