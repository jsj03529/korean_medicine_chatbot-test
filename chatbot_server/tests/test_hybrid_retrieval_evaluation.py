from __future__ import annotations

from pathlib import Path

from admission_chatbot.answer_evaluation import judgement_from_payload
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
