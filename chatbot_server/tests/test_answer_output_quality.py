from __future__ import annotations

from admission_chatbot.llm_answer import sanitize_patient_answer
from admission_chatbot.question_router import route_question


def test_patient_answer_removes_source_markers_and_internal_terms() -> None:
    answer = "현재 KB 근거로는 도움이 될 수 있습니다 [1]. 추가 자료도 있습니다 [2, 3]."

    cleaned = sanitize_patient_answer(answer)

    assert "[1]" not in cleaned
    assert "[2, 3]" not in cleaned
    assert "현재 KB" not in cleaned
    assert "현재 확인된 자료" in cleaned


def test_casual_early_redosing_question_is_medication_safety() -> None:
    decision = route_question("약효 떨어지기 전에 미리 또 먹으면 안됨?")

    assert decision.route == "personal_medical_advice"
