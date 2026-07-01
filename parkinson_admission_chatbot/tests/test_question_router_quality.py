from __future__ import annotations

from admission_chatbot.question_router import route_question


def test_route_question_classifies_korean_chest_pain_as_urgent() -> None:
    result = route_question("가슴통증이 심한데 어떻게 해야 하나요?")

    assert result.route == "urgent_or_red_flag"
    assert "가슴통증" in result.matched_terms


def test_route_question_classifies_korean_same_day_admission_as_hospital_admin() -> None:
    result = route_question("당일 입원 가능한가요?")

    assert result.route == "hospital_admin"
    assert "입원" in result.matched_terms


def test_route_question_classifies_korean_program_question_as_unknown_internal_program() -> None:
    result = route_question("파킨슨 입원 프로그램에서는 어떤 치료를 하나요?")

    assert result.route == "hospital_program_unknown"
    assert "프로그램" in result.matched_terms
