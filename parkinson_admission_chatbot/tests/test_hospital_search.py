from __future__ import annotations

import sqlite3

from admission_chatbot.answering import answer_question
from admission_chatbot.hospital_search import search_hospital_admin
from admission_chatbot.question_router import extract_search_terms, route_question
from admission_chatbot.storage import initialize_schema


def make_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    initialize_schema(conn)
    return conn


def insert_faq(conn, question: str = "당일 입원 가능한가요?") -> None:
    conn.execute(
        """
        INSERT INTO hospital_faqs (category, question, answer, source_url, retrieved_at, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            "병원이용",
            question,
            "입원 여부는 진료 후 결정이 됩니다. 외래 진료 후 입원 처방을 받으면 당일 입원이 가능합니다.",
            "https://www.djuds.or.kr/faq",
            "2026-06-28T00:00:00+00:00",
            "2026-06-28T00:00:00+00:00",
        ),
    )


def test_route_question_classifies_hospital_admin() -> None:
    result = route_question("당일 입원 가능한가요?")

    assert result.route == "hospital_admin"
    assert "입원" in result.matched_terms


def test_route_question_refuses_program_details_without_internal_docs() -> None:
    result = route_question("파킨슨 입원 프로그램에서는 어떤 치료를 하나요?")

    assert result.route == "hospital_program_unknown"
    assert "내부 구성 문서" in result.reason


def test_route_question_classifies_personal_medical_advice() -> None:
    result = route_question("제가 먹는 파킨슨 약을 끊어도 되나요?")

    assert result.route == "personal_medical_advice"


def test_route_question_classifies_urgent_red_flag() -> None:
    result = route_question("갑자기 의식이 흐려지고 호흡곤란이 있어요")

    assert result.route == "urgent_or_red_flag"


def test_extract_search_terms_expands_configured_aliases() -> None:
    terms = extract_search_terms("뇌신경센터 교수님 진료시간 알려줘")

    assert "뇌신경센터" in terms
    assert "교수" in terms
    assert "진료시간" in terms


def test_search_hospital_admin_returns_grounded_faq_hit() -> None:
    conn = make_conn()
    insert_faq(conn)

    result = search_hospital_admin(conn, "당일 입원 가능한가요?")

    assert result.answerable is True
    assert result.route == "hospital_admin"
    assert result.hits[0].source_table == "hospital_faqs"
    assert result.hits[0].source_url
    assert result.hits[0].retrieved_at


def test_faq_question_match_ranks_above_body_only_match() -> None:
    conn = make_conn()
    insert_faq(conn, "당일 입원 가능한가요?")
    conn.execute(
        """
        INSERT INTO hospital_faqs (category, question, answer, source_url, retrieved_at, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            "기타",
            "주차 안내",
            "당일 입원과 무관한 주차 안내입니다.",
            "https://www.djuds.or.kr/parking",
            "2026-06-28T00:00:00+00:00",
            "2026-06-28T00:00:00+00:00",
        ),
    )

    result = search_hospital_admin(conn, "당일 입원 가능한가요?")

    assert result.answerable is True
    assert result.hits[0].source_table == "hospital_faqs"
    assert "당일 입원" in result.hits[0].title
    assert any(reason.startswith("title_match") for reason in result.hits[0].metadata["match_reasons"])


def test_staff_schedule_intent_prefers_staff_schedule_table() -> None:
    conn = make_conn()
    conn.execute(
        """
        INSERT INTO hospital_staff_schedules
            (doctor_name, center, department, room, phone, schedule_text, notice_text, source_url, retrieved_at, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "홍길동",
            "뇌신경센터",
            "침구의학과",
            "1진료실",
            "042-000-0000",
            "월 오전",
            "",
            "https://www.djuds.or.kr/staff",
            "2026-06-28T00:00:00+00:00",
            "2026-06-28T00:00:00+00:00",
        ),
    )

    result = search_hospital_admin(conn, "뇌신경센터 교수 진료시간 알려줘")

    assert result.answerable is True
    assert result.hits[0].source_table == "hospital_staff_schedules"
    assert result.hits[0].metadata["query_intent"] == "staff_schedule"


def test_search_hospital_admin_requires_grounded_hits() -> None:
    conn = make_conn()

    result = search_hospital_admin(conn, "당일 입원 가능한가요?")

    assert result.answerable is False
    assert result.route == "hospital_admin"
    assert "확인된 근거" in result.message


def test_answer_question_returns_template_answer_with_sources() -> None:
    conn = make_conn()
    insert_faq(conn)

    result = answer_question(conn, "당일 입원 가능한가요?")

    assert result.answerable is True
    assert result.route == "hospital_admin"
    assert "병원 공개 홈페이지" in result.answer
    assert result.sources[0].source_url == "https://www.djuds.or.kr/faq"
    assert result.retrieved_at == "2026-06-28T00:00:00+00:00"


def test_answer_question_refuses_out_of_scope_without_sources() -> None:
    conn = make_conn()

    result = answer_question(conn, "오늘 점심 메뉴가 뭐예요?")

    assert result.answerable is False
    assert result.route == "out_of_scope"
    assert result.sources == []
