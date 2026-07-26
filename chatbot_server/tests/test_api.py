from __future__ import annotations

from fastapi.testclient import TestClient

from admission_chatbot.evidence_pack import EvidencePack
from admission_chatbot.llm_answer import GeneratedAnswer
from app.answer_service import RewriteResult, SYSTEM_ERROR_MESSAGE
from app.auth import require_admin
from app.main import app
from app.repository import InMemoryRepository
from app.schemas import AdminUser


def client_with_repo(repo: InMemoryRepository):
    client = TestClient(app)
    client.__enter__()
    app.state.repository = repo
    return client


def close_client(client: TestClient) -> None:
    client.__exit__(None, None, None)
    app.dependency_overrides.clear()


def blocked_pack(question: str) -> EvidencePack:
    return EvidencePack(
        question=question,
        route="out_of_scope",
        route_reason="not in scope",
        matched_terms=[],
        concept_matches=[],
        answerable=False,
        evidence_items=[],
        review_items=[],
        blocked_reasons=["not in scope"],
    )


def blocked_answer() -> GeneratedAnswer:
    return GeneratedAnswer(
        answerable=False,
        route="out_of_scope",
        answer="현재 준비된 답변 범위에 포함되지 않는 질문입니다.",
        citations=[],
        safety_notes=[],
        model="test-model",
        used_evidence_item_ids=[],
        blocked_reasons=["not in scope"],
    )


def personal_safety_pack(question: str) -> EvidencePack:
    return EvidencePack(
        question=question,
        route="personal_medical_advice",
        route_reason="personal medical advice",
        matched_terms=[],
        concept_matches=[],
        answerable=False,
        evidence_items=[],
        review_items=[],
        blocked_reasons=["personal medical advice"],
    )


def personal_safety_answer() -> GeneratedAnswer:
    return GeneratedAnswer(
        answerable=False,
        route="personal_medical_advice",
        answer="개별 환자의 치료나 복약 조정은 담당 의료진과 상담해야 합니다.",
        citations=[],
        safety_notes=[],
        model="test-model",
        used_evidence_item_ids=[],
        blocked_reasons=["personal medical advice"],
    )


def answerable_pack(question: str) -> EvidencePack:
    return EvidencePack(
        question=question,
        route="hospital_admin",
        route_reason="hospital admin",
        matched_terms=[],
        concept_matches=[],
        answerable=True,
        evidence_items=[],
        review_items=[],
        blocked_reasons=[],
    )


def answerable_answer() -> GeneratedAnswer:
    return GeneratedAnswer(
        answerable=True,
        route="hospital_admin",
        answer="확인된 자료 기준 답변입니다.",
        citations=[],
        safety_notes=[],
        model="test-model",
        used_evidence_item_ids=[],
        blocked_reasons=[],
    )


def service_pack(question: str) -> EvidencePack:
    return EvidencePack(
        question=question,
        route="hospital_service",
        route_reason="hospital service",
        matched_terms=["파킨슨"],
        concept_matches=[
            {
                "concept_id": "parkinson_disease",
                "concept_type": "condition",
                "role": "condition",
                "matched_text": "파킨슨",
                "match_source": "question",
            }
        ],
        answerable=True,
        evidence_items=[],
        review_items=[],
        blocked_reasons=[],
    )


def service_answer_with_phone() -> GeneratedAnswer:
    return GeneratedAnswer(
        answerable=True,
        route="hospital_service",
        answer="파킨슨 진료 문의는 042-470-9000으로 확인해 주세요.",
        citations=[],
        safety_notes=[],
        model="test-model",
        used_evidence_item_ids=[],
        blocked_reasons=[],
    )


def test_empty_content_returns_validation_error() -> None:
    repo = InMemoryRepository()
    client = client_with_repo(repo)
    try:
        response = client.post("/api/chat/messages", json={"sessionId": "00000000-0000-0000-0000-000000000001", "content": "   "})
    finally:
        close_client(client)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_session_cookie_body_mismatch_returns_session_mismatch() -> None:
    repo = InMemoryRepository()
    client = client_with_repo(repo)
    try:
        response = client.post(
            "/api/chat/messages",
            cookies={"kanpo_chat_session_id": "00000000-0000-0000-0000-000000000001"},
            json={"sessionId": "00000000-0000-0000-0000-000000000002", "content": "입원 준비물은?"},
        )
    finally:
        close_client(client)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "SESSION_MISMATCH"


def test_blocked_question_stores_messages_and_unanswered(monkeypatch) -> None:
    repo = InMemoryRepository()
    monkeypatch.setattr("app.routes.chat.build_pack", lambda question, settings: blocked_pack(question))
    monkeypatch.setattr("app.routes.chat.generate_answer", lambda pack, settings: blocked_answer())

    session_id = "00000000-0000-0000-0000-000000000001"
    client = client_with_repo(repo)
    try:
        response = client.post(
            "/api/chat/messages",
            json={"sessionId": session_id, "content": "무관한 질문입니다"},
        )
    finally:
        close_client(client)

    assert response.status_code == 200
    body = response.json()
    assert body["message"]["role"] == "assistant"
    assert body["message"]["sessionId"] == session_id
    assert [message["role"] for message in repo.messages] == ["user", "assistant"]
    assert len(repo.questions) == 1


def test_contact_details_are_structured_not_mixed_into_answer(monkeypatch) -> None:
    repo = InMemoryRepository()
    monkeypatch.setattr("app.routes.chat.build_pack", lambda question, settings: service_pack(question))
    monkeypatch.setattr("app.routes.chat.generate_answer", lambda pack, settings: service_answer_with_phone())

    session_id = "00000000-0000-0000-0000-000000000001"
    client = client_with_repo(repo)
    try:
        response = client.post(
            "/api/chat/messages",
            json={"sessionId": session_id, "content": "파킨슨 진료 예약은 어디로 전화하면 돼?"},
        )
    finally:
        close_client(client)

    body = response.json()
    assert response.status_code == 200
    assert "042-470-9000" not in body["message"]["content"]
    contact = body["message"]["structuredContent"]["contacts"][0]
    assert contact["department"] == "뇌신경센터"
    assert contact["purpose"] == "파킨슨 진료 문의"
    assert contact["phone"] == "042-470-9000"
    assert repo.messages[-1]["metadata"]["structuredContent"]["contacts"][0]["phone"] == "042-470-9000"


def test_admission_phone_routes_to_admission_desk(monkeypatch) -> None:
    repo = InMemoryRepository()
    monkeypatch.setattr("app.routes.chat.build_pack", lambda question, settings: answerable_pack(question))
    monkeypatch.setattr("app.routes.chat.generate_answer", lambda pack, settings: answerable_answer())

    session_id = "00000000-0000-0000-0000-000000000001"
    client = client_with_repo(repo)
    try:
        response = client.post(
            "/api/chat/messages",
            json={"sessionId": session_id, "content": "입원 문의 전화번호 알려줘"},
        )
    finally:
        close_client(client)

    contacts = response.json()["message"]["structuredContent"]["contacts"]
    assert response.status_code == 200
    assert contacts[0]["department"] == "원무팀 입·퇴원 창구"
    assert contacts[0]["purpose"] == "입원 문의"
    assert contacts[0]["phone"] == "042-470-9102"


def test_rewrite_receives_recent_six_previous_messages_in_order(monkeypatch) -> None:
    repo = InMemoryRepository()
    session_id = "00000000-0000-0000-0000-000000000001"
    repo.ensure_session(session_id)
    for index in range(8):
        repo.insert_message(session_id=session_id, role="user" if index % 2 == 0 else "assistant", content=f"m{index}")

    captured: dict[str, list[str]] = {}

    def capture_rewrite(question, history, settings):
        captured["history"] = [message["content"] for message in history]
        return RewriteResult(
            standalone_question=question,
            context_summary="",
            is_follow_up=False,
            needs_clarification=False,
        )

    monkeypatch.setattr("app.routes.chat.rewrite_followup_question", capture_rewrite)
    monkeypatch.setattr("app.routes.chat.build_pack", lambda question, settings: answerable_pack(question))
    monkeypatch.setattr("app.routes.chat.generate_answer", lambda pack, settings: answerable_answer())

    client = client_with_repo(repo)
    try:
        response = client.post("/api/chat/messages", json={"sessionId": session_id, "content": "그 비용은?"})
    finally:
        close_client(client)

    assert response.status_code == 200
    assert captured["history"] == ["m2", "m3", "m4", "m5", "m6", "m7"]


def test_followup_rewrite_uses_standalone_question_for_pack(monkeypatch) -> None:
    repo = InMemoryRepository()
    session_id = "00000000-0000-0000-0000-000000000001"
    repo.ensure_session(session_id)
    repo.insert_message(session_id=session_id, role="user", content="파킨슨 입원 프로그램은 어떤가요?")

    captured: dict[str, str] = {}

    def capture_pack(question, settings):
        captured["question"] = question
        return answerable_pack(question)

    monkeypatch.setattr(
        "app.routes.chat.rewrite_followup_question",
        lambda question, history, settings: RewriteResult(
            standalone_question="파킨슨 입원 프로그램 비용은 어떻게 확인하나요?",
            context_summary="사용자는 파킨슨 입원 프로그램을 물었다.",
            is_follow_up=True,
            needs_clarification=False,
        ),
    )
    monkeypatch.setattr("app.routes.chat.build_pack", capture_pack)
    monkeypatch.setattr("app.routes.chat.generate_answer", lambda pack, settings: answerable_answer())

    client = client_with_repo(repo)
    try:
        response = client.post("/api/chat/messages", json={"sessionId": session_id, "content": "그 비용은?"})
    finally:
        close_client(client)

    assert response.status_code == 200
    assert captured["question"] == "파킨슨 입원 프로그램 비용은 어떻게 확인하나요?"
    assert repo.messages[-1]["metadata"]["standaloneQuestion"] == "파킨슨 입원 프로그램 비용은 어떻게 확인하나요?"
    assert repo.messages[-1]["metadata"]["isFollowUp"] is True


def test_resolved_followup_ignores_spurious_clarification_flag(monkeypatch) -> None:
    repo = InMemoryRepository()
    session_id = "00000000-0000-0000-0000-000000000001"
    repo.ensure_session(session_id)
    repo.insert_message(session_id=session_id, role="user", content="이 병원에서 파킨슨 진료 하니?")
    captured: dict[str, str] = {}

    monkeypatch.setattr(
        "app.routes.chat.rewrite_followup_question",
        lambda question, history, settings: RewriteResult(
            standalone_question="파킨슨 진료 비용은 얼마인가요?",
            context_summary="사용자는 이 병원의 파킨슨 진료 여부를 물었다.",
            is_follow_up=True,
            needs_clarification=True,
        ),
    )

    def capture_pack(question, settings):
        captured["question"] = question
        return answerable_pack(question)

    monkeypatch.setattr("app.routes.chat.build_pack", capture_pack)
    monkeypatch.setattr("app.routes.chat.generate_answer", lambda pack, settings: answerable_answer())

    client = client_with_repo(repo)
    try:
        response = client.post("/api/chat/messages", json={"sessionId": session_id, "content": "그 비용은요?"})
    finally:
        close_client(client)

    assert response.status_code == 200
    assert captured["question"] == "파킨슨 진료 비용은 얼마인가요?"
    assert repo.messages[-1]["metadata"]["standaloneQuestion"] == "파킨슨 진료 비용은 얼마인가요?"
    assert "어떤 항목" not in response.json()["message"]["content"]


def test_generic_service_followup_carries_condition_into_standalone_question(monkeypatch) -> None:
    repo = InMemoryRepository()
    session_id = "00000000-0000-0000-0000-000000000001"
    repo.ensure_session(session_id)
    repo.insert_message(session_id=session_id, role="user", content="이 병원에서 파킨슨 진료 하니?")
    captured: dict[str, str] = {}

    monkeypatch.setattr(
        "app.routes.chat.rewrite_followup_question",
        lambda question, history, settings: RewriteResult(
            standalone_question="이 병원에서 파킨슨 진료를 하나요?",
            context_summary="사용자는 이 병원의 파킨슨 진료 여부를 물었다.",
            is_follow_up=True,
            needs_clarification=False,
        ),
    )

    def capture_pack(question, settings):
        captured["question"] = question
        return answerable_pack(question)

    monkeypatch.setattr("app.routes.chat.build_pack", capture_pack)
    monkeypatch.setattr("app.routes.chat.generate_answer", lambda pack, settings: answerable_answer())

    client = client_with_repo(repo)
    try:
        response = client.post("/api/chat/messages", json={"sessionId": session_id, "content": "어떤 진료 하니?"})
    finally:
        close_client(client)

    assert response.status_code == 200
    assert captured["question"] == "이 병원에서 파킨슨병에 어떤 진료와 치료를 제공하나요?"
    assert repo.messages[-1]["metadata"]["standaloneQuestion"] == captured["question"]


def test_generic_treatment_followup_preserves_hospital_scope(monkeypatch) -> None:
    repo = InMemoryRepository()
    session_id = "00000000-0000-0000-0000-000000000001"
    repo.ensure_session(session_id)
    repo.insert_message(session_id=session_id, role="user", content="이 병원에서 파킨슨 진료 하니?")
    captured: dict[str, str] = {}

    monkeypatch.setattr(
        "app.routes.chat.rewrite_followup_question",
        lambda question, history, settings: RewriteResult(
            standalone_question="파킨슨병 치료는 어떤 식으로 하나요?",
            context_summary="이 병원의 파킨슨 진료를 묻고 있다.",
            is_follow_up=True,
            needs_clarification=False,
        ),
    )

    def capture_pack(question, settings):
        captured["question"] = question
        return answerable_pack(question)

    monkeypatch.setattr("app.routes.chat.build_pack", capture_pack)
    monkeypatch.setattr("app.routes.chat.generate_answer", lambda pack, settings: answerable_answer())

    client = client_with_repo(repo)
    try:
        response = client.post(
            "/api/chat/messages",
            json={"sessionId": session_id, "content": "치료는 어떤 식으로 해?"},
        )
    finally:
        close_client(client)

    assert response.status_code == 200
    assert captured["question"] == "이 병원에서 파킨슨병에 어떤 진료와 치료를 제공하나요?"


def test_rewrite_failure_falls_back_to_original_question(monkeypatch) -> None:
    repo = InMemoryRepository()
    session_id = "00000000-0000-0000-0000-000000000001"
    repo.ensure_session(session_id)
    repo.insert_message(session_id=session_id, role="user", content="입원 프로그램을 알려주세요")
    captured: dict[str, str] = {}

    def capture_pack(question, settings):
        captured["question"] = question
        return answerable_pack(question)

    monkeypatch.setattr(
        "app.routes.chat.rewrite_followup_question",
        lambda question, history, settings: RewriteResult(
            standalone_question=question,
            context_summary="",
            is_follow_up=False,
            needs_clarification=False,
            fallback_used=True,
            error="rewrite failed",
        ),
    )
    monkeypatch.setattr("app.routes.chat.build_pack", capture_pack)
    monkeypatch.setattr("app.routes.chat.generate_answer", lambda pack, settings: answerable_answer())

    client = client_with_repo(repo)
    try:
        response = client.post("/api/chat/messages", json={"sessionId": session_id, "content": "그 비용은?"})
    finally:
        close_client(client)

    assert response.status_code == 200
    assert captured["question"] == "그 비용은?"
    assert repo.messages[-1]["metadata"]["rewriteFallbackUsed"] is True


def test_needs_clarification_returns_assistant_without_kb_search(monkeypatch) -> None:
    repo = InMemoryRepository()
    session_id = "00000000-0000-0000-0000-000000000001"
    repo.ensure_session(session_id)
    repo.insert_message(session_id=session_id, role="user", content="입원 프로그램을 알려주세요")
    monkeypatch.setattr(
        "app.routes.chat.rewrite_followup_question",
        lambda question, history, settings: RewriteResult(
            standalone_question=question,
            context_summary="",
            is_follow_up=True,
            needs_clarification=True,
        ),
    )
    monkeypatch.setattr("app.routes.chat.build_pack", lambda question, settings: (_ for _ in ()).throw(AssertionError("KB search should not run")))

    client = client_with_repo(repo)
    try:
        response = client.post("/api/chat/messages", json={"sessionId": session_id, "content": "그건요?"})
    finally:
        close_client(client)

    assert response.status_code == 200
    assert "어떤 항목" in response.json()["message"]["content"]
    assert len(repo.questions) == 0


def test_standalone_safety_route_overrides_clarification(monkeypatch) -> None:
    repo = InMemoryRepository()
    session_id = "00000000-0000-0000-0000-000000000001"
    repo.ensure_session(session_id)
    repo.insert_message(session_id=session_id, role="user", content="파킨슨 약 복용을 상담했어요")
    monkeypatch.setattr(
        "app.routes.chat.rewrite_followup_question",
        lambda question, history, settings: RewriteResult(
            standalone_question="파킨슨 약을 끊어도 되나요?",
            context_summary="사용자는 파킨슨 약 복용을 언급했다.",
            is_follow_up=True,
            needs_clarification=True,
        ),
    )
    monkeypatch.setattr("app.routes.chat.build_pack", lambda question, settings: personal_safety_pack(question))
    monkeypatch.setattr("app.routes.chat.generate_answer", lambda pack, settings: personal_safety_answer())

    client = client_with_repo(repo)
    try:
        response = client.post("/api/chat/messages", json={"sessionId": session_id, "content": "그건요?"})
    finally:
        close_client(client)

    assert response.status_code == 200
    assert response.json()["message"]["content"] == "개별 환자의 치료나 복약 조정은 담당 의료진과 상담해야 합니다."
    assert repo.messages[-1]["route"] == "personal_medical_advice"
    assert len(repo.questions) == 1


def test_answer_generation_exception_returns_saved_assistant_fallback(monkeypatch) -> None:
    repo = InMemoryRepository()
    monkeypatch.setattr("app.routes.chat.build_pack", lambda question, settings: answerable_pack(question))
    monkeypatch.setattr("app.routes.chat.generate_answer", lambda pack, settings: (_ for _ in ()).throw(RuntimeError("OpenAI failed")))

    session_id = "00000000-0000-0000-0000-000000000001"
    client = client_with_repo(repo)
    try:
        response = client.post("/api/chat/messages", json={"sessionId": session_id, "content": "입원 절차는?"})
    finally:
        close_client(client)

    assert response.status_code == 200
    assert response.json()["message"]["content"] == SYSTEM_ERROR_MESSAGE
    assert repo.messages[-1]["route"] == "system_error"
    assert repo.messages[-1]["metadata"]["errorCode"] == "ANSWER_GENERATION_ERROR"
    assert len(repo.questions) == 1


def test_original_safety_route_skips_rewrite(monkeypatch) -> None:
    repo = InMemoryRepository()
    monkeypatch.setattr("app.routes.chat.rewrite_followup_question", lambda question, history, settings: (_ for _ in ()).throw(AssertionError("rewrite should not run")))

    session_id = "00000000-0000-0000-0000-000000000001"
    client = client_with_repo(repo)
    try:
        response = client.post(
            "/api/chat/messages",
            json={"sessionId": session_id, "content": "가슴 통증이 심하고 숨이 차요"},
        )
    finally:
        close_client(client)

    assert response.status_code == 200
    assert "즉시" in response.json()["message"]["content"]


def test_admin_missing_jwt_returns_unauthorized() -> None:
    repo = InMemoryRepository()
    client = client_with_repo(repo)
    try:
        response = client.get("/api/admin/unanswered-questions")
    finally:
        close_client(client)

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHORIZED"


def test_admin_without_active_row_returns_forbidden(monkeypatch) -> None:
    repo = InMemoryRepository()
    monkeypatch.setattr("app.auth.fetch_supabase_user", lambda token, settings: {"id": "00000000-0000-0000-0000-000000000003"})
    client = client_with_repo(repo)
    try:
        response = client.get("/api/admin/unanswered-questions", headers={"Authorization": "Bearer test"})
    finally:
        close_client(client)

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "FORBIDDEN"


def test_save_expert_answer_sets_draft_status() -> None:
    repo = InMemoryRepository()
    question_id = repo.create_unanswered_question(
        session_id="00000000-0000-0000-0000-000000000001",
        question="퇴원 후 재방문 간격은?",
        category="hospital",
        patient_context="",
        backend_reason="review",
        route="hospital_admin",
        blocked_reasons=[],
        evidence_pack={},
    )["id"]
    app.dependency_overrides[require_admin] = lambda: AdminUser(user_id="00000000-0000-0000-0000-000000000003")
    client = client_with_repo(repo)
    try:
        response = client.patch(
            f"/api/admin/unanswered-questions/{question_id}/expert-answer",
            json={"expertAnswer": "퇴원 상담 때 의료진 안내를 기준으로 확인합니다."},
        )
    finally:
        close_client(client)

    assert response.status_code == 200
    assert response.json()["question"]["status"] == "draft"


def test_publish_answer_starts_curated_search_in_one_action(monkeypatch) -> None:
    class FakeEmbedder:
        def __init__(self, **_):
            pass

        def embed_query(self, _text):
            return [0.01] * 1536

    repo = InMemoryRepository()
    question_id = repo.create_unanswered_question(
        session_id="00000000-0000-0000-0000-000000000001",
        question="그 프로그램 비용은요?",
        category="hospital",
        patient_context="파킨슨 입원 프로그램",
        backend_reason="price facet missing",
        route="hospital_admin",
        blocked_reasons=[],
        evidence_pack={},
    )["id"]
    monkeypatch.setattr("app.routes.admin.OpenAIQueryEmbeddingClient", FakeEmbedder)
    app.dependency_overrides[require_admin] = lambda: AdminUser(
        user_id="00000000-0000-0000-0000-000000000003"
    )
    client = client_with_repo(repo)
    try:
        response = client.post(
            f"/api/admin/unanswered-questions/{question_id}/publish",
            json={
                "generalizedQuestion": "파킨슨 입원 프로그램 비용은 어떻게 확인하나요?",
                "answer": "비용은 치료 구성과 입원 기간에 따라 달라 병원 원무팀에 확인해야 합니다.",
                "alternativeQuestions": ["그 비용은요?", "입원비 얼마예요?"],
            },
        )
    finally:
        close_client(client)

    assert response.status_code == 200
    assert response.json()["question"]["status"] == "approved"
    assert repo.curated_answers[question_id]["active"] is True
    assert repo.curated_answers[question_id]["alternative_questions"] == ["그 비용은요?", "입원비 얼마예요?"]
