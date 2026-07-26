from __future__ import annotations

from uuid import uuid4

from fastapi import APIRouter, Depends, Request

from app.answer_service import (
    RewriteResult,
    answer_metadata,
    attach_conversation_context,
    build_pack,
    category_for_route,
    clarification_answer,
    complete_followup_context,
    evidence_pack_dict,
    generate_answer,
    preserve_original_safety_intent,
    review_reason,
    rewrite_followup_question,
    validate_rewrite_clarification,
    should_create_review_question,
    should_skip_rewrite_for_safety,
    system_error_answer,
)
from app.config import Settings
from app.contact_routing import build_structured_content, strip_contact_details_from_answer
from app.dependencies import get_app_settings, get_repository
from app.errors import api_error
from app.hybrid_service import apply_hybrid_retrieval
from app.schemas import ChatMessageOut, ChatSessionOut, CreateMessageIn, MessageResponse, SuggestedQuestionsOut
from app.supabase_v2_service import run_supabase_v2_pipeline


CHAT_SESSION_COOKIE = "kanpo_chat_session_id"

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("/sessions", response_model=ChatSessionOut)
def create_session(repository=Depends(get_repository)) -> ChatSessionOut:
    return ChatSessionOut.model_validate(repository.create_session())


@router.get("/suggested-questions", response_model=SuggestedQuestionsOut)
def suggested_questions() -> SuggestedQuestionsOut:
    return SuggestedQuestionsOut(
        questions=[
            "입원 준비물은 무엇인가요?",
            "파킨슨병 한의학 안내를 받고 싶어요",
            "보호자가 확인할 행정 절차가 있나요?",
            "내원 상담은 어떻게 예약하나요?",
        ]
    )


@router.post("/messages", response_model=MessageResponse, response_model_exclude_none=True)
def send_message(
    payload: CreateMessageIn,
    request: Request,
    settings: Settings = Depends(get_app_settings),
    repository=Depends(get_repository),
) -> MessageResponse:
    content = payload.content.strip()
    if not content:
        raise api_error(400, "VALIDATION_ERROR", "content is required")

    cookie_session_id = request.cookies.get(CHAT_SESSION_COOKIE)
    body_session_id = payload.session_id
    if cookie_session_id and body_session_id and cookie_session_id != body_session_id:
        raise api_error(400, "SESSION_MISMATCH", "sessionId does not match chat session cookie")

    session_id = body_session_id or cookie_session_id or str(uuid4())
    repository.ensure_session(session_id)
    user_row = repository.insert_message(session_id=session_id, role="user", content=content)
    recent_messages = repository.list_recent_messages(session_id, limit=7)
    history = [message for message in recent_messages if message.get("id") != user_row.get("id")][-6:]
    history_message_count = len(history)

    if settings.chat_pipeline_mode == "supabase_v2":
        return send_message_supabase_v2(
            content=content,
            session_id=session_id,
            user_row=user_row,
            history=history,
            history_message_count=history_message_count,
            settings=settings,
            repository=repository,
        )

    if should_skip_rewrite_for_safety(content):
        rewrite = RewriteResult(
            standalone_question=content,
            context_summary="",
            is_follow_up=False,
            needs_clarification=False,
        )
    else:
        rewrite = rewrite_followup_question(content, history, settings)
    rewrite = complete_followup_context(rewrite, content, history)
    rewrite = preserve_original_safety_intent(rewrite, content)
    rewrite = validate_rewrite_clarification(rewrite, history)

    if rewrite.needs_clarification and should_skip_rewrite_for_safety(rewrite.standalone_question):
        rewrite = RewriteResult(
            standalone_question=rewrite.standalone_question,
            context_summary=rewrite.context_summary,
            is_follow_up=rewrite.is_follow_up,
            needs_clarification=False,
            fallback_used=rewrite.fallback_used,
            error=rewrite.error,
        )

    if rewrite.needs_clarification:
        generated = clarification_answer(settings)
        assistant_row = repository.insert_message(
            session_id=session_id,
            role="assistant",
            content=generated.answer,
            route=generated.route,
            answerable=generated.answerable,
            metadata=answer_metadata(
                generated,
                original_question=content,
                rewrite=rewrite,
                history_message_count=history_message_count,
            ),
        )
        return MessageResponse(message=ChatMessageOut.model_validate(assistant_row))

    pack = None
    try:
        pack = build_pack(rewrite.standalone_question, settings)
        pack = attach_conversation_context(
            pack,
            original_question=content,
            rewrite=rewrite,
            history_message_count=history_message_count,
        )
        hybrid_result = apply_hybrid_retrieval(
            question=rewrite.standalone_question,
            baseline_pack=pack,
            settings=settings,
            repository=repository,
            chat_message_id=user_row.get("id"),
            conversation_context=pack.conversation_context,
        )
        pack = hybrid_result.pack
        generated = generate_answer(pack, settings)
        metadata = answer_metadata(
            generated,
            original_question=content,
            rewrite=rewrite,
            history_message_count=history_message_count,
            extra=hybrid_result.metadata,
        )
    except FileNotFoundError as exc:
        generated = system_error_answer(settings, "KB_NOT_FOUND")
        metadata = answer_metadata(
            generated,
            original_question=content,
            rewrite=rewrite,
            history_message_count=history_message_count,
            extra={"errorCode": "KB_NOT_FOUND", "errorMessage": str(exc)},
        )
    except Exception as exc:
        generated = system_error_answer(settings, "ANSWER_GENERATION_ERROR")
        metadata = answer_metadata(
            generated,
            original_question=content,
            rewrite=rewrite,
            history_message_count=history_message_count,
            extra={"errorCode": "ANSWER_GENERATION_ERROR", "errorMessage": str(exc)},
        )

    structured_content = build_structured_content(
        question=content,
        standalone_question=rewrite.standalone_question,
        route=generated.route,
        pack=pack,
        metadata=metadata,
        repository=repository,
    )
    answer_content = strip_contact_details_from_answer(generated.answer, structured_content)
    if structured_content:
        metadata["structuredContent"] = structured_content

    assistant_row = repository.insert_message(
        session_id=session_id,
        role="assistant",
        content=answer_content,
        route=generated.route,
        answerable=generated.answerable,
        metadata=metadata,
    )

    if generated.route == "system_error":
        repository.create_unanswered_question(
            session_id=session_id,
            question=content,
            category=category_for_route(generated.route, content),
            patient_context="",
            backend_reason=str(metadata.get("errorMessage") or "system error"),
            route=generated.route,
            blocked_reasons=generated.blocked_reasons,
            evidence_pack=evidence_pack_dict(pack),
        )
    elif pack is not None and should_create_review_question(pack, generated):
        repository.create_unanswered_question(
            session_id=session_id,
            question=content,
            category=category_for_route(pack.route, content),
            patient_context="",
            backend_reason=review_reason(pack, generated),
            route=pack.route,
            blocked_reasons=generated.blocked_reasons or pack.blocked_reasons,
            evidence_pack=evidence_pack_dict(pack),
        )

    return MessageResponse(message=chat_message_out(assistant_row, structured_content))


def send_message_supabase_v2(
    *,
    content: str,
    session_id: str,
    user_row: dict,
    history: list[dict],
    history_message_count: int,
    settings: Settings,
    repository,
) -> MessageResponse:
    pack = None
    standalone_question = content
    try:
        result = run_supabase_v2_pipeline(
            question=content,
            history=history,
            settings=settings,
            repository=repository,
        )
        standalone_question = result.plan.standalone_question
        pack = result.pack
        generated = result.answer
        metadata = answer_metadata(
            generated,
            original_question=content,
            history_message_count=history_message_count,
            extra=result.metadata,
        )
        metadata.update(
            {
                "standaloneQuestion": result.plan.standalone_question,
                "isFollowUp": result.plan.is_follow_up,
                "contextSummary": result.plan.context_summary,
                "historyMessageCount": history_message_count,
                "rewriteFallbackUsed": result.plan.planner_mode == "fallback",
            }
        )
    except Exception as exc:
        generated = system_error_answer(settings, "SUPABASE_V2_PIPELINE_ERROR")
        metadata = answer_metadata(
            generated,
            original_question=content,
            history_message_count=history_message_count,
            extra={
                "errorCode": "SUPABASE_V2_PIPELINE_ERROR",
                "errorMessage": str(exc),
                "supabaseV2": {"pipelineVersion": "supabase_v2", "fallbackUsed": False},
            },
        )

    structured_content = build_structured_content(
        question=content,
        standalone_question=standalone_question,
        route=generated.route,
        pack=pack,
        metadata=metadata,
        repository=repository,
    )
    answer_content = strip_contact_details_from_answer(generated.answer, structured_content)
    if structured_content:
        metadata["structuredContent"] = structured_content

    assistant_row = repository.insert_message(
        session_id=session_id,
        role="assistant",
        content=answer_content,
        route=generated.route,
        answerable=generated.answerable,
        metadata=metadata,
    )
    if generated.route == "system_error" or (pack is not None and should_create_review_question(pack, generated)):
        route = generated.route if pack is None else pack.route
        repository.create_unanswered_question(
            session_id=session_id,
            question=content,
            category=category_for_route(route, content),
            patient_context=str(metadata.get("contextSummary") or ""),
            backend_reason=(
                str(metadata.get("errorMessage") or "system error")
                if pack is None
                else review_reason(pack, generated)
            ),
            route=route,
            blocked_reasons=generated.blocked_reasons or (pack.blocked_reasons if pack else []),
            evidence_pack=evidence_pack_dict(pack),
        )
    return MessageResponse(message=chat_message_out(assistant_row, structured_content))


def chat_message_out(row: dict, structured_content: dict | None = None) -> ChatMessageOut:
    if not structured_content:
        return ChatMessageOut.model_validate(row)
    return ChatMessageOut.model_validate({**row, "structured_content": structured_content})
