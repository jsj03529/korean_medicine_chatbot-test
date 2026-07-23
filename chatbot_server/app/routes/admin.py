from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.auth import require_admin
from app.dependencies import get_repository
from app.dependencies import get_app_settings
from app.errors import api_error
from app.schemas import (
    AdminUser,
    ExpertAnswerIn,
    QuestionResponse,
    QuestionCategory,
    PublishAnswerIn,
    ReviewStatus,
    StatusUpdateIn,
    UnansweredQuestionOut,
    UnansweredQuestionsResponse,
)
from admission_chatbot.concept_dictionary import load_medical_concepts, match_concepts
from admission_chatbot.hybrid_retrieval import OpenAIQueryEmbeddingClient


router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/unanswered-questions", response_model=UnansweredQuestionsResponse)
def list_unanswered_questions(
    category: QuestionCategory | None = Query(default=None),
    status: ReviewStatus | None = Query(default=None),
    q: str | None = Query(default=None),
    _: AdminUser = Depends(require_admin),
    repository=Depends(get_repository),
) -> UnansweredQuestionsResponse:
    rows = repository.list_unanswered_questions(category=category, status=status, q=q)
    return UnansweredQuestionsResponse(questions=[UnansweredQuestionOut.model_validate(row) for row in rows])


@router.patch("/unanswered-questions/{question_id}/expert-answer", response_model=QuestionResponse)
def save_expert_answer(
    question_id: str,
    payload: ExpertAnswerIn,
    _: AdminUser = Depends(require_admin),
    repository=Depends(get_repository),
) -> QuestionResponse:
    row = repository.save_expert_answer(question_id, payload.expert_answer)
    if row is None:
        raise api_error(404, "NOT_FOUND", "question not found")
    return QuestionResponse(question=UnansweredQuestionOut.model_validate(row))


@router.patch("/unanswered-questions/{question_id}/status", response_model=QuestionResponse)
def update_review_status(
    question_id: str,
    payload: StatusUpdateIn,
    admin: AdminUser = Depends(require_admin),
    repository=Depends(get_repository),
) -> QuestionResponse:
    row = repository.update_review_status(question_id, payload.status, admin.user_id)
    if row is None:
        raise api_error(404, "NOT_FOUND", "question not found")
    return QuestionResponse(question=UnansweredQuestionOut.model_validate(row))


@router.post("/unanswered-questions/{question_id}/publish", response_model=QuestionResponse)
def publish_answer(
    question_id: str,
    payload: PublishAnswerIn,
    admin: AdminUser = Depends(require_admin),
    repository=Depends(get_repository),
    settings=Depends(get_app_settings),
) -> QuestionResponse:
    retrieval_text = "\n".join(
        [payload.generalized_question, *payload.alternative_questions, payload.answer]
    )
    embedding = OpenAIQueryEmbeddingClient(
        api_key=settings.openai_api_key,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
    ).embed_query(retrieval_text)
    concept_links = [
        (match.concept_id, match.role if match.role != "symptom" else "outcome")
        for match in match_concepts(
            retrieval_text,
            load_medical_concepts(),
            source="curated_answer_publish",
        )
    ]
    row = repository.publish_curated_answer(
        question_id=question_id,
        generalized_question=payload.generalized_question,
        answer=payload.answer,
        alternative_questions=payload.alternative_questions,
        actor_id=admin.user_id,
        embedding=embedding,
        concept_links=list(dict.fromkeys(concept_links)),
    )
    if row is None:
        raise api_error(404, "NOT_FOUND", "question not found")
    return QuestionResponse(question=UnansweredQuestionOut.model_validate(row))
