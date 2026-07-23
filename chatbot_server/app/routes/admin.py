from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.auth import require_admin
from app.dependencies import get_repository
from app.errors import api_error
from app.schemas import (
    AdminUser,
    ExpertAnswerIn,
    QuestionResponse,
    QuestionCategory,
    ReviewStatus,
    StatusUpdateIn,
    UnansweredQuestionOut,
    UnansweredQuestionsResponse,
)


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
