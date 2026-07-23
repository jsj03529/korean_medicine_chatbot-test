from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


ChatRole = Literal["assistant", "user"]
QuestionCategory = Literal["hospital", "kanpo", "parkinson", "other"]
ReviewStatus = Literal["new", "draft", "approved", "on_hold", "rejected"]


class ChatSessionOut(BaseModel):
    id: str
    started_at: str = Field(serialization_alias="startedAt")


class ChatMessageOut(BaseModel):
    id: str
    session_id: str = Field(serialization_alias="sessionId")
    role: ChatRole
    content: str
    created_at: str = Field(serialization_alias="createdAt")


class CreateMessageIn(BaseModel):
    session_id: str | None = Field(default=None, validation_alias="sessionId")
    content: str


class SuggestedQuestionsOut(BaseModel):
    questions: list[str]


class MessageResponse(BaseModel):
    message: ChatMessageOut


class UnansweredQuestionOut(BaseModel):
    id: str
    session_id: str | None = Field(serialization_alias="sessionId")
    question: str
    category: QuestionCategory
    status: ReviewStatus
    created_at: str = Field(serialization_alias="createdAt")
    patient_context: str = Field(serialization_alias="patientContext")
    backend_reason: str = Field(serialization_alias="backendReason")
    expert_answer: str | None = Field(default=None, serialization_alias="expertAnswer")
    updated_at: str | None = Field(default=None, serialization_alias="updatedAt")


class UnansweredQuestionsResponse(BaseModel):
    questions: list[UnansweredQuestionOut]


class ExpertAnswerIn(BaseModel):
    expert_answer: str = Field(validation_alias="expertAnswer")


class StatusUpdateIn(BaseModel):
    status: ReviewStatus


class QuestionResponse(BaseModel):
    question: UnansweredQuestionOut


class AdminUser(BaseModel):
    user_id: str
    email: str | None = None


class GeneratedMessageMetadata(BaseModel):
    route: str
    answerable: bool
    citations: list[dict[str, Any]]
    safety_notes: list[str]
    blocked_reasons: list[str]
    used_evidence_item_ids: list[str]
