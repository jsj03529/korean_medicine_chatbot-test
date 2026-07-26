from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


ChatRole = Literal["assistant", "user"]
QuestionCategory = Literal["hospital", "kanpo", "parkinson", "other"]
ReviewStatus = Literal["new", "draft", "approved", "on_hold", "rejected"]


class ChatSessionOut(BaseModel):
    id: str
    started_at: str = Field(serialization_alias="startedAt")


class MessageContactOut(BaseModel):
    department: str
    purpose: str
    phone: str | None = None
    available_hours: str | None = Field(
        default=None,
        validation_alias="availableHours",
        serialization_alias="availableHours",
    )
    contact_type: str | None = Field(default=None, validation_alias="contactType", serialization_alias="contactType")
    valid_from: str | None = Field(default=None, validation_alias="validFrom", serialization_alias="validFrom")
    valid_until: str | None = Field(default=None, validation_alias="validUntil", serialization_alias="validUntil")
    source_url: str | None = Field(default=None, validation_alias="sourceUrl", serialization_alias="sourceUrl")
    topic_code: str | None = Field(default=None, validation_alias="topicCode", serialization_alias="topicCode")


class MessageStructuredContentOut(BaseModel):
    contacts: list[MessageContactOut] = Field(default_factory=list)


class ChatMessageOut(BaseModel):
    id: str
    session_id: str = Field(serialization_alias="sessionId")
    role: ChatRole
    content: str
    created_at: str = Field(serialization_alias="createdAt")
    structured_content: MessageStructuredContentOut | None = Field(
        default=None,
        serialization_alias="structuredContent",
    )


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


class PublishAnswerIn(BaseModel):
    generalized_question: str = Field(validation_alias="generalizedQuestion", min_length=1, max_length=1000)
    answer: str = Field(min_length=1, max_length=12000)
    alternative_questions: list[str] = Field(
        default_factory=list,
        validation_alias="alternativeQuestions",
        max_length=20,
    )

    @field_validator("generalized_question", "answer")
    @classmethod
    def require_nonempty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be blank")
        return cleaned

    @field_validator("alternative_questions")
    @classmethod
    def normalize_alternatives(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in value if item.strip()))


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
