from __future__ import annotations

from pydantic import BaseModel


class HospitalSource(BaseModel):
    id: str
    url: str
    content_type: str
    patient_answer_allowed: bool = True
    refresh_days: int = 7
    center_name: str | None = None


class ExtractedPage(BaseModel):
    source_id: str
    source_url: str
    content_type: str
    title: str | None
    raw_text: str
    content_hash: str
    retrieved_at: str
    patient_answer_allowed: bool
    center_name: str | None = None


class TextChunk(BaseModel):
    chunk_index: int
    text: str
    char_start: int
    char_end: int


class HospitalFaq(BaseModel):
    category: str | None = None
    question: str
    answer: str
    source_url: str
    retrieved_at: str


class HospitalAdminSection(BaseModel):
    section_title: str
    body: str
    content_type: str
    source_url: str
    retrieved_at: str


class HospitalStaffSchedule(BaseModel):
    doctor_name: str
    center: str | None = None
    department: str | None = None
    room: str | None = None
    phone: str | None = None
    schedule_text: str | None = None
    notice_text: str | None = None
    source_url: str
    retrieved_at: str


class HospitalServiceLine(BaseModel):
    center: str
    clinic_name: str
    condition_terms: list[str] = []
    body: str
    treatment_summary: str | None = None
    source_url: str
    retrieved_at: str


class HospitalStaffProfile(BaseModel):
    doctor_name: str
    center: str | None = None
    department: str | None = None
    room: str | None = None
    phone: str | None = None
    specialty_terms: list[str] = []
    profile_text: str
    source_url: str
    retrieved_at: str


class HospitalFeeItem(BaseModel):
    category: str | None = None
    subcategory: str | None = None
    code: str | None = None
    item_name: str
    price_text: str | None = None
    min_price: int | None = None
    max_price: int | None = None
    note: str | None = None
    source_url: str
    retrieved_at: str
    needs_review: bool = False
