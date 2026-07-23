from __future__ import annotations

from dataclasses import dataclass

from admission_chatbot.hospital_search import HospitalAnswerDraft, SearchHit, search_hospital_admin
from admission_chatbot.medical_evidence import (
    EvidenceHit,
    build_medical_evidence_answer,
    has_sufficient_evidence,
    search_evidence,
)
from admission_chatbot.question_router import RouteDecision, route_question


@dataclass(frozen=True)
class AnswerSource:
    source_table: str
    title: str
    source_url: str
    retrieved_at: str
    snippet: str
    pmid: str | None = None
    doi: str | None = None
    pmcid: str | None = None
    publication_year: int | None = None
    study_type: str | None = None
    concept_ids: list[str] | None = None


@dataclass(frozen=True)
class QuestionAnswer:
    answerable: bool
    route: str
    answer: str
    sources: list[AnswerSource]
    retrieved_at: str | None = None


def answer_question(conn, query: str, limit: int = 3) -> QuestionAnswer:
    decision = route_question(query)
    if decision.route == "hospital_admin":
        draft = search_hospital_admin(conn, query, limit=limit)
        return answer_hospital_admin(draft)
    if decision.route == "medical_evidence":
        return answer_medical_evidence(conn, query, limit=limit)

    return refusal_answer(decision)


def answer_hospital_admin(draft: HospitalAnswerDraft) -> QuestionAnswer:
    if not draft.answerable or not has_sufficient_sources(draft.hits):
        return QuestionAnswer(
            answerable=False,
            route=draft.route,
            answer=draft.message,
            sources=[],
            retrieved_at=None,
        )

    hits = draft.hits[:3]
    sources = [source_from_hit(hit) for hit in hits]
    primary = hits[0]
    answer = (
        f"{primary.body}\n\n"
        "위 답변은 병원 공개 홈페이지에서 확인된 내용만 바탕으로 작성했습니다. "
        "세부 상황은 병원 대표번호 또는 해당 진료과에 확인하는 것이 안전합니다."
    )
    answer = (
        f"{primary.body}\n\n"
        "위 답변은 병원 공개 홈페이지에서 확인된 내용만 바탕으로 작성했습니다. "
        "시간, 비용, 전화번호 등 변동 가능한 내용은 병원 대표번호 또는 해당 진료과에 확인하는 것이 안전합니다."
    )
    if primary.metadata.get("price_answer_policy") == "published_table_not_final_cost":
        answer += (
            "\n\n요금표의 금액은 공개 비급여/요금표에 표시된 항목 기준입니다. "
            "진료, 검사, 치료 횟수, 처방, 병실, 추가 처치 등에 따라 실제 비용은 달라질 수 있으므로 "
            "최종 총액으로 안내하지 않으며 병원 원무/수납 창구 확인이 필요합니다."
        )
    return QuestionAnswer(
        answerable=True,
        route="hospital_admin",
        answer=answer,
        sources=sources,
        retrieved_at=primary.retrieved_at,
    )


def has_sufficient_sources(hits: list[SearchHit]) -> bool:
    if not hits:
        return False
    best = hits[0]
    return bool(best.source_url and best.retrieved_at and best.body.strip() and best.score > 0)


def answer_medical_evidence(conn, query: str, limit: int = 3) -> QuestionAnswer:
    hits = search_evidence(conn, query, limit=limit)
    if not has_sufficient_evidence(hits):
        return QuestionAnswer(
            answerable=False,
            route="medical_evidence",
            answer="현재 Medical Evidence KB만으로는 이 질문에 충분히 답할 수 있는 근거가 부족합니다.",
            sources=[source_from_evidence_hit(hit) for hit in hits],
            retrieved_at=None,
        )
    return QuestionAnswer(
        answerable=True,
        route="medical_evidence",
        answer=build_medical_evidence_answer(hits),
        sources=[source_from_evidence_hit(hit) for hit in hits[:limit]],
        retrieved_at=hits[0].retrieved_at,
    )


def refusal_answer(decision: RouteDecision) -> QuestionAnswer:
    return QuestionAnswer(
        answerable=False,
        route=decision.route,
        answer=decision.reason,
        sources=[],
        retrieved_at=None,
    )


def source_from_hit(hit: SearchHit) -> AnswerSource:
    return AnswerSource(
        source_table=hit.source_table,
        title=hit.title,
        source_url=hit.source_url,
        retrieved_at=hit.retrieved_at,
        snippet=hit.body[:300],
    )


def source_from_evidence_hit(hit: EvidenceHit) -> AnswerSource:
    citation_bits = [
        f"PMID: {hit.pmid}" if hit.pmid else "",
        f"DOI: {hit.doi}" if hit.doi else "",
        f"PMCID: {hit.pmcid}" if hit.pmcid else "",
    ]
    citation = " ".join(bit for bit in citation_bits if bit)
    snippet = f"{hit.summary} {citation}".strip()
    return AnswerSource(
        source_table="evidence_cards",
        title=hit.title,
        source_url=hit.source_url,
        retrieved_at=hit.retrieved_at,
        snippet=snippet[:300],
        pmid=hit.pmid,
        doi=hit.doi,
        pmcid=hit.pmcid,
        publication_year=hit.publication_year,
        study_type=hit.study_type,
        concept_ids=hit.concept_ids,
    )


def answer_medical_evidence(conn, query: str, limit: int = 3) -> QuestionAnswer:
    hits = search_evidence(conn, query, limit=limit)
    if not has_sufficient_evidence(hits):
        return QuestionAnswer(
            answerable=False,
            route="medical_evidence",
            answer="현재 Medical Evidence KB만으로는 이 질문에 충분히 답할 수 있는 근거가 부족합니다.",
            sources=[source_from_evidence_hit(hit) for hit in hits],
            retrieved_at=None,
        )
    return QuestionAnswer(
        answerable=True,
        route="medical_evidence",
        answer=build_medical_evidence_answer(hits),
        sources=[source_from_evidence_hit(hit) for hit in hits[:limit]],
        retrieved_at=hits[0].retrieved_at,
    )
