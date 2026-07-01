from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from admission_chatbot.question_router import extract_search_terms, route_question


@dataclass(frozen=True)
class SearchHit:
    source_table: str
    title: str
    body: str
    source_url: str
    retrieved_at: str
    score: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HospitalAnswerDraft:
    answerable: bool
    route: str
    message: str
    hits: list[SearchHit]


def search_hospital_admin(conn, query: str, limit: int = 5) -> HospitalAnswerDraft:
    decision = route_question(query)
    if decision.route == "hospital_program_unknown":
        return HospitalAnswerDraft(answerable=False, route=decision.route, message=decision.reason, hits=[])

    terms = extract_terms(query)
    if not terms:
        return insufficient("hospital_admin", [])

    intent = hospital_query_intent(query, terms)
    min_score = minimum_score_for_intent(intent)
    hits = [hit for hit in collect_hits(conn, terms, intent) if hit.score >= min_score]
    hits = sorted(hits, key=lambda hit: hit.score, reverse=True)[:limit]
    if not has_sufficient_hospital_hits(hits):
        return insufficient("hospital_admin", hits)

    return HospitalAnswerDraft(
        answerable=True,
        route="hospital_admin",
        message="병원 공개 홈페이지 KB에서 관련 근거를 찾았습니다.",
        hits=hits,
    )


def collect_hits(conn, terms: list[str], intent: str = "general") -> list[SearchHit]:
    hits: list[SearchHit] = []
    for row in conn.execute("SELECT category, question, answer, source_url, retrieved_at FROM hospital_faqs").fetchall():
        score, reasons = score_fields(
            terms,
            table="hospital_faqs",
            intent=intent,
            title=row["question"],
            body=row["answer"],
            category=row["category"] or "",
        )
        if score:
            hits.append(
                SearchHit(
                    source_table="hospital_faqs",
                    title=f"FAQ: {row['question']}",
                    body=row["answer"],
                    source_url=row["source_url"],
                    retrieved_at=row["retrieved_at"],
                    score=score,
                    metadata=retrieval_metadata(score, reasons, intent, True),
                )
            )

    for row in conn.execute(
        "SELECT section_title, body, content_type, source_url, retrieved_at FROM hospital_admin_sections"
    ).fetchall():
        score, reasons = score_fields(
            terms,
            table="hospital_admin_sections",
            intent=intent,
            title=row["section_title"],
            body=row["body"],
            category=row["content_type"],
        )
        if score:
            hits.append(
                SearchHit(
                    source_table="hospital_admin_sections",
                    title=f"{row['content_type']}: {row['section_title']}",
                    body=row["body"],
                    source_url=row["source_url"],
                    retrieved_at=row["retrieved_at"],
                    score=score,
                    metadata=retrieval_metadata(score, reasons, intent, True),
                )
            )

    for row in conn.execute(
        """
        SELECT doctor_name, center, department, room, phone, schedule_text, notice_text, source_url, retrieved_at
        FROM hospital_staff_schedules
        """
    ).fetchall():
        body = " ".join(
            value
            for value in [
                row["center"],
                row["department"],
                row["room"],
                row["phone"],
                row["schedule_text"],
                row["notice_text"],
            ]
            if value
        )
        score, reasons = score_fields(
            terms,
            table="hospital_staff_schedules",
            intent=intent,
            title=f"{row['doctor_name']} {row['center'] or ''} {row['department'] or ''}",
            body=body,
        )
        if score:
            primary = intent in {"staff_schedule", "general"}
            hits.append(
                SearchHit(
                    source_table="hospital_staff_schedules",
                    title=f"의료진: {row['doctor_name']}",
                    body=body,
                    source_url=row["source_url"],
                    retrieved_at=row["retrieved_at"],
                    score=score,
                    metadata=retrieval_metadata(score, reasons, intent, primary),
                )
            )

    for row in conn.execute(
        """
        SELECT category, subcategory, code, item_name, price_text, note, source_url, retrieved_at, needs_review
        FROM hospital_fee_items
        """
    ).fetchall():
        body = " ".join(
            value
            for value in [row["category"], row["subcategory"], row["code"], row["price_text"], row["note"]]
            if value
        )
        excluded = ["needs_review"] if row["needs_review"] else []
        if row["needs_review"]:
            body = f"{body} (검토 필요)"
        score, reasons = score_fields(
            terms,
            table="hospital_fee_items",
            intent=intent,
            title=row["item_name"],
            body=body,
            category=" ".join(value for value in [row["category"], row["subcategory"]] if value),
        )
        if score:
            primary = intent in {"fee", "general"} and not bool(row["needs_review"])
            hits.append(
                SearchHit(
                    source_table="hospital_fee_items",
                    title=f"비급여: {row['item_name']}",
                    body=body,
                    source_url=row["source_url"],
                    retrieved_at=row["retrieved_at"],
                    score=score,
                    metadata=retrieval_metadata(score, reasons, intent, primary, excluded),
                )
            )
    return hits


def insufficient(route: str, hits: list[SearchHit]) -> HospitalAnswerDraft:
    return HospitalAnswerDraft(
        answerable=False,
        route=route,
        message="현재 병원 공개 KB에는 이 질문에 직접 답할 수 있는 확인된 근거가 없습니다.",
        hits=hits,
    )


def has_sufficient_hospital_hits(hits: list[SearchHit]) -> bool:
    if not hits:
        return False
    best = hits[0]
    return bool(
        best.source_url
        and best.retrieved_at
        and best.body.strip()
        and best.score >= 4
        and best.metadata.get("primary_match", True)
    )


def is_program_specific_query(query: str) -> bool:
    return route_question(query).route == "hospital_program_unknown"


def extract_terms(query: str) -> list[str]:
    return extract_search_terms(query)


def hospital_query_intent(query: str, terms: list[str]) -> str:
    normalized = normalize(query)
    if any(term in normalized for term in ["비급여", "비용", "가격", "요금", "진료비", "한약"]):
        return "fee"
    if any(term in normalized for term in ["진료시간", "의료진", "교수", "센터", "뇌신경", "전화"]):
        return "staff_schedule"
    if any(term in normalized for term in ["입원", "퇴원", "병실", "병동"]):
        return "admission"
    if any(term in normalized for term in ["서류", "제증명", "의무기록", "진단서"]):
        return "documents"
    if any(term in normalized for term in ["주차", "면회", "간병"]):
        return "facility"
    return "general"


def minimum_score_for_intent(intent: str) -> int:
    return 4 if intent != "general" else 2


def score_fields(
    terms: list[str],
    *,
    table: str,
    intent: str,
    title: str,
    body: str,
    category: str = "",
) -> tuple[int, list[str]]:
    score = 0
    reasons: list[str] = []
    title_norm = normalize(title)
    body_norm = normalize(body)
    category_norm = normalize(category)
    for term in terms:
        term_norm = normalize(term)
        if not term_norm:
            continue
        if title_norm == term_norm:
            score += 12
            reasons.append(f"title_exact:{term}")
        elif term_norm in title_norm:
            score += 6
            reasons.append(f"title_match:{term}")
        if term_norm in category_norm:
            score += 3
            reasons.append(f"category_match:{term}")
        if term_norm in body_norm:
            score += 1
            reasons.append(f"body_match:{term}")
    bonus = table_intent_bonus(table, intent)
    if bonus:
        score += bonus
        reasons.append(f"table_intent_bonus:{table}:{intent}:{bonus}")
    penalty = table_intent_penalty(table, intent)
    if penalty:
        score -= penalty
        reasons.append(f"table_intent_penalty:{table}:{intent}:{penalty}")
    return max(score, 0), reasons


def table_intent_bonus(table: str, intent: str) -> int:
    preferred = {
        "admission": {"hospital_faqs": 3, "hospital_admin_sections": 3},
        "staff_schedule": {"hospital_staff_schedules": 8},
        "fee": {"hospital_fee_items": 8, "hospital_faqs": 3},
        "documents": {"hospital_admin_sections": 5, "hospital_faqs": 2},
        "facility": {"hospital_faqs": 3, "hospital_admin_sections": 2},
    }
    return preferred.get(intent, {}).get(table, 0)


def table_intent_penalty(table: str, intent: str) -> int:
    if intent == "fee" and table not in {"hospital_fee_items", "hospital_faqs"}:
        return 4
    if intent == "staff_schedule" and table != "hospital_staff_schedules":
        return 3
    if intent == "admission" and table in {"hospital_fee_items", "hospital_staff_schedules"}:
        return 4
    return 0


def retrieval_metadata(
    score: int,
    reasons: list[str],
    intent: str,
    primary_match: bool,
    excluded_reasons: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "retrieval_score": score,
        "match_reasons": reasons,
        "excluded_candidate_reasons": excluded_reasons or [],
        "primary_match": primary_match,
        "query_intent": intent,
    }


def score_text(text: str, terms: list[str]) -> int:
    normalized = normalize(text)
    return sum(1 for term in terms if normalize(term) in normalized)


def normalize(text: str) -> str:
    return "".join(str(text or "").lower().split())
