from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from admission_chatbot.question_router import extract_search_terms, route_question


FEE_PRICE_ANSWER_POLICY = "published_table_not_final_cost"
TOTAL_COST_ANSWER_POLICY = "no_average_or_total_without_direct_source"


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


def search_hospital_admin(conn, query: str, limit: int = 5, enforce_route: bool = True) -> HospitalAnswerDraft:
    decision = route_question(query)
    if enforce_route and decision.route == "hospital_program_unknown":
        return HospitalAnswerDraft(answerable=False, route=decision.route, message=decision.reason, hits=[])

    terms = extract_terms(query)
    if not terms:
        return insufficient("hospital_admin", [])

    intent = hospital_query_intent(query, terms)
    min_score = minimum_score_for_intent(intent)
    hits = [hit for hit in collect_hits(conn, terms, intent) if hit.score >= min_score]
    hits = sorted(hits, key=lambda hit: hit.score, reverse=True)[:limit]
    if is_total_or_average_cost_query(query) and not has_direct_total_cost_source(hits):
        return total_cost_insufficient(hits)
    if not has_sufficient_hospital_hits(hits):
        return insufficient("hospital_admin", hits)

    return HospitalAnswerDraft(
        answerable=True,
        route="hospital_admin",
        message="병원 공개 홈페이지 KB에서 관련 근거를 찾았습니다.",
        hits=hits,
    )


def search_hospital_service(conn, query: str, limit: int = 5) -> HospitalAnswerDraft:
    terms = extract_terms(query)
    if not terms:
        return insufficient("hospital_service", [])

    hits = [
        hit
        for hit in collect_service_hits(conn, terms)
        if hit.score >= minimum_score_for_intent("hospital_service") and is_relevant_service_hit(query, hit)
    ]
    hits = sorted(hits, key=lambda hit: service_hit_sort_key(query, hit))[:limit]
    if not has_sufficient_hospital_hits(hits):
        return insufficient("hospital_service", hits)

    return HospitalAnswerDraft(
        answerable=True,
        route="hospital_service",
        message="병원 공개 홈페이지의 센터/클리닉/의료진 담당 항목에서 관련 근거를 찾았습니다.",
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
        if score and is_intent_relevant_hit(intent, "hospital_faqs", reasons):
            hits.append(
                SearchHit(
                    source_table="hospital_faqs",
                    title=f"FAQ: {row['question']}",
                    body=row["answer"],
                    source_url=row["source_url"],
                    retrieved_at=row["retrieved_at"],
                    score=score,
                    metadata=with_fee_policy(retrieval_metadata(score, reasons, intent, True), intent),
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
        if score and is_intent_relevant_hit(intent, "hospital_admin_sections", reasons):
            hits.append(
                SearchHit(
                    source_table="hospital_admin_sections",
                    title=f"{row['content_type']}: {row['section_title']}",
                    body=row["body"],
                    source_url=row["source_url"],
                    retrieved_at=row["retrieved_at"],
                    score=score,
                    metadata=with_fee_policy(retrieval_metadata(score, reasons, intent, True), intent),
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
        if score and is_intent_relevant_hit(intent, "hospital_staff_schedules", reasons):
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
        if score and is_intent_relevant_hit(intent, "hospital_fee_items", reasons):
            primary = intent in {"fee", "general"} and not bool(row["needs_review"])
            hits.append(
                SearchHit(
                    source_table="hospital_fee_items",
                    title=f"비급여: {row['item_name']}",
                    body=body,
                    source_url=row["source_url"],
                    retrieved_at=row["retrieved_at"],
                    score=score,
                    metadata=with_fee_policy(retrieval_metadata(score, reasons, intent, primary, excluded), intent),
                )
            )
    return hits


def collect_service_hits(conn, terms: list[str]) -> list[SearchHit]:
    hits: list[SearchHit] = []
    for row in conn.execute(
        """
        SELECT center, clinic_name, condition_terms, body, treatment_summary, source_url, retrieved_at
        FROM hospital_service_lines
        """
    ).fetchall():
        body = row["body"] or row["treatment_summary"] or ""
        score, reasons = score_fields(
            terms,
            table="hospital_service_lines",
            intent="hospital_service",
            title=f"{row['center']} {row['clinic_name']}",
            body=body,
            category=row["condition_terms"] or "",
        )
        if score:
            hits.append(
                SearchHit(
                    source_table="hospital_service_lines",
                    title=f"{row['center']}: {row['clinic_name']}",
                    body=body,
                    source_url=row["source_url"],
                    retrieved_at=row["retrieved_at"],
                    score=score,
                    metadata={
                        **retrieval_metadata(score, reasons, "hospital_service", True),
                        "center": row["center"],
                        "clinic_name": row["clinic_name"],
                        "condition_terms": split_terms(row["condition_terms"]),
                    },
                )
            )

    for row in conn.execute(
        """
        SELECT doctor_name, center, department, room, phone, specialty_terms, profile_text, source_url, retrieved_at
        FROM hospital_staff_profiles
        """
    ).fetchall():
        specialty_text = row["specialty_terms"] or ""
        specialty_terms = split_terms(specialty_text)
        matched_specialty_terms = select_relevant_staff_terms(terms, specialty_terms)
        display_specialty_terms = matched_specialty_terms or specialty_terms[:12]
        compact_body = "\n".join(
            value
            for value in [
                row["center"],
                row["department"],
                row["room"],
                row["phone"],
                f"담당 질환 및 진료 분야: {', '.join(display_specialty_terms)}" if display_specialty_terms else "",
            ]
            if value
        )
        search_body = "\n".join(
            value
            for value in [
                compact_body,
                row["profile_text"],
            ]
            if value
        )
        score, reasons = score_fields(
            terms,
            table="hospital_staff_profiles",
            intent="hospital_service",
            title=f"{row['doctor_name']} {row['center'] or ''} {row['department'] or ''}",
            body=search_body,
            category=specialty_text,
        )
        if score:
            hits.append(
                SearchHit(
                    source_table="hospital_staff_profiles",
                    title=f"의료진 담당질환: {row['doctor_name']}",
                    body=compact_body,
                    source_url=row["source_url"],
                    retrieved_at=row["retrieved_at"],
                    score=score,
                    metadata={
                        **retrieval_metadata(score, reasons, "hospital_service", True),
                        "doctor_name": row["doctor_name"],
                        "center": row["center"],
                        "department": row["department"],
                        "specialty_terms": display_specialty_terms,
                        "matched_specialty_terms": matched_specialty_terms,
                    },
                )
            )
    return hits


def is_relevant_service_hit(query: str, hit: SearchHit) -> bool:
    query_norm = normalize(query)
    haystack = normalize(" ".join([hit.title, hit.body, ", ".join(hit.metadata.get("condition_terms") or []), ", ".join(hit.metadata.get("specialty_terms") or [])]))
    specific_terms = [
        normalize(term)
        for term in extract_terms(query)
        if len(normalize(term)) >= 2 and not is_service_lookup_noise_term(term)
    ]
    if specific_terms and not any(term in haystack for term in specific_terms):
        return False
    stroke_terms = ["뇌졸중", "중풍", "뇌경색", "뇌출혈", "뇌수술"]
    if any(term in query_norm for term in stroke_terms):
        return any(term in haystack for term in stroke_terms)
    return True


def select_relevant_staff_terms(query_terms: list[str], specialty_terms: list[str]) -> list[str]:
    matched: list[str] = []
    seen: set[str] = set()
    normalized_query_terms = [
        normalize(term)
        for term in query_terms
        if len(normalize(term)) >= 2 and not is_service_lookup_noise_term(term)
    ]
    for specialty_term in specialty_terms:
        specialty_norm = normalize(specialty_term)
        if not specialty_norm:
            continue
        if any(query_term in specialty_norm or specialty_norm in query_term for query_term in normalized_query_terms):
            if specialty_term not in seen:
                seen.add(specialty_term)
                matched.append(specialty_term)
    return matched


def is_service_phrase_term(term: str) -> bool:
    normalized = normalize(term)
    phrase_terms = ["여기가면", "이병원에서", "내원하면", "어떻게치료", "어떤진료", "치료받을수", "진료받을수"]
    return normalized in phrase_terms


def is_service_lookup_noise_term(term: str) -> bool:
    normalized = normalize(term)
    generic_terms = {
        "여기",
        "여기가면",
        "이병원",
        "이병원은",
        "이병원에서",
        "병원",
        "병원은",
        "병원에서",
        "내원하면",
        "진료",
        "진료보",
        "진료보니",
        "진료받을수",
        "치료",
        "치료받을수",
        "어떻게치료",
        "어떤진료",
        "어느센터",
        "센터",
        "의료진",
        "교수",
        "가능",
    }
    return normalized in generic_terms or is_service_phrase_term(term)


def service_hit_sort_key(query: str, hit: SearchHit) -> tuple[int, int]:
    normalized = normalize(query)
    asks_treatment = any(term in normalized for term in ["어떻게치료", "치료받을수", "어떤치료", "클리닉"])
    table_priority = {
        "hospital_service_lines": 0 if asks_treatment else 1,
        "hospital_staff_profiles": 1 if asks_treatment else 0,
        "hospital_staff_schedules": 2,
    }.get(hit.source_table, 3)
    return (table_priority, -hit.score)


def insufficient(route: str, hits: list[SearchHit]) -> HospitalAnswerDraft:
    return HospitalAnswerDraft(
        answerable=False,
        route=route,
        message="현재 병원 공개 KB에는 이 질문에 직접 답할 수 있는 확인된 근거가 없습니다.",
        hits=hits,
    )


def total_cost_insufficient(hits: list[SearchHit]) -> HospitalAnswerDraft:
    marked_hits = [
        SearchHit(
            source_table=hit.source_table,
            title=hit.title,
            body=hit.body,
            source_url=hit.source_url,
            retrieved_at=hit.retrieved_at,
            score=hit.score,
            metadata={
                **hit.metadata,
                "price_answer_policy": TOTAL_COST_ANSWER_POLICY,
                "requires_confirmation": True,
                "blocked_reason": "average_or_total_inpatient_cost_not_confirmed",
                "excluded_candidate_reasons": [
                    *list(hit.metadata.get("excluded_candidate_reasons") or []),
                    "average_or_total_inpatient_cost_not_confirmed",
                ],
                "primary_match": False,
            },
        )
        for hit in hits
    ]
    return HospitalAnswerDraft(
        answerable=False,
        route="hospital_admin",
        message="현재 병원 공개 KB에는 평균 입원비 또는 총 입원비를 확인할 수 있는 직접 근거가 없습니다.",
        hits=marked_hits,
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
    terms = extract_search_terms(query)
    expanded: list[str] = []
    seen: set[str] = set()
    for term in terms:
        for candidate in [term, strip_common_korean_particle(term)]:
            cleaned = candidate.strip()
            if not cleaned or len(cleaned) < 2:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            expanded.append(cleaned)
    return expanded


def strip_common_korean_particle(term: str) -> str:
    particles = ("에서는", "에서", "으로", "부터", "까지", "에게", "하고", "이나", "거나", "은", "는", "이", "가", "을", "를", "에", "로", "와", "과", "도", "만")
    for particle in particles:
        if term.endswith(particle) and len(term) > len(particle) + 1:
            return term[: -len(particle)]
    return term


def hospital_query_intent(query: str, terms: list[str]) -> str:
    normalized = normalize(query)
    if any(term in normalized for term in ["비급여", "비용", "가격", "요금", "진료비", "한약", "입원비", "병원비", "총액"]):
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


def is_total_or_average_cost_query(query: str) -> bool:
    normalized = normalize(query)
    total_terms = ["평균", "총액", "총비용", "총진료비", "전체비용", "입원비", "병원비"]
    cost_terms = ["비용", "가격", "요금", "진료비", "비급여", "원", "얼마"]
    specific_item_terms = ["한약", "약침", "침", "뜸", "부항", "추나", "도침", "매선"]
    if any(term in normalized for term in ["입원비", "병원비"]):
        return True
    if any(term in normalized for term in total_terms) and any(term in normalized for term in cost_terms):
        return True
    if any(term in normalized for term in ["평균", "총액", "총"]) and not any(term in normalized for term in specific_item_terms):
        return True
    return False


def has_direct_total_cost_source(hits: list[SearchHit]) -> bool:
    direct_terms = ["평균입원비", "총입원비", "입원비평균", "총비용", "총진료비", "병원비평균"]
    for hit in hits:
        if hit.source_table != "hospital_fee_items":
            continue
        haystack = normalize(" ".join([hit.title, hit.body]))
        if any(term in haystack for term in direct_terms):
            return True
    return False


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
        if is_low_signal_partial_term(term_norm):
            if title_norm == term_norm:
                score += 12
                reasons.append(f"title_exact:{term}")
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
    if score == 0:
        return 0, reasons
    bonus = table_intent_bonus(table, intent)
    if bonus:
        score += bonus
        reasons.append(f"table_intent_bonus:{table}:{intent}:{bonus}")
    penalty = table_intent_penalty(table, intent)
    if penalty:
        score -= penalty
        reasons.append(f"table_intent_penalty:{table}:{intent}:{penalty}")
    return max(score, 0), reasons


def is_low_signal_partial_term(term_norm: str) -> bool:
    return len(term_norm) <= 1


def is_intent_relevant_hit(intent: str, table: str, reasons: list[str]) -> bool:
    if intent != "fee":
        return True
    if table == "hospital_fee_items":
        return True
    fee_terms = ["비급여", "비용", "가격", "요금", "진료비", "입원비", "병원비", "총액", "평균"]
    return any(any(term in reason for term in fee_terms) for reason in reasons)


def table_intent_bonus(table: str, intent: str) -> int:
    preferred = {
        "admission": {"hospital_faqs": 3, "hospital_admin_sections": 3},
        "staff_schedule": {"hospital_staff_schedules": 8},
        "hospital_service": {"hospital_service_lines": 10, "hospital_staff_profiles": 8, "hospital_staff_schedules": 2},
        "fee": {"hospital_fee_items": 12, "hospital_faqs": 2},
        "documents": {"hospital_admin_sections": 5, "hospital_faqs": 2},
        "facility": {"hospital_faqs": 3, "hospital_admin_sections": 2},
    }
    return preferred.get(intent, {}).get(table, 0)


def table_intent_penalty(table: str, intent: str) -> int:
    if intent == "fee" and table not in {"hospital_fee_items", "hospital_faqs"}:
        return 4
    if intent == "staff_schedule" and table != "hospital_staff_schedules":
        return 3
    if intent == "hospital_service" and table not in {"hospital_service_lines", "hospital_staff_profiles", "hospital_staff_schedules"}:
        return 4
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


def with_fee_policy(metadata: dict[str, Any], intent: str) -> dict[str, Any]:
    if intent != "fee":
        return metadata
    return {
        **metadata,
        "price_answer_policy": FEE_PRICE_ANSWER_POLICY,
        "requires_confirmation": True,
        "avoid_final_total": True,
    }


def score_text(text: str, terms: list[str]) -> int:
    normalized = normalize(text)
    return sum(1 for term in terms if normalize(term) in normalized)


def normalize(text: str) -> str:
    return "".join(str(text or "").lower().split())


def split_terms(value: str | None) -> list[str]:
    if not value:
        return []
    return [term.strip() for term in value.split(",") if term.strip()]
