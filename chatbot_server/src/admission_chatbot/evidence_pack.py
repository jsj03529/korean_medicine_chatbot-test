from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from admission_chatbot.concept_dictionary import ConceptMatch, concept_by_id, load_medical_concepts, match_concepts
from admission_chatbot.claim_operation_retrieval import ClaimOperationCandidate, retrieve_claim_operation_candidates
from admission_chatbot.hospital_search import (
    HospitalAnswerDraft,
    SearchHit,
    has_sufficient_hospital_hits,
    search_hospital_admin,
    search_hospital_service,
)
from admission_chatbot.knowledge_graph import KnowledgeCandidate, search_knowledge_candidates
from admission_chatbot.medical_evidence import (
    GENERAL_INTERVENTION_CONDITION,
    GENERAL_INTERVENTION_SCOPE_FLAG,
    EvidenceHit,
    has_sufficient_evidence,
    search_evidence,
)
from admission_chatbot.question_router import SAFETY_ROUTES, RouteDecision, route_question
from admission_chatbot.router_model import route_question_hybrid


@dataclass(frozen=True)
class EvidencePackItem:
    item_id: str | None
    source_type: str
    source_table: str
    title: str
    body: str | None
    snippet: str
    source_url: str | None
    retrieved_at: str | None
    score: int
    patient_answer_allowed: bool
    pmid: str | None = None
    doi: str | None = None
    pmcid: str | None = None
    publication_year: int | None = None
    study_type: str | None = None
    ebm_level: str | None = None
    evidence_score: int | None = None
    use_category: str | None = None
    limitations: str | None = None
    concept_ids: list[str] = field(default_factory=list)
    kg_item_id: int | None = None
    source_priority: int | None = None
    matched_concept_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvidencePack:
    question: str
    route: str
    route_reason: str
    matched_terms: list[str]
    concept_matches: list[dict[str, str]]
    answerable: bool
    evidence_items: list[EvidencePackItem]
    review_items: list[EvidencePackItem]
    blocked_reasons: list[str]
    original_question: str | None = None
    conversation_context: dict[str, Any] = field(default_factory=dict)
    coverage_status: str = "none"
    answered_facets: list[str] = field(default_factory=list)
    missing_facets: list[str] = field(default_factory=list)


def build_evidence_pack(
    conn,
    question: str,
    limit: int = 5,
    include_review: bool = False,
    settings=None,
    router_mode: str | None = None,
) -> EvidencePack:
    decision = route_question_for_pack(question, settings=settings, router_mode=router_mode)
    concepts = load_medical_concepts()
    concept_matches = match_concepts(question, concepts, source="question")
    if decision.route in SAFETY_ROUTES or decision.route == "out_of_scope":
        return blocked_pack(question, decision, concept_matches)
    pack = build_combined_evidence_pack(conn, question, decision, concept_matches, limit, include_review)
    return merge_claim_operation_feature_pack(conn, pack, settings=settings, limit=limit)


def merge_claim_operation_feature_pack(conn, pack: EvidencePack, *, settings, limit: int) -> EvidencePack:
    """Add release-KB claim/operation candidates only when the explicit flag is enabled."""
    if not getattr(settings, "claim_operation_retrieval_enabled", False):
        return pack
    batch_id = str(getattr(settings, "claim_operation_batch_id", "") or "").strip()
    if not batch_id:
        return pack
    retrieved = retrieve_claim_operation_candidates(
        conn,
        pack.question,
        route=pack.route,
        batch_id=batch_id,
        limit=limit,
    )
    feature_candidates = select_claim_operation_candidates(retrieved, limit=limit)
    feature_items = [item_from_claim_operation_candidate(candidate) for candidate in feature_candidates]
    if not feature_items:
        return pack
    base_budget = max(limit - len(feature_items), 0)
    evidence_items = dedupe_pack_items([*feature_items, *pack.evidence_items[:base_budget]])[:limit]
    return replace(
        pack,
        answerable=bool(evidence_items),
        evidence_items=evidence_items,
        blocked_reasons=[],
        route_reason=f"{pack.route_reason} feature_flag:claim_operation_retrieval",
    )


def select_claim_operation_candidates(retrieved, *, limit: int) -> list[ClaimOperationCandidate]:
    """Reserve room for both source classes and keep the prompt within evidence_limit."""
    if retrieved.claims and retrieved.operations:
        claim_budget = min(2, limit)
        operation_budget = min(2, max(limit - claim_budget, 0))
    else:
        claim_budget = min(3, limit)
        operation_budget = min(3, limit)
    return [
        *retrieved.operations[:operation_budget],
        *retrieved.claims[:claim_budget],
    ][:limit]


def route_question_for_pack(question: str, settings=None, router_mode: str | None = None) -> RouteDecision:
    if settings is None and router_mode is None:
        return route_question(question)
    if settings is None:
        class _Settings:
            pass

        settings = _Settings()
        settings.router_mode = router_mode
        settings.router_confidence_threshold = 0.65
        settings.openai_api_key = ""
        settings.openai_router_model = "gpt-5.4-mini"
        settings.openai_model = "gpt-5.4-mini"
    return route_question_hybrid(question, settings, mode=router_mode).final


def build_hospital_admin_pack(
    conn,
    question: str,
    decision: RouteDecision,
    concept_matches: list[ConceptMatch],
    limit: int,
    enforce_route: bool = True,
) -> EvidencePack:
    draft = search_hospital_admin(conn, question, limit=limit, enforce_route=enforce_route)
    items = [item_from_hospital_hit(hit) for hit in draft.hits]
    answerable = bool(draft.answerable and has_sufficient_hospital_hits(draft.hits))
    blocked_reasons = [] if answerable else [draft.message]
    return EvidencePack(
        question=question,
        route=draft.route,
        route_reason=decision.reason,
        matched_terms=decision.matched_terms,
        concept_matches=concept_matches_as_dicts(concept_matches),
        answerable=answerable,
        evidence_items=items if answerable else [],
        review_items=[] if answerable else items,
        blocked_reasons=blocked_reasons,
    )


def build_combined_evidence_pack(
    conn,
    question: str,
    decision: RouteDecision,
    concept_matches: list[ConceptMatch],
    limit: int,
    include_review: bool,
) -> EvidencePack:
    routes = decision.retrieval_routes or [decision.route]
    evidence_items: list[EvidencePackItem] = []
    review_items: list[EvidencePackItem] = []
    blocked_reasons: list[str] = []

    for route in routes:
        route_decision = RouteDecision(
            route=route,
            reason=decision.reason,
            matched_terms=decision.matched_terms,
            retrieval_routes=[route],
        )
        pack: EvidencePack | None = None
        if route == "hospital_admin":
            pack = build_hospital_admin_pack(
                conn,
                question,
                route_decision,
                concept_matches,
                limit,
                enforce_route=False,
            )
        elif route == "hospital_service":
            pack = build_hospital_service_pack(conn, question, route_decision, concept_matches, limit)
        elif route == "hospital_program_unknown":
            pack = build_hospital_program_pack(conn, question, route_decision, concept_matches, limit, include_review)
        elif route == "medical_evidence":
            pack = build_medical_evidence_pack(conn, question, route_decision, concept_matches, limit, include_review)

        if pack is None:
            continue
        if pack.answerable:
            evidence_items.extend(pack.evidence_items)
            review_items.extend(pack.review_items)
        else:
            review_items.extend(pack.review_items)
            blocked_reasons.extend(pack.blocked_reasons)

    evidence_items = dedupe_pack_items(evidence_items)
    review_items = dedupe_pack_items(review_items)
    answerable = bool(evidence_items)
    if answerable:
        blocked_reasons = []
    else:
        blocked_reasons = dedupe_strings(
            blocked_reasons
            or [fallback_blocked_reason_for_route(decision.route)]
        )
    return EvidencePack(
        question=question,
        route=decision.route,
        route_reason=decision.reason,
        matched_terms=decision.matched_terms,
        concept_matches=concept_matches_as_dicts(concept_matches),
        answerable=answerable,
        evidence_items=evidence_items,
        review_items=review_items,
        blocked_reasons=blocked_reasons,
    )


def build_hospital_service_pack(
    conn,
    question: str,
    decision: RouteDecision,
    concept_matches: list[ConceptMatch],
    limit: int,
) -> EvidencePack:
    draft = search_hospital_service(conn, question, limit=limit)
    items = [item_from_hospital_hit(hit) for hit in draft.hits]
    answerable = bool(draft.answerable and has_sufficient_hospital_hits(draft.hits))
    blocked_reasons = [] if answerable else [draft.message]
    return EvidencePack(
        question=question,
        route=draft.route,
        route_reason=decision.reason,
        matched_terms=decision.matched_terms,
        concept_matches=concept_matches_as_dicts(concept_matches),
        answerable=answerable,
        evidence_items=items if answerable else [],
        review_items=[] if answerable else items,
        blocked_reasons=blocked_reasons,
    )


def build_medical_evidence_pack(
    conn,
    question: str,
    decision: RouteDecision,
    concept_matches: list[ConceptMatch],
    limit: int,
    include_review: bool,
) -> EvidencePack:
    hits = search_evidence(conn, question, limit=limit)
    answer_items = [item_from_evidence_hit(hit) for hit in hits]
    answerable = has_sufficient_evidence(hits)
    review_items: list[EvidencePackItem] = []
    kg_patient_candidates = search_knowledge_candidates(conn, question, limit=limit, patient_answer_only=True)
    review_items.extend(item_from_kg_candidate(candidate) for candidate in kg_patient_candidates)
    if include_review or not answerable:
        kg_review_candidates = search_knowledge_candidates(conn, question, limit=limit, patient_answer_only=False)
        review_items.extend(item_from_kg_candidate(candidate) for candidate in kg_review_candidates if not candidate.patient_answer_allowed)
    blocked_reasons = [] if answerable else ["Current Medical Evidence KB does not contain sufficient patient-answer evidence for this question."]
    return EvidencePack(
        question=question,
        route=decision.route,
        route_reason=decision.reason,
        matched_terms=decision.matched_terms,
        concept_matches=concept_matches_as_dicts(concept_matches),
        answerable=answerable,
        evidence_items=answer_items if answerable else [],
        review_items=dedupe_pack_items([*answer_items, *review_items]) if include_review or not answerable else review_items,
        blocked_reasons=blocked_reasons,
    )


def build_hospital_program_pack(
    conn,
    question: str,
    decision: RouteDecision,
    concept_matches: list[ConceptMatch],
    limit: int,
    include_review: bool,
) -> EvidencePack:
    candidate_fetch_limit = max(limit * 20, 50)
    candidates = sort_hospital_program_candidates([
        candidate
        for candidate in search_knowledge_candidates(conn, question, limit=candidate_fetch_limit, patient_answer_only=True)
        if candidate.source_type == "hospital_program" and not is_claim_operation_feature_candidate(candidate)
    ], question)[:limit]
    review_candidates: list[KnowledgeCandidate] = []
    if include_review or not candidates:
        review_candidates = sort_hospital_program_candidates([
            candidate
            for candidate in search_knowledge_candidates(conn, question, limit=candidate_fetch_limit, patient_answer_only=False)
            if (
                candidate.source_type == "hospital_program"
                and not candidate.patient_answer_allowed
                and not is_claim_operation_feature_candidate(candidate)
            )
        ], question)[:limit]
    answer_items = [item_from_kg_candidate(candidate) for candidate in candidates]
    review_items = [item_from_kg_candidate(candidate) for candidate in review_candidates]
    if candidates:
        return EvidencePack(
            question=question,
            route="hospital_program",
            route_reason="승인된 병원 프로그램 자료가 KG에 있어 hospital_program 답변 후보로 전환했습니다.",
            matched_terms=decision.matched_terms,
            concept_matches=concept_matches_as_dicts(concept_matches),
            answerable=True,
            evidence_items=answer_items,
            review_items=review_items if include_review else [],
            blocked_reasons=[],
        )
    return EvidencePack(
        question=question,
        route=decision.route,
        route_reason=decision.reason,
        matched_terms=decision.matched_terms,
        concept_matches=concept_matches_as_dicts(concept_matches),
        answerable=False,
        evidence_items=[],
        review_items=review_items,
        blocked_reasons=[decision.reason],
    )


def sort_hospital_program_candidates(candidates: list[KnowledgeCandidate], query: str = "") -> list[KnowledgeCandidate]:
    return sorted(candidates, key=lambda candidate: hospital_program_sort_key(candidate, query))


def hospital_program_sort_key(candidate: KnowledgeCandidate, query: str = "") -> tuple[int, int, int, int]:
    return (
        hospital_program_component_priority(candidate, query),
        -candidate.score,
        hospital_program_title_priority(candidate.title),
        -candidate.source_priority,
    )


def hospital_program_component_priority(candidate: KnowledgeCandidate, query: str) -> int:
    query_norm = query.lower()
    title_norm = candidate.title.lower()
    body_norm = (candidate.body or "").lower()
    component_terms = [
        "MARS-PD",
        "운동치료",
        "미술치료",
        "심리치료",
        "태극권",
        "굿볼",
        "단소",
        "영양 교육",
        "영양교육",
        "낙상 예방",
        "낙상예방",
        "훈증",
        "온열",
        "TBT",
        "턱관절균형요법",
    ]
    for term in component_terms:
        term_norm = term.lower()
        if term_norm not in query_norm:
            continue
        if term_norm in title_norm:
            return 0
        if term_norm in body_norm:
            return 1
        return 2
    return 0


def hospital_program_title_priority(title: str) -> int:
    priority_terms = [
        "프로그램 개요",
        "주간 일정",
        "입원 프로그램 침 치료",
        "뜸 치료",
        "한약 치료",
        "턱관절균형요법",
        "부항 치료",
        "약침 치료",
        "한방 훈증/온열",
        "물리치료",
        "MARS-PD",
        "연구 근거와 한계",
    ]
    for index, term in enumerate(priority_terms):
        if term in title:
            return index
    return len(priority_terms)


def is_claim_operation_feature_candidate(candidate: KnowledgeCandidate) -> bool:
    """Keep release-only operating rows behind the feature adapter when the flag is off."""
    metadata = candidate.metadata
    return bool(
        metadata.get("effective_patient_answer_allowed")
        and metadata.get("approved_by")
        and metadata.get("approved_at")
        and metadata.get("evidence_source_type") in {"public_web", "operator_confirmed"}
    )


def blocked_pack(question: str, decision: RouteDecision, concept_matches: list[ConceptMatch]) -> EvidencePack:
    return EvidencePack(
        question=question,
        route=decision.route,
        route_reason=decision.reason,
        matched_terms=decision.matched_terms,
        concept_matches=concept_matches_as_dicts(concept_matches),
        answerable=False,
        evidence_items=[],
        review_items=[],
        blocked_reasons=[decision.reason],
    )


def item_from_hospital_hit(hit: SearchHit) -> EvidencePackItem:
    return EvidencePackItem(
        item_id=None,
        source_type="hospital_public",
        source_table=hit.source_table,
        title=hit.title,
        body=hit.body,
        snippet=hit.body[:500],
        source_url=hit.source_url,
        retrieved_at=hit.retrieved_at,
        score=hit.score,
        patient_answer_allowed=bool(hit.source_url and hit.retrieved_at and hit.body.strip() and hit.score > 0),
        metadata=hit.metadata,
    )


def item_from_evidence_hit(hit: EvidenceHit) -> EvidencePackItem:
    metadata = evidence_hit_metadata(hit)
    return EvidencePackItem(
        item_id=str(hit.paper_id),
        source_type="medical_evidence",
        source_table="evidence_cards",
        title=hit.title,
        body=hit.abstract,
        snippet=(hit.summary or hit.abstract or "")[:500],
        source_url=hit.source_url,
        retrieved_at=hit.retrieved_at,
        score=hit.evidence_score,
        patient_answer_allowed=hit.use_category == "patient_answer",
        pmid=hit.pmid,
        doi=hit.doi,
        pmcid=hit.pmcid,
        publication_year=hit.publication_year,
        study_type=hit.study_type,
        ebm_level=hit.ebm_level,
        evidence_score=hit.evidence_score,
        use_category=hit.use_category,
        limitations=hit.limitations,
        concept_ids=hit.concept_ids,
        metadata=metadata,
    )


def item_from_kg_candidate(candidate: KnowledgeCandidate) -> EvidencePackItem:
    body = candidate.body or ""
    return EvidencePackItem(
        item_id=str(candidate.item_id),
        source_type=candidate.source_type,
        source_table="knowledge_items",
        title=candidate.title,
        body=candidate.body,
        snippet=body[:500],
        source_url=candidate.source_url,
        retrieved_at=None,
        score=candidate.score,
        patient_answer_allowed=candidate.patient_answer_allowed,
        pmid=candidate.metadata.get("pmid"),
        doi=candidate.metadata.get("doi"),
        pmcid=candidate.metadata.get("pmcid"),
        publication_year=candidate.metadata.get("publication_year"),
        study_type=candidate.metadata.get("study_type"),
        ebm_level=candidate.metadata.get("ebm_level"),
        evidence_score=candidate.metadata.get("evidence_score"),
        use_category=candidate.metadata.get("use_category"),
        limitations=candidate.metadata.get("limitations"),
        concept_ids=list(candidate.metadata.get("concept_ids") or []),
        kg_item_id=candidate.item_id,
        source_priority=candidate.source_priority,
        matched_concept_ids=candidate.matched_concept_ids,
        metadata=candidate.metadata,
    )


def item_from_claim_operation_candidate(candidate: ClaimOperationCandidate) -> EvidencePackItem:
    return EvidencePackItem(
        item_id=candidate.item_id,
        source_type=candidate.source_type,
        source_table=candidate.source_table,
        title=candidate.title,
        body=candidate.body,
        snippet=candidate.snippet,
        source_url=candidate.source_url,
        retrieved_at=None,
        score=candidate.score,
        patient_answer_allowed=candidate.patient_answer_allowed,
        pmid=candidate.pmid,
        doi=candidate.doi,
        pmcid=candidate.pmcid,
        publication_year=candidate.publication_year,
        study_type=candidate.study_type,
        concept_ids=candidate.concept_ids,
        metadata=candidate.metadata,
    )


def concept_matches_as_dicts(matches: list[ConceptMatch]) -> list[dict[str, str]]:
    return [
        {
            "concept_id": match.concept_id,
            "concept_type": match.concept_type,
            "role": match.role,
            "matched_text": match.matched_text,
            "match_source": match.match_source,
        }
        for match in matches
    ]


def evidence_hit_metadata(hit: EvidenceHit) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "retrieval_score": hit.evidence_score,
        "match_reasons": [
            f"use_category:{hit.use_category}",
            f"study_type:{hit.study_type}",
            *[f"quality_flag:{flag}" for flag in hit.quality_flags],
        ],
        "excluded_candidate_reasons": hit.exclusion_reasons,
        "primary_match": "direct_title_match" in hit.quality_flags,
        "quality_flags": hit.quality_flags,
        "policy_version": hit.policy_version,
    }
    if hit.condition == GENERAL_INTERVENTION_CONDITION or GENERAL_INTERVENTION_SCOPE_FLAG in hit.quality_flags:
        metadata.update(
            {
                "evidence_scope": "general_intervention",
                "generalization_warning": (
                    "범용 중재 근거는 특정 질환/증상군에서 연구된 결과만 설명할 수 있으며, "
                    "모든 질환이나 모든 환자에게 효과가 있다고 일반화할 수 없습니다."
                ),
                "matched_outcome_concepts": outcome_concept_ids(hit.concept_ids),
            }
        )
    return metadata


def outcome_concept_ids(concept_ids: list[str]) -> list[str]:
    concepts = load_medical_concepts()
    output: list[str] = []
    for concept_id in concept_ids:
        concept = concept_by_id(concepts, concept_id)
        if concept is not None and concept.concept_type in {"symptom", "outcome"}:
            output.append(concept_id)
    return output


def dedupe_pack_items(items: list[EvidencePackItem]) -> list[EvidencePackItem]:
    output: list[EvidencePackItem] = []
    seen: set[tuple[str, str | None]] = set()
    for item in items:
        key = (item.source_table, item.item_id or item.title)
        if key in seen:
            continue
        seen.add(key)
        output.append(item)
    return output


def dedupe_strings(items: list[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output


def fallback_blocked_reason_for_route(route: str) -> str:
    if route == "patient_education":
        return "현재 일반 환자 교육자료 또는 문헌 근거 KB에는 이 질문에 답할 만큼 충분한 근거가 없습니다."
    if route == "trust_and_expectation":
        return "현재 병원 프로그램 자료와 문헌 근거 KB에는 이 질문에 답할 만큼 충분한 근거가 없습니다."
    return "현재 준비된 지식 자료에는 이 질문에 답할 만큼 충분한 근거가 없습니다."
