from __future__ import annotations

from collections import Counter

from admission_chatbot.conversation_plan import ConversationPlan
from admission_chatbot.evidence_assembler import pack_item
from admission_chatbot.evidence_pack import EvidencePack
from admission_chatbot.v2_reranker import FacetRankedCandidate, FacetRerankResult


SOURCE_LIMITS = {
    "curated_answer": 1,
    "operation_fact": 3,
    "patient_guidance": 2,
    "research_claim": 3,
}


def assemble_v2_evidence_pack(
    plan: ConversationPlan,
    rerank: FacetRerankResult,
    *,
    limit: int = 5,
) -> EvidencePack:
    accepted = [item for item in rerank.ranked if item.accepted]
    selected = select_facet_coverage(plan, accepted, limit=limit)
    full_facets: list[str] = []
    partial_facets: list[str] = []
    missing_facets: list[str] = []
    for facet in plan.facets:
        matches = [item for item in selected if facet.facet_id in item.covered_facet_ids]
        if any(item.relationship in {"direct", "premise_correction"} for item in matches):
            full_facets.append(facet.facet_id)
        elif matches:
            partial_facets.append(facet.facet_id)
        elif facet.required:
            missing_facets.append(facet.facet_id)
    if plan.safety.hard_stop:
        coverage = "safety"
    elif full_facets and not partial_facets and not missing_facets:
        coverage = "full"
    elif full_facets or partial_facets:
        coverage = "partial"
    else:
        coverage = "none"
    evidence_items = [pack_item(item) for item in selected]
    return EvidencePack(
        question=plan.standalone_question,
        original_question=plan.original_question,
        route=analytics_route(plan),
        route_reason=f"supabase_v2 ({plan.planner_mode}, {rerank.mode})",
        matched_terms=[],
        concept_matches=[],
        answerable=coverage in {"full", "partial"},
        evidence_items=evidence_items,
        review_items=[],
        blocked_reasons=[] if evidence_items else ["no_relevant_evidence"],
        conversation_context={
            "pipeline_version": "supabase_v2",
            "conversation_plan": plan.as_dict(),
            "rerank_mode": rerank.mode,
            "rerank_error": rerank.error,
        },
        coverage_status=coverage,
        answered_facets=[*full_facets, *partial_facets],
        missing_facets=missing_facets,
    )


def safety_pack(plan: ConversationPlan) -> EvidencePack:
    route = "urgent_or_red_flag" if plan.safety.level == "emergency" else "personal_medical_advice"
    return EvidencePack(
        question=plan.standalone_question,
        original_question=plan.original_question,
        route=route,
        route_reason=plan.safety.reason,
        matched_terms=[],
        concept_matches=[],
        answerable=False,
        evidence_items=[],
        review_items=[],
        blocked_reasons=[plan.safety.reason or plan.safety.level],
        conversation_context={"pipeline_version": "supabase_v2", "conversation_plan": plan.as_dict()},
        coverage_status="safety",
        missing_facets=[],
    )


def select_facet_coverage(
    plan: ConversationPlan,
    ranked: list[FacetRankedCandidate],
    *,
    limit: int,
) -> list[FacetRankedCandidate]:
    selected: list[FacetRankedCandidate] = []
    counts: Counter[str] = Counter()
    seen_documents: set[str] = set()
    for facet in plan.facets:
        candidates = [item for item in ranked if facet.facet_id in item.covered_facet_ids]
        for item in candidates:
            unit_type = item.candidate.unit_type
            if counts[unit_type] >= SOURCE_LIMITS[unit_type]:
                continue
            if unit_type == "research_claim" and item.candidate.document_id in seen_documents:
                continue
            if item not in selected:
                selected.append(item)
                counts[unit_type] += 1
                seen_documents.add(item.candidate.document_id)
            break
        if len(selected) >= limit:
            return selected
    for item in ranked:
        if len(selected) >= limit:
            break
        unit_type = item.candidate.unit_type
        if item in selected or counts[unit_type] >= SOURCE_LIMITS[unit_type]:
            continue
        if unit_type == "research_claim" and item.candidate.document_id in seen_documents:
            continue
        selected.append(item)
        counts[unit_type] += 1
        seen_documents.add(item.candidate.document_id)
    return selected


def analytics_route(plan: ConversationPlan) -> str:
    if plan.safety.level == "emergency":
        return "urgent_or_red_flag"
    if plan.safety.level == "medication_change":
        return "personal_medical_advice"
    normalized = plan.original_question.replace(" ", "")
    if plan.safety.level == "personalization" or any(
        term in normalized for term in ("다필요", "전부효과", "벌려고", "효과있을까")
    ):
        return "trust_and_expectation"
    facet_ids = {facet.facet_id for facet in plan.facets}
    if any(term in normalized for term in ("보호자", "병실", "인실", "주차", "실비", "환자식", "식단", "맛")):
        return "hospital_admin"
    if "nutrition_education" in facet_ids and not any(
        term in normalized for term in ("효과", "근거", "연구", "논문")
    ):
        return "patient_education"
    if "clinical_effect" in facet_ids and any(
        term in normalized for term in ("효과", "도움", "근거", "개선", "좋")
    ):
        return "medical_evidence"
    if facet_ids.intersection({"facility_policy", "program_components", "discharge_follow_up"}):
        return "hospital_program"
    if facet_ids.intersection({"admission_preparation", "admission_process", "contact", "price_policy", "schedule"}):
        return "hospital_admin"
    if "hospital_service" in facet_ids:
        return "hospital_service"
    if facet_ids.intersection({"clinical_effect", "mechanism"}):
        return "medical_evidence"
    return "patient_education"
