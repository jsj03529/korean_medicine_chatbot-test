from __future__ import annotations

from admission_chatbot.concept_dictionary import load_medical_concepts, match_concepts
from admission_chatbot.evidence_pack import EvidencePack, EvidencePackItem
from admission_chatbot.evidence_reranker import RankedCandidate, RerankResult
from admission_chatbot.hybrid_retrieval import HybridCandidate
from admission_chatbot.query_planner import QueryPlan


def assemble_evidence_pack(
    question: str,
    plan: QueryPlan,
    rerank: RerankResult,
    *,
    limit: int = 5,
) -> EvidencePack:
    accepted = [item for item in rerank.ranked if item.accepted]
    accepted.sort(key=ranked_sort_key)
    selected = select_slots(plan, accepted, limit=limit)
    evidence_items = [pack_item(item) for item in selected]
    route = resolved_route(plan, selected)
    concept_matches = match_concepts(question, load_medical_concepts(), source="hybrid_evidence_pack")
    answerable = bool(evidence_items)
    return EvidencePack(
        question=question,
        route=route,
        route_reason=f"hybrid retrieval ({plan.planner_mode}, {rerank.mode})",
        matched_terms=[],
        concept_matches=[
            {
                "concept_id": match.concept_id,
                "concept_type": match.concept_type,
                "role": match.role,
                "matched_text": match.matched_text,
                "match_source": match.match_source,
            }
            for match in concept_matches
        ],
        answerable=answerable,
        evidence_items=evidence_items,
        review_items=[],
        blocked_reasons=[] if answerable else ["hybrid_no_relevant_evidence"],
        conversation_context={
            "hybrid_retrieval": {
                "query_plan": plan.as_dict(),
                "rerank_mode": rerank.mode,
                "rerank_error": rerank.error,
            }
        },
    )


def select_slots(plan: QueryPlan, ranked: list[RankedCandidate], *, limit: int) -> list[RankedCandidate]:
    if limit <= 0:
        return []
    by_type = {
        unit_type: [item for item in ranked if item.candidate.unit_type == unit_type]
        for unit_type in ("curated_answer", "operation_fact", "research_claim")
    }
    by_type["operation_fact"] = dedupe_operation_facts(by_type["operation_fact"])
    by_type["research_claim"] = dedupe_claim_documents(by_type["research_claim"])

    curated_direct = by_type["curated_answer"][:1]
    if curated_direct:
        supplements = sorted(
            [*by_type["operation_fact"][:2], *by_type["research_claim"][:2]],
            key=ranked_sort_key,
        )[:2]
        return [*curated_direct, *supplements][:limit]

    intent_set = set(plan.intents)
    if "trust_and_expectation" in intent_set:
        return interleave_slots(
            [
                by_type["operation_fact"][:2],
                by_type["research_claim"][:2],
            ],
            limit=limit,
        )
    if "patient_education" in intent_set and "hospital_operation" in intent_set:
        return interleave_slots(
            [
                by_type["operation_fact"][:2],
                by_type["research_claim"][:2],
            ],
            limit=min(limit, 4),
        )
    if "hospital_operation" in intent_set and intent_set.intersection({"clinical_effect", "mechanism"}):
        return interleave_slots(
            [
                by_type["operation_fact"][:2],
                by_type["research_claim"][:2],
            ],
            limit=min(limit, 4),
        )
    if "hospital_operation" in intent_set and not intent_set.intersection({"clinical_effect", "mechanism"}):
        return by_type["operation_fact"][: min(limit, 3)]
    if intent_set.intersection({"clinical_effect", "mechanism", "patient_education"}):
        return by_type["research_claim"][: min(limit, 3)]
    return ranked[:limit]


def pack_item(item: RankedCandidate) -> EvidencePackItem:
    candidate = item.candidate
    source_type = {
        "curated_answer": "curated_answer",
        "operation_fact": "hospital_operation",
        "patient_guidance": "patient_guidance",
        "research_claim": "evidence_claim",
    }[candidate.unit_type]
    evidence_role = {
        "curated_answer": "curated",
        "operation_fact": "operation",
        "patient_guidance": "guidance",
        "research_claim": "claim",
    }[candidate.unit_type]
    metadata = {
        **candidate.unit_metadata,
        "retrieval_unit_id": candidate.unit_id,
        "retrieval_unit_type": candidate.unit_type,
        "source_kind": candidate.source_kind,
        "evidence_role": evidence_role,
        "source_document_id": candidate.document_id,
        "build_key": candidate.build_key,
        "rerank_score": item.relevance,
        "source_role": item.source_role,
        "answer_mode": candidate.answer_mode,
        "claim_type": candidate.claim_type,
        "operation_topic": candidate.operation_topic,
        "rrf_score": candidate.rrf_score,
        "keyword_rank": candidate.keyword_rank,
        "vector_rank": candidate.vector_rank,
        "document_metadata": candidate.document_metadata,
    }
    if candidate.unit_type == "operation_fact":
        metadata["operation_evidence_source_type"] = candidate.unit_metadata.get("evidence_source_type")
    document_metadata = candidate.document_metadata
    source_table = (
        "curated_answer_units"
        if candidate.unit_type == "curated_answer" and candidate.unit_metadata.get("curated_overlay")
        else "retrieval_units"
    )
    return EvidencePackItem(
        item_id=candidate.unit_id,
        source_type=source_type,
        source_table=source_table,
        title=candidate.title,
        body=candidate.answer_text,
        snippet=candidate.answer_text[:500],
        source_url=candidate.source_url,
        retrieved_at=None,
        score=(item.relevance * 10_000) + int(candidate.rrf_score * 1_000_000),
        patient_answer_allowed=True,
        pmid=string_or_none(document_metadata.get("pmid")),
        doi=string_or_none(document_metadata.get("doi")),
        pmcid=string_or_none(document_metadata.get("pmcid")),
        publication_year=optional_int(document_metadata.get("publication_year")),
        study_type=string_or_none(candidate.unit_metadata.get("study_type")),
        concept_ids=candidate.concept_ids,
        matched_concept_ids=candidate.concept_ids,
        metadata=metadata,
    )


def resolved_route(plan: QueryPlan, selected: list[RankedCandidate]) -> str:
    if plan.rule_route != "out_of_scope":
        return plan.rule_route
    selected_types = {item.candidate.unit_type for item in selected}
    if "operation_fact" in selected_types:
        topics = {item.candidate.operation_topic for item in selected if item.candidate.operation_topic}
        if topics.intersection({"program_components", "facility_policy", "nutrition_education", "discharge_follow_up"}):
            return "hospital_program_unknown"
        return "hospital_admin"
    if "research_claim" in selected_types:
        return "medical_evidence"
    if "curated_answer" in selected_types:
        return "patient_education"
    return plan.rule_route


def dedupe_claim_documents(items: list[RankedCandidate]) -> list[RankedCandidate]:
    output: list[RankedCandidate] = []
    seen: set[str] = set()
    for item in items:
        if item.candidate.document_id in seen:
            continue
        seen.add(item.candidate.document_id)
        output.append(item)
    return output


def dedupe_operation_facts(items: list[RankedCandidate]) -> list[RankedCandidate]:
    output: list[RankedCandidate] = []
    seen: set[tuple[str | None, str]] = set()
    for item in items:
        key = (
            item.candidate.operation_topic,
            " ".join(item.candidate.answer_text.split()),
        )
        if key in seen:
            continue
        seen.add(key)
        output.append(item)
    return output


def interleave_slots(slots: list[list[RankedCandidate]], *, limit: int) -> list[RankedCandidate]:
    output: list[RankedCandidate] = []
    for index in range(max((len(slot) for slot in slots), default=0)):
        for slot in slots:
            if index < len(slot):
                output.append(slot[index])
                if len(output) >= limit:
                    return output
    return output


def ranked_sort_key(item: RankedCandidate) -> tuple[int, int, float, str]:
    role_priority = {"primary": 0, "supporting": 1, "context": 2}
    return (
        -item.relevance,
        role_priority.get(item.source_role, 3),
        -item.candidate.rrf_score,
        item.candidate.unit_id,
    )


def string_or_none(value: object) -> str | None:
    cleaned = str(value or "").strip()
    return cleaned or None


def optional_int(value: object) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
