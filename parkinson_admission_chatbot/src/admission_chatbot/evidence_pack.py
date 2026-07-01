from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from admission_chatbot.concept_dictionary import ConceptMatch, load_medical_concepts, match_concepts
from admission_chatbot.hospital_search import HospitalAnswerDraft, SearchHit, has_sufficient_hospital_hits, search_hospital_admin
from admission_chatbot.knowledge_graph import KnowledgeCandidate, search_knowledge_candidates
from admission_chatbot.medical_evidence import EvidenceHit, has_sufficient_evidence, search_evidence
from admission_chatbot.question_router import RouteDecision, route_question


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


def build_evidence_pack(conn, question: str, limit: int = 5, include_review: bool = False) -> EvidencePack:
    decision = route_question(question)
    concepts = load_medical_concepts()
    concept_matches = match_concepts(question, concepts, source="question")
    if decision.route == "hospital_admin":
        return build_hospital_admin_pack(conn, question, decision, concept_matches, limit)
    if decision.route == "medical_evidence":
        return build_medical_evidence_pack(conn, question, decision, concept_matches, limit, include_review)
    return blocked_pack(question, decision, concept_matches)


def build_hospital_admin_pack(
    conn,
    question: str,
    decision: RouteDecision,
    concept_matches: list[ConceptMatch],
    limit: int,
) -> EvidencePack:
    draft = search_hospital_admin(conn, question, limit=limit)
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
        metadata={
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
        },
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
