from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any, Mapping, Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field

from admission_chatbot.concept_dictionary import load_medical_concepts, match_concepts, normalize
from admission_chatbot.conversation_plan import ConversationPlan
from admission_chatbot.hybrid_retrieval import HybridCandidate


RELATIONSHIPS = {"direct", "partial", "premise_correction", "context", "irrelevant"}


@dataclass(frozen=True)
class FacetRankedCandidate:
    candidate: HybridCandidate
    relevance: int
    relationship: str
    covered_facet_ids: list[str]
    source_role: str
    reject_reason: str | None

    @property
    def accepted(self) -> bool:
        return bool(
            self.relevance >= 3
            and self.relationship in {"direct", "partial", "premise_correction"}
            and self.covered_facet_ids
            and not self.reject_reason
        )

    def summary(self) -> dict[str, Any]:
        return {
            "candidateId": self.candidate.unit_id,
            "relevance": self.relevance,
            "relationship": self.relationship,
            "coveredFacetIds": self.covered_facet_ids,
            "sourceRole": self.source_role,
            "rejectReason": self.reject_reason,
            "accepted": self.accepted,
        }


@dataclass(frozen=True)
class FacetRerankResult:
    ranked: list[FacetRankedCandidate]
    mode: str
    error: str | None = None


class FacetDecisionPayload(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    candidate_id: str = Field(alias="candidateId")
    relevance: int = Field(ge=0, le=4)
    relationship: str
    covered_facet_ids: list[str] = Field(alias="coveredFacetIds")
    source_role: str = Field(alias="sourceRole")
    reject_reason: str | None = Field(alias="rejectReason")


class FacetRerankPayload(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    decisions: list[FacetDecisionPayload]


class FacetRerankerClient(Protocol):
    def rerank(self, *, model: str, input_messages: list[dict[str, str]]) -> Sequence[Mapping[str, Any]]: ...


@dataclass(frozen=True)
class OpenAIFacetRerankerClient:
    api_key: str

    def rerank(self, *, model: str, input_messages: list[dict[str, str]]) -> Sequence[Mapping[str, Any]]:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for facet reranking")
        from openai import OpenAI

        response = OpenAI(api_key=self.api_key).responses.parse(
            model=model,
            input=input_messages,
            text_format=FacetRerankPayload,
            max_output_tokens=1400,
        )
        parsed = getattr(response, "output_parsed", None)
        if not isinstance(parsed, BaseModel):
            raise ValueError("facet reranker returned no parsed output")
        return parsed.model_dump(by_alias=True)["decisions"]


def rerank_for_facets(
    plan: ConversationPlan,
    candidates: list[HybridCandidate],
    settings,
    *,
    client: FacetRerankerClient | None = None,
) -> FacetRerankResult:
    if not candidates:
        return FacetRerankResult([], "none")
    deterministic = deterministic_fallback(plan, candidates)
    if (
        not requires_model_reranker(plan)
        or covers_required_facets(plan, deterministic)
        or not has_semantically_plausible_candidates(plan, candidates)
    ):
        return FacetRerankResult(deterministic, "deterministic")
    reranker = client
    if reranker is None and getattr(settings, "openai_api_key", ""):
        reranker = OpenAIFacetRerankerClient(api_key=settings.openai_api_key)
    if reranker is None:
        return FacetRerankResult(deterministic_fallback(plan, candidates), "deterministic_fallback")
    try:
        model_candidates = [
            candidate
            for candidate in candidates
            if deterministic_matching_facets(plan, candidate)
            and hard_reject_reason(plan, candidate) is None
        ][:12]
        decisions = reranker.rerank(
            model=getattr(settings, "openai_router_model", getattr(settings, "openai_model", "gpt-5.4-mini")),
            input_messages=build_facet_rerank_prompt(plan, model_candidates),
        )
        ranked = parse_decisions(plan, model_candidates, decisions)
        return FacetRerankResult(ranked, "model")
    except Exception as exc:
        return FacetRerankResult(deterministic_fallback(plan, candidates), "deterministic_fallback", str(exc))


def parse_decisions(
    plan: ConversationPlan,
    candidates: list[HybridCandidate],
    decisions: Sequence[Mapping[str, Any]],
) -> list[FacetRankedCandidate]:
    by_id = {candidate.unit_id: candidate for candidate in candidates}
    allowed_facets = {facet.facet_id for facet in plan.facets}
    output: dict[str, FacetRankedCandidate] = {}
    for raw in decisions:
        candidate_id = str(raw.get("candidateId") or "")
        candidate = by_id.get(candidate_id)
        if candidate is None or candidate_id in output:
            continue
        relationship = str(raw.get("relationship") or "irrelevant")
        if relationship not in RELATIONSHIPS:
            relationship = "irrelevant"
        compatible_facets = deterministic_matching_facets(plan, candidate)
        covered = [
            str(value)
            for value in raw.get("coveredFacetIds", [])
            if str(value) in allowed_facets and str(value) in compatible_facets
        ]
        relevance = clamp_int(raw.get("relevance"), 0, 4)
        reject_reason = string_or_none(raw.get("rejectReason"))
        hard_reject = hard_reject_reason(plan, candidate)
        if hard_reject:
            relationship, covered, relevance, reject_reason = "irrelevant", [], 0, hard_reject
        else:
            exact_facets = compatible_facets
            if candidate.unit_type in {"operation_fact", "patient_guidance"} and exact_facets:
                covered = list(dict.fromkeys([*covered, *exact_facets]))
                if reject_reason == "wrong_operation_topic":
                    reject_reason = None
                if corrects_premise(candidate):
                    relationship, relevance, reject_reason = "premise_correction", max(relevance, 3), None
            if (
                candidate.unit_type == "research_claim"
                and relationship == "context"
                and relevance >= 3
                and broad_treatment_question(plan)
                and compatible_facets
            ):
                relationship, covered, reject_reason = "partial", compatible_facets, None
        output[candidate_id] = FacetRankedCandidate(
            candidate=candidate,
            relevance=relevance,
            relationship=relationship,
            covered_facet_ids=covered,
            source_role=str(raw.get("sourceRole") or default_source_role(candidate.unit_type)),
            reject_reason=reject_reason,
        )
    for candidate in candidates:
        if candidate.unit_id not in output:
            output[candidate.unit_id] = deterministic_candidate(plan, candidate)
    return sorted(output.values(), key=rank_key)


def deterministic_fallback(plan: ConversationPlan, candidates: list[HybridCandidate]) -> list[FacetRankedCandidate]:
    return sorted([deterministic_candidate(plan, candidate) for candidate in candidates], key=rank_key)


def deterministic_candidate(plan: ConversationPlan, candidate: HybridCandidate) -> FacetRankedCandidate:
    reject = hard_reject_reason(plan, candidate)
    facets = deterministic_matching_facets(plan, candidate)
    rank_match = bool(
        (candidate.keyword_rank is not None and candidate.keyword_rank <= 3)
        or (candidate.vector_rank is not None and candidate.vector_rank <= 3)
    )
    deterministic_match = bool(facets) and (
        candidate.unit_type == "operation_fact" or rank_match
    )
    if not reject and not deterministic_match:
        reject = "no_deterministic_match"
    relationship = "premise_correction" if corrects_premise(candidate) and facets else "direct"
    return FacetRankedCandidate(
        candidate=candidate,
        relevance=3 if not reject else 0,
        relationship=relationship if not reject else "irrelevant",
        covered_facet_ids=facets if not reject else [],
        source_role=default_source_role(candidate.unit_type),
        reject_reason=reject,
    )


def hard_reject_reason(plan: ConversationPlan, candidate: HybridCandidate) -> str | None:
    by_role: dict[str, set[str]] = {}
    for concept in candidate.concepts:
        by_role.setdefault(str(concept.get("role")), set()).add(str(concept.get("concept_id")))
    explicit_matches = match_concepts(
        plan.standalone_question,
        load_medical_concepts(),
        source="supabase_v2_rerank_filter",
    )
    conditions = {
        *(match.concept_id for match in explicit_matches if match.role == "condition"),
        *plan.condition_ids,
    }
    interventions = {
        *(match.concept_id for match in explicit_matches if match.role == "intervention"),
        *plan.intervention_ids,
    }
    if candidate.unit_type in {"research_claim", "patient_guidance", "curated_answer"} and conditions:
        if by_role.get("condition") and not conditions.intersection(by_role.get("condition", set())):
            return "wrong_condition"
    specific = interventions.difference({"exercise_therapy", "traditional_medicine_general"})
    if candidate.unit_type in {"research_claim", "patient_guidance", "curated_answer"} and specific:
        if not specific.intersection(by_role.get("intervention", set())):
            return "wrong_intervention"
    normalized_question = normalize(" ".join([plan.standalone_question, *(facet.query for facet in plan.facets)]))
    normalized_candidate = normalize(f"{candidate.title} {candidate.retrieval_text} {candidate.answer_text}")
    if (
        candidate.unit_type in {"research_claim", "patient_guidance"}
        and "맨발" in normalized_question
        and "맨발" not in normalized_candidate
    ):
        return "wrong_intervention"
    if candidate.unit_type == "research_claim" and asks_exercise_intervention(plan):
        exercise_ids = {"exercise_therapy", "physical_therapy", "tai_chi", "mars_pd_exercise"}
        if not exercise_ids.intersection(by_role.get("intervention", set())):
            return "wrong_intervention"
        if "고강도" in normalized_question:
            candidate_text = normalize(f"{candidate.title} {candidate.retrieval_text} {candidate.answer_text}")
            if not any(term in candidate_text for term in ("고강도", "highintensity", "vigorous")):
                return "missing_question_anchor"
    if candidate.unit_type == "research_claim" and plan.outcome_ids:
        outcomes = by_role.get("outcome", set())
        if outcomes and not set(plan.outcome_ids).intersection(outcomes):
            return "wrong_outcome"
    if candidate.unit_type == "research_claim" and is_treatment_expectation_question(plan):
        candidate_text = normalize(f"{candidate.title} {candidate.retrieval_text} {candidate.answer_text}")
        if any(term in candidate_text for term in ("발생위험", "발병위험", "incidence", "예방")):
            return "wrong_outcome"
    if candidate.unit_type in {"curated_answer", "operation_fact", "patient_guidance"}:
        anchor_reject = missing_required_operational_anchor(plan, candidate)
        if anchor_reject:
            return anchor_reject
        keyword_score = float(candidate.keyword_score or 0.0)
        vector_score = float(candidate.vector_score or 0.0)
        has_retrieval_score = candidate.keyword_score is not None or candidate.vector_score is not None
        exact_operation_topic = bool(
            candidate.unit_type == "operation_fact"
            and candidate.operation_topic
            and any(candidate.operation_topic in facet.operation_topics for facet in plan.facets)
        )
        if has_retrieval_score and keyword_score < 0.32 and vector_score < 0.47 and not exact_operation_topic:
            return "weak_semantic_match"
    return None


def missing_required_operational_anchor(
    plan: ConversationPlan,
    candidate: HybridCandidate,
) -> str | None:
    question = normalize(" ".join([plan.standalone_question, *(facet.query for facet in plan.facets)]))
    text = normalize(f"{candidate.title} {candidate.question_pattern or ''} {candidate.retrieval_text} {candidate.answer_text}")
    requirements: list[tuple[bool, tuple[str, ...]]] = [
        (any(term in question for term in ("보호자", "상주", "간병")), ("보호자", "상주", "간병")),
        ("주차" in question, ("주차",)),
        (any(term in question for term in ("실비", "실손")), ("실비", "실손", "보험청구")),
        (
            any(term in question for term in ("몇인실", "인실", "1인", "2인", "3인", "4인")),
            ("인실", "1인", "2인", "3인", "4인", "다인실"),
        ),
        ("병실" in question and any(term in question for term in ("변경", "바꿀", "옮길")), ("변경", "바꿀", "옮길")),
        (any(term in question for term in ("환자식", "식단")), ("환자식", "식단", "치료식")),
        ("맛" in question, ("맛", "기호", "만족도")),
        ("봉침" in question, ("봉침", "봉약침")),
    ]
    for required, anchors in requirements:
        if required and not any(anchor in text for anchor in anchors):
            return "missing_question_anchor"
    asks_schedule = any(term in question for term in ("기간", "일정", "몇일", "며칠", "몇주", "몇개월"))
    schedule_anchors = ("기간", "일정", "몇일", "며칠", "몇주", "몇개월", "주간", "일간")
    if asks_schedule and not any(anchor in text for anchor in schedule_anchors) and not corrects_premise(candidate):
        return "missing_question_anchor"
    return None


def deterministic_matching_facets(plan: ConversationPlan, candidate: HybridCandidate) -> list[str]:
    source = {
        "curated_answer": "curated_answer",
        "operation_fact": "hospital_operation",
        "patient_guidance": "patient_guidance",
        "research_claim": "research_claim",
    }.get(candidate.unit_type)
    output: list[str] = []
    for facet in plan.facets:
        if source not in facet.source_types:
            continue
        compatible_candidate_facets = {facet.facet_id}
        if facet.facet_id == "hospital_service":
            compatible_candidate_facets.update({"contact", "program_components"})
        elif facet.facet_id == "schedule":
            compatible_candidate_facets.update(facet.operation_topics)
        elif facet.facet_id == "trust_and_expectation":
            compatible_candidate_facets.update(
                {"clinical_effect", "program_components", "price_policy", "patient_education"}
            )
        if candidate.unit_type == "research_claim":
            compatible_candidate_facets.update(facet.claim_types)
        if candidate.facets and not compatible_candidate_facets.intersection(candidate.facets):
            continue
        if candidate.unit_type in {"operation_fact", "patient_guidance"} and facet.operation_topics:
            if candidate.operation_topic not in facet.operation_topics:
                continue
        if candidate.unit_type == "research_claim" and facet.claim_types:
            if candidate.claim_type not in facet.claim_types:
                continue
        output.append(facet.facet_id)
    return output


def build_facet_rerank_prompt(plan: ConversationPlan, candidates: list[HybridCandidate]) -> list[dict[str, str]]:
    system = (
        "You rerank evidence for a Korean patient-facing hospital chatbot. Do not answer. Evaluate every candidate once. "
        "Label relationship direct, partial, premise_correction, context, or irrelevant and list covered facet IDs. "
        "A policy that says a requested service is not offered directly corrects the question premise. "
        "Do not reject a fact merely because it answers only one facet. Reject wrong conditions and concrete interventions. "
        "Operating facts cannot prove treatment effects; research claims cannot prove current hospital services. "
        "Only relevance 3 or 4 may be used. Use rejectReason null for usable evidence."
    )
    payload = {
        "question": plan.standalone_question,
        "facets": [facet.as_dict() for facet in plan.facets],
        "candidates": [
            {
                "candidateId": item.unit_id,
                "unitType": item.unit_type,
                "claimType": item.claim_type,
                "operationTopic": item.operation_topic,
                "concepts": item.concepts,
                "retrievalText": item.retrieval_text,
                "answerMode": item.answer_mode,
            }
            for item in candidates
        ],
    }
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def corrects_premise(candidate: HybridCandidate) -> bool:
    if candidate.unit_type not in {"operation_fact", "patient_guidance"}:
        return False
    text = normalize(f"{candidate.title} {candidate.retrieval_text} {candidate.answer_text}")
    return any(term in text for term in ("시행하지않", "이용할수없", "이용불가", "운영하지않", "금지"))


def default_source_role(unit_type: str) -> str:
    return "supporting" if unit_type == "research_claim" else "primary"


def rank_key(item: FacetRankedCandidate) -> tuple[int, int, float, str]:
    relation = {"direct": 0, "premise_correction": 0, "partial": 1, "context": 2, "irrelevant": 3}
    return (-item.relevance, relation[item.relationship], -item.candidate.rrf_score, item.candidate.unit_id)


def clamp_int(value: Any, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return minimum
    return min(maximum, max(minimum, parsed))


def string_or_none(value: Any) -> str | None:
    cleaned = str(value or "").strip()
    return cleaned or None


def requires_model_reranker(plan: ConversationPlan) -> bool:
    if plan.safety.level == "personalization":
        return True
    facet_ids = {facet.facet_id for facet in plan.facets}
    if "general_information" in facet_ids:
        return True
    has_operation = any("hospital_operation" in facet.source_types for facet in plan.facets)
    has_research = any("research_claim" in facet.source_types for facet in plan.facets)
    return has_operation and has_research and len(plan.facets) > 1


def broad_treatment_question(plan: ConversationPlan) -> bool:
    normalized = normalize(plan.standalone_question)
    return "치료" in normalized and any(term in normalized for term in ("여러", "여러가지", "받고있는", "진짜"))


def is_treatment_expectation_question(plan: ConversationPlan) -> bool:
    normalized = normalize(plan.standalone_question)
    return "trust_and_expectation" in {facet.facet_id for facet in plan.facets} or (
        "치료" in normalized and any(term in normalized for term in ("효과", "도움", "진짜", "필요"))
    )


def asks_exercise_intervention(plan: ConversationPlan) -> bool:
    normalized = normalize(" ".join([plan.standalone_question, *(facet.query for facet in plan.facets)]))
    explicit_exercise_terms = (
        "고강도운동",
        "근력운동",
        "유산소",
        "운동치료",
        "운동프로그램",
        "운동하면",
        "운동해",
        "운동을",
        "운동이",
        "걷기",
        "태극권",
    )
    if any(term in normalized for term in explicit_exercise_terms):
        return True
    motor_outcome_terms = ("운동증상", "운동기능", "운동장애", "운동합병증")
    return "운동" in normalized and not any(term in normalized for term in motor_outcome_terms)


def covers_required_facets(plan: ConversationPlan, ranked: Sequence[FacetRankedCandidate]) -> bool:
    covered = {
        facet_id
        for item in ranked
        if item.accepted
        for facet_id in item.covered_facet_ids
    }
    required = {facet.facet_id for facet in plan.facets if facet.required}
    return bool(required) and required.issubset(covered)


def has_semantically_plausible_candidates(
    plan: ConversationPlan,
    candidates: Sequence[HybridCandidate],
) -> bool:
    return any(
        deterministic_matching_facets(plan, candidate)
        and hard_reject_reason(plan, candidate) is None
        for candidate in candidates
    )
