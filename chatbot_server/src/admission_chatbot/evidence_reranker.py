from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any, Mapping, Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field

from admission_chatbot.concept_dictionary import load_medical_concepts, normalize
from admission_chatbot.hybrid_retrieval import HybridCandidate
from admission_chatbot.query_planner import QueryPlan


SOURCE_ROLES = {"primary", "supporting", "context"}


@dataclass(frozen=True)
class RankedCandidate:
    candidate: HybridCandidate
    relevance: int
    directly_answers_question: bool
    concept_match: bool
    source_role: str
    reject_reason: str | None

    @property
    def accepted(self) -> bool:
        return bool(
            self.relevance >= 3
            and self.directly_answers_question
            and self.concept_match
            and not self.reject_reason
        )

    def summary(self) -> dict[str, Any]:
        return {
            "candidateId": self.candidate.unit_id,
            "relevance": self.relevance,
            "directlyAnswersQuestion": self.directly_answers_question,
            "conceptMatch": self.concept_match,
            "sourceRole": self.source_role,
            "rejectReason": self.reject_reason,
            "accepted": self.accepted,
        }


@dataclass(frozen=True)
class RerankResult:
    ranked: list[RankedCandidate]
    mode: str
    error: str | None = None


class RerankDecisionPayload(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    candidate_id: str = Field(alias="candidateId")
    relevance: int = Field(ge=0, le=4)
    directly_answers_question: bool = Field(alias="directlyAnswersQuestion")
    concept_match: bool = Field(alias="conceptMatch")
    source_role: str = Field(alias="sourceRole")
    reject_reason: str | None = Field(alias="rejectReason")


class RerankPayload(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    decisions: list[RerankDecisionPayload]


class EvidenceRerankerClient(Protocol):
    def rerank(
        self,
        *,
        model: str,
        input_messages: list[dict[str, str]],
    ) -> Sequence[Mapping[str, Any]]: ...


@dataclass(frozen=True)
class OpenAIEvidenceRerankerClient:
    api_key: str

    def rerank(
        self,
        *,
        model: str,
        input_messages: list[dict[str, str]],
    ) -> Sequence[Mapping[str, Any]]:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for evidence reranking")
        from openai import OpenAI

        response = OpenAI(api_key=self.api_key).responses.parse(
            model=model,
            input=input_messages,
            text_format=RerankPayload,
            max_output_tokens=1800,
        )
        parsed = getattr(response, "output_parsed", None) or parsed_response_item(response)
        if parsed is None:
            raise ValueError("reranker returned no parsed output")
        if isinstance(parsed, RerankPayload):
            return [item.model_dump(by_alias=True) for item in parsed.decisions]
        if isinstance(parsed, BaseModel):
            payload = parsed.model_dump(by_alias=True)
        elif isinstance(parsed, Mapping):
            payload = dict(parsed)
        else:
            raise ValueError("reranker returned an unsupported output type")
        decisions = payload.get("decisions")
        if not isinstance(decisions, list):
            raise ValueError("reranker output has no decisions list")
        return [item for item in decisions if isinstance(item, Mapping)]


def rerank_evidence(
    question: str,
    plan: QueryPlan,
    candidates: list[HybridCandidate],
    settings,
    *,
    client: EvidenceRerankerClient | None = None,
) -> RerankResult:
    if not candidates:
        return RerankResult(ranked=[], mode="none")
    rerank_enabled = bool(getattr(settings, "hybrid_rerank_enabled", True))
    reranker = client
    if rerank_enabled and reranker is None and getattr(settings, "openai_api_key", ""):
        reranker = OpenAIEvidenceRerankerClient(api_key=settings.openai_api_key)
    if not rerank_enabled:
        return RerankResult(ranked=restricted_fallback(plan, candidates), mode="restricted_disabled")
    if reranker is None:
        return RerankResult(
            ranked=restricted_fallback(plan, candidates),
            mode="restricted_fallback",
            error="OPENAI_API_KEY is not configured for reranking",
        )

    try:
        raw_decisions = reranker.rerank(
            model=getattr(settings, "openai_router_model", getattr(settings, "openai_model", "gpt-5.4-mini")),
            input_messages=build_rerank_prompt(question, plan, candidates),
        )
        ranked = parse_rerank_decisions(raw_decisions, plan=plan, candidates=candidates)
        ranked = apply_named_activity_filters(question, ranked)
        ranked = apply_unasked_claim_safety_filters(question, plan, ranked)
        ranked, explicit_coverage = ensure_explicit_intervention_coverage(plan, ranked)
        ranked, trust_coverage = ensure_trust_source_coverage(plan, ranked)
        coverage_applied = explicit_coverage or trust_coverage
        return RerankResult(
            ranked=ranked,
            mode="model_policy_coverage" if coverage_applied else "model",
        )
    except Exception as exc:
        return RerankResult(
            ranked=restricted_fallback(plan, candidates),
            mode="restricted_fallback",
            error=str(exc),
        )


def parse_rerank_decisions(
    raw_decisions: Sequence[Mapping[str, Any]],
    *,
    plan: QueryPlan,
    candidates: list[HybridCandidate],
) -> list[RankedCandidate]:
    candidates_by_id = {candidate.unit_id: candidate for candidate in candidates}
    decisions: dict[str, RankedCandidate] = {}
    for raw in raw_decisions:
        candidate_id = str(raw.get("candidateId", raw.get("candidate_id", "")))
        candidate = candidates_by_id.get(candidate_id)
        if candidate is None or candidate_id in decisions:
            continue
        relevance = clamp_int(raw.get("relevance"), minimum=0, maximum=4)
        directly_answers = bool(raw.get("directlyAnswersQuestion", raw.get("directly_answers_question", False)))
        concept_match = bool(raw.get("conceptMatch", raw.get("concept_match", False)))
        source_role = str(raw.get("sourceRole", raw.get("source_role", "supporting")))
        if source_role not in SOURCE_ROLES:
            source_role = "supporting"
        reject_reason = string_or_none(raw.get("rejectReason", raw.get("reject_reason")))
        defensive_reject = hard_filter_reject_reason(plan, candidate)
        if defensive_reject:
            relevance = 0
            directly_answers = False
            concept_match = False
            reject_reason = defensive_reject
        elif candidate.unit_type == "operation_fact" and (
            not plan.operation_topics or candidate.operation_topic in plan.operation_topics
        ):
            # Operation-topic matching is the deterministic semantic contract for
            # logistics facts; a model must not reject it only because the user
            # did not mention a medical concept.
            concept_match = True
            if reject_reason == "wrong_operation_topic":
                reject_reason = None
            if operation_policy_corrects_premise(candidate):
                relevance = max(relevance, 3)
                directly_answers = True
                reject_reason = None
        decisions[candidate_id] = RankedCandidate(
            candidate=candidate,
            relevance=relevance,
            directly_answers_question=directly_answers,
            concept_match=concept_match,
            source_role=source_role,
            reject_reason=reject_reason,
        )

    for candidate in candidates:
        if candidate.unit_id not in decisions:
            decisions[candidate.unit_id] = RankedCandidate(
                candidate=candidate,
                relevance=0,
                directly_answers_question=False,
                concept_match=False,
                source_role="context",
                reject_reason="missing_rerank_decision",
            )
    return sorted(
        decisions.values(),
        key=lambda item: (-item.relevance, -item.candidate.rrf_score, item.candidate.unit_id),
    )


def operation_policy_corrects_premise(candidate: HybridCandidate) -> bool:
    searchable = normalize(f"{candidate.title} {candidate.retrieval_text} {candidate.answer_text}")
    return any(
        term in searchable
        for term in ("시행하지않", "이용할수없", "이용불가", "운영하지않", "금지")
    )


def restricted_fallback(plan: QueryPlan, candidates: list[HybridCandidate]) -> list[RankedCandidate]:
    ranked: list[RankedCandidate] = []
    requested_concepts = set([*plan.condition_ids, *plan.intervention_ids, *plan.outcome_ids])
    for candidate in candidates:
        reject_reason = hard_filter_reject_reason(plan, candidate)
        has_deterministic_match = bool(
            candidate.keyword_rank is not None
            or requested_concepts.intersection(candidate.concept_ids)
        )
        if not reject_reason and not has_deterministic_match:
            reject_reason = "no_deterministic_match"
        ranked.append(
            RankedCandidate(
                candidate=candidate,
                relevance=3 if reject_reason is None else 0,
                directly_answers_question=reject_reason is None,
                concept_match=reject_reason is None,
                source_role=default_source_role(candidate.unit_type),
                reject_reason=reject_reason,
            )
        )
    return sorted(ranked, key=lambda item: (-item.relevance, -item.candidate.rrf_score, item.candidate.unit_id))


def apply_named_activity_filters(question: str, ranked: list[RankedCandidate]) -> list[RankedCandidate]:
    named_activity_terms: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("맨발", ("맨발", "barefoot")),
    )
    required_terms = next(
        (aliases for marker, aliases in named_activity_terms if marker in normalize(question)),
        None,
    )
    if not required_terms:
        return ranked
    output: list[RankedCandidate] = []
    for item in ranked:
        candidate = item.candidate
        searchable = normalize(f"{candidate.title} {candidate.retrieval_text} {candidate.answer_text}")
        if candidate.unit_type == "research_claim" and not any(normalize(term) in searchable for term in required_terms):
            item = replace(
                item,
                relevance=0,
                directly_answers_question=False,
                concept_match=False,
                reject_reason="named_activity_mismatch",
            )
        output.append(item)
    return output


def apply_unasked_claim_safety_filters(
    question: str,
    plan: QueryPlan,
    ranked: list[RankedCandidate],
) -> list[RankedCandidate]:
    if "trust_and_expectation" not in plan.intents or plan.explicit_intervention:
        return ranked
    normalized_question = normalize(question)
    if any(term in normalized_question for term in ("약물용량", "복용량", "질병진행")):
        return ranked
    output: list[RankedCandidate] = []
    for item in ranked:
        searchable = normalize(f"{item.candidate.title} {item.candidate.answer_text}")
        if item.candidate.unit_type == "research_claim" and any(
            term in searchable for term in ("약물의용량", "복용량감소", "질병진행을지연")
        ):
            item = replace(
                item,
                relevance=0,
                directly_answers_question=False,
                concept_match=False,
                reject_reason="unasked_medication_or_progression_claim",
            )
        output.append(item)
    return output


def ensure_explicit_intervention_coverage(
    plan: QueryPlan,
    ranked: list[RankedCandidate],
) -> tuple[list[RankedCandidate], bool]:
    if (
        not plan.explicit_intervention
        or not plan.intervention_ids
        or any(item.accepted and item.candidate.unit_type == "research_claim" for item in ranked)
    ):
        return ranked, False
    concepts = {concept.concept_id: concept for concept in load_medical_concepts()}
    eligible: list[RankedCandidate] = []
    for item in ranked:
        candidate = item.candidate
        if candidate.unit_type != "research_claim" or candidate.claim_type not in plan.requested_claim_types:
            continue
        concepts_by_role: dict[str, set[str]] = {}
        for concept in candidate.concepts:
            concepts_by_role.setdefault(str(concept.get("role")), set()).add(str(concept.get("concept_id")))
        conditions = concepts_by_role.get("condition", set())
        interventions = concepts_by_role.get("intervention", set())
        matched_interventions = set(plan.intervention_ids).intersection(interventions)
        if not matched_interventions or conditions.difference(set(plan.condition_ids)):
            continue
        searchable = normalize(f"{candidate.title} {candidate.answer_text}")
        if any(term in searchable for term in ("incidence", "발생위험", "riskreduction")):
            continue
        if not any(
            normalize(term) in searchable
            for concept_id in matched_interventions
            for term in concepts.get(concept_id, empty_concept()).match_terms
            if term
        ):
            continue
        eligible.append(item)
    if not eligible:
        return ranked, False
    selected = sorted(
        eligible,
        key=lambda item: (-item.relevance, -item.candidate.rrf_score, item.candidate.unit_id),
    )[0]
    output = [
        replace(
            item,
            relevance=3,
            directly_answers_question=True,
            concept_match=True,
            source_role="supporting",
            reject_reason=None,
        )
        if item.candidate.unit_id == selected.candidate.unit_id
        else item
        for item in ranked
    ]
    return sorted(output, key=lambda item: (-item.relevance, -item.candidate.rrf_score, item.candidate.unit_id)), True


def ensure_trust_source_coverage(
    plan: QueryPlan,
    ranked: list[RankedCandidate],
) -> tuple[list[RankedCandidate], bool]:
    """Fill the program and research slots for broad treatment-trust questions.

    The policy is intentionally narrow: it never runs for an explicit
    intervention and excludes claims centered on another condition or disease
    incidence. It exists because the model can otherwise reject every concrete
    treatment merely because the user asked about "several treatments".
    """
    if (
        "trust_and_expectation" not in plan.intents
        or plan.explicit_intervention
    ):
        return ranked, False

    output = list(ranked)
    coverage_applied = False
    if not any(
        item.accepted
        and item.candidate.unit_type == "operation_fact"
        and item.candidate.operation_topic == "program_components"
        for item in output
    ):
        program_fact = next(
            (
                item
                for item in output
                if item.candidate.unit_type == "operation_fact"
                and item.candidate.operation_topic == "program_components"
            ),
            None,
        )
        if program_fact is not None:
            output = [
                replace(
                    item,
                    relevance=3,
                    directly_answers_question=True,
                    concept_match=True,
                    source_role="primary",
                    reject_reason=None,
                )
                if item.candidate.unit_id == program_fact.candidate.unit_id
                else item
                for item in output
            ]
            coverage_applied = True

    if any(item.accepted and item.candidate.unit_type == "research_claim" for item in output):
        return sorted(
            output,
            key=lambda item: (-item.relevance, -item.candidate.rrf_score, item.candidate.unit_id),
        ), coverage_applied

    eligible: list[tuple[int, RankedCandidate]] = []
    for item in output:
        candidate = item.candidate
        if candidate.unit_type != "research_claim" or candidate.claim_type != "clinical_effect":
            continue
        concepts_by_role: dict[str, set[str]] = {}
        for concept in candidate.concepts:
            concepts_by_role.setdefault(str(concept.get("role")), set()).add(str(concept.get("concept_id")))
        conditions = concepts_by_role.get("condition", set())
        interventions = concepts_by_role.get("intervention", set())
        if not interventions or "parkinson_disease" not in conditions:
            continue
        if conditions.difference({"parkinson_disease"}):
            continue
        searchable = f"{candidate.title} {candidate.answer_text}".lower()
        if any(
            term in normalize(searchable)
            for term in ("incidence", "발생위험", "riskreduction", "약물의용량", "질병진행을지연")
        ):
            continue
        eligible.append((len(interventions), item))
    if not eligible:
        return output, coverage_applied

    _, selected = sorted(
        eligible,
        key=lambda pair: (
            -pair[0],
            -pair[1].relevance,
            -pair[1].candidate.rrf_score,
            pair[1].candidate.unit_id,
        ),
    )[0]
    output = [
        replace(
            item,
            relevance=3,
            directly_answers_question=True,
            concept_match=True,
            source_role="supporting",
            reject_reason=None,
        )
        if item.candidate.unit_id == selected.candidate.unit_id
        else item
        for item in output
    ]
    return sorted(output, key=lambda item: (-item.relevance, -item.candidate.rrf_score, item.candidate.unit_id)), True


class _EmptyConcept:
    match_terms: list[str] = []


def empty_concept() -> _EmptyConcept:
    return _EmptyConcept()


def hard_filter_reject_reason(plan: QueryPlan, candidate: HybridCandidate) -> str | None:
    concepts_by_role: dict[str, set[str]] = {}
    for concept in candidate.concepts:
        concepts_by_role.setdefault(str(concept.get("role")), set()).add(str(concept.get("concept_id")))
    if plan.condition_ids and not set(plan.condition_ids).intersection(concepts_by_role.get("condition", set())):
        return "wrong_condition"
    if candidate.unit_type == "research_claim" and plan.explicit_intervention and plan.intervention_ids:
        if not set(plan.intervention_ids).intersection(concepts_by_role.get("intervention", set())):
            return "wrong_intervention"
    if candidate.unit_type == "operation_fact" and plan.operation_topics:
        if candidate.operation_topic not in plan.operation_topics:
            return "wrong_operation_topic"
    if candidate.unit_type == "research_claim" and plan.requested_claim_types:
        if candidate.claim_type not in plan.requested_claim_types:
            return "wrong_claim_type"
    if candidate.unit_type not in plan.preferred_unit_types:
        return "unrequested_source_type"
    return None


def build_rerank_prompt(
    question: str,
    plan: QueryPlan,
    candidates: list[HybridCandidate],
) -> list[dict[str, str]]:
    system = (
        "You rerank evidence candidates for a Korean patient-facing hospital chatbot. "
        "Do not answer the question. Evaluate every candidate exactly once. "
        "relevance is an integer from 0 to 4; only 3 or 4 means the item directly helps answer the question. "
        "Reject a different intervention, condition, hospital operation topic, or claim type even when words overlap. "
        "Reject clinical-effect claims for a pure hospital logistics question and operating facts used as proof of clinical effect. "
        "For a multi-intent question, directlyAnswersQuestion means the candidate directly answers at least one requested intent; "
        "it does not need to answer the entire compound question by itself. "
        "When the question names an activity or therapy that has no catalog concept, accept a research claim only when its retrievalText "
        "actually studies that named activity or therapy; same-condition evidence about another intervention is lexical or semantic noise. "
        "Judge topical relevance separately from evidence strength. Do not lower relevance merely because a directly relevant claim is "
        "cautious or reports limited evidence; answerMode controls how strongly it may later be worded. "
        "For trust_and_expectation without an explicit intervention, a program_components operating fact may identify the treatment set, "
        "and representative Parkinson treatment claims directly answer the request for an evidence overview. For this plan, set relevance "
        "to at least 3, directlyAnswersQuestion=true, and conceptMatch=true for a clinical-effect claim about a concrete Parkinson treatment, "
        "unless the claim primarily studies a different condition or population. Do not use wrong_intervention when explicitIntervention=false "
        "for this trust intent, and do not reject a candidate merely because it covers only one treatment or one intent. "
        "A curated answer may be primary when its representative question directly matches. "
        "Use rejectReason null only for accepted evidence; otherwise use a short code such as wrong_intervention, "
        "wrong_operation_topic, indirect_only, or lexical_overlap_only."
    )
    payload = {
        "question": question,
        "queryPlan": plan.as_dict(),
        "candidates": [
            {
                "candidateId": candidate.unit_id,
                "unitType": candidate.unit_type,
                "sourceKind": candidate.source_kind,
                "claimType": candidate.claim_type,
                "operationTopic": candidate.operation_topic,
                "concepts": candidate.concepts,
                "retrievalText": candidate.retrieval_text,
                "sourceMetadata": candidate.document_metadata,
                "rrfScore": candidate.rrf_score,
            }
            for candidate in candidates
        ],
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def default_source_role(unit_type: str) -> str:
    return "primary" if unit_type in {"curated_answer", "operation_fact"} else "supporting"


def parsed_response_item(response: Any) -> Any | None:
    for output in getattr(response, "output", []) or []:
        for item in getattr(output, "content", []) or []:
            parsed = getattr(item, "parsed", None)
            if parsed is not None:
                return parsed
    return None


def clamp_int(value: Any, *, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return minimum
    return min(max(parsed, minimum), maximum)


def string_or_none(value: Any) -> str | None:
    cleaned = str(value or "").strip()
    return cleaned or None
