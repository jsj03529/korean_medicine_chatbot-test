from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any, Mapping, Protocol

from pydantic import BaseModel, ConfigDict, Field

from admission_chatbot.concept_dictionary import MedicalConcept, load_medical_concepts, match_concepts
from admission_chatbot.question_router import SAFETY_ROUTES, RouteDecision, normalize, route_question


ALLOWED_INTENTS = {
    "curated_answer",
    "hospital_operation",
    "clinical_effect",
    "mechanism",
    "patient_education",
    "trust_and_expectation",
}
ALLOWED_OPERATION_TOPICS = {
    "admission_preparation",
    "admission_process",
    "contact",
    "price_policy",
    "facility_policy",
    "nutrition_education",
    "discharge_follow_up",
    "program_components",
    "general_operation",
}
ALLOWED_CLAIM_TYPES = {"summary", "mechanism", "clinical_effect"}
ALLOWED_UNIT_TYPES = {"curated_answer", "operation_fact", "research_claim"}
BROAD_INTERVENTION_IDS = {
    "exercise_therapy",
    "traditional_medicine_general",
}


class SafetyQueryPlanError(ValueError):
    """Raised when a caller tries to plan a safety-gated question."""


@dataclass(frozen=True)
class QueryPlan:
    intents: list[str]
    condition_ids: list[str]
    intervention_ids: list[str]
    outcome_ids: list[str]
    operation_topics: list[str]
    requested_claim_types: list[str]
    preferred_unit_types: list[str]
    explicit_intervention: bool
    needs_clarification: bool
    rule_route: str
    planner_mode: str
    planner_error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "intents": self.intents,
            "conditionIds": self.condition_ids,
            "interventionIds": self.intervention_ids,
            "outcomeIds": self.outcome_ids,
            "operationTopics": self.operation_topics,
            "requestedClaimTypes": self.requested_claim_types,
            "preferredUnitTypes": self.preferred_unit_types,
            "explicitIntervention": self.explicit_intervention,
            "needsClarification": self.needs_clarification,
            "ruleRoute": self.rule_route,
            "plannerMode": self.planner_mode,
            "plannerError": self.planner_error,
        }


class QueryPlanPayload(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    intents: list[str]
    condition_ids: list[str] = Field(alias="conditionIds")
    intervention_ids: list[str] = Field(alias="interventionIds")
    outcome_ids: list[str] = Field(alias="outcomeIds")
    operation_topics: list[str] = Field(alias="operationTopics")
    requested_claim_types: list[str] = Field(alias="requestedClaimTypes")
    preferred_unit_types: list[str] = Field(alias="preferredUnitTypes")
    explicit_intervention: bool = Field(alias="explicitIntervention")
    needs_clarification: bool = Field(alias="needsClarification")


class QueryPlannerClient(Protocol):
    def create_plan(
        self,
        *,
        model: str,
        input_messages: list[dict[str, str]],
    ) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class OpenAIQueryPlannerClient:
    api_key: str

    def create_plan(
        self,
        *,
        model: str,
        input_messages: list[dict[str, str]],
    ) -> Mapping[str, Any]:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for query planning")
        from openai import OpenAI

        response = OpenAI(api_key=self.api_key).responses.parse(
            model=model,
            input=input_messages,
            text_format=QueryPlanPayload,
            max_output_tokens=500,
        )
        parsed = getattr(response, "output_parsed", None) or parsed_response_item(response)
        if parsed is None:
            raise ValueError("query planner returned no parsed output")
        if isinstance(parsed, BaseModel):
            return parsed.model_dump(by_alias=True)
        if isinstance(parsed, Mapping):
            return parsed
        raise ValueError("query planner returned an unsupported output type")


def build_query_plan(
    question: str,
    conversation_context: Mapping[str, Any] | None,
    settings,
    *,
    decision: RouteDecision | None = None,
    client: QueryPlannerClient | None = None,
) -> QueryPlan:
    decision = decision or route_question(question)
    if decision.route in SAFETY_ROUTES:
        raise SafetyQueryPlanError(f"Safety route must be handled before query planning: {decision.route}")

    concepts = load_medical_concepts()
    fallback = fallback_query_plan(question, decision=decision, concepts=concepts)
    planner_client = client
    if planner_client is None and getattr(settings, "openai_api_key", ""):
        planner_client = OpenAIQueryPlannerClient(api_key=settings.openai_api_key)
    if planner_client is None:
        return replace(fallback, planner_error="OPENAI_API_KEY is not configured for query planning")

    try:
        payload = planner_client.create_plan(
            model=getattr(settings, "openai_router_model", getattr(settings, "openai_model", "gpt-5.4-mini")),
            input_messages=build_query_plan_prompt(
                question,
                conversation_context=conversation_context or {},
                concepts=concepts,
                fallback=fallback,
            ),
        )
        return normalize_model_plan(
            payload,
            question=question,
            decision=decision,
            concepts=concepts,
            fallback=fallback,
        )
    except Exception as exc:
        return replace(fallback, planner_error=str(exc))


def fallback_query_plan(
    question: str,
    *,
    decision: RouteDecision | None = None,
    concepts: list[MedicalConcept] | None = None,
) -> QueryPlan:
    decision = decision or route_question(question)
    if decision.route in SAFETY_ROUTES:
        raise SafetyQueryPlanError(f"Safety route must be handled before query planning: {decision.route}")
    concepts = concepts or load_medical_concepts()
    matches = match_concepts(question, concepts, source="hybrid_query_fallback")
    condition_ids = dedupe([match.concept_id for match in matches if match.role == "condition"])
    intervention_ids = dedupe([match.concept_id for match in matches if match.role == "intervention"])
    outcome_ids = dedupe([match.concept_id for match in matches if match.role in {"outcome", "symptom"}])
    intents = intents_for_route(decision.route, question)
    operation_topics = detect_operation_topics(question) if "hospital_operation" in intents else []
    if decision.route == "hospital_service" and not operation_topics:
        operation_topics = ["contact"]
    elif decision.route == "hospital_program_unknown" and not operation_topics:
        operation_topics = ["program_components"]
    claim_types = requested_claim_types(question, intents)
    preferred_types = preferred_unit_types(intents)
    return QueryPlan(
        intents=intents,
        condition_ids=condition_ids,
        intervention_ids=intervention_ids,
        outcome_ids=outcome_ids,
        operation_topics=operation_topics,
        requested_claim_types=claim_types,
        preferred_unit_types=preferred_types,
        explicit_intervention=has_specific_intervention(intervention_ids),
        needs_clarification=False,
        rule_route=decision.route,
        planner_mode="fallback",
    )


def normalize_model_plan(
    payload: Mapping[str, Any],
    *,
    question: str,
    decision: RouteDecision,
    concepts: list[MedicalConcept],
    fallback: QueryPlan,
) -> QueryPlan:
    known_by_role: dict[str, set[str]] = {"condition": set(), "intervention": set(), "outcome": set()}
    for concept in concepts:
        role = "outcome" if concept.concept_type in {"symptom", "outcome"} else concept.concept_type
        if role in known_by_role:
            known_by_role[role].add(concept.concept_id)

    explicit_matches = match_concepts(question, concepts, source="hybrid_query_explicit")
    explicit_conditions = [match.concept_id for match in explicit_matches if match.role == "condition"]
    explicit_interventions = [match.concept_id for match in explicit_matches if match.role == "intervention"]
    explicit_outcomes = [match.concept_id for match in explicit_matches if match.role in {"outcome", "symptom"}]

    intents = dedupe([
        *fallback.intents,
        *allowed_values(payload.get("intents"), ALLOWED_INTENTS),
    ])
    model_conditions = allowed_values(
        payload.get("conditionIds", payload.get("condition_ids")), known_by_role["condition"]
    )
    model_interventions = allowed_values(
        payload.get("interventionIds", payload.get("intervention_ids")), known_by_role["intervention"]
    )
    model_outcomes = allowed_values(
        payload.get("outcomeIds", payload.get("outcome_ids")), known_by_role["outcome"]
    )
    condition_ids = dedupe(explicit_conditions or model_conditions or fallback.condition_ids)
    intervention_ids = dedupe(explicit_interventions or model_interventions or fallback.intervention_ids)
    outcome_ids = dedupe(explicit_outcomes or model_outcomes or fallback.outcome_ids)
    operation_topics = normalize_operation_topics([
        *fallback.operation_topics,
        *allowed_values(
            payload.get("operationTopics", payload.get("operation_topics")),
            ALLOWED_OPERATION_TOPICS,
        ),
    ])
    if operation_topics:
        intents = dedupe([*intents, "hospital_operation"])
    claim_types = dedupe([
        *fallback.requested_claim_types,
        *allowed_values(
            payload.get("requestedClaimTypes", payload.get("requested_claim_types")),
            ALLOWED_CLAIM_TYPES,
        ),
    ])
    preferred = dedupe([
        *preferred_unit_types(intents),
        *allowed_values(
            payload.get("preferredUnitTypes", payload.get("preferred_unit_types")),
            ALLOWED_UNIT_TYPES,
        ),
    ])
    if operation_topics:
        preferred = dedupe([*preferred, "operation_fact"])

    return QueryPlan(
        intents=intents,
        condition_ids=condition_ids,
        intervention_ids=intervention_ids,
        outcome_ids=outcome_ids,
        operation_topics=operation_topics,
        requested_claim_types=claim_types,
        preferred_unit_types=preferred,
        explicit_intervention=has_specific_intervention(explicit_interventions) or (
            bool(payload.get("explicitIntervention", payload.get("explicit_intervention", False)))
            and has_specific_intervention(intervention_ids)
        ),
        needs_clarification=bool(payload.get("needsClarification", payload.get("needs_clarification", False))),
        rule_route=decision.route,
        planner_mode="model",
    )


def build_query_plan_prompt(
    question: str,
    *,
    conversation_context: Mapping[str, Any],
    concepts: list[MedicalConcept],
    fallback: QueryPlan,
) -> list[dict[str, str]]:
    concept_catalog = [
        {
            "conceptId": concept.concept_id,
            "role": "outcome" if concept.concept_type in {"symptom", "outcome"} else concept.concept_type,
            "label": concept.preferred_label_ko,
        }
        for concept in concepts
        if concept.concept_type in {"condition", "intervention", "symptom", "outcome"}
    ]
    system = (
        "You plan retrieval for a Korean patient-facing Parkinson hospital chatbot. "
        "Do not answer the question. Return the requested structured fields only. "
        "A question may have multiple intents. Routes are hints, not exclusive gates. "
        "Use only concept IDs, operation topics, claim types, and unit types present in the supplied catalogs. "
        "Mark explicitIntervention true only when the user names a concrete intervention. "
        "For logistics, price, schedule, facility, program, or follow-up questions include hospital_operation. "
        "For effects or mechanisms include clinical_effect or mechanism. Prefer curated_answer whenever a human answer could directly match. "
        "Set needsClarification only when the standalone question still has an unresolved reference."
    )
    user_payload = {
        "question": question,
        "conversationContext": dict(conversation_context),
        "ruleFallback": fallback.as_dict(),
        "allowedIntents": sorted(ALLOWED_INTENTS),
        "allowedOperationTopics": sorted(ALLOWED_OPERATION_TOPICS),
        "allowedClaimTypes": sorted(ALLOWED_CLAIM_TYPES),
        "allowedUnitTypes": sorted(ALLOWED_UNIT_TYPES),
        "conceptCatalog": concept_catalog,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def intents_for_route(route: str, question: str) -> list[str]:
    intents = ["curated_answer"]
    if route in {"hospital_admin", "hospital_service", "hospital_program_unknown"}:
        intents.append("hospital_operation")
    elif route == "medical_evidence":
        intents.append("mechanism" if has_any(question, ("기전", "원리", "작용")) else "clinical_effect")
    elif route == "patient_education":
        intents.extend(["patient_education", "clinical_effect"])
        if detect_operation_topics(question):
            intents.append("hospital_operation")
    elif route == "trust_and_expectation":
        intents.extend(["trust_and_expectation", "hospital_operation", "clinical_effect"])
    if has_any(question, ("효과", "도움", "좋은지", "개선", "낫", "치료되")):
        intents.append("clinical_effect")
    if has_any(question, ("기전", "원리", "작용")):
        intents.append("mechanism")
    return dedupe(intents)


def preferred_unit_types(intents: list[str]) -> list[str]:
    output = ["curated_answer"]
    if "hospital_operation" in intents:
        output.append("operation_fact")
    if any(intent in intents for intent in {"clinical_effect", "mechanism", "patient_education", "trust_and_expectation"}):
        output.append("research_claim")
    return dedupe(output)


def requested_claim_types(question: str, intents: list[str]) -> list[str]:
    if "mechanism" in intents or has_any(question, ("기전", "원리", "작용")):
        return ["mechanism", "summary"]
    if any(intent in intents for intent in {"clinical_effect", "patient_education", "trust_and_expectation"}):
        return ["clinical_effect", "summary"]
    return []


def detect_operation_topics(question: str) -> list[str]:
    normalized_question = normalize(question)
    rules = [
        ("admission_preparation", ("준비물", "준비서류", "필요서류", "챙겨", "가져가")),
        ("admission_process", ("입원절차", "입원과정", "입원수속", "당일입원", "입원하려", "바로입원")),
        ("contact", ("문의처", "연락처", "전화", "예약")),
        ("price_policy", ("가격", "비용", "입원비", "보험")),
        ("facility_policy", ("맨발", "시설", "이용")),
        ("nutrition_education", ("음식", "식이", "영양", "단백질", "식단", "환자식", "고기", "콩", "공복")),
        ("discharge_follow_up", ("퇴원", "사후관리", "재방문", "외래")),
        ("program_components", ("프로그램", "치료구성", "치료내용")),
    ]
    topics = [topic for topic, terms in rules if any(normalize(term) in normalized_question for term in terms)]
    medication_terms = ("약", "한약", "복용", "레보도파")
    if "먹" in normalized_question and not any(term in normalized_question for term in medication_terms):
        topics.append("nutrition_education")
    return dedupe(topics)


def normalize_operation_topics(values: list[str]) -> list[str]:
    """Treat general_operation as an unfiltered operation search, not a stored topic."""
    return [topic for topic in dedupe(values) if topic != "general_operation"]


def parsed_response_item(response: Any) -> Any | None:
    for output in getattr(response, "output", []) or []:
        for item in getattr(output, "content", []) or []:
            parsed = getattr(item, "parsed", None)
            if parsed is not None:
                return parsed
    return None


def allowed_values(value: Any, allowed: set[str]) -> list[str]:
    if not isinstance(value, list):
        return []
    return dedupe([str(item) for item in value if str(item) in allowed])


def dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def has_specific_intervention(intervention_ids: list[str]) -> bool:
    """Only named therapies should become mandatory intervention filters."""
    return any(concept_id not in BROAD_INTERVENTION_IDS for concept_id in intervention_ids)


def has_any(question: str, terms: tuple[str, ...]) -> bool:
    normalized_question = normalize(question)
    return any(normalize(term) in normalized_question for term in terms)
