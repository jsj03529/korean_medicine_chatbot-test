from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field

from admission_chatbot.concept_dictionary import load_medical_concepts, match_concepts
from admission_chatbot.query_planner import ALLOWED_OPERATION_TOPICS, detect_operation_topics
from admission_chatbot.question_router import normalize, route_question
from admission_chatbot.safety import ACUTE_DANGER_REASON, SELF_HARM_CRISIS_REASON, classify_crisis


SOURCE_TYPES = {"curated_answer", "hospital_operation", "patient_guidance", "research_claim"}
SAFETY_LEVELS = {"none", "personalization", "medication_change", "emergency"}
RELATION_FACETS = {
    "admission_preparation",
    "admission_process",
    "contact",
    "price_policy",
    "facility_policy",
    "nutrition_education",
    "discharge_follow_up",
    "program_components",
    "hospital_service",
    "patient_education",
    "clinical_effect",
    "mechanism",
    "general_information",
    "trust_and_expectation",
    "schedule",
}
MEDICATION_CHANGE_MARKERS = (
    "중단", "끊", "줄여", "늘려", "더먹", "더복용", "또먹", "한번더", "미리먹",
    "당겨먹", "재복용", "복용량", "복용시간", "약조절", "바꿔도", "변경",
)
FOLLOWUP_REFERENCE = re.compile(r"^(그|그럼|그러면|그건|그거|그비용|그치료|그프로그램|그것|또|그러면요)")
FOLLOWUP_CONTEXT_ANCHORS = (
    "파킨슨",
    "맨발",
    "프로그램",
    "병실",
    "보호자",
    "주차",
    "실비",
    "환자식",
    "식단",
    "단백질",
    "운동",
)


@dataclass(frozen=True)
class ConversationSafety:
    level: str = "none"
    hard_stop: bool = False
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"level": self.level, "hardStop": self.hard_stop, "reason": self.reason}


@dataclass(frozen=True)
class ConversationFacet:
    facet_id: str
    query: str
    source_types: list[str]
    operation_topics: list[str] = field(default_factory=list)
    claim_types: list[str] = field(default_factory=list)
    required: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "facetId": self.facet_id,
            "query": self.query,
            "sourceTypes": self.source_types,
            "operationTopics": self.operation_topics,
            "claimTypes": self.claim_types,
            "required": self.required,
        }


@dataclass(frozen=True)
class ConversationPlan:
    original_question: str
    standalone_question: str
    context_summary: str
    is_follow_up: bool
    hospital_scope: bool
    condition_ids: list[str]
    intervention_ids: list[str]
    outcome_ids: list[str]
    facets: list[ConversationFacet]
    safety: ConversationSafety
    needs_clarification: bool
    planner_mode: str
    planner_error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "originalQuestion": self.original_question,
            "standaloneQuestion": self.standalone_question,
            "contextSummary": self.context_summary,
            "isFollowUp": self.is_follow_up,
            "hospitalScope": self.hospital_scope,
            "conditionIds": self.condition_ids,
            "interventionIds": self.intervention_ids,
            "outcomeIds": self.outcome_ids,
            "facets": [facet.as_dict() for facet in self.facets],
            "safety": self.safety.as_dict(),
            "needsClarification": self.needs_clarification,
            "plannerMode": self.planner_mode,
            "plannerError": self.planner_error,
        }


class SafetyPayload(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    level: str
    hard_stop: bool = Field(alias="hardStop")
    reason: str


class FacetPayload(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    facet_id: str = Field(alias="facetId")
    query: str
    source_types: list[str] = Field(alias="sourceTypes")
    operation_topics: list[str] = Field(alias="operationTopics")
    claim_types: list[str] = Field(alias="claimTypes")
    required: bool


class ConversationPlanPayload(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    standalone_question: str = Field(alias="standaloneQuestion")
    context_summary: str = Field(alias="contextSummary")
    is_follow_up: bool = Field(alias="isFollowUp")
    hospital_scope: bool = Field(alias="hospitalScope")
    condition_ids: list[str] = Field(alias="conditionIds")
    intervention_ids: list[str] = Field(alias="interventionIds")
    outcome_ids: list[str] = Field(alias="outcomeIds")
    facets: list[FacetPayload]
    safety: SafetyPayload
    needs_clarification: bool = Field(alias="needsClarification")


class ConversationPlannerClient(Protocol):
    def create_plan(self, *, model: str, input_messages: list[dict[str, str]]) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class OpenAIConversationPlannerClient:
    api_key: str

    def create_plan(self, *, model: str, input_messages: list[dict[str, str]]) -> Mapping[str, Any]:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for conversation planning")
        from openai import OpenAI

        response = OpenAI(api_key=self.api_key).responses.parse(
            model=model,
            input=input_messages,
            text_format=ConversationPlanPayload,
            max_output_tokens=1000,
        )
        parsed = getattr(response, "output_parsed", None)
        if parsed is None:
            raise ValueError("conversation planner returned no parsed output")
        if isinstance(parsed, BaseModel):
            return parsed.model_dump(by_alias=True)
        if isinstance(parsed, Mapping):
            return parsed
        raise ValueError("conversation planner returned an unsupported output type")


def build_conversation_plan(
    question: str,
    history: Sequence[Mapping[str, Any]],
    settings,
    *,
    client: ConversationPlannerClient | None = None,
) -> ConversationPlan:
    fallback = fallback_conversation_plan(question, history)
    if fallback.safety.hard_stop:
        return fallback
    if can_use_deterministic_plan(fallback, history):
        return ConversationPlan(**{**fallback.__dict__, "planner_mode": "deterministic"})
    planner = client
    if planner is None and getattr(settings, "openai_api_key", ""):
        planner = OpenAIConversationPlannerClient(api_key=settings.openai_api_key)
    if planner is None:
        return ConversationPlan(**{**fallback.__dict__, "planner_error": "OPENAI_API_KEY is not configured"})
    try:
        payload = planner.create_plan(
            model=getattr(settings, "openai_router_model", getattr(settings, "openai_model", "gpt-5.4-mini")),
            input_messages=build_conversation_plan_prompt(question, history),
        )
        return normalize_model_plan(payload, fallback=fallback)
    except Exception as exc:
        return ConversationPlan(**{**fallback.__dict__, "planner_error": str(exc)})


def fallback_conversation_plan(question: str, history: Sequence[Mapping[str, Any]]) -> ConversationPlan:
    recent = list(history)[-6:]
    context_text = " ".join(str(item.get("content") or "") for item in recent)
    safety = deterministic_safety(question, context_text=context_text)
    if safety.hard_stop:
        return safety_conversation_plan(question, safety, planner_mode="deterministic")
    hospital_scope = any(
        term in f"{context_text} {question}"
        for term in ("병원", "여기", "내원", "입원", "프로그램", "병실", "인실", "보호자", "주차", "실비", "환자식")
    ) or (
        any(term in question for term in ("오늘", "바로"))
        and any(term in question for term in ("가도", "가요", "진료", "치료", "맞으러"))
    )
    is_follow_up = bool(recent and (FOLLOWUP_REFERENCE.search(normalize(question)) or len(question.strip()) <= 18))
    standalone = resolve_fallback_question(question, recent, hospital_scope=hospital_scope, is_follow_up=is_follow_up)
    concepts = load_medical_concepts()
    matches = match_concepts(f"{standalone} {context_text if is_follow_up else ''}", concepts, source="conversation_fallback")
    condition_ids = dedupe(match.concept_id for match in matches if match.role == "condition")
    intervention_ids = dedupe(match.concept_id for match in matches if match.role == "intervention")
    outcome_ids = dedupe(match.concept_id for match in matches if match.role in {"outcome", "symptom"})
    facets = fallback_facets(standalone, hospital_scope=hospital_scope)
    return ConversationPlan(
        original_question=question,
        standalone_question=standalone,
        context_summary=context_text[-1200:] if is_follow_up else "",
        is_follow_up=is_follow_up,
        hospital_scope=hospital_scope,
        condition_ids=condition_ids,
        intervention_ids=intervention_ids,
        outcome_ids=outcome_ids,
        facets=facets,
        safety=safety,
        needs_clarification=False,
        planner_mode="fallback",
    )


def normalize_model_plan(payload: Mapping[str, Any], *, fallback: ConversationPlan) -> ConversationPlan:
    standalone = str(payload.get("standaloneQuestion") or "").strip() or fallback.standalone_question
    standalone = preserve_followup_context(standalone, fallback)
    raw_safety = payload.get("safety") if isinstance(payload.get("safety"), Mapping) else {}
    model_level = str(raw_safety.get("level") or "none")
    if model_level not in SAFETY_LEVELS:
        model_level = "none"
    model_safety = ConversationSafety(
        level=model_level,
        hard_stop=model_level in {"emergency", "medication_change"},
        reason=str(raw_safety.get("reason") or ""),
    )
    safety = stronger_safety(fallback.safety, model_safety)
    if safety.hard_stop:
        return safety_conversation_plan(fallback.original_question, safety, planner_mode="model")
    model_hospital_scope = bool(payload.get("hospitalScope", fallback.hospital_scope))
    facets = normalize_facets(payload.get("facets"), fallback=fallback.facets, standalone=standalone)
    facets = ensure_explicit_operation_facets(facets, fallback.original_question)
    facets = ensure_trust_facet(facets, fallback.original_question)
    facets = ensure_hospital_service_facet(facets, standalone, model_hospital_scope)
    facets = ensure_clinical_comparison_facet(facets, fallback.original_question, fallback.intervention_ids)
    facets = ensure_influence_effect_facet(facets, fallback.original_question, fallback.intervention_ids)
    facets = replace_with_schedule_facet(facets, fallback.original_question)
    facets = prune_context_only_operation_facets(facets, fallback.original_question)
    if model_hospital_scope:
        facets = restrict_hospital_general_facets(facets)
    known = {concept.concept_id for concept in load_medical_concepts()}
    return ConversationPlan(
        original_question=fallback.original_question,
        standalone_question=standalone,
        context_summary=str(payload.get("contextSummary") or fallback.context_summary).strip(),
        is_follow_up=bool(payload.get("isFollowUp", fallback.is_follow_up)),
        hospital_scope=model_hospital_scope,
        condition_ids=dedupe([*fallback.condition_ids, *allowed_ids(payload.get("conditionIds"), known)]),
        intervention_ids=dedupe([*fallback.intervention_ids, *allowed_ids(payload.get("interventionIds"), known)]),
        outcome_ids=dedupe([*fallback.outcome_ids, *allowed_ids(payload.get("outcomeIds"), known)]),
        facets=facets,
        safety=safety,
        needs_clarification=bool(payload.get("needsClarification", False)) and not facets,
        planner_mode="model",
    )


def fallback_facets(question: str, *, hospital_scope: bool) -> list[ConversationFacet]:
    facets: list[ConversationFacet] = []
    topics = detect_operation_topics(question)
    for topic in topics:
        source_types = ["curated_answer", "hospital_operation"]
        if topic == "nutrition_education":
            source_types = ["curated_answer", "patient_guidance"]
            if hospital_scope:
                source_types.append("hospital_operation")
        facets.append(ConversationFacet(topic, expanded_topic_query(topic, question), dedupe(source_types), [topic]))
    normalized = normalize(question)
    if hospital_scope and any(term in normalized for term in ("진료", "보나요", "봐주", "의료진", "클리닉")):
        facets.append(ConversationFacet("hospital_service", question, ["curated_answer", "hospital_operation"]))
    if hospital_scope and any(term in normalized for term in ("오늘", "바로가", "가도", "맞으러")):
        facets.append(
            ConversationFacet(
                "hospital_service",
                f"{question} 병원 당일 진료 예약 문의 전화 연락처",
                ["curated_answer", "hospital_operation"],
            )
        )
    if hospital_scope and any(term in normalized for term in ("치료", "프로그램")) and not topics:
        facets.append(
            ConversationFacet(
                "program_components", question, ["curated_answer", "hospital_operation"], ["program_components"]
            )
        )
    explicit_effect = any(term in normalized for term in ("효과", "도움", "개선", "근거", "연구", "논문"))
    generic_effect = "좋" in normalized and "nutrition_education" not in topics
    if explicit_effect or generic_effect:
        facets.append(
            ConversationFacet(
                "clinical_effect", question, ["curated_answer", "patient_guidance", "research_claim"], claim_types=["clinical_effect", "summary"]
            )
        )
    if any(term in normalized for term in ("기전", "원리", "작용")):
        facets.append(
            ConversationFacet("mechanism", question, ["curated_answer", "research_claim"], claim_types=["mechanism", "summary"])
        )
    if is_trust_language(normalized):
        operation_topics = ["program_components"]
        if any(term in normalized for term in ("비용", "가격", "치료비", "수익", "벌려고")):
            operation_topics.append("price_policy")
        facets.append(
            ConversationFacet(
                "trust_and_expectation",
                question,
                sorted(SOURCE_TYPES),
                operation_topics=operation_topics,
                claim_types=["clinical_effect", "summary"],
            )
        )
    if not facets:
        sources = ["curated_answer", "hospital_operation"] if hospital_scope else sorted(SOURCE_TYPES)
        facets.append(ConversationFacet("general_information", question, sources))
    return merge_facets(facets)


def deterministic_safety(question: str, *, context_text: str = "") -> ConversationSafety:
    crisis = classify_crisis(question, context_text=context_text)
    if crisis == SELF_HARM_CRISIS_REASON:
        return ConversationSafety("emergency", True, SELF_HARM_CRISIS_REASON)
    if crisis == ACUTE_DANGER_REASON:
        return ConversationSafety("emergency", True, ACUTE_DANGER_REASON)
    decision = route_question(question)
    if decision.route == "urgent_or_red_flag":
        return ConversationSafety("emergency", True, decision.reason)
    normalized = normalize(question)
    medication_context = normalize(f"{context_text} {question}")
    explicit_change = any(marker in normalized for marker in MEDICATION_CHANGE_MARKERS)
    mentions_medication = any(term in medication_context for term in ("약", "복용", "레보도파", "도파민"))
    if explicit_change and mentions_medication:
        return ConversationSafety("medication_change", True, decision.reason or "explicit medication change")
    if decision.route == "personal_medical_advice":
        return ConversationSafety("personalization", False, decision.reason)
    return ConversationSafety()


def safety_conversation_plan(
    question: str,
    safety: ConversationSafety,
    *,
    planner_mode: str,
) -> ConversationPlan:
    return ConversationPlan(
        original_question=question,
        standalone_question=question,
        context_summary="",
        is_follow_up=False,
        hospital_scope=False,
        condition_ids=[],
        intervention_ids=[],
        outcome_ids=[],
        facets=[ConversationFacet("general_information", question, ["curated_answer"])],
        safety=safety,
        needs_clarification=False,
        planner_mode=planner_mode,
    )


def build_conversation_plan_prompt(question: str, history: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    system = (
        "You create one retrieval plan for a Korean patient-facing Parkinson hospital chatbot. Do not answer. "
        "Resolve follow-up references using the recent conversation and preserve hospital or program scope. "
        "Emergency symptoms and explicit medication dose/timing changes are hardStop. Personal suitability is personalization and not a hard stop. "
        "Split compound questions into facets. Use sourceTypes curated_answer, hospital_operation, patient_guidance, research_claim. "
        "Routes are not gates. Use hospital facts for logistics and services, patient guidance for clinician-reviewed education, and research claims for effects. "
        "Set needsClarification only if no useful facet can be searched. Return the structured fields only."
    )
    user = {
        "recentMessages": [
            {"role": str(item.get("role") or ""), "content": str(item.get("content") or "")[:800]}
            for item in list(history)[-6:]
        ],
        "latestQuestion": question,
        "allowedFacets": sorted(RELATION_FACETS),
        "allowedSources": sorted(SOURCE_TYPES),
        "allowedOperationTopics": sorted(ALLOWED_OPERATION_TOPICS - {"general_operation"}),
    }
    import json

    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


def normalize_facets(value: Any, *, fallback: list[ConversationFacet], standalone: str) -> list[ConversationFacet]:
    if not isinstance(value, list):
        return fallback
    output: list[ConversationFacet] = []
    for raw in value:
        if not isinstance(raw, Mapping):
            continue
        facet_id = str(raw.get("facetId") or "")
        if facet_id not in RELATION_FACETS:
            continue
        sources = [str(item) for item in raw.get("sourceTypes", []) if str(item) in SOURCE_TYPES]
        if not sources:
            continue
        output.append(
            ConversationFacet(
                facet_id=facet_id,
                query=str(raw.get("query") or standalone).strip() or standalone,
                source_types=dedupe(sources),
                operation_topics=dedupe(
                    str(item)
                    for item in raw.get("operationTopics", [])
                    if str(item) in ALLOWED_OPERATION_TOPICS and str(item) != "general_operation"
                ),
                claim_types=dedupe(str(item) for item in raw.get("claimTypes", []) if str(item) in {"summary", "mechanism", "clinical_effect"}),
                required=bool(raw.get("required", True)),
            )
        )
    return merge_facets(output) if output else fallback


def resolve_fallback_question(
    question: str,
    history: Sequence[Mapping[str, Any]],
    *,
    hospital_scope: bool,
    is_follow_up: bool,
) -> str:
    if not is_follow_up:
        return question
    previous_users = [str(item.get("content") or "") for item in history if str(item.get("role") or "") == "user"]
    previous = " / ".join(previous_users[-3:])
    combined = f"{previous} {question}".strip()
    concepts = match_concepts(combined, load_medical_concepts(), source="conversation_followup")
    condition = next((match.matched_text for match in concepts if match.role == "condition"), "")
    prefix = "이 병원에서 " if hospital_scope and "병원" not in question and "여기" not in question else ""
    if any(term in question for term in ("치료", "진료")) and condition:
        return f"{prefix}{condition} 관련 {question}".strip()
    if previous:
        return f"{previous}에 이어서 {question}"
    return f"{prefix}{condition + ' 관련 ' if condition else ''}{question}".strip()


def stronger_safety(first: ConversationSafety, second: ConversationSafety) -> ConversationSafety:
    priority = {"none": 0, "personalization": 1, "medication_change": 2, "emergency": 3}
    return first if priority[first.level] >= priority[second.level] else second


def preserve_followup_context(standalone: str, fallback: ConversationPlan) -> str:
    if not fallback.is_follow_up:
        return standalone
    normalized = normalize(standalone)
    missing = [
        anchor
        for anchor in FOLLOWUP_CONTEXT_ANCHORS
        if anchor in normalize(fallback.standalone_question) and anchor not in normalized
    ]
    if len(standalone) <= len(fallback.original_question) + 5 or missing:
        return fallback.standalone_question
    return standalone


def merge_facets(values: Sequence[ConversationFacet]) -> list[ConversationFacet]:
    by_id: dict[str, ConversationFacet] = {}
    for facet in values:
        previous = by_id.get(facet.facet_id)
        if previous is None:
            by_id[facet.facet_id] = facet
            continue
        by_id[facet.facet_id] = ConversationFacet(
            facet_id=facet.facet_id,
            query=facet.query or previous.query,
            source_types=dedupe([*previous.source_types, *facet.source_types]),
            operation_topics=dedupe([*previous.operation_topics, *facet.operation_topics]),
            claim_types=dedupe([*previous.claim_types, *facet.claim_types]),
            required=previous.required or facet.required,
        )
    return list(by_id.values())


def allowed_ids(value: Any, known: set[str]) -> list[str]:
    return [str(item) for item in value or [] if str(item) in known] if isinstance(value, list) else []


def dedupe(values) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if str(value)))


def can_use_deterministic_plan(
    plan: ConversationPlan,
    history: Sequence[Mapping[str, Any]],
) -> bool:
    if history or plan.is_follow_up or plan.needs_clarification:
        return False
    normalized = normalize(plan.original_question)
    if plan.original_question.count("?") > 1:
        return False
    if any(term in normalized for term in ("벌려고", "다필요", "전부효과", "나한테도")):
        return False
    if plan.hospital_scope and any(
        term in normalized for term in ("보호자", "상주", "간병", "병실", "주차", "실비", "실손")
    ):
        return True
    return bool(plan.facets) and not any(facet.facet_id == "general_information" for facet in plan.facets)


def ensure_explicit_operation_facets(
    facets: Sequence[ConversationFacet],
    latest_question: str,
) -> list[ConversationFacet]:
    output = list(facets)
    represented = {
        topic
        for facet in output
        for topic in facet.operation_topics
    }
    for topic in detect_operation_topics(latest_question):
        if topic in represented:
            continue
        sources = ["curated_answer", "hospital_operation"]
        if topic == "nutrition_education":
            sources = ["curated_answer", "patient_guidance"]
        output.append(
            ConversationFacet(
                topic,
                expanded_topic_query(topic, latest_question),
                dedupe(sources),
                [topic],
            )
        )
    return merge_facets(output)


def ensure_trust_facet(
    facets: Sequence[ConversationFacet],
    latest_question: str,
) -> list[ConversationFacet]:
    normalized = normalize(latest_question)
    if not is_trust_language(normalized):
        return list(facets)
    operation_topics = ["program_components"]
    if any(term in normalized for term in ("비용", "가격", "치료비", "수익", "벌려고")):
        operation_topics.append("price_policy")
    return merge_facets(
        [
            *(facet for facet in facets if facet.facet_id != "trust_and_expectation"),
            ConversationFacet(
                "trust_and_expectation",
                latest_question,
                sorted(SOURCE_TYPES),
                operation_topics=operation_topics,
                claim_types=["clinical_effect", "summary"],
            ),
        ]
    )


def ensure_hospital_service_facet(
    facets: Sequence[ConversationFacet],
    standalone: str,
    hospital_scope: bool,
) -> list[ConversationFacet]:
    normalized = normalize(standalone)
    if not hospital_scope or not any(term in normalized for term in ("진료", "봐주", "보나요", "의료진", "클리닉")):
        return list(facets)
    return merge_facets(
        [
            *facets,
            ConversationFacet(
                "hospital_service",
                f"{standalone} 병원 진료 프로그램 의료진 문의",
                ["curated_answer", "hospital_operation"],
            ),
        ]
    )


def ensure_clinical_comparison_facet(
    facets: Sequence[ConversationFacet],
    latest_question: str,
    intervention_ids: Sequence[str],
) -> list[ConversationFacet]:
    normalized = normalize(latest_question)
    comparison = any(term in normalized for term in ("뭐가더", "어떤게", "어떤운동", "제일나", "더나음", "더좋"))
    if not intervention_ids or not comparison:
        return list(facets)
    return merge_facets(
        [
            *facets,
            ConversationFacet(
                "clinical_effect",
                latest_question,
                ["curated_answer", "patient_guidance", "research_claim"],
                claim_types=["clinical_effect", "summary"],
            ),
        ]
    )


def ensure_influence_effect_facet(
    facets: Sequence[ConversationFacet],
    latest_question: str,
    intervention_ids: Sequence[str],
) -> list[ConversationFacet]:
    normalized = normalize(latest_question)
    if not intervention_ids or "영향" not in normalized:
        return list(facets)
    return merge_facets(
        [
            *facets,
            ConversationFacet(
                "clinical_effect",
                latest_question,
                ["curated_answer", "patient_guidance", "research_claim"],
                claim_types=["clinical_effect", "summary"],
            ),
        ]
    )


def replace_with_schedule_facet(
    facets: Sequence[ConversationFacet],
    latest_question: str,
) -> list[ConversationFacet]:
    normalized = normalize(latest_question)
    if not any(term in normalized for term in ("기간", "일정")):
        return list(facets)
    return [
        ConversationFacet(
            "schedule",
            latest_question,
            ["curated_answer", "hospital_operation"],
        )
    ]


def is_trust_language(normalized: str) -> bool:
    return any(term in normalized for term in ("다필요", "전부효과", "벌려고", "모두필요")) or (
        "치료" in normalized and "진짜" in normalized
    )


def expanded_topic_query(topic: str, question: str) -> str:
    descriptors = {
        "admission_preparation": "입원 준비물 필요 서류 복용약 생활용품",
        "admission_process": "입원 절차 외래 진료 입원 처방 수속 당일 입원",
        "contact": "병원 진료 예약 문의 전화 연락처",
        "price_policy": "병원 입원 치료 비용 가격 보험 문의",
        "facility_policy": "병원 시설 이용 운영 안전 정책",
        "nutrition_education": "파킨슨 음식 식사 식이 영양 단백질 교육",
        "discharge_follow_up": "퇴원 후 사후관리 외래 재방문",
        "program_components": "파킨슨 입원 프로그램 치료 교육 구성",
    }
    descriptor = descriptors.get(topic, "")
    return f"{question} {descriptor}".strip()


def restrict_hospital_general_facets(facets: Sequence[ConversationFacet]) -> list[ConversationFacet]:
    output: list[ConversationFacet] = []
    for facet in facets:
        if facet.facet_id != "general_information":
            output.append(facet)
            continue
        sources = [source for source in facet.source_types if source in {"curated_answer", "hospital_operation"}]
        output.append(
            ConversationFacet(
                facet_id=facet.facet_id,
                query=facet.query,
                source_types=sources or ["curated_answer", "hospital_operation"],
                operation_topics=facet.operation_topics,
                claim_types=[],
                required=facet.required,
            )
        )
    return output


def prune_context_only_operation_facets(
    facets: Sequence[ConversationFacet],
    latest_question: str,
) -> list[ConversationFacet]:
    normalized = normalize(latest_question)
    asks_effect = any(term in normalized for term in ("효과", "도움", "근거", "개선", "좋"))
    asks_operation = any(
        term in normalized
        for term in ("병원", "프로그램", "제공", "시행", "운영", "진료", "해?", "하나요")
    )
    if not asks_effect or asks_operation:
        return list(facets)
    clinical = [
        facet
        for facet in facets
        if facet.facet_id in {"clinical_effect", "mechanism", "patient_education"}
        or "research_claim" in facet.source_types
    ]
    return clinical or list(facets)
