from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from admission_chatbot.evidence_pack import EvidencePack, EvidencePackItem
from admission_chatbot.safety import SELF_HARM_CRISIS_REASON


BLOCKED_ROUTES = {
    "personal_medical_advice",
    "urgent_or_red_flag",
    "out_of_scope",
}


PATIENT_FRIENDLY_STYLE_POLICY = (
    "Write for Korean patients or caregivers in their 40s to 60s. "
    "Start with the practical conclusion, then add short supporting points. "
    "Use short sentences and plain Korean. "
    "When the evidence is answerable, use a calm and hopeful tone: mention confirmed positive reports or examples first, "
    "then add cautions and recommend consultation. "
    "Avoid internal system terms and unexplained academic or medical jargon. "
    "Do not use terms such as 현재 KB, Evidence Card, route, 메타분석, 체계적 문헌고찰, 유침, 혈위, PSQI, or UPDRS "
    "unless the user explicitly asks about them; when a research term is necessary, explain it in everyday words, "
    "for example '여러 연구를 모아 분석한 연구'. "
    "Do not guarantee effects, cure, individual suitability, prescription decisions, or final costs."
)

CITATION_MARKER_PATTERN = re.compile(r"\s*\[(?:\d+)(?:\s*[,;-]\s*\d+)*\]")
INTERNAL_OUTPUT_PATTERN = re.compile(
    r"(?:현재\s*KB|Evidence\s*(?:Card|Pack|Item)|evidence_items?|retrieval_units?|"
    r"route(?:\s|:|=)|source_index|used_evidence_item_ids)",
    re.IGNORECASE,
)
PATIENT_TEXT_REPLACEMENTS = {
    "확정 운영 안내에 따르면, ": "",
    "확정 운영 안내에 따르면 ": "",
    "공개 안내에 따르면, ": "",
    "공개 안내에 따르면 ": "",
    "제공된 자료에는": "현재 확인 가능한 안내에는",
    "제공된 자료에서": "현재 확인 가능한 안내에서",
    "현재 제공된 소스": "현재 확인 가능한 안내",
    "현재 저장된 문헌 자료": "현재 확인된 연구 자료",
    "현재 준비된 답변 범위": "현재 확인 가능한 내용",
    "현재 KB": "현재 확인된 자료",
    "Evidence Card": "확인된 자료",
    "evidence_items": "확인된 자료",
}


@dataclass(frozen=True)
class AnswerCitation:
    source_index: int
    item_id: str | None
    source_type: str
    source_table: str
    title: str
    source_url: str | None
    retrieved_at: str | None
    pmid: str | None = None
    doi: str | None = None
    pmcid: str | None = None
    publication_year: int | None = None
    study_type: str | None = None


@dataclass(frozen=True)
class GeneratedAnswer:
    answerable: bool
    route: str
    answer: str
    citations: list[AnswerCitation]
    safety_notes: list[str]
    model: str | None
    used_evidence_item_ids: list[str]
    blocked_reasons: list[str]
    dry_run: bool = False
    prompt: dict[str, Any] | None = None
    validation_retry_used: bool = False
    validation_fallback_used: bool = False
    validation_error: str | None = None
    answer_segments: list[dict[str, Any]] = field(default_factory=list)


class LlmClient(Protocol):
    def create_response(self, *, model: str, input_messages: list[dict[str, str]], max_output_tokens: int) -> str:
        ...


class AnswerValidationError(ValueError):
    pass


class AnswerSegmentPayload(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    text: str
    evidence_ids: list[str] = Field(alias="evidenceIds")
    kind: Literal["evidence", "premise_correction", "caution", "missing"]


class StructuredAnswerPayload(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    response_type: Literal["full", "partial"] = Field(alias="responseType")
    segments: list[AnswerSegmentPayload]
    used_evidence_ids: list[str] = Field(alias="usedEvidenceIds")
    missing_facets: list[str] = Field(alias="missingFacets")
    safety_notes: list[str] = Field(alias="safetyNotes")


@dataclass(frozen=True)
class OpenAIAnswerClient:
    api_key: str
    temperature: float = 0.2

    def create_response(self, *, model: str, input_messages: list[dict[str, str]], max_output_tokens: int) -> str:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for live answer generation. Use --dry-run to inspect the prompt.")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("The openai package is required for live answer generation. Install requirements.txt.") from exc

        client = OpenAI(api_key=self.api_key)
        response = client.responses.create(
            model=model,
            input=input_messages,
            max_output_tokens=max_output_tokens,
            temperature=self.temperature,
        )
        output_text = getattr(response, "output_text", None)
        if output_text:
            return str(output_text)
        return str(response)

    def create_structured_response(
        self,
        *,
        model: str,
        input_messages: list[dict[str, str]],
        max_output_tokens: int,
    ) -> str:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for live answer generation")
        from openai import OpenAI

        response = OpenAI(api_key=self.api_key).responses.parse(
            model=model,
            input=input_messages,
            text_format=StructuredAnswerPayload,
            max_output_tokens=max_output_tokens,
            temperature=self.temperature,
        )
        parsed = getattr(response, "output_parsed", None)
        if not isinstance(parsed, BaseModel):
            raise ValueError("answer model returned no parsed output")
        return parsed.model_dump_json(by_alias=True)


def generate_answer_from_pack(
    pack: EvidencePack,
    settings,
    dry_run: bool = False,
    client: LlmClient | None = None,
) -> GeneratedAnswer:
    model = settings.openai_model
    if should_block_without_llm(pack):
        return blocked_answer(pack, model, dry_run=dry_run)

    input_messages = build_answer_prompt(pack)
    if dry_run:
        return GeneratedAnswer(
            answerable=pack.answerable,
            route=pack.route,
            answer="DRY_RUN: OpenAI API was not called. Inspect the prompt and evidence items.",
            citations=[citation_from_item(index + 1, item) for index, item in enumerate(pack.evidence_items)],
            safety_notes=safety_notes_for_route(pack.route),
            model=model,
            used_evidence_item_ids=[evidence_item_key(item, index + 1) for index, item in enumerate(pack.evidence_items)],
            blocked_reasons=[],
            dry_run=True,
            prompt={"input": input_messages},
        )

    answer_client = client or OpenAIAnswerClient(
        api_key=settings.openai_api_key,
        temperature=settings.openai_temperature,
    )
    raw_output = create_answer_output(
        answer_client,
        model=model,
        input_messages=input_messages,
        max_output_tokens=settings.openai_max_output_tokens,
        structured=is_supabase_v2_pack(pack),
    )
    if is_supabase_v2_pack(pack):
        try:
            return parse_structured_model_answer(pack, raw_output, model)
        except AnswerValidationError as first_error:
            retry_output = create_answer_output(
                answer_client,
                model=model,
                input_messages=build_answer_repair_prompt(input_messages, raw_output, str(first_error)),
                max_output_tokens=settings.openai_max_output_tokens,
                structured=True,
            )
            try:
                repaired = parse_structured_model_answer(pack, retry_output, model)
                return replace(repaired, validation_retry_used=True, validation_error=str(first_error))
            except AnswerValidationError as second_error:
                return safe_partial_answer(
                    pack,
                    model,
                    validation_error=f"{first_error}; retry: {second_error}",
                )
    return parse_model_answer(pack, raw_output, model)


def create_answer_output(
    client: LlmClient,
    *,
    model: str,
    input_messages: list[dict[str, str]],
    max_output_tokens: int,
    structured: bool,
) -> str:
    structured_method = getattr(client, "create_structured_response", None)
    if structured and callable(structured_method):
        return structured_method(
            model=model,
            input_messages=input_messages,
            max_output_tokens=max_output_tokens,
        )
    return client.create_response(
        model=model,
        input_messages=input_messages,
        max_output_tokens=max_output_tokens,
    )


def should_block_without_llm(pack: EvidencePack) -> bool:
    return (not pack.answerable) or pack.route in BLOCKED_ROUTES or not pack.evidence_items


def blocked_answer(pack: EvidencePack, model: str | None, dry_run: bool = False) -> GeneratedAnswer:
    answer = deterministic_blocked_message(pack)
    return GeneratedAnswer(
        answerable=False,
        route=pack.route,
        answer=answer,
        citations=[],
        safety_notes=safety_notes_for_route(pack.route),
        model=model,
        used_evidence_item_ids=[],
        blocked_reasons=pack.blocked_reasons or [answer],
        dry_run=dry_run,
    )


def deterministic_blocked_message(pack: EvidencePack) -> str:
    if pack.route == "urgent_or_red_flag":
        if pack.route_reason == SELF_HARM_CRISIS_REASON:
            return (
                "지금 혼자 감당하지 마세요. 스스로를 해칠 생각이 있거나 안전을 장담하기 어렵다면 "
                "즉시 119에 전화하거나 가까운 응급실로 가세요. 가능하면 혼자 있지 말고 믿을 수 있는 사람에게 "
                "지금 함께 있어 달라고 요청하세요. 자살예방상담전화 109에서도 24시간 상담받을 수 있습니다."
            )
        return "응급 또는 급격한 악화 가능성이 있는 질문입니다. 챗봇 답변으로 판단하지 말고 즉시 병원, 응급실, 119 등 의료기관에 연락하세요."
    if pack.route == "personal_medical_advice":
        return "개별 환자의 진단, 처방, 복약 조정, 치료 선택은 챗봇으로 답하기 어렵습니다. 담당 의료진과 상담해야 합니다."
    if pack.route == "hospital_program_unknown":
        return "확인된 병원 안내에서 질문하신 세부 내용을 찾지 못했습니다. 프로그램 구성과 현재 운영 여부는 내원 전 병원에 문의해 주세요."
    if pack.route == "medical_evidence":
        return "확인된 연구 자료에서는 질문하신 내용을 충분히 확인하기 어렵습니다. 일반적인 치료 가능성은 진료실에서 현재 상태와 함께 상담해 주세요."
    if pack.route == "hospital_admin":
        if any("평균 입원비" in reason or "총 입원비" in reason for reason in pack.blocked_reasons):
            return "평균 입원비나 총 입원비를 확인할 수 있는 공개 자료가 없습니다. 실제 비용은 진료, 검사, 치료 횟수, 처방, 병실, 추가 처치에 따라 달라질 수 있어 병원 원무/상담 창구에 확인해야 합니다."
        return "확인된 병원 안내에서 질문하신 정보를 찾지 못했습니다. 정확한 내용은 병원 원무·상담 창구에 문의해 주세요."
    if pack.route == "hospital_service":
        return "오늘 진료나 치료가 가능한지는 현재 확인하기 어렵습니다. 방문 전에 병원 진료과나 예약 창구에 당일 진료 가능 여부를 확인해 주세요."
    return "질문하신 내용 중 지금 확인해 드릴 수 있는 정보가 부족합니다. 필요한 항목을 조금 더 구체적으로 알려주시거나 내원 상담 시 확인해 주세요."


def build_answer_prompt(pack: EvidencePack) -> list[dict[str, str]]:
    evidence_payload = [evidence_item_for_prompt(index + 1, item) for index, item in enumerate(pack.evidence_items)]
    structured_v2 = is_supabase_v2_pack(pack)
    system_prompt = (
        "You are a Korean patient-facing hospital inquiry assistant. "
        "Answer in Korean only. Use only the provided evidence_items. "
        "Answer only the facets requested in the latest question. Do not add unrelated fees, schedules, treatments, contacts, or outcomes "
        "merely because they appear in an evidence item. "
        "Do not infer hospital programs, clinical effects, fees, schedules, or medical advice beyond the evidence. "
        "If an asked facet is not answered, state briefly that the specific detail cannot currently be confirmed and name only that missing detail. "
        "Do not say '제공된 자료', '현재 소스', '확정 운영 안내', '공개 안내', or otherwise describe the retrieval process. "
        "Do not write phone numbers, contact blocks, or department/contact headings in the answer text; runtime code appends contact details from structured hospital contact records. "
        "Do not include citation numbers, source indices, bracketed references such as [1], or internal identifiers in answer. "
        + PATIENT_FRIENDLY_STYLE_POLICY
    )
    if structured_v2:
        system_prompt += (
            " Return valid JSON only with keys responseType, segments, usedEvidenceIds, missingFacets, safetyNotes. "
            "segments must be an array of sentence-level objects with text, evidenceIds, and kind. "
            "kind must be evidence, premise_correction, caution, or missing. "
            "Every evidence or premise_correction segment must cite one or more exact item_id values from evidence_items. "
            "Caution and missing segments may have no evidence IDs, but must not add facts. "
            "Use responseType full or partial according to coverageStatus. Do not put evidence IDs in segment text. "
        )
        if pack.coverage_status == "partial":
            system_prompt += (
                " Answer the confirmed facets first. Mention only the missing facets briefly and direct the user to hospital consultation "
                "when current operating details or individual suitability still need confirmation."
            )
    else:
        system_prompt += " Return valid JSON only with keys: answer, used_evidence_item_ids, safety_notes."
    if pack.route == "medical_evidence":
        system_prompt += (
            " For answerable medical evidence questions, do not lead with uncertainty or negative limitations. "
            "Begin by saying that there are positive studies, reports, or examples for the relevant symptom, condition, "
            "or intervention represented in the evidence. Then briefly explain what was studied. "
            "After that, add that individual effect and suitability can differ and should be discussed with clinicians. "
            "Keep the answer concise: one positive opening sentence, two or three short supporting bullets at most, "
            "and one consultation sentence. "
            "Do not discuss outcomes the user did not ask about when those outcomes are mainly negative or uncertain. "
            "Do not list every negative result, uncertainty, limitation, or future-research statement. "
            "Mention uncertainty only when it is necessary for safety, and keep it to one short sentence. "
            "The default caution should be only that individual suitability can differ; do not add study-variability "
            "phrases such as 'research results differ', 'more studies are needed', or 'effects were not clear' unless "
            "the user specifically asks about evidence quality or risks. "
            "Describe findings as literature evidence, not diagnosis, prescription, or a recommendation to start/stop treatment. "
            "Recommend consulting the user's 담당 의료진 without inventing a name or phone number. "
            "For comparisons, do not say one option is better or that combining options is superior unless a supplied item directly "
            "compares them. Explain the separately supported findings and say that no direct comparison is confirmed."
        )
    if pack.route == "hospital_admin":
        system_prompt += " For details that can change, recommend confirming them with the relevant hospital desk without discussing source provenance."
    if pack.route == "hospital_service":
        system_prompt += (
            " For hospital service questions, describe only public website center, clinic, staff specialty, schedule, "
            "and contact information. Do not create a personalized treatment plan, decide admission necessity, "
            "or claim that a treatment will be provided to the individual user. Say actual care is decided after consultation. "
            "A contact number alone does not prove same-day availability. Never say that contact, a visit, or treatment is "
            "available today unless an evidence item explicitly confirms same-day availability. Ask the user to confirm today's availability through the contact block shown with the answer."
            " Do not list clinician names unless the user asks who the clinicians are. A clinician profile listing Parkinson's "
            "disease supports that the condition is seen, but does not by itself prove a specific test, procedure, or treatment."
        )
    if pack.route in {"hospital_program", "hospital_program_unknown"}:
        system_prompt += (
            " For hospital program questions, describe only the program components explicitly present in the evidence. "
            "Respect each item's metadata.answer_caution. Do not claim personalized suitability, guaranteed effects, "
            "or current availability beyond the approved evidence items."
        )
    if has_claim_items(pack.evidence_items):
        system_prompt += (
            " Some evidence_items are research claims. Keep them separate from hospital operating facts. "
            "Use each claim item's metadata.answer_mode as a wording ceiling: direct may be described as '연구에서 보고되었습니다'; "
            "supportive only as '도움 가능성을 뒷받침하는 자료가 있습니다'; cautious only as '일부 연구·보고에서 가능성이 언급됩니다'. "
            "Never turn a claim into a guaranteed effect, a hospital-provided service, or advice to change treatment. "
            "Do not use excluded claims; they are not supplied as evidence_items."
        )
    if pack.route == "trust_and_expectation":
        system_prompt += (
            " For broad treatment-trust questions, explain that the supplied claims are representative evidence for individual treatments, "
            "not proof that every current treatment has the same effect. Do not mention medication dose reduction, medication timing, "
            "or delayed disease progression unless the user explicitly asks about that point and a safety-appropriate source supports it."
        )
    if has_operation_items(pack.evidence_items):
        system_prompt += (
            " Some evidence_items are approved hospital operating facts. State the confirmed fact directly in patient-friendly language. "
            "Do not present an operating fact as clinical-effect evidence, and do not infer schedules, prices, availability, "
            "or personalized eligibility beyond the item body and metadata.answer_caution."
        )
    if has_guidance_items(pack.evidence_items):
        system_prompt += (
            " Some evidence_items are clinician-reviewed patient guidance. Use them for general education, not as a current hospital policy "
            "or an individualized prescription. Preserve any medication, diet, fall-risk, and consultation cautions in the item. "
            "Do not call protein generally helpful or harmful when the evidence only discusses its timing relative to levodopa."
        )
    if has_curated_items(pack.evidence_items):
        system_prompt += (
            " A directly matched curated_answer is a human-written reference answer. Use it as the primary response structure and wording policy. "
            "Use operating facts or research claims only as supplements, keep their source roles separate, and do not contradict or expand "
            "the curated answer beyond the supplied evidence."
        )
    if has_fee_policy(pack.evidence_items):
        system_prompt += (
            " For fee or price questions, never describe listed amounts as the final total cost. "
            "Say only that the public fee table lists the amount or range, and state that actual cost may vary by "
            "consultation, examination, treatment count, prescription, ward or room, and additional procedures. "
            "Recommend confirming with the hospital billing or administration desk."
        )
    if has_general_intervention_evidence(pack.evidence_items):
        system_prompt += (
            " For general intervention evidence, do not claim the intervention works for all diseases or all patients. "
            "Describe only the specific studied conditions, symptoms, or outcomes represented in the evidence."
        )

    user_payload = {
        "question": getattr(pack, "original_question", None) or pack.question,
        "standalone_question": pack.question,
        "conversation_context": getattr(pack, "conversation_context", {}) or {},
        "route": pack.route,
        "route_reason": pack.route_reason,
        "matched_terms": pack.matched_terms,
        "concept_matches": pack.concept_matches,
        "coverageStatus": pack.coverage_status,
        "answeredFacets": pack.answered_facets,
        "missingFacets": pack.missing_facets,
        "evidence_items": evidence_payload,
    }
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def evidence_item_for_prompt(index: int, item: EvidencePackItem) -> dict[str, Any]:
    return {
        "source_index": index,
        "item_id": evidence_item_key(item, index),
        "source_type": item.source_type,
        "source_table": item.source_table,
        "title": item.title,
        "snippet": item.snippet,
        "body": item.body,
        "source_url": item.source_url,
        "retrieved_at": item.retrieved_at,
        "pmid": item.pmid,
        "doi": item.doi,
        "pmcid": item.pmcid,
        "publication_year": item.publication_year,
        "study_type": item.study_type,
        "ebm_level": item.ebm_level,
        "evidence_score": item.evidence_score,
        "use_category": item.use_category,
        "limitations": item.limitations,
        "concept_ids": item.concept_ids,
        "metadata": item.metadata,
    }


def has_fee_policy(items: list[EvidencePackItem]) -> bool:
    return any(item.metadata.get("price_answer_policy") == "published_table_not_final_cost" for item in items)


def has_general_intervention_evidence(items: list[EvidencePackItem]) -> bool:
    return any(item.metadata.get("evidence_scope") == "general_intervention" for item in items)


def has_claim_items(items: list[EvidencePackItem]) -> bool:
    return any(
        item.source_type == "evidence_claim"
        and (
            item.metadata.get("source_kind") == "claim"
            or item.metadata.get("evidence_role") == "claim"
            or item.metadata.get("retrieval_unit_type") == "research_claim"
        )
        for item in items
    )


def has_operation_items(items: list[EvidencePackItem]) -> bool:
    return any(
        item.metadata.get("source_kind") == "operation"
        or item.metadata.get("evidence_role") == "operation"
        or item.metadata.get("retrieval_unit_type") == "operation_fact"
        for item in items
    )


def has_curated_items(items: list[EvidencePackItem]) -> bool:
    return any(
        item.source_type == "curated_answer"
        or item.metadata.get("evidence_role") == "curated"
        or item.metadata.get("retrieval_unit_type") == "curated_answer"
        for item in items
    )


def has_guidance_items(items: list[EvidencePackItem]) -> bool:
    return any(
        item.source_type == "patient_guidance"
        or item.metadata.get("evidence_role") == "guidance"
        or item.metadata.get("retrieval_unit_type") == "patient_guidance"
        for item in items
    )


def parse_model_answer(pack: EvidencePack, raw_output: str, model: str | None) -> GeneratedAnswer:
    parsed = parse_json_object(raw_output)
    answer = sanitize_patient_answer(str(parsed.get("answer") or ""))
    if not answer:
        answer = "현재 확인 가능한 내용을 답변으로 정리하지 못했습니다. 잠시 후 다시 질문해 주세요."

    allowed_ids = {
        evidence_item_key(item, index + 1): (index + 1, item)
        for index, item in enumerate(pack.evidence_items)
    }
    requested_ids = normalize_string_list(parsed.get("used_evidence_item_ids"))
    used_ids = [item_id for item_id in requested_ids if item_id in allowed_ids]
    if not used_ids and pack.evidence_items:
        used_ids = list(allowed_ids.keys())

    citations = [citation_from_item(allowed_ids[item_id][0], allowed_ids[item_id][1]) for item_id in used_ids]
    safety_notes = normalize_string_list(parsed.get("safety_notes")) or safety_notes_for_route(pack.route)
    return GeneratedAnswer(
        answerable=pack.answerable,
        route=pack.route,
        answer=answer,
        citations=citations,
        safety_notes=safety_notes,
        model=model,
        used_evidence_item_ids=used_ids,
        blocked_reasons=[],
    )


def parse_structured_model_answer(pack: EvidencePack, raw_output: str, model: str | None) -> GeneratedAnswer:
    parsed = parse_json_object(raw_output)
    segments = parsed.get("segments")
    if not isinstance(segments, list) or not segments:
        raise AnswerValidationError("segments must be a non-empty array")
    allowed_ids = {
        evidence_item_key(item, index + 1): (index + 1, item)
        for index, item in enumerate(pack.evidence_items)
    }
    used_ids: list[str] = []
    answer_parts: list[str] = []
    validated_segments: list[dict[str, Any]] = []
    for index, raw_segment in enumerate(segments):
        if not isinstance(raw_segment, dict):
            raise AnswerValidationError(f"segment {index} is not an object")
        raw_text = str(raw_segment.get("text") or "").strip()
        if not raw_text:
            raise AnswerValidationError(f"segment {index} has no text")
        if CITATION_MARKER_PATTERN.search(raw_text):
            raise AnswerValidationError(f"segment {index} exposes a citation marker")
        kind = str(raw_segment.get("kind") or "")
        if kind not in {"evidence", "premise_correction", "caution", "missing"}:
            raise AnswerValidationError(f"segment {index} has an invalid kind")
        evidence_ids = normalize_string_list(raw_segment.get("evidenceIds"))
        invalid_ids = [item_id for item_id in evidence_ids if item_id not in allowed_ids]
        if invalid_ids:
            raise AnswerValidationError(f"segment {index} uses unknown evidence IDs")
        if kind in {"evidence", "premise_correction"} and not evidence_ids:
            raise AnswerValidationError(f"segment {index} has an unsupported factual statement")
        text = sanitize_patient_answer(raw_text)
        validate_patient_output(text)
        validate_contextual_answer_policy(pack, text, evidence_ids, allowed_ids)
        answer_parts.append(text)
        used_ids.extend(evidence_ids)
        validated_segments.append({"text": text, "evidenceIds": evidence_ids, "kind": kind})
    answer = "\n".join(answer_parts).strip()
    validate_patient_output(answer)
    used_ids = list(dict.fromkeys(used_ids))
    if not used_ids:
        raise AnswerValidationError("the response does not use any supplied evidence")
    citations = [citation_from_item(allowed_ids[item_id][0], allowed_ids[item_id][1]) for item_id in used_ids]
    safety_notes = normalize_string_list(parsed.get("safetyNotes")) or safety_notes_for_route(pack.route)
    return GeneratedAnswer(
        answerable=pack.answerable,
        route=pack.route,
        answer=answer,
        citations=citations,
        safety_notes=safety_notes,
        model=model,
        used_evidence_item_ids=used_ids,
        blocked_reasons=[],
        answer_segments=validated_segments,
    )


def build_answer_repair_prompt(
    input_messages: list[dict[str, str]],
    raw_output: str,
    validation_error: str,
) -> list[dict[str, str]]:
    return [
        *input_messages,
        {"role": "assistant", "content": raw_output[:6000]},
        {
            "role": "user",
            "content": (
                "The previous JSON failed validation: "
                f"{validation_error}. Regenerate once using the exact schema and only supplied item_id values."
            ),
        },
    ]


def safe_partial_answer(
    pack: EvidencePack,
    model: str | None,
    *,
    validation_error: str,
) -> GeneratedAnswer:
    selected = pack.evidence_items[:2]
    parts = ["확인 가능한 내용부터 안내드리겠습니다."]
    for item in selected:
        text = sanitize_patient_answer(str(item.body or item.snippet or ""))
        if text:
            parts.append(text[:600].rstrip())
    if pack.missing_facets:
        parts.append("다만 질문하신 내용 중 일부는 현재 확인이 더 필요합니다. 자세한 운영 내용이나 개인별 적용 여부는 병원에 문의해 주세요.")
    answer = "\n".join(parts)
    validate_patient_output(answer)
    citations = [citation_from_item(index + 1, item) for index, item in enumerate(selected)]
    return GeneratedAnswer(
        answerable=bool(selected),
        route=pack.route,
        answer=answer,
        citations=citations,
        safety_notes=safety_notes_for_route(pack.route),
        model=model,
        used_evidence_item_ids=[evidence_item_key(item, index + 1) for index, item in enumerate(selected)],
        blocked_reasons=[] if selected else ["validated_answer_unavailable"],
        validation_retry_used=True,
        validation_fallback_used=True,
        validation_error=validation_error,
        answer_segments=[
            {
                "text": sanitize_patient_answer(str(item.body or item.snippet or ""))[:600].rstrip(),
                "evidenceIds": [evidence_item_key(item, index + 1)],
                "kind": "evidence",
            }
            for index, item in enumerate(selected)
            if sanitize_patient_answer(str(item.body or item.snippet or ""))
        ],
    )


def validate_patient_output(text: str) -> None:
    if not text.strip():
        raise AnswerValidationError("answer text is empty")
    if CITATION_MARKER_PATTERN.search(text):
        raise AnswerValidationError("answer text exposes citation markers")
    if INTERNAL_OUTPUT_PATTERN.search(text):
        raise AnswerValidationError("answer text exposes internal system terms")


def validate_contextual_answer_policy(
    pack: EvidencePack,
    text: str,
    evidence_ids: list[str],
    allowed_ids: dict[str, tuple[int, EvidencePackItem]],
) -> None:
    question = re.sub(r"\s+", "", (pack.original_question or pack.question).lower())
    normalized = re.sub(r"\s+", "", text.lower())
    comparison_question = any(term in question for term in ("뭐가더", "어떤게더", "더나음", "더좋"))
    unsupported_comparison = any(term in normalized for term in ("고르기보다", "함께하는쪽이더", "같이하는쪽이더"))
    if comparison_question and unsupported_comparison:
        raise AnswerValidationError("comparison answer claims an unsupported combined preference")
    asks_for_clinician = any(term in question for term in ("누구", "의료진", "교수", "선생"))
    if pack.route == "hospital_service" and not asks_for_clinician and "교수" in text:
        raise AnswerValidationError("hospital service answer lists clinicians who were not requested")
    if "고강도" in question and "고강도" in normalized and evidence_ids:
        referenced_text = " ".join(
            f"{allowed_ids[item_id][1].title} {allowed_ids[item_id][1].body} {allowed_ids[item_id][1].snippet}"
            for item_id in evidence_ids
        )
        if "고강도" not in re.sub(r"\s+", "", referenced_text.lower()):
            raise AnswerValidationError("high-intensity claim is not present in the referenced evidence")


def is_supabase_v2_pack(pack: EvidencePack) -> bool:
    return (pack.conversation_context or {}).get("pipeline_version") == "supabase_v2"


def sanitize_patient_answer(answer: str) -> str:
    text = CITATION_MARKER_PATTERN.sub("", answer or "")
    for internal, patient_text in PATIENT_TEXT_REPLACEMENTS.items():
        text = text.replace(internal, patient_text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def parse_json_object(raw_output: str) -> dict[str, Any]:
    text = raw_output.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return {"answer": raw_output}
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return {"answer": raw_output}
    return parsed if isinstance(parsed, dict) else {"answer": raw_output}


def normalize_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value if item is not None]
    return []


def citation_from_item(source_index: int, item: EvidencePackItem) -> AnswerCitation:
    return AnswerCitation(
        source_index=source_index,
        item_id=evidence_item_key(item, source_index),
        source_type=item.source_type,
        source_table=item.source_table,
        title=item.title,
        source_url=item.source_url,
        retrieved_at=item.retrieved_at,
        pmid=item.pmid,
        doi=item.doi,
        pmcid=item.pmcid,
        publication_year=item.publication_year,
        study_type=item.study_type,
    )


def evidence_item_key(item: EvidencePackItem, source_index: int) -> str:
    if item.source_table and item.item_id:
        return f"{item.source_table}:{item.item_id}"
    if item.kg_item_id is not None:
        return f"knowledge_items:{item.kg_item_id}"
    return f"source:{source_index}"


def safety_notes_for_route(route: str) -> list[str]:
    if route == "medical_evidence":
        return ["이 답변은 저장된 문헌 근거 요약이며, 진단이나 처방이 아닙니다.", "치료 결정은 담당 의료진과 상담해야 합니다."]
    if route == "hospital_admin":
        return ["병원 공개 홈페이지 기반 정보이며, 비용/시간/규정은 변경될 수 있어 병원 확인이 필요합니다."]
    if route == "hospital_service":
        return ["병원 공개 홈페이지의 센터/의료진 담당 항목 기반 안내이며, 실제 치료 계획은 진료 후 결정됩니다."]
    if route in {"hospital_program", "hospital_program_unknown"}:
        return ["병원 프로그램 자료 기반 답변이며, 개인별 치료 적합성은 담당 의료진 상담이 필요합니다."]
    if route == "urgent_or_red_flag":
        return ["응급 가능성이 있으면 즉시 의료기관 또는 119에 연락해야 합니다."]
    if route == "personal_medical_advice":
        return ["개별 진료 판단은 담당 의료진 상담이 필요합니다."]
    return []


def generated_answer_asdict(answer: GeneratedAnswer) -> dict[str, Any]:
    return asdict(answer)
