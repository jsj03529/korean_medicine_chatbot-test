from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from admission_chatbot.evidence_pack import EvidencePack, EvidencePackItem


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
PATIENT_TEXT_REPLACEMENTS = {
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


class LlmClient(Protocol):
    def create_response(self, *, model: str, input_messages: list[dict[str, str]], max_output_tokens: int) -> str:
        ...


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
    raw_output = answer_client.create_response(
        model=model,
        input_messages=input_messages,
        max_output_tokens=settings.openai_max_output_tokens,
    )
    return parse_model_answer(pack, raw_output, model)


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
    return "질문하신 내용 중 지금 확인해 드릴 수 있는 정보가 부족합니다. 필요한 항목을 조금 더 구체적으로 알려주시거나 내원 상담 시 확인해 주세요."


def build_answer_prompt(pack: EvidencePack) -> list[dict[str, str]]:
    evidence_payload = [evidence_item_for_prompt(index + 1, item) for index, item in enumerate(pack.evidence_items)]
    system_prompt = (
        "You are a Korean patient-facing hospital inquiry assistant. "
        "Answer in Korean only. Use only the provided evidence_items. "
        "Do not infer hospital programs, clinical effects, fees, schedules, or medical advice beyond the evidence. "
        "If the evidence does not answer the question, say the provided sources do not contain enough confirmed information. "
        "Return valid JSON only with keys: answer, used_evidence_item_ids, safety_notes. "
        "Do not include citation numbers, source indices, bracketed references such as [1], or internal identifiers in answer. "
        + PATIENT_FRIENDLY_STYLE_POLICY
    )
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
            "If hospital department, doctor, or phone evidence is present, include it as the consultation contact; otherwise, "
            "recommend consulting the user's 담당 의료진 without inventing a name or phone number."
        )
    if pack.route == "hospital_admin":
        system_prompt += " For hospital administrative facts, mention that public website information may change."
    if pack.route == "hospital_service":
        system_prompt += (
            " For hospital service questions, describe only public website center, clinic, staff specialty, schedule, "
            "and contact information. Do not create a personalized treatment plan, decide admission necessity, "
            "or claim that a treatment will be provided to the individual user. Say actual care is decided after consultation."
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
            " Some evidence_items are approved hospital operating facts. Introduce them as '확정 운영 안내에 따르면' "
            "or '공개 안내에 따르면' according to metadata.operation_evidence_source_type. "
            "Do not present an operating fact as clinical-effect evidence, and do not infer schedules, prices, availability, "
            "or personalized eligibility beyond the item body and metadata.answer_caution."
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


def parse_model_answer(pack: EvidencePack, raw_output: str, model: str | None) -> GeneratedAnswer:
    parsed = parse_json_object(raw_output)
    answer = sanitize_patient_answer(str(parsed.get("answer") or ""))
    if not answer:
        answer = "모델 응답을 답변 형식으로 해석하지 못했습니다. 현재 KB 근거를 바탕으로 다시 생성해야 합니다."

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
