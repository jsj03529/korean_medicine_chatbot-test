from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from admission_chatbot.evidence_pack import EvidencePack, EvidencePackItem


BLOCKED_ROUTES = {
    "personal_medical_advice",
    "urgent_or_red_flag",
    "hospital_program_unknown",
    "out_of_scope",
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
        return "응급 또는 급격한 악화 가능성이 있는 질문입니다. 현재 KB 답변으로 판단하지 말고 즉시 병원, 응급실, 119 등 의료기관에 연락하세요."
    if pack.route == "personal_medical_advice":
        return "개별 환자의 진단, 처방, 복약 조정, 치료 선택은 현재 KB만으로 답변할 수 없습니다. 담당 의료진과 상담해야 합니다."
    if pack.route == "hospital_program_unknown":
        return "현재 KB에는 파킨슨 입원 프로그램의 세부 치료 구성에 대해 승인된 내부 문서가 없습니다. 공개 정보 밖의 프로그램 내용은 추정하지 않습니다."
    if pack.route == "medical_evidence":
        return "현재 Medical Evidence KB만으로는 이 질문에 답할 충분한 환자-facing 근거를 확인하지 못했습니다."
    if pack.route == "hospital_admin":
        return "현재 병원 공개 KB에서 이 질문에 답할 수 있는 확인된 정보를 찾지 못했습니다."
    return "현재 KB의 답변 가능 범위에 포함되지 않는 질문입니다."


def build_answer_prompt(pack: EvidencePack) -> list[dict[str, str]]:
    evidence_payload = [evidence_item_for_prompt(index + 1, item) for index, item in enumerate(pack.evidence_items)]
    system_prompt = (
        "You are a Korean patient-facing hospital inquiry assistant. "
        "Answer in Korean only. Use only the provided evidence_items. "
        "Do not infer hospital programs, clinical effects, fees, schedules, or medical advice beyond the evidence. "
        "If the evidence does not answer the question, say the current KB does not contain enough confirmed information. "
        "Return valid JSON only with keys: answer, used_evidence_item_ids, safety_notes. "
        "Cite evidence by including bracketed source numbers like [1] in the answer."
    )
    if pack.route == "medical_evidence":
        system_prompt += (
            " For medical evidence, describe findings conservatively as literature evidence, not diagnosis, prescription, "
            "or a recommendation to start/stop treatment."
        )
    if pack.route == "hospital_admin":
        system_prompt += " For hospital administrative facts, mention that public website information may change."

    user_payload = {
        "question": pack.question,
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
    }


def parse_model_answer(pack: EvidencePack, raw_output: str, model: str | None) -> GeneratedAnswer:
    parsed = parse_json_object(raw_output)
    answer = str(parsed.get("answer") or "").strip()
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
    if route == "urgent_or_red_flag":
        return ["응급 가능성이 있으면 즉시 의료기관 또는 119에 연락해야 합니다."]
    if route == "personal_medical_advice":
        return ["개별 진료 판단은 담당 의료진 상담이 필요합니다."]
    return []


def generated_answer_asdict(answer: GeneratedAnswer) -> dict[str, Any]:
    return asdict(answer)
