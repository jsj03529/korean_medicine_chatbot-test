from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass, replace
from typing import Any

from app.config import PROJECT_ROOT, Settings
from app.kb import open_kb_connection

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from admission_chatbot.evidence_pack import EvidencePack, build_evidence_pack  # noqa: E402
from admission_chatbot.concept_dictionary import load_medical_concepts, match_concepts  # noqa: E402
from admission_chatbot.llm_answer import GeneratedAnswer, generated_answer_asdict, generate_answer_from_pack  # noqa: E402
from admission_chatbot.question_router import route_question  # noqa: E402


SAFETY_ROUTES = {"urgent_or_red_flag", "personal_medical_advice", "out_of_scope"}
ROUTE_SAFETY_ROUTES = {"urgent_or_red_flag"}
CLARIFICATION_MESSAGE = "어떤 항목을 말씀하시는지 한 번만 더 알려주세요. 예를 들어 비용, 일정, 준비물, 치료 구성 중 궁금한 내용을 알려주시면 확인된 자료 기준으로 안내하겠습니다."
SYSTEM_ERROR_MESSAGE = "일시적으로 답변을 생성하지 못했습니다. 질문은 검토 대상으로 기록했으며, 잠시 후 다시 시도해 주세요."
UNRESOLVED_REFERENCE_PATTERN = re.compile(
    r"(그것|그거|그건|그게|그 비용|그 일정|그 항목|이것|이거|저것|저거|해당 항목|앞의 내용|위의 내용)"
)
CONTEXT_STOPWORDS = {
    "가격",
    "비용",
    "얼마",
    "어떻게",
    "무엇",
    "문의",
    "질문",
    "알려",
    "하나요",
    "하니",
    "인가요",
}
GENERIC_SERVICE_FOLLOWUP_PATTERN = re.compile(
    r"(어떤|무슨).*(진료|치료)|(진료|치료).*(뭐|무엇|어떤|무슨|어떻게|어느|방식|식으로)"
)


@dataclass(frozen=True)
class RewriteResult:
    standalone_question: str
    context_summary: str
    is_follow_up: bool
    needs_clarification: bool
    fallback_used: bool = False
    error: str | None = None


def build_pack(question: str, settings: Settings) -> EvidencePack:
    with open_kb_connection(settings.kb_path) as conn:
        return build_evidence_pack(
            conn,
            question,
            limit=settings.evidence_limit,
            include_review=True,
            settings=settings,
        )


def attach_conversation_context(
    pack: EvidencePack,
    *,
    original_question: str,
    rewrite: RewriteResult,
    history_message_count: int,
) -> EvidencePack:
    return replace(
        pack,
        original_question=original_question,
        conversation_context={
            **pack.conversation_context,
            "standalone_question": rewrite.standalone_question,
            "context_summary": rewrite.context_summary,
            "is_follow_up": rewrite.is_follow_up,
            "needs_clarification": rewrite.needs_clarification,
            "history_message_count": history_message_count,
            "rewrite_fallback_used": rewrite.fallback_used,
        },
    )


def generate_answer(pack: EvidencePack, settings: Settings) -> GeneratedAnswer:
    return generate_answer_from_pack(pack, settings, dry_run=settings.answer_dry_run)


def answer_metadata(
    answer: GeneratedAnswer,
    *,
    original_question: str | None = None,
    rewrite: RewriteResult | None = None,
    history_message_count: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = generated_answer_asdict(answer)
    if original_question is not None:
        metadata["originalQuestion"] = original_question
    if rewrite is not None:
        metadata.update(
            {
                "standaloneQuestion": rewrite.standalone_question,
                "isFollowUp": rewrite.is_follow_up,
                "contextSummary": rewrite.context_summary,
                "historyMessageCount": history_message_count,
                "rewriteFallbackUsed": rewrite.fallback_used,
            }
        )
        if rewrite.error:
            metadata["rewriteError"] = rewrite.error
    if extra:
        metadata.update(extra)
    return metadata


def rewrite_followup_question(question: str, history: list[dict[str, Any]], settings: Settings) -> RewriteResult:
    history = trim_history(history)
    if not history:
        return RewriteResult(
            standalone_question=question,
            context_summary="",
            is_follow_up=False,
            needs_clarification=False,
        )
    if not settings.openai_api_key:
        return RewriteResult(
            standalone_question=question,
            context_summary="",
            is_follow_up=False,
            needs_clarification=False,
            fallback_used=True,
            error="OPENAI_API_KEY is not configured for rewrite.",
        )

    try:
        raw_output = create_rewrite_response(question, history, settings)
        payload = parse_json_object(raw_output)
        standalone_question = str(payload.get("standaloneQuestion") or payload.get("standalone_question") or "").strip()
        if not standalone_question:
            raise ValueError("rewrite returned empty standaloneQuestion")
        return RewriteResult(
            standalone_question=standalone_question,
            context_summary=str(payload.get("contextSummary") or payload.get("context_summary") or "").strip(),
            is_follow_up=bool(payload.get("isFollowUp", payload.get("is_follow_up", False))),
            needs_clarification=bool(payload.get("needsClarification", payload.get("needs_clarification", False))),
        )
    except Exception as exc:
        return RewriteResult(
            standalone_question=question,
            context_summary="",
            is_follow_up=False,
            needs_clarification=False,
            fallback_used=True,
            error=str(exc),
        )


def validate_rewrite_clarification(rewrite: RewriteResult, history: list[dict[str, Any]]) -> RewriteResult:
    """Ignore a spurious clarification flag when the rewrite resolved the reference."""
    if not rewrite.needs_clarification or not rewrite.is_follow_up:
        return rewrite
    if UNRESOLVED_REFERENCE_PATTERN.search(rewrite.standalone_question):
        return rewrite

    standalone_terms = meaningful_context_terms(rewrite.standalone_question)
    history_terms: set[str] = set()
    for message in trim_history(history):
        if str(message.get("role") or "") == "user":
            history_terms.update(meaningful_context_terms(str(message.get("content") or "")))
    if standalone_terms.intersection(history_terms):
        return replace(rewrite, needs_clarification=False)
    return rewrite


def complete_followup_context(
    rewrite: RewriteResult,
    question: str,
    history: list[dict[str, Any]],
) -> RewriteResult:
    """Carry a missing condition into generic follow-up questions before retrieval."""
    if not rewrite.is_follow_up:
        return rewrite
    concepts = load_medical_concepts()
    standalone_condition_matches = [
        match
        for match in match_concepts(rewrite.standalone_question, concepts, source="followup_standalone")
        if match.role == "condition"
    ]

    concept_by_id = {concept.concept_id: concept for concept in concepts}
    condition = concept_by_id.get(standalone_condition_matches[0].concept_id) if standalone_condition_matches else None
    hospital_context = False
    for message in reversed(trim_history(history)):
        if str(message.get("role") or "") != "user":
            continue
        content = str(message.get("content") or "")
        hospital_context = hospital_context or any(term in content for term in ("병원", "여기", "내원", "방문"))
        matches = match_concepts(content, concepts, source="followup_history")
        condition_match = next((match for match in matches if match.role == "condition"), None)
        if condition is None and condition_match is not None:
            condition = concept_by_id.get(condition_match.concept_id)
    if condition is None:
        return rewrite

    label = condition.preferred_label_ko
    if GENERIC_SERVICE_FOLLOWUP_PATTERN.search(question):
        prefix = "이 병원에서 " if hospital_context else ""
        standalone = f"{prefix}{label}에 어떤 진료와 치료를 제공하나요?"
    elif standalone_condition_matches:
        return rewrite
    else:
        standalone = f"{label} 관련 {rewrite.standalone_question}"
    return replace(rewrite, standalone_question=standalone, needs_clarification=False)


def meaningful_context_terms(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[0-9A-Za-z가-힣]+", text)
        if len(token) >= 2 and token not in CONTEXT_STOPWORDS
    }


def create_rewrite_response(question: str, history: list[dict[str, Any]], settings: Settings) -> str:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("The openai package is required for follow-up question rewriting.") from exc

    client = OpenAI(api_key=settings.openai_api_key)
    response = client.responses.create(
        model=settings.openai_router_model,
        input=build_rewrite_prompt(question, history),
        max_output_tokens=300,
        temperature=0,
    )
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text)
    return str(response)


def build_rewrite_prompt(question: str, history: list[dict[str, Any]]) -> list[dict[str, str]]:
    history_payload = [
        {
            "role": str(message.get("role") or ""),
            "content": str(message.get("content") or "")[:800],
        }
        for message in trim_history(history)
    ]
    system_prompt = (
        "You rewrite Korean hospital chatbot follow-up questions for retrieval. "
        "Return valid JSON only with keys: standaloneQuestion, contextSummary, isFollowUp, needsClarification. "
        "Use the latest user question as authoritative. Use chat history only to resolve references such as 그것, 그 비용, 그 일정, 두 번째 항목. "
        "When isFollowUp is true, standaloneQuestion must include the relevant condition, hospital service, program, or treatment name from history. "
        "Never return the latest question unchanged when it depends on history to identify the subject. "
        "Preserve safety-sensitive intent: emergency symptoms, medication changes, diagnosis, prescription decisions, and personal treatment suitability. "
        "Do not answer the question. Do not invent facts not present in the latest question or recent history. "
        "If the reference cannot be resolved, keep a concise standaloneQuestion and set needsClarification true."
    )
    user_payload = {
        "recentMessages": history_payload,
        "latestQuestion": question,
    }
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def trim_history(history: list[dict[str, Any]], limit: int = 6) -> list[dict[str, Any]]:
    return history[-limit:]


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
            return {}
        parsed = json.loads(text[start : end + 1])
    return parsed if isinstance(parsed, dict) else {}


def should_skip_rewrite_for_safety(question: str) -> bool:
    return route_question(question).route in ROUTE_SAFETY_ROUTES


def preserve_original_safety_intent(rewrite: RewriteResult, original_question: str) -> RewriteResult:
    original_route = route_question(original_question).route
    if original_route not in {"urgent_or_red_flag", "personal_medical_advice"}:
        return rewrite
    if route_question(rewrite.standalone_question).route == original_route:
        return rewrite
    return replace(
        rewrite,
        standalone_question=original_question,
        needs_clarification=False,
        fallback_used=True,
        error=rewrite.error or "rewrite_safety_intent_restored",
    )


def clarification_answer(settings: Settings) -> GeneratedAnswer:
    return GeneratedAnswer(
        answerable=False,
        route="needs_clarification",
        answer=CLARIFICATION_MESSAGE,
        citations=[],
        safety_notes=[],
        model=settings.openai_router_model,
        used_evidence_item_ids=[],
        blocked_reasons=[],
    )


def system_error_answer(settings: Settings, error_code: str) -> GeneratedAnswer:
    return GeneratedAnswer(
        answerable=False,
        route="system_error",
        answer=SYSTEM_ERROR_MESSAGE,
        citations=[],
        safety_notes=[],
        model=settings.openai_model,
        used_evidence_item_ids=[],
        blocked_reasons=[error_code],
    )


def should_create_review_question(pack: EvidencePack, answer: GeneratedAnswer) -> bool:
    if not answer.answerable or answer.blocked_reasons:
        return True
    if pack.blocked_reasons or pack.route in SAFETY_ROUTES:
        return True
    return bool(pack.review_items and not pack.evidence_items)


def review_reason(pack: EvidencePack, answer: GeneratedAnswer) -> str:
    reasons = answer.blocked_reasons or pack.blocked_reasons
    if reasons:
        return "; ".join(str(reason) for reason in reasons)
    return "답변 근거 확인 또는 관리자 검토가 필요한 질문입니다."


def category_for_route(route: str, question: str) -> str:
    if route in {"hospital_admin", "hospital_service", "hospital_program", "hospital_program_unknown"}:
        return "hospital"
    if route == "medical_evidence":
        normalized = question.lower()
        if any(term in normalized for term in ["한약", "침", "약침", "뜸", "한의", "kanpo", "acupuncture"]):
            return "kanpo"
        return "parkinson"
    if route == "patient_education":
        return "parkinson"
    return "other"


def evidence_pack_dict(pack: EvidencePack | None) -> dict[str, Any]:
    return asdict(pack) if pack is not None else {}
