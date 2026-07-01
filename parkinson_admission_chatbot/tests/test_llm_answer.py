from __future__ import annotations

import json
from types import SimpleNamespace

from admission_chatbot.evidence_pack import EvidencePack, EvidencePackItem
from admission_chatbot.llm_answer import generate_answer_from_pack


class FakeClient:
    def __init__(self, output: str) -> None:
        self.output = output
        self.calls: list[dict] = []

    def create_response(self, *, model: str, input_messages: list[dict[str, str]], max_output_tokens: int) -> str:
        self.calls.append(
            {
                "model": model,
                "input_messages": input_messages,
                "max_output_tokens": max_output_tokens,
            }
        )
        return self.output


def settings():
    return SimpleNamespace(
        openai_api_key="",
        openai_model="gpt-5.4-mini",
        openai_max_output_tokens=700,
        openai_temperature=0.2,
    )


def evidence_item(item_id: str = "1") -> EvidencePackItem:
    return EvidencePackItem(
        item_id=item_id,
        source_type="medical_evidence",
        source_table="evidence_cards",
        title="Systematic review of acupuncture for Parkinson disease",
        body="This systematic review evaluated acupuncture for Parkinson disease.",
        snippet="systematic review evaluated acupuncture",
        source_url="https://pubmed.ncbi.nlm.nih.gov/1/",
        retrieved_at="2026-06-30T00:00:00+00:00",
        score=95,
        patient_answer_allowed=True,
        pmid="1",
        doi="10.1000/test",
        publication_year=2025,
        study_type="systematic_review",
        use_category="patient_answer",
    )


def answerable_pack(review_items: list[EvidencePackItem] | None = None) -> EvidencePack:
    return EvidencePack(
        question="파킨슨병에 침 치료 근거가 있나요?",
        route="medical_evidence",
        route_reason="matched medical evidence terms",
        matched_terms=["근거"],
        concept_matches=[],
        answerable=True,
        evidence_items=[evidence_item("10")],
        review_items=review_items or [],
        blocked_reasons=[],
    )


def test_answerable_pack_calls_llm_with_evidence_items_only() -> None:
    review = EvidencePackItem(
        item_id="review-only",
        source_type="medical_evidence",
        source_table="evidence_cards",
        title="REVIEW ITEM MUST NOT ENTER PROMPT",
        body="review-only-body",
        snippet="review-only-snippet",
        source_url="https://example.test/review",
        retrieved_at="2026-06-30T00:00:00+00:00",
        score=10,
        patient_answer_allowed=False,
    )
    client = FakeClient(
        json.dumps(
            {
                "answer": "현재 KB 논문 근거에서는 침 치료에 대한 문헌 근거가 확인됩니다 [1].",
                "used_evidence_item_ids": ["evidence_cards:10"],
                "safety_notes": ["진단이나 처방이 아닙니다."],
            },
            ensure_ascii=False,
        )
    )

    result = generate_answer_from_pack(answerable_pack([review]), settings(), client=client)

    assert result.answerable is True
    assert result.route == "medical_evidence"
    assert result.citations[0].item_id == "evidence_cards:10"
    assert client.calls
    prompt_text = json.dumps(client.calls[0]["input_messages"], ensure_ascii=False)
    assert "Systematic review of acupuncture" in prompt_text
    assert "REVIEW ITEM MUST NOT ENTER PROMPT" not in prompt_text


def test_blocked_pack_does_not_call_llm() -> None:
    pack = EvidencePack(
        question="파킨슨 약을 끊어도 되나요?",
        route="personal_medical_advice",
        route_reason="personal treatment decision",
        matched_terms=["약"],
        concept_matches=[],
        answerable=False,
        evidence_items=[],
        review_items=[],
        blocked_reasons=["personal treatment decision"],
    )
    client = FakeClient("{}")

    result = generate_answer_from_pack(pack, settings(), client=client)

    assert result.answerable is False
    assert result.route == "personal_medical_advice"
    assert "담당 의료진" in result.answer
    assert client.calls == []


def test_unknown_model_citation_is_rejected() -> None:
    client = FakeClient(
        json.dumps(
            {
                "answer": "근거가 확인됩니다 [9].",
                "used_evidence_item_ids": ["evidence_cards:999"],
                "safety_notes": [],
            },
            ensure_ascii=False,
        )
    )

    result = generate_answer_from_pack(answerable_pack(), settings(), client=client)

    assert result.used_evidence_item_ids == ["evidence_cards:10"]
    assert result.citations[0].item_id == "evidence_cards:10"


def test_dry_run_works_without_openai_api_key() -> None:
    result = generate_answer_from_pack(answerable_pack(), settings(), dry_run=True)

    assert result.dry_run is True
    assert result.model == "gpt-5.4-mini"
    assert result.prompt is not None
    assert result.citations[0].item_id == "evidence_cards:10"
