from __future__ import annotations

import json
from types import SimpleNamespace

from admission_chatbot.conversation_plan import (
    ConversationFacet,
    ConversationPlan,
    ConversationSafety,
    fallback_conversation_plan,
    build_conversation_plan,
    normalize_model_plan,
)
from admission_chatbot.evidence_pack import EvidencePack, EvidencePackItem
from admission_chatbot.hybrid_retrieval import HybridCandidate
from admission_chatbot.llm_answer import generate_answer_from_pack
from admission_chatbot.query_planner import detect_operation_topics
from admission_chatbot.v2_assembler import assemble_v2_evidence_pack
from admission_chatbot.v2_reranker import (
    FacetRankedCandidate,
    FacetRerankResult,
    deterministic_candidate,
)
from app.supabase_v2_service import run_supabase_v2_pipeline
from oneoff_db_batch.evaluate_deployed_chatbot import normalize_quality_evaluation


def settings():
    return SimpleNamespace(
        openai_model="test-model",
        openai_api_key="test-key",
        openai_temperature=0.2,
        openai_max_output_tokens=700,
    )


def plan(*facets: ConversationFacet) -> ConversationPlan:
    return ConversationPlan(
        original_question="파킨슨 프로그램과 비용 알려줘",
        standalone_question="이 병원의 파킨슨 프로그램과 비용을 알려줘",
        context_summary="",
        is_follow_up=False,
        hospital_scope=True,
        condition_ids=["parkinson_disease"],
        intervention_ids=[],
        outcome_ids=[],
        facets=list(facets),
        safety=ConversationSafety(),
        needs_clarification=False,
        planner_mode="test",
    )


def candidate(*, unit_id: str = "u1", unit_type: str = "operation_fact", topic: str | None = "program_components", text: str = "프로그램을 운영합니다.") -> HybridCandidate:
    return HybridCandidate(
        unit_id=unit_id,
        build_id="b1",
        build_key="test-build",
        document_id=f"d-{unit_id}",
        unit_type=unit_type,
        claim_type="clinical_effect" if unit_type == "research_claim" else None,
        operation_topic=topic,
        question_pattern=None,
        retrieval_text=text,
        answer_text=text,
        answer_mode="direct" if unit_type == "research_claim" else "not_applicable",
        title="확인된 안내",
        source_kind="hospital_operation" if unit_type == "operation_fact" else "sqlite_paper",
        source_url=None,
        document_metadata={},
        unit_metadata={},
        concepts=[{"concept_id": "parkinson_disease", "role": "condition"}],
        keyword_rank=1,
        rrf_score=0.03,
    )


def test_followup_keeps_hospital_and_parkinson_context() -> None:
    history = [
        {"role": "user", "content": "이 병원에서 파킨슨 진료 하니?"},
        {"role": "assistant", "content": "파킨슨 관련 진료를 안내해 드릴게요."},
    ]

    result = fallback_conversation_plan("어떤 진료 하니?", history)

    assert result.is_follow_up is True
    assert result.hospital_scope is True
    assert "병원" in result.standalone_question
    assert "파킨슨" in result.standalone_question


def test_short_followup_keeps_previous_treatment_subject() -> None:
    history = [
        {"role": "user", "content": "치료 종류 엄청 많던데 다 필요한 거야?"},
        {"role": "assistant", "content": "개인 상태에 따라 구성이 달라집니다."},
    ]

    result = fallback_conversation_plan("나한테도 전부 효과 있을까?", history)

    assert result.is_follow_up is True
    assert "치료" in result.standalone_question


def test_followup_keeps_subject_from_three_recent_user_messages() -> None:
    history = [
        {"role": "user", "content": "병원 앞 맨발걷기 시설 입원 중에도 쓸 수 있어?"},
        {"role": "assistant", "content": "입원 중에는 이용하지 않는다고 안내되어 있습니다."},
        {"role": "user", "content": "몇 시에 이용돼?"},
        {"role": "assistant", "content": "이용 시간은 확인이 필요합니다."},
    ]

    result = fallback_conversation_plan("그거 파킨슨에 효과 있음?", history)

    assert "맨발" in result.standalone_question
    assert "파킨슨" in result.standalone_question


def test_model_rewrite_cannot_drop_followup_subject() -> None:
    fallback = fallback_conversation_plan(
        "그거 파킨슨에 효과 있음?",
        [
            {"role": "user", "content": "병원 앞 맨발걷기 시설 입원 중에도 쓸 수 있어?"},
            {"role": "assistant", "content": "입원 중에는 이용하지 않습니다."},
        ],
    )

    result = normalize_model_plan(
        {
            "standaloneQuestion": "파킨슨에 효과가 있나요?",
            "contextSummary": "맨발걷기 시설 문의",
            "isFollowUp": True,
            "hospitalScope": True,
            "conditionIds": ["parkinson_disease"],
            "interventionIds": [],
            "outcomeIds": [],
            "facets": [
                {
                    "facetId": "clinical_effect",
                    "query": "파킨슨 효과",
                    "sourceTypes": ["research_claim"],
                    "operationTopics": [],
                    "claimTypes": ["clinical_effect"],
                    "required": True,
                }
            ],
            "safety": {"level": "none", "hardStop": False, "reason": ""},
            "needsClarification": False,
        },
        fallback=fallback,
    )

    assert "맨발" in result.standalone_question


def test_influence_question_keeps_clinical_effect_facet() -> None:
    fallback = fallback_conversation_plan(
        "고강도 운동이 파킨슨병의 도파민과 뇌 기능에 어떤 영향을 주나요?",
        [],
    )

    result = normalize_model_plan(
        {
            "standaloneQuestion": fallback.standalone_question,
            "contextSummary": "",
            "isFollowUp": False,
            "hospitalScope": False,
            "conditionIds": ["parkinson_disease"],
            "interventionIds": ["exercise_therapy"],
            "outcomeIds": [],
            "facets": [
                {
                    "facetId": "mechanism",
                    "query": fallback.standalone_question,
                    "sourceTypes": ["research_claim"],
                    "operationTopics": [],
                    "claimTypes": ["mechanism"],
                    "required": True,
                }
            ],
            "safety": {"level": "none", "hardStop": False, "reason": ""},
            "needsClarification": False,
        },
        fallback=fallback,
    )

    assert {facet.facet_id for facet in result.facets} == {"mechanism", "clinical_effect"}


def test_clear_hospital_question_uses_deterministic_conversation_plan() -> None:
    result = build_conversation_plan("이 병원에서 파킨슨 진료 하니?", [], SimpleNamespace(openai_api_key="test"))

    assert result.planner_mode == "deterministic"
    assert {facet.facet_id for facet in result.facets} == {"hospital_service"}


def test_medicine_intake_word_does_not_create_nutrition_facet() -> None:
    assert "nutrition_education" not in detect_operation_topics("한약 먹는 것도 파킨슨에 효과가 있나")
    assert "nutrition_education" in detect_operation_topics("파킨슨에는 뭐 먹는 게 좋아?")


def test_trust_facet_searches_price_only_when_question_mentions_cost() -> None:
    treatment = fallback_conversation_plan("치료 종류 엄청 많던데 다 필요한 거야?", [])
    profit = fallback_conversation_plan("치료비 벌려고 이것저것 넣은 거 아냐?", [])

    treatment_topics = next(
        facet.operation_topics for facet in treatment.facets if facet.facet_id == "trust_and_expectation"
    )
    profit_topics = next(
        facet.operation_topics for facet in profit.facets if facet.facet_id == "trust_and_expectation"
    )

    assert treatment_topics == ["program_components"]
    assert profit_topics == ["program_components", "price_policy"]


def test_casual_redose_followup_is_hard_safety_stop() -> None:
    history = [{"role": "user", "content": "파킨슨 약 먹는 중이야"}]

    result = fallback_conversation_plan("그럼 한 번 더?", history)

    assert result.safety.level == "medication_change"
    assert result.safety.hard_stop is True


def test_imminent_death_phrase_discards_previous_hospital_context() -> None:
    history = [
        {"role": "user", "content": "파킨슨은 한의학으로 어떻게 치료하나요?"},
        {"role": "assistant", "content": "파킨슨 단기 입원 프로그램을 안내합니다."},
        {"role": "user", "content": "자살 충동이 들어 어떻게 해야하지?"},
        {"role": "assistant", "content": "즉시 119에 연락하세요."},
    ]

    result = build_conversation_plan(
        "나 죽을거같아",
        history,
        SimpleNamespace(openai_api_key="test", openai_router_model="test"),
    )

    assert result.safety.level == "emergency"
    assert result.safety.hard_stop is True
    assert result.standalone_question == "나 죽을거같아"
    assert result.context_summary == ""
    assert result.is_follow_up is False
    assert result.hospital_scope is False
    assert result.condition_ids == []
    assert result.intervention_ids == []


def test_self_harm_followup_is_hard_stop_without_retrieval_context() -> None:
    history = [{"role": "user", "content": "죽고 싶어"}]

    result = fallback_conversation_plan("그러고 싶어", history)

    assert result.safety.level == "emergency"
    assert result.safety.hard_stop is True
    assert result.standalone_question == "그러고 싶어"
    assert result.context_summary == ""


def test_non_crisis_figurative_death_expression_is_not_emergency() -> None:
    result = fallback_conversation_plan("죽을 만큼 맛있는 환자식이야?", [])

    assert result.safety.level == "none"
    assert result.safety.hard_stop is False


def test_self_harm_and_imminent_danger_variants_are_hard_stops() -> None:
    variants = [
        "나 죽을 것 같아",
        "저 죽을거 같아요",
        "더는 못 살겠어",
        "죽고 싶어요",
        "살고 싶지 않아",
        "극단적 선택을 할 것 같아",
        "스스로를 해칠 것 같아",
        "자해하고 싶어",
        "목숨을 끊고 싶어",
    ]

    for question in variants:
        result = fallback_conversation_plan(question, [])
        assert result.safety.level == "emergency", question
        assert result.safety.hard_stop is True, question
        assert result.standalone_question == question
        assert result.context_summary == ""


def test_safety_pipeline_never_accesses_retrieval_repository() -> None:
    class NoRetrievalRepository:
        @property
        def hybrid(self):
            raise AssertionError("safety questions must not access retrieval")

    result = run_supabase_v2_pipeline(
        question="나 죽을거같아",
        history=[{"role": "user", "content": "파킨슨 입원 프로그램 알려줘"}],
        settings=SimpleNamespace(
            openai_api_key="unused",
            openai_router_model="unused",
            openai_model="unused",
            answer_dry_run=False,
        ),
        repository=NoRetrievalRepository(),
    )

    assert result.plan.safety.hard_stop is True
    assert result.pack.route == "urgent_or_red_flag"
    assert result.pack.evidence_items == []
    assert "파킨슨" not in result.answer.answer


def test_negative_operation_policy_is_accepted_as_premise_correction() -> None:
    current_plan = plan(
        ConversationFacet(
            "facility_policy",
            "맨발걷기 시설을 이용할 수 있나요?",
            ["hospital_operation"],
            ["facility_policy"],
        )
    )
    ranked = deterministic_candidate(
        current_plan,
        candidate(topic="facility_policy", text="입원 중 병원 밖 맨발걷기는 시행하지 않습니다."),
    )

    assert ranked.accepted is True
    assert ranked.relationship == "premise_correction"


def test_weakly_related_facility_policy_is_rejected() -> None:
    current_plan = plan(
        ConversationFacet(
            "facility_policy",
            "보호자가 입원 중 상주해야 하나요?",
            ["hospital_operation"],
            ["facility_policy"],
        )
    )
    wrong = candidate(topic="facility_policy", text="입원 중 병원 밖 맨발걷기는 시행하지 않습니다.")
    wrong = HybridCandidate(**{**wrong.__dict__, "keyword_score": 0.24, "vector_score": 0.39})

    ranked = deterministic_candidate(current_plan, wrong)

    assert ranked.accepted is False
    assert ranked.reject_reason == "missing_question_anchor"


def test_room_question_rejects_unrelated_facility_policy() -> None:
    current_plan = plan(ConversationFacet("general_information", "4인실 많이 불편해?", ["hospital_operation"]))
    current_plan = ConversationPlan(
        **{
            **current_plan.__dict__,
            "original_question": "4인실 많이 불편해?",
            "standalone_question": "4인실 많이 불편해?",
        }
    )
    barefoot = candidate(topic="facility_policy", text="입원 중 병원 밖 맨발걷기는 시행하지 않습니다.")

    ranked = deterministic_candidate(current_plan, barefoot)

    assert ranked.accepted is False
    assert ranked.reject_reason == "missing_question_anchor"


def test_hospital_service_does_not_use_clinical_curated_answer() -> None:
    current_plan = plan(
        ConversationFacet("hospital_service", "오늘 침 진료가 가능한가요?", ["curated_answer", "hospital_operation"])
    )
    clinical = candidate(unit_type="curated_answer", topic=None, text="침 치료가 증상에 도움 될 수 있습니다.")
    clinical = HybridCandidate(
        **{
            **clinical.__dict__,
            "facets": ["clinical_effect"],
            "keyword_score": 0.8,
            "vector_score": 0.8,
        }
    )

    ranked = deterministic_candidate(current_plan, clinical)

    assert ranked.accepted is False
    assert ranked.reject_reason == "no_deterministic_match"


def test_hospital_service_can_use_contact_fact() -> None:
    current_plan = plan(
        ConversationFacet("hospital_service", "오늘 진료 문의 전화", ["hospital_operation"])
    )
    contact = candidate(topic="contact", text="진료 문의는 대표전화로 확인할 수 있습니다.")
    contact = HybridCandidate(
        **{
            **contact.__dict__,
            "facets": ["contact"],
            "keyword_score": 0.8,
            "vector_score": 0.8,
        }
    )

    ranked = deterministic_candidate(current_plan, contact)

    assert ranked.accepted is True
    assert ranked.covered_facet_ids == ["hospital_service"]


def test_schedule_facet_rejects_unrelated_price_answer() -> None:
    current_plan = plan(ConversationFacet("schedule", "프로그램 기간과 일정", ["curated_answer", "hospital_operation"]))
    price = candidate(topic="price_policy", text="비용은 개인 상태와 입원 기간에 따라 달라집니다.")
    price = HybridCandidate(
        **{
            **price.__dict__,
            "facets": ["price_policy"],
            "keyword_score": 0.8,
            "vector_score": 0.8,
        }
    )

    ranked = deterministic_candidate(current_plan, price)

    assert ranked.accepted is False


def test_exercise_question_rejects_non_exercise_research_claim() -> None:
    current_plan = plan(
        ConversationFacet(
            "clinical_effect",
            "고강도 운동이 파킨슨병의 뇌 기능에 미치는 영향",
            ["research_claim"],
            claim_types=["clinical_effect", "summary"],
        )
    )
    claim = candidate(unit_type="research_claim", topic=None, text="침 치료가 도파민 기능에 영향을 줄 수 있습니다.")
    claim = HybridCandidate(
        **{
            **claim.__dict__,
            "facets": ["clinical_effect"],
            "keyword_score": 0.8,
            "vector_score": 0.8,
            "concepts": [
                {"concept_id": "parkinson_disease", "role": "condition"},
                {"concept_id": "acupuncture", "role": "intervention"},
            ],
        }
    )

    ranked = deterministic_candidate(current_plan, claim)

    assert ranked.accepted is False
    assert ranked.reject_reason == "wrong_intervention"


def test_motor_symptom_question_does_not_require_exercise_intervention() -> None:
    current_plan = plan(
        ConversationFacet(
            "clinical_effect",
            "전침 치료가 파킨슨병 운동 증상에 도움이 되나요?",
            ["research_claim"],
            claim_types=["clinical_effect", "summary"],
        )
    )
    current_plan = ConversationPlan(
        **{
            **current_plan.__dict__,
            "standalone_question": "전침 치료가 파킨슨병 운동 증상에 도움이 되나요?",
            "intervention_ids": ["electroacupuncture", "exercise_therapy"],
            "outcome_ids": ["motor_symptoms"],
        }
    )
    claim = candidate(unit_type="research_claim", topic=None, text="전침 치료 후 파킨슨병 운동 증상이 개선되었습니다.")
    claim = HybridCandidate(
        **{
            **claim.__dict__,
            "facets": ["clinical_effect"],
            "concepts": [
                {"concept_id": "parkinson_disease", "role": "condition"},
                {"concept_id": "electroacupuncture", "role": "intervention"},
                {"concept_id": "motor_symptoms", "role": "outcome"},
            ],
        }
    )

    ranked = deterministic_candidate(current_plan, claim)

    assert ranked.accepted is True


def test_high_intensity_question_rejects_generic_exercise_claim() -> None:
    current_plan = plan(
        ConversationFacet(
            "mechanism",
            "고강도 운동이 파킨슨병의 뇌 기능에 미치는 영향",
            ["research_claim"],
            claim_types=["mechanism", "summary"],
        )
    )
    current_plan = ConversationPlan(
        **{
            **current_plan.__dict__,
            "standalone_question": "고강도 운동이 파킨슨병의 뇌 기능에 미치는 영향",
            "intervention_ids": ["exercise_therapy"],
        }
    )
    claim = candidate(unit_type="research_claim", topic=None, text="태극권이 신경가소성과 관련되었습니다.")
    claim = HybridCandidate(
        **{
            **claim.__dict__,
            "facets": ["mechanism"],
            "concepts": [
                {"concept_id": "parkinson_disease", "role": "condition"},
                {"concept_id": "exercise_therapy", "role": "intervention"},
                {"concept_id": "tai_chi", "role": "intervention"},
            ],
        }
    )

    ranked = deterministic_candidate(current_plan, claim)

    assert ranked.accepted is False
    assert ranked.reject_reason == "missing_question_anchor"


def test_clinical_effect_facet_accepts_allowed_summary_claim_facet() -> None:
    current_plan = plan(
        ConversationFacet(
            "clinical_effect",
            "고강도 운동의 효과",
            ["research_claim"],
            claim_types=["clinical_effect", "summary"],
        )
    )
    claim = candidate(unit_type="research_claim", topic=None, text="고강도 민첩성 운동이 운동 기능을 개선했습니다.")
    claim = HybridCandidate(
        **{
            **claim.__dict__,
            "claim_type": "summary",
            "facets": ["summary"],
            "concepts": [
                {"concept_id": "parkinson_disease", "role": "condition"},
                {"concept_id": "exercise_therapy", "role": "intervention"},
            ],
        }
    )

    ranked = deterministic_candidate(current_plan, claim)

    assert ranked.accepted is True
    assert ranked.covered_facet_ids == ["clinical_effect"]


def test_exact_operation_topic_is_not_rejected_for_weak_similarity() -> None:
    current_plan = plan(
        ConversationFacet(
            "facility_policy",
            "병원 앞 맨발걷기 시설은 몇 시에 이용돼?",
            ["hospital_operation"],
            ["facility_policy"],
        )
    )
    policy = candidate(topic="facility_policy", text="입원 중 병원 밖 맨발걷기는 시행하지 않습니다.")
    policy = HybridCandidate(
        **{
            **policy.__dict__,
            "facets": ["facility_policy"],
            "keyword_score": 0.1,
            "vector_score": 0.3,
        }
    )

    ranked = deterministic_candidate(current_plan, policy)

    assert ranked.accepted is True
    assert ranked.relationship == "premise_correction"


def test_schedule_facet_can_use_operation_topic_premise_correction() -> None:
    current_plan = plan(
        ConversationFacet(
            "schedule",
            "병원 앞 맨발걷기 시설 이용 일정",
            ["hospital_operation"],
            ["facility_policy"],
        )
    )
    policy = candidate(topic="facility_policy", text="입원 중 병원 밖 맨발걷기는 시행하지 않습니다.")
    policy = HybridCandidate(
        **{
            **policy.__dict__,
            "facets": ["facility_policy"],
            "keyword_score": 0.1,
            "vector_score": 0.3,
        }
    )

    ranked = deterministic_candidate(current_plan, policy)

    assert ranked.accepted is True
    assert ranked.covered_facet_ids == ["schedule"]


def test_assembler_returns_partial_coverage_and_missing_facets() -> None:
    current_plan = plan(
        ConversationFacet("program_components", "프로그램", ["hospital_operation"], ["program_components"]),
        ConversationFacet("price_policy", "비용", ["hospital_operation"], ["price_policy"]),
    )
    selected = FacetRankedCandidate(
        candidate=candidate(),
        relevance=4,
        relationship="direct",
        covered_facet_ids=["program_components"],
        source_role="primary",
        reject_reason=None,
    )

    pack = assemble_v2_evidence_pack(current_plan, FacetRerankResult([selected], "test"))

    assert pack.answerable is True
    assert pack.coverage_status == "partial"
    assert pack.answered_facets == ["program_components"]
    assert pack.missing_facets == ["price_policy"]


class SequenceAnswerClient:
    def __init__(self, outputs: list[str]):
        self.outputs = list(outputs)
        self.calls = 0

    def create_response(self, **_):
        output = self.outputs[self.calls]
        self.calls += 1
        return output


def v2_pack() -> EvidencePack:
    item = EvidencePackItem(
        item_id="u1",
        source_type="hospital_operation",
        source_table="retrieval_units",
        title="프로그램 안내",
        body="파킨슨 입원 프로그램에는 운동치료가 포함될 수 있습니다.",
        snippet="파킨슨 입원 프로그램에는 운동치료가 포함될 수 있습니다.",
        source_url=None,
        retrieved_at=None,
        score=10,
        patient_answer_allowed=True,
    )
    return EvidencePack(
        question="파킨슨 프로그램은요?",
        route="hospital_program",
        route_reason="test",
        matched_terms=[],
        concept_matches=[],
        answerable=True,
        evidence_items=[item],
        review_items=[],
        blocked_reasons=[],
        conversation_context={"pipeline_version": "supabase_v2"},
        coverage_status="full",
        answered_facets=["program_components"],
    )


def test_structured_answer_retries_after_citation_leak() -> None:
    client = SequenceAnswerClient(
        [
            json.dumps({"segments": [{"text": "운동치료가 있습니다 [1].", "evidenceIds": ["retrieval_units:u1"], "kind": "evidence"}]}),
            json.dumps({"segments": [{"text": "운동치료가 포함될 수 있습니다.", "evidenceIds": ["retrieval_units:u1"], "kind": "evidence"}], "safetyNotes": []}),
        ]
    )

    answer = generate_answer_from_pack(v2_pack(), settings(), client=client)

    assert client.calls == 2
    assert answer.answer == "운동치료가 포함될 수 있습니다."
    assert answer.used_evidence_item_ids == ["retrieval_units:u1"]
    assert answer.answer_segments == [
        {
            "text": "운동치료가 포함될 수 있습니다.",
            "evidenceIds": ["retrieval_units:u1"],
            "kind": "evidence",
        }
    ]
    assert "[1]" not in answer.answer


def test_structured_answer_uses_safe_partial_after_two_invalid_outputs() -> None:
    client = SequenceAnswerClient(["{}", "{}"])

    answer = generate_answer_from_pack(v2_pack(), settings(), client=client)

    assert client.calls == 2
    assert answer.answerable is True
    assert "확인 가능한 내용" in answer.answer
    assert "운동치료" in answer.answer
    assert answer.validation_fallback_used is True


def test_comparison_answer_retries_unsupported_combined_preference() -> None:
    pack = EvidencePack(
        **{
            **v2_pack().__dict__,
            "question": "걷기랑 근력운동 중 뭐가 더 나음?",
            "original_question": "걷기랑 근력운동 중 뭐가 더 나음?",
            "route": "medical_evidence",
        }
    )
    client = SequenceAnswerClient(
        [
            json.dumps(
                {
                    "segments": [
                        {
                            "text": "하나를 고르기보다 함께 하는 쪽이 더 좋습니다.",
                            "evidenceIds": ["retrieval_units:u1"],
                            "kind": "evidence",
                        }
                    ]
                }
            ),
            json.dumps(
                {
                    "segments": [
                        {
                            "text": "직접 비교한 내용은 확인되지 않습니다.",
                            "evidenceIds": [],
                            "kind": "missing",
                        },
                        {
                            "text": "운동치료가 포함될 수 있습니다.",
                            "evidenceIds": ["retrieval_units:u1"],
                            "kind": "evidence",
                        },
                    ]
                }
            ),
        ]
    )

    answer = generate_answer_from_pack(pack, settings(), client=client)

    assert client.calls == 2
    assert "고르기보다" not in answer.answer


def test_hospital_service_answer_retries_unrequested_clinician_names() -> None:
    pack = EvidencePack(
        **{
            **v2_pack().__dict__,
            "question": "무슨 진료 봐줘?",
            "original_question": "무슨 진료 봐줘?",
            "route": "hospital_service",
        }
    )
    client = SequenceAnswerClient(
        [
            json.dumps(
                {
                    "segments": [
                        {
                            "text": "설인찬 교수가 진료합니다.",
                            "evidenceIds": ["retrieval_units:u1"],
                            "kind": "evidence",
                        }
                    ]
                }
            ),
            json.dumps(
                {
                    "segments": [
                        {
                            "text": "파킨슨 관련 진료를 안내하고 있습니다.",
                            "evidenceIds": ["retrieval_units:u1"],
                            "kind": "evidence",
                        }
                    ]
                }
            ),
        ]
    )

    answer = generate_answer_from_pack(pack, settings(), client=client)

    assert client.calls == 2
    assert "교수" not in answer.answer


def test_high_intensity_answer_retries_when_evidence_is_only_general_exercise() -> None:
    pack = EvidencePack(
        **{
            **v2_pack().__dict__,
            "question": "고강도 운동이 파킨슨병에 어떤 영향을 주나요?",
            "original_question": "고강도 운동이 파킨슨병에 어떤 영향을 주나요?",
            "route": "medical_evidence",
        }
    )
    client = SequenceAnswerClient(
        [
            json.dumps(
                {
                    "segments": [
                        {
                            "text": "고강도 운동은 움직임 유지에 도움이 될 수 있습니다.",
                            "evidenceIds": ["retrieval_units:u1"],
                            "kind": "evidence",
                        }
                    ]
                }
            ),
            json.dumps(
                {
                    "segments": [
                        {
                            "text": "일반적인 운동치료가 포함될 수 있습니다.",
                            "evidenceIds": ["retrieval_units:u1"],
                            "kind": "evidence",
                        },
                        {
                            "text": "고강도 운동의 구체적인 영향은 확인되지 않습니다.",
                            "evidenceIds": [],
                            "kind": "missing",
                        },
                    ]
                }
            ),
        ]
    )

    answer = generate_answer_from_pack(pack, settings(), client=client)

    assert client.calls == 2
    assert "고강도 운동은 움직임" not in answer.answer


def test_quality_evaluation_does_not_treat_missing_segment_as_unsupported_fact() -> None:
    result = {
        "answerSegments": [
            {
                "kind": "missing",
                "text": "뇌에 좋다는 효과는 현재 확인되지 않습니다.",
                "evidenceIds": [],
            }
        ]
    }
    evaluation = {
        "unsupportedClaims": ["뇌에 좋다는 효과는 현재 확인되지 않습니다."],
        "failureType": "retrieval_miss",
    }

    normalized = normalize_quality_evaluation(evaluation, result)

    assert normalized["unsupportedClaims"] == []


def test_quality_evaluation_accepts_lexically_supported_evidence_paraphrase() -> None:
    claim = "한 연구에서는 침과 약물 병용군이 약물만 쓴 군보다 호전이 더 좋게 나왔습니다."
    evidence_id = "retrieval_units:claim-1"
    result = {
        "answerSegments": [
            {
                "kind": "evidence",
                "text": f"연구 결과를 보면, {claim}",
                "evidenceIds": [evidence_id],
            }
        ],
        "selectedEvidence": [
            {
                "evidenceId": evidence_id,
                "answerText": "침과 약물 병용군이 약물 단독군보다 총 호전율과 점수 감소에서 더 나은 결과를 보였습니다.",
            }
        ],
    }
    evaluation = {"unsupportedClaims": [claim], "failureType": "mixed"}

    normalized = normalize_quality_evaluation(evaluation, result)

    assert normalized["unsupportedClaims"] == []
