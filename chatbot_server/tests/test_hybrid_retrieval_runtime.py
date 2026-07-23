from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from admission_chatbot.evidence_assembler import assemble_evidence_pack
from admission_chatbot.evidence_pack import EvidencePack, EvidencePackItem
from admission_chatbot.evidence_reranker import RerankResult, RankedCandidate, rerank_evidence
from admission_chatbot.hybrid_retrieval import HybridCandidate, reciprocal_rank_fusion
from admission_chatbot.query_planner import QueryPlan, build_query_plan, fallback_query_plan
from admission_chatbot.question_router import RouteDecision
from app.config import Settings
from app.hybrid_repository import HybridRetrievalResult, SupabaseHybridRepository, build_filter_sql
from app.hybrid_service import apply_hybrid_retrieval


def test_query_plan_fallback_maps_price_to_operation_only() -> None:
    plan = fallback_query_plan("파킨슨 입원 프로그램 비용은 어떻게 확인하나요?")

    assert "hospital_operation" in plan.intents
    assert plan.operation_topics == ["price_policy", "program_components"]
    assert plan.preferred_unit_types == ["curated_answer", "operation_fact"]
    assert plan.condition_ids == ["parkinson_disease"]


def test_hospital_service_route_defaults_to_contact_operation_topic() -> None:
    plan = fallback_query_plan(
        "여기 파킨슨도 봐주나요?",
        decision=RouteDecision(
            route="hospital_service",
            reason="model fallback",
            matched_terms=[],
            retrieval_routes=["hospital_service"],
        ),
    )

    assert plan.operation_topics == ["contact"]
    assert "hospital_operation" in plan.intents


def test_hospital_program_route_defaults_to_program_components() -> None:
    plan = fallback_query_plan(
        "이 병원에서 파킨슨병에 어떤 진료와 치료를 제공하나요?",
        decision=RouteDecision(
            route="hospital_program_unknown",
            reason="program details",
            matched_terms=[],
            retrieval_routes=["hospital_program_unknown"],
        ),
    )

    assert plan.operation_topics == ["program_components"]
    assert "hospital_operation" in plan.intents


def test_query_plan_fallback_keeps_operation_and_effect_as_multiple_intents() -> None:
    plan = fallback_query_plan(
        "병원 앞 맨발 걷기 시설을 이용할 수 있는지와 파킨슨에 어떤 효과가 있는지 알려줘"
    )

    assert "hospital_operation" in plan.intents
    assert "clinical_effect" in plan.intents
    assert plan.operation_topics == ["facility_policy"]
    assert plan.preferred_unit_types == ["curated_answer", "operation_fact", "research_claim"]


def test_generic_exercise_does_not_become_a_mandatory_intervention_filter() -> None:
    plan = fallback_query_plan("파킨슨 환자에게 어떤 운동이 효과적인가요?")

    assert plan.intervention_ids == ["exercise_therapy"]
    assert plan.explicit_intervention is False


def test_parkinson_exercise_phrase_does_not_map_to_mars_pd() -> None:
    plan = fallback_query_plan("파킨슨 운동 효과를 알려줘")

    assert plan.intervention_ids == ["exercise_therapy"]
    assert plan.explicit_intervention is False


def test_named_intervention_remains_a_mandatory_filter() -> None:
    plan = fallback_query_plan("파킨슨병 침 치료 효과가 있나요?")

    assert plan.intervention_ids == ["acupuncture"]
    assert plan.explicit_intervention is True


def test_model_plan_cannot_remove_explicit_intervention() -> None:
    plan = build_query_plan(
        "파킨슨병 침 치료 효과가 있나요?",
        {},
        runtime_settings(),
        client=StaticPlannerClient(
            {
                "intents": ["clinical_effect"],
                "conditionIds": [],
                "interventionIds": [],
                "outcomeIds": [],
                "operationTopics": [],
                "requestedClaimTypes": ["clinical_effect"],
                "preferredUnitTypes": ["research_claim"],
                "explicitIntervention": False,
                "needsClarification": False,
            }
        ),
    )

    assert plan.planner_mode == "model"
    assert "parkinson_disease" in plan.condition_ids
    assert "acupuncture" in plan.intervention_ids
    assert plan.explicit_intervention is True


def test_operation_topic_always_enables_operation_units() -> None:
    payload = claim_plan_payload()
    payload["operationTopics"] = ["nutrition_education"]
    plan = build_query_plan(
        "파킨슨에 뭐 먹는 게 좋아?",
        {},
        runtime_settings(),
        decision=RouteDecision(
            route="patient_education",
            reason="patient education",
            matched_terms=[],
            retrieval_routes=["patient_education"],
        ),
        client=StaticPlannerClient(payload),
    )

    assert "hospital_operation" in plan.intents
    assert "operation_fact" in plan.preferred_unit_types


def test_general_operation_plan_searches_all_operation_topics() -> None:
    payload = operation_plan_payload()
    payload["operationTopics"] = ["general_operation"]
    plan = build_query_plan(
        "병원 운영 안내를 받고 싶어요",
        {},
        runtime_settings(),
        decision=RouteDecision(
            route="hospital_admin",
            reason="general operation",
            matched_terms=[],
            retrieval_routes=["hospital_admin"],
        ),
        client=StaticPlannerClient(payload),
    )

    filters, _params = build_filter_sql(plan)

    assert plan.operation_topics == []
    assert "ru.operation_topic = ANY" not in filters


def test_model_router_decision_flows_into_query_plan() -> None:
    payload = operation_plan_payload()
    payload["intents"] = ["curated_answer"]
    payload["operationTopics"] = []
    payload["preferredUnitTypes"] = ["curated_answer"]
    plan = build_query_plan(
        "여기 파킨슨도 봐주나요?",
        {},
        runtime_settings(),
        decision=RouteDecision(
            route="hospital_service",
            reason="model fallback",
            matched_terms=[],
            retrieval_routes=["hospital_service"],
        ),
        client=StaticPlannerClient(payload),
    )

    assert plan.rule_route == "hospital_service"
    assert "hospital_operation" in plan.intents
    assert "operation_fact" in plan.preferred_unit_types


def test_rrf_keeps_keyword_and_vector_ranks_per_source() -> None:
    operation = candidate_row("operation-1", "operation_fact", keyword_score=0.8)
    claim = candidate_row("claim-1", "research_claim", keyword_score=0.7)
    claim_vector = candidate_row("claim-1", "research_claim", vector_score=0.9)
    curated_vector = candidate_row("curated-1", "curated_answer", vector_score=0.85)

    fused = reciprocal_rank_fusion(
        [operation, claim],
        [claim_vector, curated_vector],
        limit_per_source=1,
    )
    by_id = {candidate.unit_id: candidate for candidate in fused}

    assert set(by_id) == {"operation-1", "claim-1", "curated-1"}
    assert by_id["claim-1"].keyword_rank == 1
    assert by_id["claim-1"].vector_rank == 1
    assert by_id["claim-1"].rrf_score > by_id["operation-1"].rrf_score


def test_reranker_defensively_rejects_wrong_intervention() -> None:
    plan = plan_for_claim(intervention_ids=["acupuncture"], explicit_intervention=True)
    wrong = candidate("wrong", "research_claim", concepts=[
        {"concept_id": "parkinson_disease", "role": "condition"},
        {"concept_id": "exercise_therapy", "role": "intervention"},
    ])
    result = rerank_evidence(
        "침 치료 효과가 있나요?",
        plan,
        [wrong],
        runtime_settings(),
        client=StaticRerankerClient([accepted_decision("wrong")]),
    )

    assert result.ranked[0].accepted is False
    assert result.ranked[0].reject_reason == "wrong_intervention"


def test_reranker_uses_operation_topic_when_model_marks_concept_false() -> None:
    plan = fallback_query_plan("입원 절차는 어떻게 되나요?")
    operation = candidate("operation", "operation_fact", operation_topic="admission_process")
    decision = accepted_decision("operation")
    decision["conceptMatch"] = False
    result = rerank_evidence(
        "입원 절차는 어떻게 되나요?",
        plan,
        [operation],
        runtime_settings(),
        client=StaticRerankerClient([decision]),
    )

    assert result.ranked[0].accepted is True


def test_reranker_accepts_negative_policy_that_corrects_question_premise() -> None:
    plan = fallback_query_plan("병원 앞 맨발걷기 시설은 몇 시에 이용돼?")
    operation = replace(
        candidate("operation", "operation_fact", operation_topic="facility_policy"),
        retrieval_text="입원 기간 중 외부 맨발걷기는 시행하지 않습니다.",
        answer_text="입원 기간 중 병원 외부 맨발걷기는 안전상 시행하지 않습니다.",
    )
    decision = accepted_decision("operation")
    decision.update(
        relevance=1,
        directlyAnswersQuestion=False,
        conceptMatch=False,
        rejectReason="wrong_operation_topic",
    )
    result = rerank_evidence(
        "병원 앞 맨발걷기 시설은 몇 시에 이용돼?",
        plan,
        [operation],
        runtime_settings(),
        client=StaticRerankerClient([decision]),
    )

    assert result.ranked[0].accepted is True


def test_reranker_failure_does_not_accept_vector_only_candidate() -> None:
    plan = replace(
        plan_for_claim(intervention_ids=[], explicit_intervention=False),
        condition_ids=[],
    )
    vector_only = replace(
        candidate("vector-only", "research_claim"),
        vector_rank=1,
        vector_score=0.9,
        keyword_rank=None,
    )
    result = rerank_evidence(
        "치료가 도움이 되나요?",
        plan,
        [vector_only],
        runtime_settings(),
        client=FailingRerankerClient(),
    )

    assert result.mode == "restricted_fallback"
    assert result.ranked[0].accepted is False
    assert result.ranked[0].reject_reason == "no_deterministic_match"


def test_reranker_prompt_separates_relevance_from_evidence_strength() -> None:
    from admission_chatbot.evidence_reranker import build_rerank_prompt

    prompt = build_rerank_prompt(
        "한약이 파킨슨병에 도움이 되나요?",
        plan_for_claim(intervention_ids=["herbal_medicine"], explicit_intervention=True),
        [candidate("claim", "research_claim")],
    )

    assert "Judge topical relevance separately from evidence strength" in prompt[0]["content"]
    assert "answerMode controls" in prompt[0]["content"]


def test_broad_trust_question_gets_narrow_research_coverage_fallback() -> None:
    plan = QueryPlan(
        intents=["curated_answer", "trust_and_expectation", "hospital_operation", "clinical_effect"],
        condition_ids=["parkinson_disease"],
        intervention_ids=[],
        outcome_ids=[],
        operation_topics=[],
        requested_claim_types=["clinical_effect", "summary"],
        preferred_unit_types=["curated_answer", "operation_fact", "research_claim"],
        explicit_intervention=False,
        needs_clarification=False,
        rule_route="trust_and_expectation",
        planner_mode="model",
    )
    broad_claim = candidate(
        "broad-claim",
        "research_claim",
        concepts=[
            {"concept_id": "parkinson_disease", "role": "condition"},
            {"concept_id": "acupuncture", "role": "intervention"},
            {"concept_id": "herbal_medicine", "role": "intervention"},
        ],
    )
    rejected = {
        "candidateId": "broad-claim",
        "relevance": 2,
        "directlyAnswersQuestion": False,
        "conceptMatch": True,
        "sourceRole": "supporting",
        "rejectReason": "indirect_only",
    }
    program = candidate("program", "operation_fact", operation_topic="program_components")
    rejected_program = {
        "candidateId": "program",
        "relevance": 2,
        "directlyAnswersQuestion": False,
        "conceptMatch": True,
        "sourceRole": "context",
        "rejectReason": "indirect_only",
    }

    result = rerank_evidence(
        "여러 치료가 정말 파킨슨에 도움이 되나요?",
        plan,
        [broad_claim, program],
        runtime_settings(),
        client=StaticRerankerClient([rejected, rejected_program]),
    )

    assert result.mode == "model_policy_coverage"
    assert {
        item.candidate.unit_type for item in result.ranked if item.accepted
    } == {"operation_fact", "research_claim"}


def test_named_barefoot_activity_rejects_generic_exercise_claim() -> None:
    plan = fallback_query_plan("맨발걷기 시설 이용과 파킨슨 효과를 알려줘")
    generic_exercise = candidate("exercise", "research_claim")
    result = rerank_evidence(
        "맨발걷기 시설 이용과 파킨슨 효과를 알려줘",
        plan,
        [generic_exercise],
        runtime_settings(),
        client=StaticRerankerClient([accepted_decision("exercise")]),
    )

    assert result.ranked[0].accepted is False
    assert result.ranked[0].reject_reason == "named_activity_mismatch"


def test_explicit_intervention_coverage_uses_claim_text_not_only_concept_tag() -> None:
    plan = plan_for_claim(intervention_ids=["herbal_medicine"], explicit_intervention=True)
    valid = replace(
        candidate(
            "herbal",
            "research_claim",
            concepts=[
                {"concept_id": "parkinson_disease", "role": "condition"},
                {"concept_id": "herbal_medicine", "role": "intervention"},
            ],
        ),
        title="Herbal medicine for Parkinson's disease",
        answer_text="한약 치료의 가능성을 다룬 연구입니다.",
    )
    mislabeled = replace(
        candidate(
            "mislabeled",
            "research_claim",
            concepts=[
                {"concept_id": "parkinson_disease", "role": "condition"},
                {"concept_id": "herbal_medicine", "role": "intervention"},
            ],
        ),
        title="Drug monitoring",
        answer_text="도파민 약물 모니터링을 다룬 연구입니다.",
    )
    rejected = [
        {
            "candidateId": item.unit_id,
            "relevance": 2,
            "directlyAnswersQuestion": False,
            "conceptMatch": True,
            "sourceRole": "supporting",
            "rejectReason": "indirect_only",
        }
        for item in (valid, mislabeled)
    ]

    result = rerank_evidence(
        "한약 치료가 파킨슨병에 도움이 되나요?",
        plan,
        [valid, mislabeled],
        runtime_settings(),
        client=StaticRerankerClient(rejected),
    )

    accepted = [item.candidate.unit_id for item in result.ranked if item.accepted]
    assert accepted == ["herbal"]


def test_assembler_uses_curated_answer_plus_two_supplements() -> None:
    plan = QueryPlan(
        intents=["curated_answer", "trust_and_expectation", "hospital_operation", "clinical_effect"],
        condition_ids=["parkinson_disease"],
        intervention_ids=[],
        outcome_ids=[],
        operation_topics=[],
        requested_claim_types=["clinical_effect"],
        preferred_unit_types=["curated_answer", "operation_fact", "research_claim"],
        explicit_intervention=False,
        needs_clarification=False,
        rule_route="trust_and_expectation",
        planner_mode="model",
    )
    ranked = [
        ranked_candidate(candidate("curated", "curated_answer"), relevance=4, role="primary"),
        ranked_candidate(candidate("operation", "operation_fact"), relevance=4),
        ranked_candidate(candidate("claim-1", "research_claim", document_id="paper-1"), relevance=4),
        ranked_candidate(candidate("claim-2", "research_claim", document_id="paper-1"), relevance=3),
        ranked_candidate(candidate("claim-3", "research_claim", document_id="paper-2"), relevance=3),
    ]

    pack = assemble_evidence_pack("치료를 믿을 수 있나요?", plan, RerankResult(ranked=ranked, mode="model"))

    assert len(pack.evidence_items) == 3
    assert pack.evidence_items[0].item_id == "curated"
    assert {item.metadata["evidence_role"] for item in pack.evidence_items[1:]} == {"operation", "claim"}
    assert all(item.metadata["build_key"] == "build-v1" for item in pack.evidence_items)


def test_assembler_keeps_operation_and_claim_separate_for_mixed_question() -> None:
    plan = fallback_query_plan(
        "병원 앞 맨발 걷기 시설을 이용할 수 있는지와 파킨슨에 어떤 효과가 있는지 알려줘"
    )
    ranked = [
        ranked_candidate(
            candidate("operation", "operation_fact", operation_topic="facility_policy"),
            relevance=4,
            role="primary",
        ),
        ranked_candidate(candidate("claim", "research_claim"), relevance=3),
    ]

    pack = assemble_evidence_pack("혼합 질문", plan, RerankResult(ranked=ranked, mode="model"))

    assert [item.metadata["evidence_role"] for item in pack.evidence_items] == ["operation", "claim"]
    assert pack.evidence_items[0].metadata["operation_topic"] == "facility_policy"


def test_assembler_deduplicates_identical_operation_facts() -> None:
    plan = fallback_query_plan("입원 준비물은 무엇인가요?")
    duplicate_a = candidate("operation-a", "operation_fact", operation_topic="admission_preparation")
    duplicate_b = replace(
        candidate("operation-b", "operation_fact", operation_topic="admission_preparation"),
        answer_text=duplicate_a.answer_text,
    )
    distinct = replace(
        candidate("operation-c", "operation_fact", operation_topic="admission_preparation"),
        answer_text="신분증을 준비합니다.",
    )
    ranked = [
        ranked_candidate(duplicate_a, relevance=4),
        ranked_candidate(duplicate_b, relevance=4),
        ranked_candidate(distinct, relevance=4),
    ]

    pack = assemble_evidence_pack("입원 준비물", plan, RerankResult(ranked=ranked, mode="model"))

    assert [item.item_id for item in pack.evidence_items] == ["operation-a", "operation-c"]


def test_explicit_filters_are_present_in_repository_sql_contract() -> None:
    plan = plan_for_claim(intervention_ids=["acupuncture"], explicit_intervention=True)
    plan = replace(plan, operation_topics=["program_components"])
    sql, params = build_filter_sql(plan)

    assert "condition_concept" in sql
    assert "intervention_concept" in sql
    assert "ru.unit_type <> 'research_claim'" in sql
    assert "ru.operation_topic" in sql
    assert "ru.claim_type" in sql
    assert ["acupuncture"] in params


def test_explicit_intervention_does_not_reject_matching_operation_topic() -> None:
    plan = replace(
        plan_for_claim(intervention_ids=["acupuncture"], explicit_intervention=True),
        preferred_unit_types=["operation_fact", "research_claim"],
        operation_topics=["price_policy"],
    )
    operation = candidate("operation", "operation_fact", operation_topic="price_policy")
    result = rerank_evidence(
        "침 치료 가격과 효과를 알려줘",
        plan,
        [operation],
        runtime_settings(),
        client=StaticRerankerClient([accepted_decision("operation")]),
    )

    assert result.ranked[0].accepted is True


def test_wrong_build_key_fails_health() -> None:
    repository = SupabaseHybridRepository(lambda: FakeConnection(None))

    health = repository.build_health("missing-build", expected_status="shadow")

    assert health["ok"] is False
    assert health["found"] is False
    assert health["error"] == "retrieval build not found"


def test_build_health_rejects_wrong_status() -> None:
    repository = SupabaseHybridRepository(
        lambda: FakeConnection(
            {
                "build_id": "00000000-0000-0000-0000-000000000010",
                "build_key": "build-v1",
                "status": "shadow",
                "embedding_model": "text-embedding-3-small",
                "embedding_dimensions": 1536,
                "units_total": 10,
                "units_active": 9,
                "missing_embeddings": 0,
            }
        )
    )

    health = repository.build_health("build-v1", expected_status="active")

    assert health["ok"] is False
    assert health["found"] is True
    assert health["status"] == "shadow"


def test_safety_pack_skips_planner_and_hybrid_repository() -> None:
    baseline = baseline_pack(route="personal_medical_advice", answerable=False)
    repo = SimpleNamespace(hybrid=FailIfCalledHybridRepository())

    result = apply_hybrid_retrieval(
        question="약을 끊어도 되나요?",
        baseline_pack=baseline,
        settings=runtime_settings(hybrid_retrieval_shadow_enabled=True),
        repository=repo,
        chat_message_id="message-1",
        planner_client=FailIfCalledPlannerClient(),
    )

    assert result.pack is baseline
    assert result.metadata["hybridRetrieval"]["mode"] == "skipped_safety"
    assert result.metadata["hybridRetrieval"]["plannerCalled"] is False


def test_shadow_pipeline_logs_result_and_keeps_baseline_pack() -> None:
    baseline = baseline_pack(route="hospital_admin", answerable=True)
    hybrid_repository = FakeHybridRepository([candidate("operation", "operation_fact")])
    repo = SimpleNamespace(hybrid=hybrid_repository)
    settings = runtime_settings(hybrid_retrieval_shadow_enabled=True)

    result = apply_hybrid_retrieval(
        question="입원 프로그램 비용은요?",
        baseline_pack=baseline,
        settings=settings,
        repository=repo,
        chat_message_id="00000000-0000-0000-0000-000000000001",
        planner_client=StaticPlannerClient(operation_plan_payload()),
        embedding_client=StaticEmbeddingClient(),
        reranker_client=StaticRerankerClient([accepted_decision("operation")]),
    )

    assert result.pack is baseline
    assert result.metadata["hybridRetrieval"]["mode"] == "shadow"
    assert result.metadata["hybridRetrieval"]["selectedCount"] == 1
    assert len(hybrid_repository.shadow_runs) == 1
    assert hybrid_repository.shadow_runs[0]["question"] == "입원 프로그램 비용은요?"
    assert hybrid_repository.shadow_runs[0]["store_question_text"] is False
    assert hybrid_repository.shadow_runs[0]["baseline_pack"]["question"] is None
    assert hybrid_repository.shadow_runs[0]["baseline_pack"]["conversation_context"] == {}


def test_active_pipeline_error_falls_back_to_baseline() -> None:
    baseline = baseline_pack(route="medical_evidence", answerable=True)
    repo = SimpleNamespace(hybrid=FailingHybridRepository())

    result = apply_hybrid_retrieval(
        question="운동이 도움이 되나요?",
        baseline_pack=baseline,
        settings=runtime_settings(hybrid_retrieval_enabled=True),
        repository=repo,
        chat_message_id="message-1",
        planner_client=StaticPlannerClient(claim_plan_payload()),
        embedding_client=StaticEmbeddingClient(),
    )

    assert result.pack is baseline
    assert result.metadata["hybridRetrieval"]["fallbackUsed"] is True
    assert result.metadata["hybridRetrieval"]["errorCode"] == "HYBRID_RETRIEVAL_ERROR"


def test_active_pipeline_returns_only_hybrid_pack() -> None:
    baseline = baseline_pack(route="hospital_admin", answerable=True)
    hybrid_repository = FakeHybridRepository([candidate("operation", "operation_fact")])
    repo = SimpleNamespace(hybrid=hybrid_repository)

    result = apply_hybrid_retrieval(
        question="입원 프로그램 비용은요?",
        baseline_pack=baseline,
        settings=runtime_settings(hybrid_retrieval_enabled=True),
        repository=repo,
        chat_message_id="message-1",
        planner_client=StaticPlannerClient(operation_plan_payload()),
        embedding_client=StaticEmbeddingClient(),
        reranker_client=StaticRerankerClient([accepted_decision("operation")]),
    )

    assert [item.item_id for item in result.pack.evidence_items] == ["operation"]
    assert all(item.item_id != "baseline-1" for item in result.pack.evidence_items)
    assert result.metadata["hybridRetrieval"]["mode"] == "active"
    assert hybrid_repository.shadow_runs == []


def test_hybrid_settings_require_one_mode_and_build_key() -> None:
    with pytest.raises(ValueError, match="HYBRID_RETRIEVAL_BUILD_KEY"):
        Settings(hybrid_retrieval_enabled=True, hybrid_retrieval_build_key="")
    with pytest.raises(ValueError, match="cannot both be true"):
        Settings(
            hybrid_retrieval_enabled=True,
            hybrid_retrieval_shadow_enabled=True,
            hybrid_retrieval_build_key="build-v1",
        )


class StaticPlannerClient:
    def __init__(self, payload):
        self.payload = payload

    def create_plan(self, **_):
        return self.payload


class FailIfCalledPlannerClient:
    def create_plan(self, **_):
        raise AssertionError("planner must not run for safety questions")


class StaticRerankerClient:
    def __init__(self, decisions):
        self.decisions = decisions

    def rerank(self, **_):
        return self.decisions


class FailingRerankerClient:
    def rerank(self, **_):
        raise RuntimeError("reranker unavailable")


class StaticEmbeddingClient:
    model = "text-embedding-3-small"
    dimensions = 1536

    def embed_query(self, _):
        return [0.01] * 1536


class FakeHybridRepository:
    def __init__(self, candidates):
        self.candidates = candidates
        self.shadow_runs = []

    def retrieve(self, *_args, **_kwargs):
        return HybridRetrievalResult(
            build_id="00000000-0000-0000-0000-000000000010",
            build_key="build-v1",
            build_status=str(_kwargs.get("required_status") or "shadow"),
            candidates=self.candidates,
        )

    def save_shadow_run(self, **kwargs):
        self.shadow_runs.append(kwargs)
        return "00000000-0000-0000-0000-000000000020"

    def build_health(self, *_args, **_kwargs):
        return {"ok": True, "buildId": "00000000-0000-0000-0000-000000000010"}


class FailingHybridRepository:
    def retrieve(self, *_args, **_kwargs):
        raise RuntimeError("Supabase unavailable")


class FailIfCalledHybridRepository:
    def retrieve(self, *_args, **_kwargs):
        raise AssertionError("hybrid repository must not run for safety questions")


class FakeCursor:
    def __init__(self, row):
        self.row = row

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def execute(self, *_args, **_kwargs):
        return None

    def fetchone(self):
        return self.row


class FakeConnection:
    def __init__(self, row):
        self.row = row

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def cursor(self):
        return FakeCursor(self.row)


def runtime_settings(**overrides):
    values = {
        "openai_api_key": "test-key",
        "openai_model": "test-model",
        "openai_router_model": "test-router",
        "embedding_model": "text-embedding-3-small",
        "embedding_dimensions": 1536,
        "hybrid_retrieval_enabled": False,
        "hybrid_retrieval_shadow_enabled": False,
        "hybrid_retrieval_build_key": "build-v1",
        "hybrid_rerank_enabled": True,
        "hybrid_shadow_store_question_text": False,
        "evidence_limit": 5,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def baseline_pack(*, route: str, answerable: bool) -> EvidencePack:
    items = [
        EvidencePackItem(
            item_id="baseline-1",
            source_type="hospital_faq",
            source_table="hospital_faqs",
            title="기존 근거",
            body="기존 답변 근거",
            snippet="기존 답변 근거",
            source_url=None,
            retrieved_at=None,
            score=1,
            patient_answer_allowed=True,
        )
    ] if answerable else []
    return EvidencePack(
        question="질문",
        route=route,
        route_reason="rule",
        matched_terms=[],
        concept_matches=[],
        answerable=answerable,
        evidence_items=items,
        review_items=[],
        blocked_reasons=[] if answerable else ["blocked"],
    )


def plan_for_claim(*, intervention_ids, explicit_intervention) -> QueryPlan:
    return QueryPlan(
        intents=["curated_answer", "clinical_effect"],
        condition_ids=["parkinson_disease"],
        intervention_ids=intervention_ids,
        outcome_ids=[],
        operation_topics=[],
        requested_claim_types=["clinical_effect"],
        preferred_unit_types=["curated_answer", "research_claim"],
        explicit_intervention=explicit_intervention,
        needs_clarification=False,
        rule_route="medical_evidence",
        planner_mode="model",
    )


def candidate(
    unit_id: str,
    unit_type: str,
    *,
    document_id: str | None = None,
    concepts=None,
    operation_topic: str | None = None,
) -> HybridCandidate:
    default_concepts = [{"concept_id": "parkinson_disease", "role": "condition"}]
    return HybridCandidate(
        unit_id=unit_id,
        build_id="00000000-0000-0000-0000-000000000010",
        build_key="build-v1",
        document_id=document_id or f"document-{unit_id}",
        unit_type=unit_type,
        claim_type="clinical_effect" if unit_type == "research_claim" else None,
        operation_topic=(operation_topic or "price_policy") if unit_type == "operation_fact" else None,
        question_pattern="대표 질문" if unit_type == "curated_answer" else None,
        retrieval_text="질문에 직접 답하는 검색 문장",
        answer_text="환자에게 제공할 검증된 답변 원문",
        answer_mode="direct" if unit_type == "research_claim" else "not_applicable",
        title=f"title-{unit_id}",
        source_kind={
            "curated_answer": "curated_answer",
            "operation_fact": "hospital_operation",
            "research_claim": "sqlite_paper",
        }[unit_type],
        source_url=None,
        document_metadata={},
        unit_metadata={},
        concepts=concepts if concepts is not None else default_concepts,
        keyword_rank=1,
        keyword_score=0.8,
        vector_rank=1,
        vector_score=0.9,
        rrf_score=0.03,
    )


def candidate_row(unit_id: str, unit_type: str, **scores):
    value = candidate(unit_id, unit_type)
    return {
        "unit_id": value.unit_id,
        "build_id": value.build_id,
        "build_key": value.build_key,
        "document_id": value.document_id,
        "unit_type": value.unit_type,
        "claim_type": value.claim_type,
        "operation_topic": value.operation_topic,
        "question_pattern": value.question_pattern,
        "retrieval_text": value.retrieval_text,
        "answer_text": value.answer_text,
        "answer_mode": value.answer_mode,
        "title": value.title,
        "source_kind": value.source_kind,
        "source_url": value.source_url,
        "document_metadata": value.document_metadata,
        "unit_metadata": value.unit_metadata,
        "concepts": value.concepts,
        **scores,
    }


def ranked_candidate(value: HybridCandidate, *, relevance: int, role: str = "supporting"):
    return RankedCandidate(
        candidate=value,
        relevance=relevance,
        directly_answers_question=True,
        concept_match=True,
        source_role=role,
        reject_reason=None,
    )


def accepted_decision(candidate_id: str):
    return {
        "candidateId": candidate_id,
        "relevance": 4,
        "directlyAnswersQuestion": True,
        "conceptMatch": True,
        "sourceRole": "primary",
        "rejectReason": None,
    }


def operation_plan_payload():
    return {
        "intents": ["curated_answer", "hospital_operation"],
        "conditionIds": ["parkinson_disease"],
        "interventionIds": [],
        "outcomeIds": [],
        "operationTopics": ["price_policy"],
        "requestedClaimTypes": [],
        "preferredUnitTypes": ["curated_answer", "operation_fact"],
        "explicitIntervention": False,
        "needsClarification": False,
    }


def claim_plan_payload():
    return {
        "intents": ["curated_answer", "clinical_effect"],
        "conditionIds": ["parkinson_disease"],
        "interventionIds": ["exercise_therapy"],
        "outcomeIds": [],
        "operationTopics": [],
        "requestedClaimTypes": ["clinical_effect"],
        "preferredUnitTypes": ["curated_answer", "research_claim"],
        "explicitIntervention": True,
        "needsClarification": False,
    }
