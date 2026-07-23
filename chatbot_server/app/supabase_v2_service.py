from __future__ import annotations

from dataclasses import dataclass
from time import monotonic
from typing import Any, Mapping, Sequence

from admission_chatbot.conversation_plan import ConversationPlan, build_conversation_plan
from admission_chatbot.evidence_pack import EvidencePack
from admission_chatbot.hybrid_retrieval import OpenAIQueryEmbeddingClient
from admission_chatbot.llm_answer import GeneratedAnswer, generate_answer_from_pack
from admission_chatbot.retrieval_contract import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from admission_chatbot.v2_assembler import assemble_v2_evidence_pack, safety_pack
from admission_chatbot.v2_reranker import rerank_for_facets
from app.hybrid_repository import v2_source_queries


@dataclass(frozen=True)
class SupabaseV2Result:
    plan: ConversationPlan
    pack: EvidencePack
    answer: GeneratedAnswer
    metadata: dict[str, Any]


def run_supabase_v2_pipeline(
    *,
    question: str,
    history: Sequence[Mapping[str, Any]],
    settings,
    repository,
) -> SupabaseV2Result:
    started = monotonic()
    planner_started = monotonic()
    plan = build_conversation_plan(question, history, settings)
    phase_timings = {"plannerMs": int((monotonic() - planner_started) * 1000)}
    if plan.needs_clarification:
        pack = EvidencePack(
            question=plan.standalone_question,
            original_question=question,
            route="needs_clarification",
            route_reason="conversation plan requires clarification",
            matched_terms=[],
            concept_matches=[],
            answerable=False,
            evidence_items=[],
            review_items=[],
            blocked_reasons=[],
            conversation_context={"pipeline_version": "supabase_v2", "conversation_plan": plan.as_dict()},
            coverage_status="none",
            missing_facets=[],
        )
        from app.answer_service import clarification_answer

        answer = clarification_answer(settings)
        return SupabaseV2Result(
            plan,
            pack,
            answer,
            pipeline_metadata(plan, pack, 0, int((monotonic() - started) * 1000), phase_timings),
        )
    if plan.safety.hard_stop:
        pack = safety_pack(plan)
        answer = generate_answer_from_pack(pack, settings, dry_run=settings.answer_dry_run)
        return SupabaseV2Result(
            plan,
            pack,
            answer,
            pipeline_metadata(plan, pack, 0, int((monotonic() - started) * 1000), phase_timings),
        )

    embedding_started = monotonic()
    embedder = OpenAIQueryEmbeddingClient(
        api_key=settings.openai_api_key,
        model=getattr(settings, "embedding_model", EMBEDDING_MODEL),
        dimensions=getattr(settings, "embedding_dimensions", EMBEDDING_DIMENSIONS),
    )
    source_queries = v2_source_queries(plan)
    source_names = list(source_queries)
    vectors = embedder.embed_queries([source_queries[name] for name in source_names])
    embeddings = dict(zip(source_names, vectors, strict=True))
    phase_timings["embeddingMs"] = int((monotonic() - embedding_started) * 1000)
    retrieval_started = monotonic()
    retrieval = repository.hybrid.retrieve_v2(
        plan,
        embeddings,
        build_key=settings.retrieval_build_key,
        required_status=settings.retrieval_build_status,
    )
    phase_timings["retrievalMs"] = int((monotonic() - retrieval_started) * 1000)
    rerank_started = monotonic()
    rerank = rerank_for_facets(plan, retrieval.candidates, settings)
    phase_timings["rerankerMs"] = int((monotonic() - rerank_started) * 1000)
    pack = assemble_v2_evidence_pack(plan, rerank, limit=settings.evidence_limit)
    answer_started = monotonic()
    answer = generate_answer_from_pack(pack, settings, dry_run=settings.answer_dry_run)
    phase_timings["answerMs"] = int((monotonic() - answer_started) * 1000)
    metadata = pipeline_metadata(
        plan,
        pack,
        len(retrieval.candidates),
        int((monotonic() - started) * 1000),
        phase_timings,
    )
    metadata["supabaseV2"].update(
        {
            "buildId": retrieval.build_id,
            "buildKey": retrieval.build_key,
            "buildStatus": retrieval.build_status,
            "rerankMode": rerank.mode,
            "rerankError": rerank.error,
        }
    )
    return SupabaseV2Result(plan, pack, answer, metadata)


def pipeline_metadata(
    plan: ConversationPlan,
    pack: EvidencePack,
    candidate_count: int,
    latency_ms: int,
    phase_timings: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "supabaseV2": {
            "pipelineVersion": "supabase_v2",
            "conversationPlan": plan.as_dict(),
            "coverageStatus": pack.coverage_status,
            "answeredFacets": pack.answered_facets,
            "missingFacets": pack.missing_facets,
            "candidateCount": candidate_count,
            "selectedCount": len(pack.evidence_items),
            "latencyMs": latency_ms,
            "phaseTimings": dict(phase_timings or {}),
        }
    }
