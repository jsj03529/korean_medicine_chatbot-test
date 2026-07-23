from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from time import monotonic
from typing import Any, Mapping

from admission_chatbot.evidence_assembler import assemble_evidence_pack
from admission_chatbot.evidence_pack import EvidencePack
from admission_chatbot.evidence_reranker import EvidenceRerankerClient, rerank_evidence
from admission_chatbot.hybrid_retrieval import OpenAIQueryEmbeddingClient, QueryEmbeddingClient
from admission_chatbot.query_planner import QueryPlannerClient, build_query_plan
from admission_chatbot.question_router import SAFETY_ROUTES, RouteDecision
from admission_chatbot.retrieval_contract import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL


@dataclass(frozen=True)
class HybridPipelineResult:
    pack: EvidencePack
    metadata: dict[str, Any]


def apply_hybrid_retrieval(
    *,
    question: str,
    baseline_pack: EvidencePack,
    settings,
    repository,
    chat_message_id: str | None,
    conversation_context: Mapping[str, Any] | None = None,
    planner_client: QueryPlannerClient | None = None,
    embedding_client: QueryEmbeddingClient | None = None,
    reranker_client: EvidenceRerankerClient | None = None,
) -> HybridPipelineResult:
    active_enabled = bool(getattr(settings, "hybrid_retrieval_enabled", False))
    shadow_enabled = bool(getattr(settings, "hybrid_retrieval_shadow_enabled", False))
    if not active_enabled and not shadow_enabled:
        return HybridPipelineResult(pack=baseline_pack, metadata={})
    if baseline_pack.route in SAFETY_ROUTES:
        return HybridPipelineResult(
            pack=baseline_pack,
            metadata={
                "hybridRetrieval": {
                    "mode": "skipped_safety",
                    "plannerCalled": False,
                }
            },
        )

    mode = "active" if active_enabled else "shadow"
    required_status = "active" if active_enabled else "shadow"
    build_key = str(getattr(settings, "hybrid_retrieval_build_key", "") or "").strip()
    started = monotonic()
    build_id: str | None = None
    plan = None
    try:
        plan = build_query_plan(
            question,
            conversation_context or {},
            settings,
            decision=RouteDecision(
                route=baseline_pack.route,
                reason=baseline_pack.route_reason,
                matched_terms=baseline_pack.matched_terms,
                retrieval_routes=[baseline_pack.route],
            ),
            client=planner_client,
        )
        if plan.needs_clarification:
            return HybridPipelineResult(
                pack=baseline_pack,
                metadata={
                    "hybridRetrieval": {
                        "mode": mode,
                        "buildKey": build_key,
                        "plannerMode": plan.planner_mode,
                        "needsClarification": True,
                        "fallbackUsed": True,
                    }
                },
            )

        embedder = embedding_client or OpenAIQueryEmbeddingClient(
            api_key=getattr(settings, "openai_api_key", ""),
            model=getattr(settings, "embedding_model", EMBEDDING_MODEL),
            dimensions=getattr(settings, "embedding_dimensions", EMBEDDING_DIMENSIONS),
        )
        query_embedding = embedder.embed_query(question)
        retrieval = repository.hybrid.retrieve(
            plan,
            question,
            query_embedding,
            build_key=build_key,
            required_status=required_status,
        )
        build_id = retrieval.build_id
        rerank = rerank_evidence(
            question,
            plan,
            retrieval.candidates,
            settings,
            client=reranker_client,
        )
        hybrid_pack = assemble_evidence_pack(
            question,
            plan,
            rerank,
            limit=getattr(settings, "evidence_limit", 5),
        )
        hybrid_pack = replace(
            hybrid_pack,
            original_question=baseline_pack.original_question,
            conversation_context={
                **hybrid_pack.conversation_context,
                **baseline_pack.conversation_context,
            },
        )
        selected_ids = {item.item_id for item in hybrid_pack.evidence_items if item.item_id}
        selected = [
            item.summary()
            for item in rerank.ranked
            if item.accepted and item.candidate.unit_id in selected_ids
        ]
        comparison = compare_packs(baseline_pack, hybrid_pack)
        latency_ms = int((monotonic() - started) * 1000)
        shadow_run_id = None
        if shadow_enabled:
            store_question_text = bool(getattr(settings, "hybrid_shadow_store_question_text", False))
            shadow_run_id = repository.hybrid.save_shadow_run(
                build_id=retrieval.build_id,
                chat_message_id=chat_message_id,
                question=baseline_pack.original_question or question,
                standalone_question=question,
                store_question_text=store_question_text,
                query_plan=plan.as_dict(),
                candidate_summary=[candidate.summary() for candidate in retrieval.candidates],
                selected_evidence=selected,
                baseline_pack=shadow_pack_payload(baseline_pack, store_question_text=store_question_text),
                comparison=comparison,
                latency_ms=latency_ms,
            )
        metadata = {
            "hybridRetrieval": {
                "mode": mode,
                "buildId": retrieval.build_id,
                "buildKey": retrieval.build_key,
                "buildStatus": retrieval.build_status,
                "plannerMode": plan.planner_mode,
                "plannerFallbackUsed": plan.planner_mode == "fallback",
                "rerankMode": rerank.mode,
                "rerankFallbackUsed": rerank.mode.startswith("restricted"),
                "candidateCount": len(retrieval.candidates),
                "selectedCount": len(hybrid_pack.evidence_items),
                "shadowRunId": shadow_run_id,
                "latencyMs": latency_ms,
                "fallbackUsed": False,
            }
        }
        return HybridPipelineResult(
            pack=baseline_pack if shadow_enabled else hybrid_pack,
            metadata=metadata,
        )
    except Exception as exc:
        latency_ms = int((monotonic() - started) * 1000)
        if shadow_enabled:
            build_id = build_id or build_id_from_health(repository, build_key, required_status)
            if build_id:
                try:
                    store_question_text = bool(getattr(settings, "hybrid_shadow_store_question_text", False))
                    repository.hybrid.save_shadow_run(
                        build_id=build_id,
                        chat_message_id=chat_message_id,
                        question=baseline_pack.original_question or question,
                        standalone_question=question,
                        store_question_text=store_question_text,
                        query_plan=plan.as_dict() if plan else {},
                        candidate_summary=[],
                        selected_evidence=[],
                        baseline_pack=shadow_pack_payload(baseline_pack, store_question_text=store_question_text),
                        comparison={"fallbackToBaseline": True},
                        latency_ms=latency_ms,
                        status="error",
                        error_code="HYBRID_RETRIEVAL_ERROR",
                        error_message=str(exc),
                    )
                except Exception:
                    pass
        return HybridPipelineResult(
            pack=baseline_pack,
            metadata={
                "hybridRetrieval": {
                    "mode": mode,
                    "buildId": build_id,
                    "buildKey": build_key,
                    "fallbackUsed": True,
                    "errorCode": "HYBRID_RETRIEVAL_ERROR",
                    "errorMessage": str(exc),
                    "latencyMs": latency_ms,
                }
            },
        )


def compare_packs(baseline: EvidencePack, hybrid: EvidencePack) -> dict[str, Any]:
    baseline_ids = [item.item_id for item in baseline.evidence_items if item.item_id]
    hybrid_ids = [item.item_id for item in hybrid.evidence_items if item.item_id]
    return {
        "baselineRoute": baseline.route,
        "hybridRoute": hybrid.route,
        "baselineAnswerable": baseline.answerable,
        "hybridAnswerable": hybrid.answerable,
        "baselineEvidenceCount": len(baseline.evidence_items),
        "hybridEvidenceCount": len(hybrid.evidence_items),
        "baselineEvidenceIds": baseline_ids,
        "hybridEvidenceIds": hybrid_ids,
        "overlapEvidenceIds": sorted(set(baseline_ids).intersection(hybrid_ids)),
    }


def shadow_pack_payload(pack: EvidencePack, *, store_question_text: bool) -> dict[str, Any]:
    payload = asdict(pack)
    if store_question_text:
        return payload
    payload["question"] = None
    payload["original_question"] = None
    payload["conversation_context"] = {}
    return payload


def build_id_from_health(repository, build_key: str, required_status: str) -> str | None:
    try:
        health = repository.hybrid.build_health(build_key, expected_status=required_status)
    except Exception:
        return None
    return str(health.get("buildId")) if health.get("buildId") else None
