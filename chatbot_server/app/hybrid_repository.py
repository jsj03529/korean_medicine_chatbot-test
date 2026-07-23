from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Mapping, Sequence

from admission_chatbot.hybrid_retrieval import HybridCandidate, reciprocal_rank_fusion, vector_literal
from admission_chatbot.query_planner import QueryPlan
from admission_chatbot.retrieval_contract import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL


class HybridBuildError(RuntimeError):
    pass


@dataclass(frozen=True)
class HybridRetrievalResult:
    build_id: str
    build_key: str
    build_status: str
    candidates: list[HybridCandidate]


class SupabaseHybridRepository:
    def __init__(self, connection_factory: Callable):
        self._connection = connection_factory

    def build_health(self, build_key: str, *, expected_status: str) -> dict[str, Any]:
        if not build_key.strip():
            return {
                "ok": False,
                "found": False,
                "buildKey": build_key,
                "expectedStatus": expected_status,
                "error": "HYBRID_RETRIEVAL_BUILD_KEY is not configured",
            }
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT rb.id::text AS build_id, rb.build_key, rb.status,
                               rb.embedding_model, rb.embedding_dimensions,
                               count(ru.id)::int AS units_total,
                               count(ru.id) FILTER (
                                   WHERE ru.active AND ru.patient_answer_allowed
                               )::int AS units_active,
                               count(ru.id) FILTER (
                                   WHERE ru.active AND ru.patient_answer_allowed AND ru.embedding IS NULL
                               )::int AS missing_embeddings
                        FROM retrieval_builds rb
                        LEFT JOIN retrieval_units ru ON ru.build_id = rb.id
                        WHERE rb.build_key = %s
                        GROUP BY rb.id
                        """,
                        (build_key,),
                    )
                    row = cur.fetchone()
        except Exception as exc:
            return {
                "ok": False,
                "found": False,
                "buildKey": build_key,
                "expectedStatus": expected_status,
                "error": str(exc),
            }
        if row is None:
            return {
                "ok": False,
                "found": False,
                "buildKey": build_key,
                "expectedStatus": expected_status,
                "error": "retrieval build not found",
            }
        payload = dict(row)
        ok = bool(
            payload["status"] == expected_status
            and payload["embedding_model"] == EMBEDDING_MODEL
            and payload["embedding_dimensions"] == EMBEDDING_DIMENSIONS
            and payload["units_active"] > 0
            and payload["missing_embeddings"] == 0
        )
        return {
            "ok": ok,
            "found": True,
            "buildId": payload["build_id"],
            "buildKey": payload["build_key"],
            "status": payload["status"],
            "expectedStatus": expected_status,
            "embeddingModel": payload["embedding_model"],
            "embeddingDimensions": payload["embedding_dimensions"],
            "unitsTotal": payload["units_total"],
            "unitsActive": payload["units_active"],
            "missingEmbeddings": payload["missing_embeddings"],
            "error": None if ok else "retrieval build contract mismatch",
        }

    def retrieve(
        self,
        plan: QueryPlan,
        question: str,
        query_embedding: Sequence[float],
        *,
        build_key: str,
        required_status: str,
        keyword_limit: int = 20,
        vector_limit: int = 20,
        limit_per_source: int = 10,
    ) -> HybridRetrievalResult:
        if not plan.preferred_unit_types:
            raise ValueError("QueryPlan has no preferred unit types")
        build = self._require_build(build_key, required_status=required_status)
        filters, filter_params = build_filter_sql(plan)
        select_columns = candidate_select_columns()
        concept_ids = list(dict.fromkeys([*plan.condition_ids, *plan.intervention_ids, *plan.outcome_ids]))

        keyword_sql = f"""
            WITH eligible AS (
                SELECT {select_columns},
                       ts_rank_cd(ru.fts, plainto_tsquery('simple', %s)) AS fts_score,
                       greatest(
                           extensions.similarity(coalesce(ru.question_pattern, '') || ' ' || ru.retrieval_text, %s),
                           extensions.word_similarity(%s, coalesce(ru.question_pattern, '') || ' ' || ru.retrieval_text)
                       ) AS trigram_score,
                       (
                           SELECT count(*)::float
                           FROM retrieval_unit_concepts boost_concept
                           WHERE boost_concept.unit_id = ru.id
                             AND boost_concept.concept_id = ANY(%s::text[])
                       ) AS concept_score
                FROM retrieval_units ru
                JOIN retrieval_builds rb ON rb.id = ru.build_id
                JOIN source_documents sd ON sd.id = ru.document_id
                WHERE rb.id = %s::uuid
                  AND ru.active AND ru.patient_answer_allowed AND sd.active
                  AND (ru.effective_from IS NULL OR ru.effective_from <= now())
                  AND (ru.effective_to IS NULL OR ru.effective_to > now())
                  {filters}
            )
            SELECT *, greatest(fts_score, trigram_score) + (concept_score * 0.05) AS keyword_score
            FROM eligible
            WHERE fts_score > 0 OR trigram_score >= 0.05 OR concept_score > 0
            ORDER BY keyword_score DESC, unit_id
            LIMIT %s
        """
        vector_sql = f"""
            SELECT {select_columns},
                   1 - (ru.embedding OPERATOR(extensions.<=>) %s::extensions.vector) AS vector_score
            FROM retrieval_units ru
            JOIN retrieval_builds rb ON rb.id = ru.build_id
            JOIN source_documents sd ON sd.id = ru.document_id
            WHERE rb.id = %s::uuid
              AND ru.active AND ru.patient_answer_allowed AND sd.active
              AND ru.embedding IS NOT NULL
              AND (ru.effective_from IS NULL OR ru.effective_from <= now())
              AND (ru.effective_to IS NULL OR ru.effective_to > now())
              {filters}
            ORDER BY ru.embedding OPERATOR(extensions.<=>) %s::extensions.vector, ru.id
            LIMIT %s
        """
        embedding_literal = vector_literal(query_embedding)
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    keyword_sql,
                    (
                        question,
                        question,
                        question,
                        concept_ids,
                        build["id"],
                        *filter_params,
                        keyword_limit,
                    ),
                )
                keyword_rows = list(cur.fetchall())
                cur.execute(
                    vector_sql,
                    (
                        embedding_literal,
                        build["id"],
                        *filter_params,
                        embedding_literal,
                        vector_limit,
                    ),
                )
                vector_rows = list(cur.fetchall())
        candidates = reciprocal_rank_fusion(
            keyword_rows,
            vector_rows,
            limit_per_source=limit_per_source,
        )
        return HybridRetrievalResult(
            build_id=str(build["id"]),
            build_key=str(build["build_key"]),
            build_status=str(build["status"]),
            candidates=candidates,
        )

    def save_shadow_run(
        self,
        *,
        build_id: str,
        chat_message_id: str | None,
        question: str,
        standalone_question: str,
        store_question_text: bool,
        query_plan: Mapping[str, Any],
        candidate_summary: Sequence[Mapping[str, Any]],
        selected_evidence: Sequence[Mapping[str, Any]],
        baseline_pack: Mapping[str, Any],
        comparison: Mapping[str, Any],
        latency_ms: int,
        status: str = "completed",
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> str:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO retrieval_shadow_runs (
                        build_id, chat_message_id, question_hash, question_text,
                        standalone_question, query_plan, candidate_summary,
                        selected_evidence, baseline_pack, comparison, status,
                        latency_ms, error_code, error_message
                    ) VALUES (
                        %s::uuid, %s::uuid, %s, %s, %s,
                        %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb,
                        %s, %s, %s, %s
                    )
                    RETURNING id::text
                    """,
                    (
                        build_id,
                        chat_message_id,
                        question_hash(question),
                        question if store_question_text else None,
                        standalone_question if store_question_text else None,
                        json.dumps(dict(query_plan), ensure_ascii=False),
                        json.dumps(list(candidate_summary), ensure_ascii=False),
                        json.dumps(list(selected_evidence), ensure_ascii=False),
                        json.dumps(dict(baseline_pack), ensure_ascii=False),
                        json.dumps(dict(comparison), ensure_ascii=False),
                        status,
                        latency_ms,
                        error_code,
                        error_message,
                    ),
                )
                row = cur.fetchone()
            conn.commit()
        return str(row["id"])

    def _require_build(self, build_key: str, *, required_status: str) -> dict[str, Any]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id::text, build_key, status, embedding_model, embedding_dimensions
                    FROM retrieval_builds
                    WHERE build_key = %s
                    """,
                    (build_key,),
                )
                row = cur.fetchone()
        if row is None:
            raise HybridBuildError(f"retrieval build not found: {build_key}")
        if row["status"] != required_status:
            raise HybridBuildError(
                f"retrieval build {build_key} must be {required_status}; current status={row['status']}"
            )
        if row["embedding_model"] != EMBEDDING_MODEL or row["embedding_dimensions"] != EMBEDDING_DIMENSIONS:
            raise HybridBuildError(f"retrieval build {build_key} has an incompatible embedding contract")
        return dict(row)


def build_filter_sql(plan: QueryPlan) -> tuple[str, list[Any]]:
    clauses = ["AND ru.unit_type = ANY(%s::text[])"]
    params: list[Any] = [plan.preferred_unit_types]
    if plan.condition_ids:
        clauses.append(
            """
            AND EXISTS (
                SELECT 1 FROM retrieval_unit_concepts condition_concept
                WHERE condition_concept.unit_id = ru.id
                  AND condition_concept.role = 'condition'
                  AND condition_concept.concept_id = ANY(%s::text[])
            )
            """
        )
        params.append(plan.condition_ids)
    if plan.explicit_intervention and plan.intervention_ids:
        clauses.append(
            """
            AND (
                ru.unit_type <> 'research_claim'
                OR EXISTS (
                    SELECT 1 FROM retrieval_unit_concepts intervention_concept
                    WHERE intervention_concept.unit_id = ru.id
                      AND intervention_concept.role = 'intervention'
                      AND intervention_concept.concept_id = ANY(%s::text[])
                )
            )
            """
        )
        params.append(plan.intervention_ids)
    if plan.operation_topics:
        clauses.append(
            "AND (ru.unit_type <> 'operation_fact' OR ru.operation_topic = ANY(%s::text[]))"
        )
        params.append(plan.operation_topics)
    if plan.requested_claim_types:
        clauses.append(
            "AND (ru.unit_type <> 'research_claim' OR ru.claim_type = ANY(%s::text[]))"
        )
        params.append(plan.requested_claim_types)
    return "\n".join(clauses), params


def candidate_select_columns() -> str:
    return """
        ru.id::text AS unit_id,
        ru.build_id::text AS build_id,
        rb.build_key,
        ru.document_id::text AS document_id,
        ru.unit_type,
        ru.claim_type,
        ru.operation_topic,
        ru.question_pattern,
        ru.retrieval_text,
        ru.answer_text,
        ru.answer_mode,
        ru.metadata AS unit_metadata,
        sd.title,
        sd.source_kind,
        sd.source_url,
        sd.metadata AS document_metadata,
        coalesce((
            SELECT jsonb_agg(
                jsonb_build_object('concept_id', unit_concept.concept_id, 'role', unit_concept.role)
                ORDER BY unit_concept.role, unit_concept.concept_id
            )
            FROM retrieval_unit_concepts unit_concept
            WHERE unit_concept.unit_id = ru.id
        ), '[]'::jsonb) AS concepts
    """


def question_hash(question: str) -> str:
    return sha256(question.strip().encode("utf-8")).hexdigest()
