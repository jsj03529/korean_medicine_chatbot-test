from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Mapping, Sequence

from admission_chatbot.hybrid_retrieval import HybridCandidate, reciprocal_rank_fusion, vector_literal
from admission_chatbot.concept_dictionary import load_medical_concepts, match_concepts
from admission_chatbot.conversation_plan import ConversationPlan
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

    def retrieve_v2(
        self,
        plan: ConversationPlan,
        query_embedding: Sequence[float] | Mapping[str, Sequence[float]],
        *,
        build_key: str,
        required_status: str,
    ) -> HybridRetrievalResult:
        build = self._require_build(build_key, required_status=required_status)
        keyword_rows: list[Mapping[str, Any]] = []
        vector_rows: list[Mapping[str, Any]] = []
        concept_ids = list(dict.fromkeys([*plan.condition_ids, *plan.intervention_ids, *plan.outcome_ids]))
        facet_ids = [facet.facet_id for facet in plan.facets]
        requested_claim_types = list(dict.fromkeys(
            claim_type for facet in plan.facets for claim_type in facet.claim_types
        ))
        source_queries = v2_source_queries(plan)
        source_limits = {
            "curated_answer": 5,
            "operation_fact": 10,
            "patient_guidance": 5,
            "research_claim": 10,
        }
        with self._connection() as conn:
            with conn.cursor() as cur:
                for unit_type in source_queries:
                    query = source_queries[unit_type]
                    limit = source_limits[unit_type]
                    unit_embedding = (
                        query_embedding[unit_type]
                        if isinstance(query_embedding, Mapping)
                        else query_embedding
                    )
                    embedding_literal = vector_literal(unit_embedding)
                    filters, params = v2_unit_filters(plan, unit_type, requested_claim_types)
                    select_columns = candidate_select_columns()
                    cur.execute(
                        f"""
                        WITH eligible AS (
                            SELECT {select_columns},
                                   ts_rank_cd(ru.fts, plainto_tsquery('simple', %s)) AS fts_score,
                                   greatest(
                                       extensions.similarity(coalesce(ru.question_pattern, '') || ' ' || ru.retrieval_text, %s),
                                       extensions.word_similarity(%s, coalesce(ru.question_pattern, '') || ' ' || ru.retrieval_text)
                                   ) AS trigram_score,
                                   (SELECT count(*)::float FROM retrieval_unit_concepts c
                                    WHERE c.unit_id = ru.id AND c.concept_id = ANY(%s::text[])) AS concept_score,
                                   (SELECT count(*)::float FROM retrieval_unit_facets f
                                    WHERE f.unit_id = ru.id AND f.facet_id = ANY(%s::text[])) AS facet_score
                            FROM retrieval_units ru
                            JOIN retrieval_builds rb ON rb.id = ru.build_id
                            JOIN source_documents sd ON sd.id = ru.document_id
                            WHERE rb.id = %s::uuid
                              AND ru.unit_type = %s
                              AND ru.active AND ru.patient_answer_allowed AND sd.active
                              AND (ru.effective_from IS NULL OR ru.effective_from <= now())
                              AND (ru.effective_to IS NULL OR ru.effective_to > now())
                              {filters}
                        )
                        SELECT *, greatest(fts_score, trigram_score)
                               + concept_score * 0.05 + facet_score * 0.1 AS keyword_score
                        FROM eligible
                        WHERE fts_score > 0 OR trigram_score >= 0.05 OR concept_score > 0 OR facet_score > 0
                        ORDER BY keyword_score DESC, unit_id
                        LIMIT %s
                        """,
                        (query, query, query, concept_ids, facet_ids, build["id"], unit_type, *params, limit),
                    )
                    keyword_rows.extend(cur.fetchall())
                    cur.execute(
                        f"""
                        SELECT {select_columns},
                               1 - (ru.embedding OPERATOR(extensions.<=>) %s::extensions.vector) AS vector_score
                        FROM retrieval_units ru
                        JOIN retrieval_builds rb ON rb.id = ru.build_id
                        JOIN source_documents sd ON sd.id = ru.document_id
                        WHERE rb.id = %s::uuid
                          AND ru.unit_type = %s
                          AND ru.active AND ru.patient_answer_allowed AND sd.active
                          AND ru.embedding IS NOT NULL
                          AND (ru.effective_from IS NULL OR ru.effective_from <= now())
                          AND (ru.effective_to IS NULL OR ru.effective_to > now())
                          {filters}
                        ORDER BY ru.embedding OPERATOR(extensions.<=>) %s::extensions.vector, ru.id
                        LIMIT %s
                        """,
                        (embedding_literal, build["id"], unit_type, *params, embedding_literal, limit),
                    )
                    vector_rows.extend(cur.fetchall())
                if "curated_answer" in source_queries:
                    overlay_keyword, overlay_vector = retrieve_curated_overlay_rows(
                        cur,
                        query=source_queries["curated_answer"],
                        embedding_literal=vector_literal(
                            query_embedding["curated_answer"]
                            if isinstance(query_embedding, Mapping)
                            else query_embedding
                        ),
                        concept_ids=concept_ids,
                        build=build,
                        limit=source_limits["curated_answer"],
                    )
                    keyword_rows.extend(overlay_keyword)
                    vector_rows.extend(overlay_vector)
        candidates = reciprocal_rank_fusion(keyword_rows, vector_rows, limit_per_source=10)
        candidates = limit_v2_candidates(candidates, source_limits)
        return HybridRetrievalResult(
            build_id=str(build["id"]),
            build_key=str(build["build_key"]),
            build_status=str(build["status"]),
            candidates=candidates,
        )

    def curated_overlay_count(self) -> int:
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT count(*)::int AS count FROM curated_answer_units WHERE active")
                    row = cur.fetchone()
            return int(row["count"] if row else 0)
        except Exception:
            return 0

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


def v2_source_queries(plan: ConversationPlan) -> dict[str, str]:
    source_map = {
        "curated_answer": "curated_answer",
        "hospital_operation": "operation_fact",
        "patient_guidance": "patient_guidance",
        "research_claim": "research_claim",
    }
    requested = {
        source_map[source]
        for facet in plan.facets
        for source in facet.source_types
        if source in source_map
    }
    output: dict[str, list[str]] = {
        key: [plan.standalone_question]
        for key in ("curated_answer", "operation_fact", "patient_guidance", "research_claim")
        if key in requested
    }
    for facet in plan.facets:
        for source in facet.source_types:
            unit_type = source_map.get(source)
            if unit_type:
                output[unit_type].append(facet.query)
    return {key: " ".join(dict.fromkeys(values)) for key, values in output.items()}


def v2_unit_filters(
    plan: ConversationPlan,
    unit_type: str,
    requested_claim_types: list[str],
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    explicit_conditions, explicit_interventions = explicit_plan_concepts(plan)
    if unit_type == "research_claim" and explicit_conditions:
        clauses.append(
            """AND EXISTS (
                SELECT 1 FROM retrieval_unit_concepts c
                WHERE c.unit_id = ru.id AND c.role = 'condition' AND c.concept_id = ANY(%s::text[])
            )"""
        )
        params.append(explicit_conditions)
    specific_interventions = [
        value for value in explicit_interventions
        if value not in {"exercise_therapy", "traditional_medicine_general"}
    ]
    if unit_type == "research_claim" and specific_interventions:
        clauses.append(
            """AND EXISTS (
                SELECT 1 FROM retrieval_unit_concepts c
                WHERE c.unit_id = ru.id AND c.role = 'intervention' AND c.concept_id = ANY(%s::text[])
            )"""
        )
        params.append(specific_interventions)
    if unit_type == "research_claim" and plan.outcome_ids:
        clauses.append(
            """AND EXISTS (
                SELECT 1 FROM retrieval_unit_concepts c
                WHERE c.unit_id = ru.id AND c.role = 'outcome' AND c.concept_id = ANY(%s::text[])
            )"""
        )
        params.append(plan.outcome_ids)
    if unit_type == "research_claim" and requested_claim_types:
        clauses.append("AND ru.claim_type = ANY(%s::text[])")
        params.append(requested_claim_types)
    return "\n".join(clauses), params


def explicit_plan_concepts(plan: ConversationPlan) -> tuple[list[str], list[str]]:
    matches = match_concepts(
        plan.standalone_question,
        load_medical_concepts(),
        source="supabase_v2_hard_filter",
    )
    conditions = list(dict.fromkeys([
        *(match.concept_id for match in matches if match.role == "condition"),
        *plan.condition_ids,
    ]))
    interventions = list(dict.fromkeys([
        *(match.concept_id for match in matches if match.role == "intervention"),
        *plan.intervention_ids,
    ]))
    return conditions, interventions


def limit_v2_candidates(
    candidates: list[HybridCandidate],
    source_limits: Mapping[str, int],
) -> list[HybridCandidate]:
    counts: dict[str, int] = {}
    output: list[HybridCandidate] = []
    for candidate in candidates:
        limit = source_limits.get(candidate.unit_type, 0)
        if counts.get(candidate.unit_type, 0) >= limit:
            continue
        output.append(candidate)
        counts[candidate.unit_type] = counts.get(candidate.unit_type, 0) + 1
    return output


def retrieve_curated_overlay_rows(
    cur,
    *,
    query: str,
    embedding_literal: str,
    concept_ids: list[str],
    build: Mapping[str, Any],
    limit: int,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    columns = """
        cau.id::text AS unit_id,
        %s::text AS build_id,
        %s::text AS build_key,
        cau.id::text AS document_id,
        'curated_answer'::text AS unit_type,
        null::text AS claim_type,
        null::text AS operation_topic,
        cau.question_pattern,
        cau.retrieval_text,
        cau.answer_text,
        'not_applicable'::text AS answer_mode,
        cau.metadata || jsonb_build_object('curated_overlay', true) AS unit_metadata,
        cau.question_pattern AS title,
        'curated_answer'::text AS source_kind,
        null::text AS source_url,
        cau.metadata AS document_metadata,
        coalesce((
            SELECT jsonb_agg(jsonb_build_object('concept_id', c.concept_id, 'role', c.role))
            FROM curated_answer_unit_concepts c WHERE c.unit_id = cau.id
        ), '[]'::jsonb) AS concepts,
        '[]'::jsonb AS facets
    """
    cur.execute(
        f"""
        WITH eligible AS (
            SELECT {columns},
                   ts_rank_cd(cau.fts, plainto_tsquery('simple', %s)) AS fts_score,
                   greatest(
                       extensions.similarity(cau.question_pattern || ' ' || cau.retrieval_text, %s),
                       extensions.word_similarity(%s, cau.question_pattern || ' ' || cau.retrieval_text)
                   ) AS trigram_score,
                   (SELECT count(*)::float FROM curated_answer_unit_concepts c
                    WHERE c.unit_id = cau.id AND c.concept_id = ANY(%s::text[])) AS concept_score
            FROM curated_answer_units cau WHERE cau.active
        )
        SELECT *, greatest(fts_score, trigram_score) + concept_score * 0.05 AS keyword_score
        FROM eligible
        WHERE fts_score > 0 OR trigram_score >= 0.05 OR concept_score > 0
        ORDER BY keyword_score DESC, unit_id LIMIT %s
        """,
        (build["id"], build["build_key"], query, query, query, concept_ids, limit),
    )
    keyword_rows = list(cur.fetchall())
    cur.execute(
        f"""
        SELECT {columns},
               1 - (cau.embedding OPERATOR(extensions.<=>) %s::extensions.vector) AS vector_score
        FROM curated_answer_units cau
        WHERE cau.active
        ORDER BY cau.embedding OPERATOR(extensions.<=>) %s::extensions.vector, cau.id
        LIMIT %s
        """,
        (build["id"], build["build_key"], embedding_literal, embedding_literal, limit),
    )
    return keyword_rows, list(cur.fetchall())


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
        ), '[]'::jsonb) AS concepts,
        coalesce((
            SELECT jsonb_agg(unit_facet.facet_id ORDER BY unit_facet.facet_id)
            FROM retrieval_unit_facets unit_facet
            WHERE unit_facet.unit_id = ru.id
        ), '[]'::jsonb) AS facets
    """


def question_hash(question: str) -> str:
    return sha256(question.strip().encode("utf-8")).hexdigest()
