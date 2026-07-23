from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Protocol, Sequence

from admission_chatbot.retrieval_contract import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, validate_embedding_contract


RRF_K = 60


@dataclass(frozen=True)
class HybridCandidate:
    unit_id: str
    build_id: str
    build_key: str
    document_id: str
    unit_type: str
    claim_type: str | None
    operation_topic: str | None
    question_pattern: str | None
    retrieval_text: str
    answer_text: str
    answer_mode: str
    title: str
    source_kind: str
    source_url: str | None
    document_metadata: dict[str, Any]
    unit_metadata: dict[str, Any]
    concepts: list[dict[str, str]]
    keyword_rank: int | None = None
    keyword_score: float | None = None
    vector_rank: int | None = None
    vector_score: float | None = None
    rrf_score: float = 0.0
    facets: list[str] = field(default_factory=list)

    @property
    def concept_ids(self) -> list[str]:
        return list(dict.fromkeys(str(item.get("concept_id") or "") for item in self.concepts if item.get("concept_id")))

    def summary(self) -> dict[str, Any]:
        return {
            "candidateId": self.unit_id,
            "documentId": self.document_id,
            "unitType": self.unit_type,
            "claimType": self.claim_type,
            "operationTopic": self.operation_topic,
            "conceptIds": self.concept_ids,
            "keywordRank": self.keyword_rank,
            "keywordScore": self.keyword_score,
            "vectorRank": self.vector_rank,
            "vectorScore": self.vector_score,
            "rrfScore": self.rrf_score,
            "facets": self.facets,
        }


class QueryEmbeddingClient(Protocol):
    model: str
    dimensions: int

    def embed_query(self, text: str) -> list[float]: ...


@dataclass(frozen=True)
class OpenAIQueryEmbeddingClient:
    api_key: str
    model: str = EMBEDDING_MODEL
    dimensions: int = EMBEDDING_DIMENSIONS

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for hybrid query embedding")
        values = [str(text).strip() for text in texts]
        if not values or any(not text for text in values):
            raise ValueError("embedding input must contain non-empty text")
        validate_embedding_contract(self.model, self.dimensions)
        from openai import OpenAI

        response = OpenAI(api_key=self.api_key).embeddings.create(
            model=self.model,
            input=values,
            dimensions=self.dimensions,
            encoding_format="float",
        )
        ordered = sorted(response.data, key=lambda item: int(item.index))
        if len(ordered) != len(values):
            raise ValueError("embedding API returned an unexpected number of vectors")
        vectors = [list(item.embedding) for item in ordered]
        if any(len(vector) != self.dimensions for vector in vectors):
            raise ValueError(f"Expected {self.dimensions} embedding dimensions")
        return vectors


def reciprocal_rank_fusion(
    keyword_rows: Sequence[Mapping[str, Any]],
    vector_rows: Sequence[Mapping[str, Any]],
    *,
    limit_per_source: int = 10,
    rrf_k: int = RRF_K,
) -> list[HybridCandidate]:
    if limit_per_source <= 0:
        return []
    candidates: dict[str, HybridCandidate] = {}
    scores: dict[str, float] = {}

    for rank, row in source_local_ranks(keyword_rows):
        candidate = candidates.setdefault(str(row["unit_id"]), candidate_from_row(row))
        candidates[candidate.unit_id] = replace(
            candidate,
            keyword_rank=rank,
            keyword_score=float(row.get("keyword_score") or 0.0),
        )
        scores[candidate.unit_id] = scores.get(candidate.unit_id, 0.0) + 1.0 / (rrf_k + rank)

    for rank, row in source_local_ranks(vector_rows):
        candidate = candidates.setdefault(str(row["unit_id"]), candidate_from_row(row))
        candidates[candidate.unit_id] = replace(
            candidate,
            vector_rank=rank,
            vector_score=float(row.get("vector_score") or 0.0),
        )
        scores[candidate.unit_id] = scores.get(candidate.unit_id, 0.0) + 1.0 / (rrf_k + rank)

    fused = [replace(candidate, rrf_score=scores[unit_id]) for unit_id, candidate in candidates.items()]
    output: list[HybridCandidate] = []
    for unit_type in sorted({candidate.unit_type for candidate in fused}):
        source_candidates = [candidate for candidate in fused if candidate.unit_type == unit_type]
        source_candidates.sort(
            key=lambda candidate: (
                -candidate.rrf_score,
                candidate.keyword_rank or 10_000,
                candidate.vector_rank or 10_000,
                candidate.unit_id,
            )
        )
        output.extend(source_candidates[:limit_per_source])
    return sorted(output, key=lambda candidate: (-candidate.rrf_score, candidate.unit_type, candidate.unit_id))


def candidate_from_row(row: Mapping[str, Any]) -> HybridCandidate:
    return HybridCandidate(
        unit_id=str(row["unit_id"]),
        build_id=str(row["build_id"]),
        build_key=str(row["build_key"]),
        document_id=str(row["document_id"]),
        unit_type=str(row["unit_type"]),
        claim_type=string_or_none(row.get("claim_type")),
        operation_topic=string_or_none(row.get("operation_topic")),
        question_pattern=string_or_none(row.get("question_pattern")),
        retrieval_text=str(row.get("retrieval_text") or ""),
        answer_text=str(row.get("answer_text") or ""),
        answer_mode=str(row.get("answer_mode") or "not_applicable"),
        title=str(row.get("title") or ""),
        source_kind=str(row.get("source_kind") or ""),
        source_url=string_or_none(row.get("source_url")),
        document_metadata=dict(row.get("document_metadata") or {}),
        unit_metadata=dict(row.get("unit_metadata") or {}),
        concepts=normalize_concepts(row.get("concepts")),
        facets=[str(item) for item in row.get("facets", []) if str(item)],
    )


def source_local_ranks(rows: Sequence[Mapping[str, Any]]) -> list[tuple[int, Mapping[str, Any]]]:
    counters: dict[str, int] = {}
    output: list[tuple[int, Mapping[str, Any]]] = []
    for row in rows:
        unit_type = str(row["unit_type"])
        counters[unit_type] = counters.get(unit_type, 0) + 1
        output.append((counters[unit_type], row))
    return output


def normalize_concepts(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    output: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        concept_id = str(item.get("concept_id") or "").strip()
        role = str(item.get("role") or "").strip()
        if concept_id and role:
            output.append({"concept_id": concept_id, "role": role})
    return output


def vector_literal(values: Sequence[float]) -> str:
    if len(values) != EMBEDDING_DIMENSIONS:
        raise ValueError(f"Expected {EMBEDDING_DIMENSIONS} embedding values, received {len(values)}")
    return "[" + ",".join(format(float(value), ".9g") for value in values) + "]"


def string_or_none(value: Any) -> str | None:
    cleaned = str(value or "").strip()
    return cleaned or None
