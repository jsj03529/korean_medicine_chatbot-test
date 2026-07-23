"""Deterministic projection from validated sources into hybrid retrieval records."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import Any, Iterable, Mapping, Protocol, Sequence
from uuid import UUID, uuid5

from admission_chatbot.concept_dictionary import MedicalConcept, load_medical_concepts, match_concepts
from admission_chatbot.internal_import import InternalKnowledgeRow, parse_bool, split_concept_ids
from admission_chatbot.retrieval_contract import (
    ANSWER_MODES,
    CLAIM_TYPES,
    CONCEPT_ROLES,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    UNIT_TYPES,
)


BUILD_NAMESPACE = UUID("9dd79756-34b3-4a38-92a5-8794e403989a")
DOCUMENT_NAMESPACE = UUID("ae20d31a-4f88-4f22-9c94-7bc8f29d35cb")
UNIT_NAMESPACE = UUID("e79ee46f-f2cf-4783-a20d-e4b7556389ee")
APPROVED_OPERATION_EVIDENCE_SOURCES = {"public_web", "operator_confirmed"}
APPROVED_OPERATION_STATUSES = {"active", "conditional"}
ELIGIBLE_CLAIM_MODES = {"direct", "supportive", "cautious"}
AMBIGUOUS_INFERRED_INTERVENTIONS = {
    "exercise_therapy",
    "traditional_medicine_general",
    "pharmacology_topic",
}


@dataclass(frozen=True)
class SourceDocumentRecord:
    id: str
    source_kind: str
    external_key: str
    source_version: str
    title: str
    source_url: str | None
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)
    active: bool = True


@dataclass(frozen=True)
class RetrievalUnitRecord:
    id: str
    build_id: str
    document_id: str
    parent_unit_id: str | None
    external_key: str
    unit_type: str
    claim_type: str | None
    operation_topic: str | None
    question_pattern: str | None
    retrieval_text: str
    answer_text: str
    answer_mode: str
    sequence: int
    patient_answer_allowed: bool
    active: bool
    effective_from: str | None
    effective_to: str | None
    verified_at: str | None
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: tuple[float, ...] | None = None


@dataclass(frozen=True, order=True)
class ConceptLinkRecord:
    unit_id: str
    concept_id: str
    role: str


@dataclass(frozen=True, order=True)
class FacetLinkRecord:
    unit_id: str
    facet_id: str


@dataclass
class ProjectionBundle:
    build_key: str
    build_id: str
    documents: dict[str, SourceDocumentRecord] = field(default_factory=dict)
    units: list[RetrievalUnitRecord] = field(default_factory=list)
    concepts: list[ConceptLinkRecord] = field(default_factory=list)
    facets: list[FacetLinkRecord] = field(default_factory=list)
    source_counts: Counter[str] = field(default_factory=Counter)

    def add_document(self, document: SourceDocumentRecord) -> None:
        existing = self.documents.get(document.id)
        if existing is not None and existing != document:
            raise ValueError(f"Conflicting source document projection: {document.external_key}")
        self.documents[document.id] = document

    def add_unit(
        self,
        unit: RetrievalUnitRecord,
        concepts: Iterable[tuple[str, str]] = (),
        facets: Iterable[str] = (),
    ) -> None:
        self.units.append(unit)
        for concept_id, role in sorted(set(concepts)):
            self.concepts.append(ConceptLinkRecord(unit.id, concept_id, role))
        for facet_id in sorted(set(facets)):
            self.facets.append(FacetLinkRecord(unit.id, facet_id))


class EmbeddingProvider(Protocol):
    model: str
    dimensions: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def new_bundle(build_key: str) -> ProjectionBundle:
    cleaned = build_key.strip()
    if not cleaned:
        raise ValueError("build_key is required")
    return ProjectionBundle(build_key=cleaned, build_id=stable_uuid(BUILD_NAMESPACE, cleaned))


def project_sqlite_claims(
    bundle: ProjectionBundle,
    conn: sqlite3.Connection,
    *,
    batch_id: str,
    concepts: list[MedicalConcept] | None = None,
) -> None:
    if not batch_id.strip():
        raise ValueError("claim batch_id is required")
    concepts = concepts or load_medical_concepts()
    labels = {concept.concept_id: concept.preferred_label_ko for concept in concepts}
    rows = conn.execute(
        """
        SELECT ec.paper_id, ec.evidence_card_id, ec.claim_type, ec.claim_text,
               ec.condition_concept_id, ec.intervention_concept_id, ec.answer_mode,
               ec.source_table, ec.source_row_id, ec.patient_answer_allowed,
               ec.confidence, ec.metadata_json, ec.claim_hash, ec.batch_id,
               p.canonical_id_type, p.canonical_id_value, p.pmid, p.doi, p.pmcid,
               p.title, p.source_url, p.publication_year
        FROM evidence_claims ec
        JOIN medical_papers p ON p.id = ec.paper_id
        WHERE ec.batch_id = ?
          AND ec.answer_mode IN ('direct', 'supportive', 'cautious')
          AND ec.patient_answer_allowed = 1
        ORDER BY ec.source_table, ec.source_row_id, ec.claim_type
        """,
        (batch_id,),
    ).fetchall()
    for row in rows:
        metadata = json_object(row["metadata_json"])
        paper_key = canonical_paper_key(row)
        source_version = batch_id
        document = make_document(
            source_kind="sqlite_paper",
            external_key=paper_key,
            source_version=source_version,
            title=str(row["title"] or paper_key),
            source_url=string_or_none(row["source_url"]),
            metadata={
                "paper_id": int(row["paper_id"]),
                "pmid": string_or_none(row["pmid"]),
                "doi": string_or_none(row["doi"]),
                "pmcid": string_or_none(row["pmcid"]),
                "publication_year": row["publication_year"],
            },
        )
        bundle.add_document(document)

        claim_type = str(row["claim_type"])
        answer_mode = str(row["answer_mode"])
        condition_ids = string_list(metadata.get("condition_concept_ids"))
        intervention_ids = string_list(metadata.get("intervention_concept_ids"))
        condition_ids = dedupe([*condition_ids, string_or_none(row["condition_concept_id"])])
        intervention_ids = dedupe([*intervention_ids, string_or_none(row["intervention_concept_id"])])
        claim_text = str(row["claim_text"]).strip()
        inferred_matches = match_concepts(
            f"{claim_text}\n{document.title}",
            concepts,
            source="research_claim_projection",
        )
        condition_ids = dedupe(
            [*condition_ids, *(match.concept_id for match in inferred_matches if match.role == "condition")]
        )
        intervention_ids = dedupe(
            [
                *intervention_ids,
                *(
                    match.concept_id
                    for match in inferred_matches
                    if match.role == "intervention"
                    and match.concept_id not in AMBIGUOUS_INFERRED_INTERVENTIONS
                ),
            ]
        )
        outcome_ids = dedupe(
            match.concept_id for match in inferred_matches if match.role in {"outcome", "symptom"}
        )
        retrieval_text = build_claim_retrieval_text(
            claim_text=claim_text,
            claim_type=claim_type,
            condition_ids=condition_ids,
            intervention_ids=intervention_ids,
            outcome_ids=outcome_ids,
            labels=labels,
            title=document.title,
            original_intervention=string_or_none(metadata.get("original_intervention")),
        )
        external_key = f"research_claim:{row['source_table']}:{row['source_row_id']}"
        unit = make_unit(
            bundle=bundle,
            document=document,
            external_key=external_key,
            unit_type="research_claim",
            claim_type=claim_type,
            retrieval_text=retrieval_text,
            answer_text=claim_text,
            answer_mode=answer_mode,
            sequence=0,
            patient_answer_allowed=True,
            active=True,
            metadata={
                **metadata,
                "condition_concept_ids": condition_ids,
                "intervention_concept_ids": intervention_ids,
                "outcome_concept_ids": outcome_ids,
                "evidence_card_id": row["evidence_card_id"],
                "claim_hash": row["claim_hash"],
                "confidence": float(row["confidence"]),
                "source_table": row["source_table"],
                "source_row_id": row["source_row_id"],
                "batch_id": row["batch_id"],
            },
        )
        concept_links = [
            *((concept_id, "condition") for concept_id in condition_ids),
            *((concept_id, "intervention") for concept_id in intervention_ids),
            *((concept_id, "outcome") for concept_id in outcome_ids),
        ]
        bundle.add_unit(unit, concept_links, facets=[claim_type])
        bundle.source_counts["research_claim"] += 1


def project_operation_rows(
    bundle: ProjectionBundle,
    rows: Sequence[InternalKnowledgeRow],
) -> None:
    for row in rows:
        values = row.values
        if not operation_row_is_eligible(values):
            bundle.source_counts["operation_skipped"] += 1
            continue
        title = values["title"].strip()
        body = values["body"].strip()
        source_id = values["source_id"].strip()
        document_type = values["document_type"].strip()
        base_key = f"hospital_operation:{source_id}:{document_type}:{normalize_text(title)}"
        source_version = values.get("last_updated", "").strip() or "v1"
        operation_topic = classify_operation_topic(values)
        unit_type = (
            "patient_guidance"
            if document_type == "hospital_patient_education"
            and operation_topic in {"nutrition_education", "general_operation"}
            else "operation_fact"
        )
        document = make_document(
            source_kind="patient_guidance" if unit_type == "patient_guidance" else "hospital_operation",
            external_key=base_key,
            source_version=source_version,
            title=title,
            source_url=string_or_none(values.get("source_url")),
            metadata=operation_metadata(values),
        )
        bundle.add_document(document)
        concept_links = operation_concept_links(values)
        parts = semantic_parts(body)
        parent_id: str | None = None
        if len(parts) > 1:
            parent_key = f"{base_key}:parent"
            parent = make_unit(
                bundle=bundle,
                document=document,
                external_key=parent_key,
                unit_type=unit_type,
                operation_topic=operation_topic,
                retrieval_text=build_operation_retrieval_text(values, operation_topic, body),
                answer_text=body,
                answer_mode="not_applicable",
                sequence=0,
                patient_answer_allowed=False,
                active=False,
                effective_from=string_or_none(values.get("approved_at") or values.get("last_updated")),
                verified_at=string_or_none(values.get("status_checked_at") or values.get("last_updated")),
                metadata={**operation_metadata(values), "is_parent": True},
            )
            parent_id = parent.id
            bundle.add_unit(parent, concept_links, facets=[operation_topic])
            bundle.source_counts["operation_parent"] += 1

        for index, part in enumerate(parts, start=1):
            external_key = f"{base_key}:part:{index}"
            unit = make_unit(
                bundle=bundle,
                document=document,
                parent_unit_id=parent_id,
                external_key=external_key,
                unit_type=unit_type,
                operation_topic=operation_topic,
                retrieval_text=build_operation_retrieval_text(values, operation_topic, part),
                answer_text=body,
                answer_mode="not_applicable",
                sequence=index,
                patient_answer_allowed=True,
                active=True,
                effective_from=string_or_none(values.get("approved_at") or values.get("last_updated")),
                verified_at=string_or_none(values.get("status_checked_at") or values.get("last_updated")),
                metadata={**operation_metadata(values), "fact_text": part},
            )
            bundle.add_unit(unit, concept_links, facets=[operation_topic])
            bundle.source_counts[unit_type] += 1


def project_curated_answers(
    bundle: ProjectionBundle,
    rows: Sequence[Mapping[str, Any]],
    *,
    concepts: list[MedicalConcept] | None = None,
) -> None:
    concepts = concepts or load_medical_concepts()
    for row in rows:
        answer_id = str(row["id"])
        question = str(row["generalized_question"]).strip()
        answer = str(row["generalized_answer"]).strip()
        alternative_questions = mapping_string_list(row.get("alternative_questions"))
        if not question or not answer:
            bundle.source_counts["curated_skipped"] += 1
            continue
        source_version = string_or_none(row.get("approved_at")) or "v1"
        base_key = f"curated_answer:{answer_id}"
        document = make_document(
            source_kind="curated_answer",
            external_key=base_key,
            source_version=source_version,
            title=question,
            source_url=None,
            metadata={
                "approved_answer_id": answer_id,
                "question_id": string_or_none(row.get("question_id")),
                "approved_by": string_or_none(row.get("approved_by")),
                "approved_at": string_or_none(row.get("approved_at")),
                "category": string_or_none(row.get("category")),
                "original_question": string_or_none(row.get("original_question")),
            },
        )
        bundle.add_document(document)
        searchable_answer = "\n".join([question, *alternative_questions, answer])
        concept_links = [
            (match.concept_id, normalize_concept_role(match.role))
            for match in match_concepts(searchable_answer, concepts, source="curated_answer")
        ]
        curated_facets = infer_curated_facets("\n".join([question, *alternative_questions]))
        parent = make_unit(
            bundle=bundle,
            document=document,
            external_key=f"{base_key}:parent",
            unit_type="curated_answer",
            question_pattern=question,
            retrieval_text=build_curated_retrieval_text(question, alternative_questions, answer),
            answer_text=answer,
            answer_mode="not_applicable",
            sequence=0,
            patient_answer_allowed=False,
            active=False,
            verified_at=string_or_none(row.get("approved_at")),
            metadata={"is_parent": True, **document.metadata},
        )
        bundle.add_unit(parent, concept_links, facets=curated_facets)
        question_unit = make_unit(
            bundle=bundle,
            document=document,
            parent_unit_id=parent.id,
            external_key=f"{base_key}:question",
            unit_type="curated_answer",
            question_pattern=question,
            retrieval_text=build_curated_retrieval_text(question, alternative_questions, answer),
            answer_text=answer,
            answer_mode="not_applicable",
            sequence=1,
            patient_answer_allowed=True,
            active=True,
            verified_at=string_or_none(row.get("approved_at")),
            metadata={"child_kind": "question", **document.metadata},
        )
        bundle.add_unit(question_unit, concept_links, facets=curated_facets)
        bundle.source_counts["curated_answer"] += 1

        paragraphs = paragraph_parts(answer)
        if len(paragraphs) > 1:
            for index, paragraph in enumerate(paragraphs, start=1):
                paragraph_unit = make_unit(
                    bundle=bundle,
                    document=document,
                    parent_unit_id=parent.id,
                    external_key=f"{base_key}:answer:{index}",
                    unit_type="curated_answer",
                    question_pattern=question,
                    retrieval_text=f"자료유형: 사람 모범답안\n대표 질문: {question}\n답변 항목: {paragraph}",
                    answer_text=answer,
                    answer_mode="not_applicable",
                    sequence=index + 1,
                    patient_answer_allowed=True,
                    active=True,
                    verified_at=string_or_none(row.get("approved_at")),
                    metadata={"child_kind": "answer_paragraph", "paragraph": paragraph, **document.metadata},
                )
                bundle.add_unit(paragraph_unit, concept_links, facets=curated_facets)
                bundle.source_counts["curated_answer_paragraph"] += 1


def embed_bundle(bundle: ProjectionBundle, provider: EmbeddingProvider, *, batch_size: int = 100) -> ProjectionBundle:
    if provider.model != EMBEDDING_MODEL or provider.dimensions != EMBEDDING_DIMENSIONS:
        raise ValueError("Embedding provider does not match the hybrid retrieval v1 contract")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    units = list(bundle.units)
    target_indexes = [
        index for index, unit in enumerate(units)
        if unit.active and unit.patient_answer_allowed
    ]
    for start in range(0, len(target_indexes), batch_size):
        indexes = target_indexes[start:start + batch_size]
        vectors = provider.embed([units[index].retrieval_text for index in indexes])
        if len(vectors) != len(indexes):
            raise ValueError("Embedding provider returned an unexpected number of vectors")
        for index, vector in zip(indexes, vectors, strict=True):
            if len(vector) != EMBEDDING_DIMENSIONS:
                raise ValueError(
                    f"Embedding dimension mismatch for {units[index].external_key}: {len(vector)}"
                )
            units[index] = replace(units[index], embedding=tuple(float(value) for value in vector))
    return ProjectionBundle(
        build_key=bundle.build_key,
        build_id=bundle.build_id,
        documents=dict(bundle.documents),
        units=units,
        concepts=list(bundle.concepts),
        facets=list(bundle.facets),
        source_counts=Counter(bundle.source_counts),
    )


def projection_report(
    bundle: ProjectionBundle,
    *,
    known_concept_ids: set[str],
    require_embeddings: bool,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    document_ids = set(bundle.documents)
    unit_ids = [unit.id for unit in bundle.units]
    unit_id_set = set(unit_ids)
    external_keys = [unit.external_key for unit in bundle.units]
    if len(unit_ids) != len(unit_id_set):
        errors.append("duplicate_unit_id")
    if len(external_keys) != len(set(external_keys)):
        errors.append("duplicate_unit_external_key")
    for unit in bundle.units:
        if unit.document_id not in document_ids:
            errors.append(f"missing_document:{unit.external_key}")
        if unit.parent_unit_id and unit.parent_unit_id not in unit_id_set:
            errors.append(f"missing_parent:{unit.external_key}")
        if unit.unit_type not in UNIT_TYPES:
            errors.append(f"invalid_unit_type:{unit.external_key}")
        if unit.claim_type and unit.claim_type not in CLAIM_TYPES:
            errors.append(f"invalid_claim_type:{unit.external_key}")
        if unit.answer_mode not in ANSWER_MODES:
            errors.append(f"invalid_answer_mode:{unit.external_key}")
        if unit.active and not unit.patient_answer_allowed:
            errors.append(f"active_unit_not_patient_allowed:{unit.external_key}")
        if not unit.retrieval_text.strip() or not unit.answer_text.strip():
            errors.append(f"empty_unit_text:{unit.external_key}")
        if require_embeddings and unit.active and unit.patient_answer_allowed and unit.embedding is None:
            errors.append(f"missing_embedding:{unit.external_key}")
        if unit.embedding is not None and len(unit.embedding) != EMBEDDING_DIMENSIONS:
            errors.append(f"invalid_embedding_dimensions:{unit.external_key}")
    for link in bundle.concepts:
        if link.unit_id not in unit_id_set:
            errors.append(f"orphan_concept_link:{link.unit_id}:{link.concept_id}")
        if link.role not in CONCEPT_ROLES:
            errors.append(f"invalid_concept_role:{link.unit_id}:{link.role}")
        if link.concept_id not in known_concept_ids:
            errors.append(f"unknown_concept:{link.concept_id}")
    for link in bundle.facets:
        if link.unit_id not in unit_id_set:
            errors.append(f"orphan_facet_link:{link.unit_id}:{link.facet_id}")
        if not link.facet_id.strip():
            errors.append(f"empty_facet:{link.unit_id}")

    claim_units = [unit for unit in bundle.units if unit.unit_type == "research_claim"]
    if any(unit.answer_mode == "exclude" for unit in claim_units):
        errors.append("excluded_claim_projected")
    if not any(unit.active for unit in bundle.units):
        warnings.append("no_active_units")

    unit_type_counts = Counter(unit.unit_type for unit in bundle.units if unit.active)
    answer_mode_counts = Counter(
        unit.answer_mode for unit in bundle.units
        if unit.unit_type == "research_claim" and unit.active
    )
    claim_type_counts = Counter(
        str(unit.claim_type) for unit in bundle.units
        if unit.unit_type == "research_claim" and unit.active
    )
    statistics = {
        "documents": len(bundle.documents),
        "units_total": len(bundle.units),
        "units_active": sum(1 for unit in bundle.units if unit.active),
        "units_embedded": sum(1 for unit in bundle.units if unit.embedding is not None),
        "concept_links": len(set(bundle.concepts)),
        "facet_links": len(set(bundle.facets)),
        "unit_types": dict(sorted(unit_type_counts.items())),
        "claim_types": dict(sorted(claim_type_counts.items())),
        "answer_modes": dict(sorted(answer_mode_counts.items())),
        "source_counts": dict(sorted(bundle.source_counts.items())),
    }
    fingerprint_payload = {
        "build_key": bundle.build_key,
        "documents": sorted((doc.id, doc.content_hash) for doc in bundle.documents.values()),
        "units": sorted((unit.id, unit.content_hash) for unit in bundle.units),
        "concepts": sorted((link.unit_id, link.concept_id, link.role) for link in set(bundle.concepts)),
        "facets": sorted((link.unit_id, link.facet_id) for link in set(bundle.facets)),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
    }
    return {
        "build_id": bundle.build_id,
        "build_key": bundle.build_key,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "fingerprint": stable_hash(fingerprint_payload),
        "statistics": statistics,
        "integrity": {
            "ok": not errors,
            "errors": sorted(set(errors)),
            "warnings": sorted(set(warnings)),
        },
    }


def make_document(
    *,
    source_kind: str,
    external_key: str,
    source_version: str,
    title: str,
    source_url: str | None,
    metadata: dict[str, Any],
) -> SourceDocumentRecord:
    identity = f"{source_kind}:{external_key}:{source_version}"
    payload = {
        "source_kind": source_kind,
        "external_key": external_key,
        "source_version": source_version,
        "title": title,
        "source_url": source_url,
        "metadata": metadata,
    }
    return SourceDocumentRecord(
        id=stable_uuid(DOCUMENT_NAMESPACE, identity),
        source_kind=source_kind,
        external_key=external_key,
        source_version=source_version,
        title=title,
        source_url=source_url,
        content_hash=stable_hash(payload),
        metadata=metadata,
    )


def make_unit(
    *,
    bundle: ProjectionBundle,
    document: SourceDocumentRecord,
    external_key: str,
    unit_type: str,
    retrieval_text: str,
    answer_text: str,
    answer_mode: str,
    sequence: int,
    patient_answer_allowed: bool,
    active: bool,
    parent_unit_id: str | None = None,
    claim_type: str | None = None,
    operation_topic: str | None = None,
    question_pattern: str | None = None,
    effective_from: str | None = None,
    effective_to: str | None = None,
    verified_at: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> RetrievalUnitRecord:
    payload = {
        "document_id": document.id,
        "parent_unit_id": parent_unit_id,
        "external_key": external_key,
        "unit_type": unit_type,
        "claim_type": claim_type,
        "operation_topic": operation_topic,
        "question_pattern": question_pattern,
        "retrieval_text": normalize_whitespace(retrieval_text),
        "answer_text": normalize_whitespace(answer_text),
        "answer_mode": answer_mode,
        "sequence": sequence,
        "patient_answer_allowed": patient_answer_allowed,
        "active": active,
        "effective_from": effective_from,
        "effective_to": effective_to,
        "verified_at": verified_at,
        "metadata": metadata or {},
    }
    return RetrievalUnitRecord(
        id=stable_uuid(UNIT_NAMESPACE, f"{bundle.build_key}:{external_key}"),
        build_id=bundle.build_id,
        document_id=document.id,
        parent_unit_id=parent_unit_id,
        external_key=external_key,
        unit_type=unit_type,
        claim_type=claim_type,
        operation_topic=operation_topic,
        question_pattern=question_pattern,
        retrieval_text=retrieval_text.strip(),
        answer_text=answer_text.strip(),
        answer_mode=answer_mode,
        sequence=sequence,
        patient_answer_allowed=patient_answer_allowed,
        active=active,
        effective_from=effective_from,
        effective_to=effective_to,
        verified_at=verified_at,
        content_hash=stable_hash(payload),
        metadata=metadata or {},
    )


def canonical_paper_key(row: Mapping[str, Any]) -> str:
    for name in ("pmid", "doi", "pmcid"):
        value = string_or_none(row[name])
        if value:
            return f"{name}:{value.casefold()}"
    canonical_type = string_or_none(row["canonical_id_type"]) or "sqlite_id"
    canonical_value = string_or_none(row["canonical_id_value"]) or str(row["paper_id"])
    return f"{canonical_type}:{canonical_value.casefold()}"


def build_claim_retrieval_text(
    *,
    claim_text: str,
    claim_type: str,
    condition_ids: list[str],
    intervention_ids: list[str],
    outcome_ids: list[str],
    labels: Mapping[str, str],
    title: str,
    original_intervention: str | None,
) -> str:
    conditions = ", ".join(labels.get(value, value) for value in condition_ids) or "미지정"
    interventions = ", ".join(labels.get(value, value) for value in intervention_ids)
    outcomes = ", ".join(labels.get(value, value) for value in outcome_ids)
    if original_intervention and original_intervention not in interventions:
        interventions = ", ".join(value for value in (interventions, original_intervention) if value)
    return "\n".join(
        [
            "자료유형: 연구 claim",
            f"질환: {conditions}",
            f"중재: {interventions or '미지정'}",
            f"결과·증상: {outcomes or '미지정'}",
            f"claim 유형: {claim_type}",
            f"주장: {claim_text}",
            f"논문: {title}",
        ]
    )


def operation_row_is_eligible(values: Mapping[str, str]) -> bool:
    return bool(
        parse_bool(values.get("patient_answer_allowed"))
        and not parse_bool(values.get("needs_review"))
        and not parse_bool(values.get("internal_only"))
        and values.get("approved_by", "").strip()
        and values.get("approved_at", "").strip()
        and values.get("current_status", "").strip().casefold() in APPROVED_OPERATION_STATUSES
        and values.get("evidence_source_type", "").strip() in APPROVED_OPERATION_EVIDENCE_SOURCES
    )


def operation_metadata(values: Mapping[str, str]) -> dict[str, Any]:
    keys = [
        "source_id", "document_type", "source_file", "last_updated", "department",
        "doctor_name", "program_name", "approved_by", "approved_at", "current_status",
        "status_checked_by", "status_checked_at", "evidence_source_type", "source_section",
        "source_page", "answer_caution", "notes",
    ]
    return {key: values.get(key, "") for key in keys}


def operation_concept_links(values: Mapping[str, str]) -> list[tuple[str, str]]:
    field_roles = {
        "condition_concepts": "condition",
        "symptom_concepts": "outcome",
        "intervention_concepts": "intervention",
    }
    return [
        (concept_id, role)
        for field_name, role in field_roles.items()
        for concept_id in split_concept_ids(values.get(field_name, ""))
    ]


def classify_operation_topic(values: Mapping[str, str]) -> str:
    searchable = normalize_text(
        " ".join(
            values.get(key, "")
            for key in ("title", "source_section", "source_page", "program_name")
        )
    )
    rules = [
        ("admission_preparation", ("준비물", "필요한서류", "수속서류")),
        ("admission_process", ("입원절차", "당일입원", "입원수속")),
        ("contact", ("문의처", "전화", "연락처", "진료문의")),
        ("price_policy", ("가격", "비용", "보험")),
        ("facility_policy", ("맨발", "시설이용", "외부시설")),
        ("nutrition_education", ("음식", "식이", "영양")),
        ("discharge_follow_up", ("퇴원", "사후관리", "외래")),
        ("program_components", ("프로그램", "치료구성")),
    ]
    for topic, terms in rules:
        if any(term in searchable for term in terms):
            return topic
    return "general_operation"


def build_operation_retrieval_text(values: Mapping[str, str], topic: str, fact: str) -> str:
    return "\n".join(
        [
            "자료유형: 병원 운영정보",
            f"운영 주제: {topic}",
            f"제목: {values.get('title', '')}",
            f"문서 항목: {values.get('source_section', '')}",
            f"확인된 사실: {fact}",
        ]
    )


def build_curated_retrieval_text(question: str, alternatives: list[str], answer: str) -> str:
    lines = ["자료유형: 사람 모범답안", f"대표 질문: {question}"]
    if alternatives:
        lines.append(f"유사 질문: {' | '.join(alternatives)}")
    lines.append(f"답변: {answer}")
    return "\n".join(lines)


def infer_curated_facets(text: str) -> list[str]:
    normalized = normalize_text(text)
    rules = {
        "admission_preparation": ("준비물", "챙겨", "서류"),
        "admission_process": ("입원절차", "입원수속", "입원하려면"),
        "contact": ("전화", "문의", "예약"),
        "price_policy": ("가격", "비용", "입원비"),
        "facility_policy": ("맨발", "시설"),
        "nutrition_education": ("음식", "식이", "영양"),
        "discharge_follow_up": ("퇴원", "사후관리", "외래"),
        "program_components": ("프로그램", "치료구성"),
        "hospital_service": ("진료", "의료진", "클리닉"),
        "clinical_effect": ("효과", "도움", "개선", "연구"),
        "mechanism": ("기전", "원리", "작용"),
        "trust_and_expectation": ("받고있는치료", "정말", "다필요", "모든치료", "전부효과"),
    }
    matched = [facet for facet, terms in rules.items() if any(term in normalized for term in terms)]
    return matched or ["general_information"]


def semantic_parts(text: str) -> list[str]:
    paragraphs = paragraph_parts(text)
    parts: list[str] = []
    for paragraph in paragraphs:
        sentences = [value.strip() for value in re.split(r"(?<=[.!?])\s+", paragraph) if value.strip()]
        parts.extend(sentences or [paragraph])
    return parts or [text.strip()]


def paragraph_parts(text: str) -> list[str]:
    return [value.strip() for value in re.split(r"\n\s*\n", text.strip()) if value.strip()]


def normalize_concept_role(role: str) -> str:
    if role == "symptom":
        return "outcome"
    return role if role in CONCEPT_ROLES else "topic"


def stable_uuid(namespace: UUID, value: str) -> str:
    return str(uuid5(namespace, value))


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return sha256(payload.encode("utf-8")).hexdigest()


def normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", "", value).casefold()


def json_object(value: str | None) -> dict[str, Any]:
    try:
        payload = json.loads(value or "{}")
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def mapping_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return [item.strip() for item in value.split("|") if item.strip()]
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    return []


def string_or_none(value: Any) -> str | None:
    cleaned = str(value or "").strip()
    return cleaned or None


def dedupe(values: Iterable[str | None]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = str(value or "").strip()
        if cleaned and cleaned not in seen:
            output.append(cleaned)
            seen.add(cleaned)
    return output
