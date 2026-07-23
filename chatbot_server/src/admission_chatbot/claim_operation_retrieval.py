"""Feature-flagged retrieval for projected paper claims and approved operating knowledge.

The module does not mutate SQLite.  A release-build step prepares the required
tables before the runtime opens the KB in immutable read-only mode.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from admission_chatbot.concept_dictionary import load_medical_concepts, match_concepts


ELIGIBLE_ANSWER_MODES = {"direct", "supportive", "cautious"}
APPROVED_OPERATION_SOURCE_TYPES = {
    "hospital_internal",
    "hospital_program",
    "hospital_patient_education",
}
APPROVED_OPERATION_EVIDENCE_SOURCES = {"public_web", "operator_confirmed"}
CLAIM_ROUTES = {"medical_evidence", "patient_education", "trust_and_expectation"}
OPERATION_ROUTES = {
    "hospital_admin",
    "hospital_service",
    "hospital_program_unknown",
    "trust_and_expectation",
    "patient_education",
}
STOP_TERMS = {
    "알려줘",
    "알려주세요",
    "어떻게",
    "어떤",
    "있는지",
    "있고",
    "되는지",
    "환자",
    "환자들",
    "파킨슨",
    "파킨슨병",
    "정말",
    "진짜",
    "여러가지",
    "이루어지는지",
    "가능하다면",
    "도움이",
    "좋은",
    "좋아",
}


@dataclass(frozen=True)
class ClaimOperationCandidate:
    source_kind: str
    source_type: str
    source_table: str
    item_id: str
    title: str
    body: str | None
    snippet: str
    source_url: str | None
    score: int
    patient_answer_allowed: bool
    concept_ids: list[str] = field(default_factory=list)
    pmid: str | None = None
    doi: str | None = None
    pmcid: str | None = None
    publication_year: int | None = None
    study_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ClaimOperationRetrieval:
    claims: list[ClaimOperationCandidate]
    operations: list[ClaimOperationCandidate]

    @property
    def candidates(self) -> list[ClaimOperationCandidate]:
        return [*self.operations, *self.claims]


def retrieve_claim_operation_candidates(
    conn: sqlite3.Connection,
    question: str,
    *,
    route: str,
    batch_id: str,
    limit: int = 5,
) -> ClaimOperationRetrieval:
    """Return approved candidates only; caller decides whether feature flag is enabled."""
    if not batch_id or route in {"urgent_or_red_flag", "personal_medical_advice", "out_of_scope"}:
        return ClaimOperationRetrieval(claims=[], operations=[])

    claims = (
        retrieve_claims(conn, question, batch_id=batch_id, limit=limit)
        if route in CLAIM_ROUTES
        else []
    )
    operations = (
        retrieve_operations(conn, question, limit=limit)
        if route in OPERATION_ROUTES
        else []
    )
    # A general medical-evidence question must not treat hospital-program facts
    # as evidence of clinical effect merely because an exercise term overlaps.
    if (
        route == "patient_education"
        and claims
        and not has_hospital_context(question)
        and not has_operation_subject(question)
    ):
        operations = []
    return ClaimOperationRetrieval(claims=claims, operations=operations)


def retrieve_claims(
    conn: sqlite3.Connection,
    question: str,
    *,
    batch_id: str,
    limit: int,
) -> list[ClaimOperationCandidate]:
    if not table_exists(conn, "evidence_claims"):
        return []
    concept_ids = matched_concept_ids(question)
    terms = query_terms(question)
    rows = conn.execute(
        """
        SELECT ec.id, ec.claim_text, ec.claim_type, ec.answer_mode,
               ec.condition_concept_id, ec.intervention_concept_id,
               ec.patient_answer_allowed, ec.confidence, ec.metadata_json,
               ec.source_table, ec.source_row_id,
               p.title, p.pmid, p.doi, p.pmcid, p.publication_year, p.source_url
        FROM evidence_claims ec
        JOIN medical_papers p ON p.id = ec.paper_id
        WHERE ec.batch_id = ? AND ec.answer_mode IN ('direct', 'supportive', 'cautious')
        """,
        (batch_id,),
    ).fetchall()
    candidates: list[ClaimOperationCandidate] = []
    for row in rows:
        metadata = json_object(row["metadata_json"])
        searchable = " ".join(
            [
                str(row["claim_text"] or ""),
                str(row["title"] or ""),
                str(metadata.get("original_intervention") or ""),
            ]
        )
        lexical_score = lexical_score_for(searchable, terms)
        condition_match = str(row["condition_concept_id"] or "") in concept_ids
        intervention_match = str(row["intervention_concept_id"] or "") in concept_ids
        if not lexical_score and not intervention_match:
            continue
        score = lexical_score + (3 if condition_match else 0) + (3 if intervention_match else 0)
        answer_mode = str(row["answer_mode"])
        score += {"direct": 3, "supportive": 2, "cautious": 1}[answer_mode]
        candidate_concepts = [
            concept_id
            for concept_id in (row["condition_concept_id"], row["intervention_concept_id"])
            if concept_id
        ]
        candidates.append(
            ClaimOperationCandidate(
                source_kind="claim",
                source_type="evidence_claim",
                source_table="evidence_claims",
                item_id=str(row["id"]),
                title=str(row["title"]),
                body=str(row["claim_text"]),
                snippet=str(row["claim_text"])[:500],
                source_url=string_or_none(row["source_url"]),
                score=score,
                patient_answer_allowed=True,
                concept_ids=candidate_concepts,
                pmid=string_or_none(row["pmid"]),
                doi=string_or_none(row["doi"]),
                pmcid=string_or_none(row["pmcid"]),
                publication_year=int(row["publication_year"]) if row["publication_year"] is not None else None,
                study_type=string_or_none(metadata.get("study_type")),
                metadata={
                    **metadata,
                    "source_kind": "claim",
                    "answer_mode": answer_mode,
                    "claim_type": str(row["claim_type"]),
                    "claim_source_table": str(row["source_table"]),
                    "claim_source_row_id": str(row["source_row_id"]),
                    "claim_patient_answer_allowed": bool(row["patient_answer_allowed"]),
                    "claim_confidence": float(row["confidence"]),
                },
            )
        )
    return sorted(candidates, key=lambda item: (-item.score, item.title, item.item_id))[:limit]


def retrieve_operations(
    conn: sqlite3.Connection,
    question: str,
    *,
    limit: int,
) -> list[ClaimOperationCandidate]:
    if not table_exists(conn, "knowledge_items") or not table_exists(conn, "knowledge_sources"):
        return []
    placeholders = ", ".join("?" for _ in APPROVED_OPERATION_SOURCE_TYPES)
    rows = conn.execute(
        f"""
        SELECT ki.id, ki.title, ki.body, ki.source_url, ki.source_priority,
               ki.metadata_json, ks.source_type
        FROM knowledge_items ki
        JOIN knowledge_sources ks ON ks.source_id = ki.source_id
        WHERE ki.patient_answer_allowed = 1
          AND ks.source_type IN ({placeholders})
        """,
        tuple(sorted(APPROVED_OPERATION_SOURCE_TYPES)),
    ).fetchall()
    concept_ids = matched_concept_ids(question)
    terms = query_terms(question)
    candidates: list[ClaimOperationCandidate] = []
    for row in rows:
        metadata = json_object(row["metadata_json"])
        if not is_approved_operation(metadata):
            continue
        searchable = " ".join([str(row["title"] or ""), str(row["body"] or "")])
        lexical_score = lexical_score_for(searchable, terms)
        operation_concepts = item_concept_ids(conn, int(row["id"]))
        concept_score = len(set(operation_concepts).intersection(concept_ids)) * 2
        if not lexical_score:
            continue
        candidates.append(
            ClaimOperationCandidate(
                source_kind="operation",
                source_type=str(row["source_type"]),
                source_table="knowledge_items",
                item_id=str(row["id"]),
                title=str(row["title"]),
                body=string_or_none(row["body"]),
                snippet=str(row["body"] or "")[:500],
                source_url=string_or_none(row["source_url"]),
                score=(lexical_score * 100) + (concept_score * 10) + int(row["source_priority"] or 0),
                patient_answer_allowed=True,
                concept_ids=operation_concepts,
                metadata={
                    **metadata,
                    "source_kind": "operation",
                    "operation_evidence_source_type": metadata.get("evidence_source_type"),
                },
            )
        )
    return sorted(candidates, key=lambda item: (-item.score, item.title, item.item_id))[:limit]


def is_approved_operation(metadata: dict[str, Any]) -> bool:
    return bool(
        metadata.get("effective_patient_answer_allowed")
        and metadata.get("approved_by")
        and metadata.get("approved_at")
        and metadata.get("current_status") in {"active", "conditional"}
        and not metadata.get("needs_review")
        and not metadata.get("internal_only")
        and metadata.get("evidence_source_type") in APPROVED_OPERATION_EVIDENCE_SOURCES
    )


def item_concept_ids(conn: sqlite3.Connection, item_id: int) -> list[str]:
    rows = conn.execute(
        "SELECT concept_id FROM knowledge_item_concepts WHERE item_id = ? ORDER BY concept_id",
        (item_id,),
    ).fetchall()
    return [str(row["concept_id"]) for row in rows]


def matched_concept_ids(question: str) -> set[str]:
    return {
        match.concept_id
        for match in match_concepts(question, load_medical_concepts(), source="claim_operation_question")
    }


def query_terms(question: str) -> list[str]:
    terms: list[str] = []
    for token in re.findall(r"[0-9A-Za-z가-힣-]{2,}", question.lower()):
        if token in STOP_TERMS:
            continue
        terms.append(token)
        if len(token) >= 3:
            terms.append(token[:3])
        if len(token) >= 3 and re.fullmatch(r"[가-힣]+", token):
            terms.append(token[:-1])
    return list(dict.fromkeys(terms))


def lexical_score_for(searchable: str, terms: list[str]) -> int:
    normalized = normalize(searchable)
    return sum(1 for term in terms if normalize(term) in normalized)


def has_hospital_context(question: str) -> bool:
    normalized = normalize(question)
    return any(term in normalized for term in ("병원", "입원", "프로그램", "시설", "원무", "병동"))


def has_operation_subject(question: str) -> bool:
    normalized = normalize(question)
    return any(term in normalized for term in ("음식", "식이", "영양", "준비물", "퇴원", "사후관리", "가격", "비용"))


def table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def normalize(value: str) -> str:
    return re.sub(r"\s+", "", value).casefold()


def json_object(value: str | None) -> dict[str, Any]:
    try:
        parsed = json.loads(value or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def string_or_none(value: object) -> str | None:
    value = str(value or "").strip()
    return value or None
