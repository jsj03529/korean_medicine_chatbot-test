from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime

from admission_chatbot.concept_dictionary import (
    MedicalConcept,
    load_medical_concepts,
    match_concepts,
    role_for_type,
    sync_medical_concepts,
)
from admission_chatbot.medical_evidence import is_retracted_publication
from admission_chatbot.pubmed_client import PubMedPaper


SOURCE_PRIORITIES = {
    "hospital_internal": 100,
    "hospital_program": 100,
    "hospital_doctor_paper": 90,
    "hospital_doctor_material": 90,
    "hospital_patient_education": 85,
    "guideline": 80,
    "textbook": 70,
    "systematic_review": 60,
    "rct": 50,
    "supporting_reference": 30,
    "hospital_public": 20,
    "review_required": 10,
    "excluded": 0,
    "concept_dictionary": 0,
}


@dataclass(frozen=True)
class KnowledgeCandidate:
    item_id: int
    source_id: str
    source_type: str
    item_type: str
    title: str
    body: str | None
    source_url: str | None
    source_priority: int
    patient_answer_allowed: bool
    metadata: dict
    matched_concept_ids: list[str] = field(default_factory=list)
    score: int = 0


def sync_concepts_to_kg(conn: sqlite3.Connection, concepts: list[MedicalConcept]) -> int:
    sync_medical_concepts(conn, concepts)
    upsert_knowledge_source(
        conn,
        source_id="concept_dictionary",
        source_type="concept_dictionary",
        display_name="Medical Concept Dictionary",
        priority=SOURCE_PRIORITIES["concept_dictionary"],
        base_url=None,
        metadata={"purpose": "KG concept seed"},
    )
    count = 0
    for concept in concepts:
        item_id = upsert_knowledge_item(
            conn,
            source_id="concept_dictionary",
            item_type="concept",
            source_record_id=concept.concept_id,
            title=concept.preferred_label_ko or concept.preferred_label_en,
            body=concept.preferred_label_en,
            source_url=None,
            source_priority=SOURCE_PRIORITIES["concept_dictionary"],
            patient_answer_allowed=False,
            metadata={
                "concept_id": concept.concept_id,
                "concept_type": concept.concept_type,
                "aliases": concept.aliases,
            },
        )
        replace_item_concepts(
            conn,
            item_id,
            [
                {
                    "concept_id": concept.concept_id,
                    "role": role_for_type(concept.concept_type),
                    "match_source": "concept_dictionary",
                    "weight": 1,
                }
            ],
        )
        count += 1
    return count


def sync_evidence_cards_to_knowledge_items(conn: sqlite3.Connection) -> int:
    conn.execute(
        """
        DELETE FROM knowledge_relationships
        WHERE evidence_item_id IN (
            SELECT id FROM knowledge_items WHERE item_type = 'evidence_card'
        )
        OR evidence_item_id IS NULL
        """
    )
    conn.execute("DELETE FROM knowledge_items WHERE item_type = 'evidence_card'")
    rows = conn.execute(
        """
        SELECT
            c.id AS card_id,
            c.paper_id,
            c.condition,
            c.intervention,
            c.study_type,
            c.ebm_level,
            c.evidence_score,
            c.summary,
            c.limitations,
            c.answer_allowed,
            c.use_category,
            c.quality_flags_json,
            c.exclusion_reasons_json,
            c.policy_version,
            p.title,
            p.abstract,
            p.publication_year,
            p.article_type,
            p.pmid,
            p.doi,
            p.pmcid,
            p.source_url
        FROM evidence_cards c
        JOIN medical_papers p ON p.id = c.paper_id
        """
    ).fetchall()
    for row in rows:
        source = source_for_evidence_card(row)
        upsert_knowledge_source(conn, **source)
        metadata = {
            "card_id": row["card_id"],
            "paper_id": row["paper_id"],
            "condition": row["condition"],
            "intervention": row["intervention"],
            "study_type": row["study_type"],
            "ebm_level": row["ebm_level"],
            "evidence_score": row["evidence_score"],
            "use_category": row["use_category"],
            "quality_flags": json.loads(row["quality_flags_json"] or "[]"),
            "exclusion_reasons": json.loads(row["exclusion_reasons_json"] or "[]"),
            "policy_version": row["policy_version"],
            "pmid": row["pmid"],
            "doi": row["doi"],
            "pmcid": row["pmcid"],
            "publication_year": row["publication_year"],
            "article_type": row["article_type"],
        }
        patient_answer_allowed = bool(row["answer_allowed"] and row["use_category"] == "patient_answer")
        if is_retracted_evidence_row(row):
            patient_answer_allowed = False
        item_id = upsert_knowledge_item(
            conn,
            source_id=source["source_id"],
            item_type="evidence_card",
            source_record_id=f"evidence_card:{row['card_id']}",
            title=row["title"],
            body=row["abstract"] or row["summary"],
            source_url=row["source_url"],
            source_priority=source["priority"],
            patient_answer_allowed=patient_answer_allowed,
            metadata=metadata,
        )
        concept_links = [
            {
                "concept_id": concept_row["concept_id"],
                "role": concept_row["role"],
                "match_source": concept_row["match_source"],
                "weight": 1,
            }
            for concept_row in conn.execute(
                """
                SELECT concept_id, role, match_source
                FROM evidence_card_concepts
                WHERE evidence_card_id = ?
                """,
                (row["card_id"],),
            ).fetchall()
        ]
        replace_item_concepts(conn, item_id, concept_links)
        replace_evidence_relationships(conn, item_id, concept_links)
    return len(rows)


def search_knowledge_candidates(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 10,
    patient_answer_only: bool = True,
) -> list[KnowledgeCandidate]:
    concepts = load_medical_concepts()
    matches = match_concepts(query, concepts, source="question")
    requested_ids = {match.concept_id for match in matches}
    requested_by_role: dict[str, set[str]] = {}
    for match in matches:
        requested_by_role.setdefault(match.role, set()).add(match.concept_id)
    if not requested_ids:
        return []

    where = ["kic.concept_id IN ({})".format(",".join("?" for _ in requested_ids))]
    params: list[str | int] = list(requested_ids)
    if patient_answer_only:
        where.append("ki.patient_answer_allowed = 1")
    params.append(max(limit * 20, limit))

    rows = conn.execute(
        f"""
        SELECT
            ki.id AS item_id,
            ki.source_id,
            ks.source_type,
            ki.item_type,
            ki.title,
            ki.body,
            ki.source_url,
            ki.source_priority,
            ki.patient_answer_allowed,
            ki.metadata_json,
            COUNT(DISTINCT kic.concept_id) AS score,
            GROUP_CONCAT(DISTINCT kic.concept_id) AS matched_concept_ids
        FROM knowledge_items ki
        JOIN knowledge_sources ks ON ks.source_id = ki.source_id
        JOIN knowledge_item_concepts kic ON kic.item_id = ki.id
        WHERE {' AND '.join(where)}
        GROUP BY ki.id
        ORDER BY ki.patient_answer_allowed DESC, score DESC, ki.source_priority DESC, ki.id DESC
        LIMIT ?
        """,
        tuple(params),
    ).fetchall()
    candidates: list[KnowledgeCandidate] = []
    for row in rows:
        item_concepts_by_role = get_item_concepts_by_role(conn, int(row["item_id"]))
        if not item_satisfies_requested_roles(item_concepts_by_role, requested_by_role):
            continue
        candidates.append(row_to_candidate(row))
        if len(candidates) >= limit:
            break
    return candidates


def upsert_knowledge_source(
    conn: sqlite3.Connection,
    *,
    source_id: str,
    source_type: str,
    display_name: str,
    priority: int,
    base_url: str | None = None,
    metadata: dict | None = None,
) -> None:
    now = datetime.now(UTC).isoformat()
    conn.execute(
        """
        INSERT INTO knowledge_sources (
            source_id, source_type, display_name, priority, base_url,
            metadata_json, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(source_id) DO UPDATE SET
            source_type = excluded.source_type,
            display_name = excluded.display_name,
            priority = excluded.priority,
            base_url = excluded.base_url,
            metadata_json = excluded.metadata_json,
            updated_at = excluded.updated_at
        """,
        (
            source_id,
            source_type,
            display_name,
            priority,
            base_url,
            json.dumps(metadata or {}, ensure_ascii=False),
            now,
            now,
        ),
    )


def upsert_knowledge_item(
    conn: sqlite3.Connection,
    *,
    source_id: str,
    item_type: str,
    source_record_id: str,
    title: str,
    body: str | None,
    source_url: str | None,
    source_priority: int,
    patient_answer_allowed: bool,
    metadata: dict | None = None,
) -> int:
    now = datetime.now(UTC).isoformat()
    conn.execute(
        """
        INSERT INTO knowledge_items (
            source_id, item_type, source_record_id, title, body, source_url,
            source_priority, patient_answer_allowed, metadata_json, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(source_id, item_type, source_record_id) DO UPDATE SET
            title = excluded.title,
            body = excluded.body,
            source_url = excluded.source_url,
            source_priority = excluded.source_priority,
            patient_answer_allowed = excluded.patient_answer_allowed,
            metadata_json = excluded.metadata_json,
            updated_at = excluded.updated_at
        """,
        (
            source_id,
            item_type,
            source_record_id,
            title,
            body,
            source_url,
            source_priority,
            1 if patient_answer_allowed else 0,
            json.dumps(metadata or {}, ensure_ascii=False),
            now,
            now,
        ),
    )
    row = conn.execute(
        """
        SELECT id FROM knowledge_items
        WHERE source_id = ? AND item_type = ? AND source_record_id = ?
        """,
        (source_id, item_type, source_record_id),
    ).fetchone()
    if row is None:
        raise RuntimeError("Failed to upsert knowledge item.")
    return int(row["id"])


def replace_item_concepts(conn: sqlite3.Connection, item_id: int, concept_links: list[dict]) -> None:
    now = datetime.now(UTC).isoformat()
    conn.execute("DELETE FROM knowledge_item_concepts WHERE item_id = ?", (item_id,))
    seen: set[tuple[str, str]] = set()
    for link in concept_links:
        key = (str(link["concept_id"]), str(link["role"]))
        if key in seen:
            continue
        seen.add(key)
        conn.execute(
            """
            INSERT INTO knowledge_item_concepts (
                item_id, concept_id, role, match_source, weight, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                item_id,
                link["concept_id"],
                link["role"],
                link.get("match_source", "sync"),
                int(link.get("weight", 1)),
                now,
            ),
        )


def get_item_concepts_by_role(conn: sqlite3.Connection, item_id: int) -> dict[str, set[str]]:
    grouped: dict[str, set[str]] = {}
    for row in conn.execute(
        "SELECT concept_id, role FROM knowledge_item_concepts WHERE item_id = ?",
        (item_id,),
    ).fetchall():
        grouped.setdefault(row["role"], set()).add(row["concept_id"])
    return grouped


def item_satisfies_requested_roles(
    item_concepts_by_role: dict[str, set[str]],
    requested_by_role: dict[str, set[str]],
) -> bool:
    for role, requested_ids in requested_by_role.items():
        if requested_ids and not item_concepts_by_role.get(role, set()).intersection(requested_ids):
            return False
    return True


def replace_evidence_relationships(conn: sqlite3.Connection, item_id: int, concept_links: list[dict]) -> None:
    conn.execute("DELETE FROM knowledge_relationships WHERE evidence_item_id = ?", (item_id,))
    conditions = {link["concept_id"] for link in concept_links if link["role"] == "condition"}
    interventions = {link["concept_id"] for link in concept_links if link["role"] == "intervention"}
    outcomes = {link["concept_id"] for link in concept_links if link["role"] == "outcome"}
    for intervention_id in interventions:
        for condition_id in conditions:
            upsert_relationship(
                conn,
                subject_type="concept",
                subject_id=intervention_id,
                predicate="intervention_has_evidence_for_condition",
                object_type="concept",
                object_id=condition_id,
                evidence_item_id=item_id,
            )
        for outcome_id in outcomes:
            upsert_relationship(
                conn,
                subject_type="concept",
                subject_id=intervention_id,
                predicate="intervention_has_evidence_for_outcome",
                object_type="concept",
                object_id=outcome_id,
                evidence_item_id=item_id,
            )


def upsert_relationship(
    conn: sqlite3.Connection,
    *,
    subject_type: str,
    subject_id: str,
    predicate: str,
    object_type: str,
    object_id: str,
    evidence_item_id: int | None,
    confidence: float = 1.0,
    metadata: dict | None = None,
) -> None:
    now = datetime.now(UTC).isoformat()
    conn.execute(
        """
        INSERT INTO knowledge_relationships (
            subject_type, subject_id, predicate, object_type, object_id,
            evidence_item_id, confidence, metadata_json, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(subject_type, subject_id, predicate, object_type, object_id, evidence_item_id)
        DO UPDATE SET
            confidence = excluded.confidence,
            metadata_json = excluded.metadata_json
        """,
        (
            subject_type,
            subject_id,
            predicate,
            object_type,
            object_id,
            evidence_item_id,
            confidence,
            json.dumps(metadata or {}, ensure_ascii=False),
            now,
        ),
    )


def source_for_evidence_card(row: sqlite3.Row) -> dict:
    if is_retracted_evidence_row(row):
        return {
            "source_id": "pubmed_excluded",
            "source_type": "excluded",
            "display_name": "PubMed excluded evidence",
            "priority": SOURCE_PRIORITIES["excluded"],
            "base_url": "https://pubmed.ncbi.nlm.nih.gov/",
            "metadata": {"source_name": "pubmed"},
        }
    use_category = str(row["use_category"])
    study_type = str(row["study_type"])
    if use_category == "patient_answer" and study_type == "systematic_review_or_meta_analysis":
        source_type = "systematic_review"
        source_id = "pubmed_systematic_review"
        display_name = "PubMed systematic review/meta-analysis"
    elif use_category == "patient_answer" and study_type == "randomized_controlled_trial":
        source_type = "rct"
        source_id = "pubmed_rct"
        display_name = "PubMed randomized controlled trial"
    elif use_category == "supporting_reference":
        source_type = "supporting_reference"
        source_id = "pubmed_supporting_reference"
        display_name = "PubMed supporting reference"
    elif use_category == "review_required":
        source_type = "review_required"
        source_id = "pubmed_review_required"
        display_name = "PubMed review-required evidence"
    else:
        source_type = "excluded"
        source_id = "pubmed_excluded"
        display_name = "PubMed excluded evidence"
    return {
        "source_id": source_id,
        "source_type": source_type,
        "display_name": display_name,
        "priority": SOURCE_PRIORITIES[source_type],
        "base_url": "https://pubmed.ncbi.nlm.nih.gov/",
        "metadata": {"source_name": "pubmed"},
    }


def is_retracted_evidence_row(row: sqlite3.Row) -> bool:
    paper = PubMedPaper(
        pmid=row["pmid"],
        doi=row["doi"],
        pmcid=row["pmcid"],
        title=row["title"],
        abstract=row["abstract"],
        journal_title=None,
        publication_year=row["publication_year"],
        article_type=row["article_type"],
        source_url=row["source_url"],
    )
    return is_retracted_publication(paper)


def row_to_candidate(row: sqlite3.Row) -> KnowledgeCandidate:
    concept_ids = str(row["matched_concept_ids"] or "")
    return KnowledgeCandidate(
        item_id=int(row["item_id"]),
        source_id=row["source_id"],
        source_type=row["source_type"],
        item_type=row["item_type"],
        title=row["title"],
        body=row["body"],
        source_url=row["source_url"],
        source_priority=int(row["source_priority"]),
        patient_answer_allowed=bool(row["patient_answer_allowed"]),
        metadata=json.loads(row["metadata_json"] or "{}"),
        matched_concept_ids=[value for value in concept_ids.split(",") if value],
        score=int(row["score"]),
    )
