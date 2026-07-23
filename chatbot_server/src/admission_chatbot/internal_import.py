from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from admission_chatbot.concept_dictionary import MedicalConcept, concept_by_id, load_medical_concepts
from admission_chatbot.knowledge_graph import (
    SOURCE_PRIORITIES,
    replace_item_concepts,
    upsert_knowledge_item,
    upsert_knowledge_source,
)


REQUIRED_FIELDS = [
    "source_id",
    "document_type",
    "title",
    "body",
    "patient_answer_allowed",
    "needs_review",
    "internal_only",
    "source_file",
    "last_updated",
]

OPTIONAL_FIELDS = [
    "department",
    "doctor_name",
    "program_name",
    "approved_by",
    "approved_at",
    "current_status",
    "status_checked_by",
    "status_checked_at",
    "evidence_source_type",
    "source_section",
    "source_page",
    "answer_caution",
    "condition_concepts",
    "symptom_concepts",
    "intervention_concepts",
    "source_url",
    "notes",
]

INTERNAL_SOURCE_TYPES = {
    "hospital_internal",
    "hospital_program",
    "hospital_doctor_material",
    "hospital_patient_education",
}

CONCEPT_FIELD_ROLES = {
    "condition_concepts": "condition",
    "symptom_concepts": "outcome",
    "intervention_concepts": "intervention",
}

CURRENT_STATUS_VALUES = {"active", "inactive", "unknown", "conditional"}
PATIENT_ANSWER_STATUS_VALUES = {"active", "conditional"}


@dataclass(frozen=True)
class InternalKnowledgeRow:
    row_number: int
    values: dict[str, str]


@dataclass
class InternalImportResult:
    read_rows: int = 0
    imported_items: int = 0
    skipped_rows: int = 0
    needs_review_count: int = 0
    patient_answer_allowed_count: int = 0
    errors: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "read_rows": self.read_rows,
            "imported_items": self.imported_items,
            "skipped_rows": self.skipped_rows,
            "needs_review_count": self.needs_review_count,
            "patient_answer_allowed_count": self.patient_answer_allowed_count,
            "errors": self.errors,
        }


def load_internal_knowledge_rows(path: Path) -> list[InternalKnowledgeRow]:
    if path.suffix.lower() == ".csv":
        return load_csv_rows(path)
    if path.suffix.lower() == ".jsonl":
        return load_jsonl_rows(path)
    raise ValueError("Only .csv and .jsonl internal knowledge imports are supported.")


def load_csv_rows(path: Path) -> list[InternalKnowledgeRow]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return [
            InternalKnowledgeRow(
                row_number=index,
                values={key: normalize_cell(value) for key, value in dict(row).items() if key is not None},
            )
            for index, row in enumerate(reader, start=2)
        ]


def load_jsonl_rows(path: Path) -> list[InternalKnowledgeRow]:
    rows: list[InternalKnowledgeRow] = []
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            rows.append(
                InternalKnowledgeRow(
                    row_number=index,
                    values={str(key): normalize_cell(value) for key, value in payload.items()},
                )
            )
    return rows


def import_internal_knowledge(
    conn: sqlite3.Connection | None,
    rows: list[InternalKnowledgeRow],
    concepts: list[MedicalConcept] | None = None,
    dry_run: bool = False,
) -> InternalImportResult:
    concepts = concepts or load_medical_concepts()
    result = InternalImportResult(read_rows=len(rows))
    for row in rows:
        validation_errors = validate_internal_row(row, concepts)
        if validation_errors:
            result.skipped_rows += 1
            for error in validation_errors:
                result.errors.append({"row": row.row_number, "error": error})
            continue
        values = row.values
        needs_review = parse_bool(values["needs_review"])
        internal_only = parse_bool(values["internal_only"])
        approved_by = values.get("approved_by", "")
        approved_at = values.get("approved_at", "")
        current_status = normalize_current_status(values.get("current_status"))
        requested_patient_answer = parse_bool(values["patient_answer_allowed"])
        effective_patient_answer = bool(
            requested_patient_answer
            and current_status in PATIENT_ANSWER_STATUS_VALUES
            and not needs_review
            and not internal_only
            and approved_by
            and approved_at
        )
        if needs_review:
            result.needs_review_count += 1
        if effective_patient_answer:
            result.patient_answer_allowed_count += 1
        if not dry_run:
            if conn is None:
                raise ValueError("conn is required when dry_run is false.")
            upsert_internal_knowledge_row(conn, row, concepts, effective_patient_answer)
        result.imported_items += 1
    return result


def validate_internal_row(row: InternalKnowledgeRow, concepts: list[MedicalConcept]) -> list[str]:
    values = row.values
    errors: list[str] = []
    for field_name in REQUIRED_FIELDS:
        if not values.get(field_name, "").strip():
            errors.append(f"missing_required_field:{field_name}")
    document_type = values.get("document_type", "")
    if document_type and document_type not in INTERNAL_SOURCE_TYPES:
        errors.append(f"unsupported_document_type:{document_type}")
    current_status = normalize_current_status(values.get("current_status"))
    if current_status not in CURRENT_STATUS_VALUES:
        errors.append(f"unsupported_current_status:{current_status}")
    for bool_field in ["patient_answer_allowed", "needs_review", "internal_only"]:
        if values.get(bool_field, "") and values[bool_field].lower() not in {"true", "false", "1", "0", "yes", "no", "y", "n"}:
            errors.append(f"invalid_boolean:{bool_field}")
    known_ids = {concept.concept_id for concept in concepts}
    for field_name in CONCEPT_FIELD_ROLES:
        for concept_id in split_concept_ids(values.get(field_name, "")):
            if concept_id not in known_ids:
                errors.append(f"unknown_concept:{concept_id}")
    source_url = values.get("source_url", "").strip()
    if source_url and not is_http_url(source_url):
        errors.append("invalid_source_url")
    return errors


def is_http_url(value: str) -> bool:
    parsed = urlparse(value.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def upsert_internal_knowledge_row(
    conn: sqlite3.Connection,
    row: InternalKnowledgeRow,
    concepts: list[MedicalConcept],
    effective_patient_answer: bool,
) -> int:
    values = row.values
    document_type = values["document_type"]
    priority = SOURCE_PRIORITIES[document_type]
    source_id = kg_source_id(values)
    upsert_knowledge_source(
        conn,
        source_id=source_id,
        source_type=document_type,
        display_name=display_name_for_source(values),
        priority=priority,
        base_url=values.get("source_url") or None,
        metadata=internal_metadata(values),
    )
    source_record_id = build_source_record_id(values)
    item_id = upsert_knowledge_item(
        conn,
        source_id=source_id,
        item_type=document_type,
        source_record_id=source_record_id,
        title=values["title"],
        body=values["body"],
        source_url=values.get("source_url") or None,
        source_priority=priority,
        patient_answer_allowed=effective_patient_answer,
        metadata={
            **internal_metadata(values),
            "requested_patient_answer_allowed": parse_bool(values["patient_answer_allowed"]),
            "effective_patient_answer_allowed": effective_patient_answer,
        },
    )
    replace_item_concepts(conn, item_id, concept_links_from_row(values, concepts))
    return item_id


def concept_links_from_row(values: dict[str, str], concepts: list[MedicalConcept]) -> list[dict[str, Any]]:
    links: list[dict[str, Any]] = []
    for field_name, role in CONCEPT_FIELD_ROLES.items():
        for concept_id in split_concept_ids(values.get(field_name, "")):
            concept = concept_by_id(concepts, concept_id)
            if concept is None:
                continue
            links.append(
                {
                    "concept_id": concept.concept_id,
                    "role": role,
                    "match_source": field_name,
                    "weight": 1,
                }
            )
    return links


def internal_metadata(values: dict[str, str]) -> dict[str, Any]:
    return {
        "source_id": values.get("source_id"),
        "source_file": values.get("source_file"),
        "document_type": values.get("document_type"),
        "department": values.get("department"),
        "doctor_name": values.get("doctor_name"),
        "program_name": values.get("program_name"),
        "approved_by": values.get("approved_by"),
        "approved_at": values.get("approved_at"),
        "current_status": normalize_current_status(values.get("current_status")),
        "status_checked_by": values.get("status_checked_by"),
        "status_checked_at": values.get("status_checked_at"),
        "evidence_source_type": values.get("evidence_source_type"),
        "source_section": values.get("source_section"),
        "source_page": values.get("source_page"),
        "answer_caution": values.get("answer_caution"),
        "last_updated": values.get("last_updated"),
        "needs_review": parse_bool(values.get("needs_review", "false")),
        "internal_only": parse_bool(values.get("internal_only", "false")),
        "notes": values.get("notes"),
    }


def display_name_for_source(values: dict[str, str]) -> str:
    for key in ["program_name", "department", "source_file", "source_id"]:
        if values.get(key):
            return values[key]
    return values["source_id"]


def build_source_record_id(values: dict[str, str]) -> str:
    return normalize_key(f"{values['source_id']}:{values['document_type']}:{values['title']}")


def kg_source_id(values: dict[str, str]) -> str:
    return normalize_key(f"{values['source_id']}:{values['document_type']}")


def split_concept_ids(value: str) -> list[str]:
    return [part.strip() for part in re.split(r"[;,|]", value or "") if part.strip()]


def parse_bool(value: str | bool | int | None) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    return str(value or "").strip().lower() in {"true", "1", "yes", "y"}


def normalize_current_status(value: str | None) -> str:
    status = str(value or "unknown").strip().lower()
    return status or "unknown"


def normalize_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ";".join(str(item).strip() for item in value)
    return str(value).strip()


def normalize_key(value: str) -> str:
    readable = re.sub(r"[^0-9A-Za-z.:-]+", "_", value.strip()).strip("_").lower()
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]
    if readable:
        return f"{readable}:{digest}"
    return digest
