from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ConceptCode:
    system: str
    code: str | None = None
    label: str | None = None
    version: str | None = None
    source_url: str | None = None


@dataclass(frozen=True)
class MedicalConcept:
    concept_id: str
    concept_type: str
    preferred_label_ko: str
    preferred_label_en: str
    aliases: list[str] = field(default_factory=list)
    pubmed_terms: list[str] = field(default_factory=list)
    patient_terms: list[str] = field(default_factory=list)
    codes: list[ConceptCode] = field(default_factory=list)

    @property
    def match_terms(self) -> list[str]:
        return dedupe(
            [
                self.preferred_label_ko,
                self.preferred_label_en,
                *self.aliases,
                *self.patient_terms,
                *strip_pubmed_syntax(self.pubmed_terms),
            ]
        )


@dataclass(frozen=True)
class ConceptMatch:
    concept_id: str
    concept_type: str
    role: str
    matched_text: str
    match_source: str


def load_medical_concepts(path: Path | None = None) -> list[MedicalConcept]:
    if path is None:
        path = Path(__file__).resolve().parents[2] / "configs" / "medical_concepts.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    concepts: list[MedicalConcept] = []
    for item in payload.get("concepts", []) or []:
        codes = [
            ConceptCode(
                system=str(code.get("system", "")),
                code=str(code["code"]) if code.get("code") is not None else None,
                label=str(code["label"]) if code.get("label") is not None else None,
                version=str(code["version"]) if code.get("version") is not None else None,
                source_url=str(code["source_url"]) if code.get("source_url") is not None else None,
            )
            for code in item.get("codes", []) or []
        ]
        concepts.append(
            MedicalConcept(
                concept_id=str(item["concept_id"]),
                concept_type=str(item["type"]),
                preferred_label_ko=str(item.get("preferred_label_ko", "")),
                preferred_label_en=str(item.get("preferred_label_en", "")),
                aliases=[str(value) for value in item.get("aliases", []) or []],
                pubmed_terms=[str(value) for value in item.get("pubmed_terms", []) or []],
                patient_terms=[str(value) for value in item.get("patient_terms", []) or []],
                codes=codes,
            )
        )
    return concepts


def sync_medical_concepts(conn: sqlite3.Connection, concepts: list[MedicalConcept]) -> None:
    now = datetime.now(UTC).isoformat()
    for concept in concepts:
        conn.execute(
            """
            INSERT INTO medical_concepts (
                concept_id, concept_type, preferred_label_ko, preferred_label_en,
                pubmed_terms_json, patient_terms_json, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(concept_id) DO UPDATE SET
                concept_type = excluded.concept_type,
                preferred_label_ko = excluded.preferred_label_ko,
                preferred_label_en = excluded.preferred_label_en,
                pubmed_terms_json = excluded.pubmed_terms_json,
                patient_terms_json = excluded.patient_terms_json,
                updated_at = excluded.updated_at
            """,
            (
                concept.concept_id,
                concept.concept_type,
                concept.preferred_label_ko,
                concept.preferred_label_en,
                json.dumps(concept.pubmed_terms, ensure_ascii=False),
                json.dumps(concept.patient_terms, ensure_ascii=False),
                now,
                now,
            ),
        )
        conn.execute("DELETE FROM concept_aliases WHERE concept_id = ?", (concept.concept_id,))
        seen_aliases: set[str] = set()
        for alias in dedupe([concept.preferred_label_ko, concept.preferred_label_en, *concept.aliases]):
            normalized_alias = normalize(alias)
            if normalized_alias in seen_aliases:
                continue
            seen_aliases.add(normalized_alias)
            conn.execute(
                """
                INSERT INTO concept_aliases (concept_id, alias, normalized_alias, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (concept.concept_id, alias, normalized_alias, now),
            )

        conn.execute("DELETE FROM concept_codes WHERE concept_id = ?", (concept.concept_id,))
        for code in concept.codes:
            conn.execute(
                """
                INSERT INTO concept_codes (
                    concept_id, system, version, code, label, source_url, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    concept.concept_id,
                    code.system,
                    code.version,
                    code.code,
                    code.label,
                    code.source_url,
                    now,
                ),
            )


def match_concepts(text: str, concepts: list[MedicalConcept], source: str = "text") -> list[ConceptMatch]:
    normalized_text = normalize(text)
    matches: list[ConceptMatch] = []
    for concept in concepts:
        for term in sorted(concept.match_terms, key=len, reverse=True):
            if not term:
                continue
            if term_matches(text, normalized_text, term):
                matches.append(
                    ConceptMatch(
                        concept_id=concept.concept_id,
                        concept_type=concept.concept_type,
                        role=role_for_type(concept.concept_type),
                        matched_text=term,
                        match_source=source,
                    )
                )
                break
    return matches


def term_matches(raw_text: str, normalized_text: str, term: str) -> bool:
    normalized_term = normalize(term)
    if not normalized_term:
        return False
    if is_short_korean_term(term):
        particle_or_boundary = r"(?=$|[^가-힣]|[은는이가을를에의과와도만])"
        return re.search(rf"(?<![가-힣]){re.escape(term)}{particle_or_boundary}", raw_text) is not None
    if is_short_ascii_term(term):
        return re.search(rf"(?<![0-9A-Za-z]){re.escape(term)}(?![0-9A-Za-z])", raw_text, re.IGNORECASE) is not None
    return normalized_term in normalized_text


def is_short_korean_term(term: str) -> bool:
    return len(term) <= 1 and re.fullmatch(r"[가-힣]+", term) is not None


def is_short_ascii_term(term: str) -> bool:
    return len(term.strip()) <= 3 and re.fullmatch(r"[0-9A-Za-z]+", term.strip()) is not None


def concepts_by_type(concepts: list[MedicalConcept], concept_type: str) -> list[MedicalConcept]:
    return [concept for concept in concepts if concept.concept_type == concept_type]


def concept_by_id(concepts: list[MedicalConcept], concept_id: str) -> MedicalConcept | None:
    for concept in concepts:
        if concept.concept_id == concept_id:
            return concept
    return None


def build_pubmed_or_query(terms: list[str]) -> str:
    return " OR ".join(terms)


def role_for_type(concept_type: str) -> str:
    return {
        "condition": "condition",
        "intervention": "intervention",
        "symptom": "outcome",
        "outcome": "outcome",
    }.get(concept_type, concept_type)


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def strip_pubmed_syntax(terms: list[str]) -> list[str]:
    output: list[str] = []
    for term in terms:
        cleaned = re.sub(r"\[[^\]]+\]", "", term)
        cleaned = cleaned.strip().strip('"')
        if cleaned:
            output.append(cleaned)
    return output


def dedupe(values: list[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = value.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            output.append(cleaned)
    return output


# Windows UTF-8 guard: keep the effective Korean boundary regex definitions at
# EOF so older mojibake definitions above cannot break one-character terms such
# as "침" in patient questions.


def term_matches(raw_text: str, normalized_text: str, term: str) -> bool:
    normalized_term = normalize(term)
    if not normalized_term:
        return False
    if is_short_korean_term(term):
        particle_or_boundary = r"(?=$|[^가-힣]|[은는이가을를에의과와도만])"
        return re.search(rf"(?<![가-힣]){re.escape(term)}{particle_or_boundary}", raw_text) is not None
    if is_short_ascii_term(term):
        return re.search(rf"(?<![0-9A-Za-z]){re.escape(term)}(?![0-9A-Za-z])", raw_text, re.IGNORECASE) is not None
    return normalized_term in normalized_text


def is_short_korean_term(term: str) -> bool:
    return len(term) <= 1 and re.fullmatch(r"[가-힣]+", term) is not None
