"""Shared, non-runtime helpers for the SCI_Paper evidence-claim shadow PoC."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_TABLE = "SCI_Paper"
ANSWER_MODE_BY_USE_CATEGORY = {
    "patient_answer": "direct",
    "supporting_reference": "supportive",
    "review_required": "cautious",
    "excluded": "exclude",
}
HARD_EXCLUSION_REASONS = {
    "preclinical_or_animal_study",
    "missing_abstract",
    "retracted_publication",
    "excluded_study_type:study_protocol",
    "excluded_study_type:case_report",
}


class ComponentLengthMismatch(ValueError):
    """Raised when a staged source row cannot be safely split into card components."""


@dataclass(frozen=True)
class StagedComponent:
    evidence_card_id: int
    original_intervention: str
    source_use_category: str


@dataclass(frozen=True)
class CardPolicy:
    paper_id: int
    evidence_card_id: int
    use_category: str
    answer_mode: str
    answer_mode_reason: str
    condition_concept_id: str | None
    intervention_concept_id: str | None
    condition_concept_ids: list[str]
    intervention_concept_ids: list[str]
    exclusion_reasons: list[str]
    quality_flags: list[str]
    intervention_mapping_source: str


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).casefold()


def split_pipe(value: str | None) -> list[str]:
    return [item.strip() for item in str(value or "").split("|") if item.strip()]


def split_staged_components(row: sqlite3.Row | dict[str, Any]) -> list[StagedComponent]:
    card_ids = split_pipe(row["evidence_card_ids"])
    interventions = split_pipe(row["intervention"])
    use_categories = split_pipe(row["use_categories"])
    lengths = (len(card_ids), len(interventions), len(use_categories))
    if not card_ids or len(set(lengths)) != 1:
        source_index = row["source_csv_row_index"]
        raise ComponentLengthMismatch(
            f"source_csv_row_index={source_index}: evidence_card_ids/intervention/use_categories lengths={lengths}"
        )
    components: list[StagedComponent] = []
    for raw_card_id, intervention, use_category in zip(card_ids, interventions, use_categories, strict=True):
        try:
            card_id = int(raw_card_id)
        except ValueError as exc:
            raise ComponentLengthMismatch(
                f"source_csv_row_index={row['source_csv_row_index']}: invalid evidence_card_id={raw_card_id!r}"
            ) from exc
        components.append(
            StagedComponent(card_id, intervention, use_category))
    return components


def stable_claim_hash(claim_text: str, evidence_card_id: int, claim_type: str, answer_mode: str) -> str:
    payload = "\x1f".join(
        [normalize_text(claim_text), str(evidence_card_id), claim_type.strip(), answer_mode.strip()]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def safe_json_list(value: str | None) -> list[str]:
    try:
        decoded = json.loads(value or "[]")
    except json.JSONDecodeError:
        return []
    return [str(item) for item in decoded] if isinstance(decoded, list) else []


def ensure_claim_schema(conn: sqlite3.Connection) -> None:
    """Create only PoC tables and indexes; runtime schema is deliberately untouched."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS evidence_claims (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          paper_id INTEGER NOT NULL,
          evidence_card_id INTEGER,
          claim_type TEXT NOT NULL CHECK(claim_type IN ('summary', 'mechanism', 'clinical_effect', 'limitation')),
          claim_text TEXT NOT NULL,
          condition_concept_id TEXT,
          intervention_concept_id TEXT,
          answer_mode TEXT NOT NULL CHECK(answer_mode IN ('direct', 'supportive', 'cautious', 'exclude')),
          source_table TEXT NOT NULL,
          source_row_id TEXT NOT NULL,
          generated_by TEXT NOT NULL CHECK(generated_by IN ('rule', 'llm', 'human')),
          patient_answer_allowed INTEGER NOT NULL DEFAULT 0 CHECK(patient_answer_allowed IN (0, 1)),
          confidence REAL NOT NULL DEFAULT 1.0,
          metadata_json TEXT NOT NULL DEFAULT '{}',
          claim_hash TEXT NOT NULL,
          batch_id TEXT,
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL,
          FOREIGN KEY (paper_id) REFERENCES medical_papers(id) ON DELETE CASCADE,
          FOREIGN KEY (evidence_card_id) REFERENCES evidence_cards(id) ON DELETE CASCADE,
          UNIQUE(source_table, source_row_id, claim_hash)
        );

        CREATE INDEX IF NOT EXISTS idx_evidence_claims_answer_mode_intervention
          ON evidence_claims(answer_mode, intervention_concept_id);
        CREATE INDEX IF NOT EXISTS idx_evidence_claims_condition_intervention
          ON evidence_claims(condition_concept_id, intervention_concept_id);
        CREATE INDEX IF NOT EXISTS idx_evidence_claims_paper ON evidence_claims(paper_id);
        CREATE INDEX IF NOT EXISTS idx_evidence_claims_card ON evidence_claims(evidence_card_id);
        """
    )


def load_intervention_aliases(path: Path | None = None) -> dict[str, list[str]]:
    path = path or PROJECT_ROOT / "configs" / "medical_concepts.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    aliases: dict[str, list[str]] = {}
    for concept in payload.get("concepts", []):
        if concept.get("type") != "intervention":
            continue
        concept_id = str(concept["concept_id"])
        values = [
            concept.get("preferred_label_ko", ""),
            concept.get("preferred_label_en", ""),
            *(concept.get("aliases", []) or []),
            *(concept.get("patient_terms", []) or []),
        ]
        for value in values:
            normalized = normalize_text(str(value))
            if normalized:
                aliases.setdefault(normalized, []).append(concept_id)
    return aliases


def fallback_intervention_concept(term: str, aliases: dict[str, list[str]]) -> str | None:
    candidates = aliases.get(normalize_text(term), [])
    return sorted(set(candidates))[0] if candidates else None


def card_policy(
    conn: sqlite3.Connection,
    *,
    source_paper_id: int,
    source_pmid: str | None,
    component: StagedComponent,
    aliases: dict[str, list[str]],
) -> CardPolicy:
    card = conn.execute(
        """
        SELECT c.id, c.paper_id, c.use_category, c.exclusion_reasons_json, c.quality_flags_json,
               p.pmid, p.article_type
        FROM evidence_cards c
        JOIN medical_papers p ON p.id = c.paper_id
        WHERE c.id = ?
        """,
        (component.evidence_card_id,),
    ).fetchone()
    if card is None:
        raise ValueError(f"evidence_card_id={component.evidence_card_id} does not exist")
    if int(card["paper_id"]) != int(source_paper_id):
        raise ValueError(
            f"evidence_card_id={component.evidence_card_id} belongs to paper_id={card['paper_id']}, "
            f"not staged paper_id={source_paper_id}"
        )
    if source_pmid and str(card["pmid"] or "") != str(source_pmid):
        raise ValueError(
            f"evidence_card_id={component.evidence_card_id} PMID={card['pmid']} does not match staged PMID={source_pmid}"
        )

    concept_rows = conn.execute(
        """
        SELECT concept_id, role
        FROM evidence_card_concepts
        WHERE evidence_card_id = ?
        ORDER BY role, concept_id
        """,
        (component.evidence_card_id,),
    ).fetchall()
    condition_ids = [str(row["concept_id"]) for row in concept_rows if row["role"] == "condition"]
    intervention_ids = [str(row["concept_id"]) for row in concept_rows if row["role"] == "intervention"]
    intervention_mapping_source = "evidence_card_concepts"
    if not intervention_ids:
        fallback = fallback_intervention_concept(component.original_intervention, aliases)
        if fallback:
            intervention_ids = [fallback]
            intervention_mapping_source = "medical_concepts_alias"
        else:
            intervention_mapping_source = "unmapped"

    exclusion_reasons = safe_json_list(card["exclusion_reasons_json"])
    quality_flags = safe_json_list(card["quality_flags_json"])
    use_category = str(card["use_category"] or "excluded")
    answer_mode = ANSWER_MODE_BY_USE_CATEGORY.get(use_category, "exclude")
    reasons: list[str] = [f"sqlite_use_category:{use_category}"]
    if component.source_use_category != use_category:
        reasons.append(f"source_category_mismatch:{component.source_use_category}")
    hard_reasons = set(exclusion_reasons).intersection(HARD_EXCLUSION_REASONS)
    if "excluded_study_type:unknown" in exclusion_reasons:
        hard_reasons.add("excluded_study_type:unknown")
    if "retracted publication" in str(card["article_type"] or "").casefold():
        hard_reasons.add("article_type:retracted_publication")
    if hard_reasons:
        answer_mode = "exclude"
        reasons.extend(sorted(hard_reasons))

    return CardPolicy(
        paper_id=int(card["paper_id"]),
        evidence_card_id=int(card["id"]),
        use_category=use_category,
        answer_mode=answer_mode,
        answer_mode_reason=";".join(reasons),
        condition_concept_id=preferred_condition_concept(condition_ids),
        intervention_concept_id=intervention_ids[0] if intervention_ids else None,
        condition_concept_ids=condition_ids,
        intervention_concept_ids=intervention_ids,
        exclusion_reasons=exclusion_reasons,
        quality_flags=quality_flags,
        intervention_mapping_source=intervention_mapping_source,
    )


def preferred_condition_concept(ids: list[str]) -> str | None:
    if "parkinson_disease" in ids:
        return "parkinson_disease"
    return ids[0] if ids else None


def claim_fields(row: sqlite3.Row | dict[str, Any]) -> list[tuple[str, str]]:
    fields = [
        ("summary", row["summary_sentence"]),
        ("mechanism", row["mechanism_sentence"]),
        ("clinical_effect", row["clinical_effect_sentence"]),
    ]
    return [(claim_type, str(text).strip()) for claim_type, text in fields if text and str(text).strip()]


def upsert_claim(
    conn: sqlite3.Connection,
    *,
    policy: CardPolicy,
    claim_type: str,
    claim_text: str,
    source_row_id: str,
    batch_id: str,
    metadata: dict[str, Any],
) -> str:
    now = utc_now()
    claim_hash = stable_claim_hash(claim_text, policy.evidence_card_id, claim_type, policy.answer_mode)
    existing_rows = conn.execute(
        """
        SELECT id, claim_hash FROM evidence_claims
        WHERE source_table = ? AND source_row_id = ?
        """,
        (SOURCE_TABLE, source_row_id),
    ).fetchall()
    # claim_hash intentionally includes answer_mode.  Remove a stale variant when
    # the card policy changes, so this projection remains one claim per source row.
    conn.execute(
        """
        DELETE FROM evidence_claims
        WHERE source_table = ? AND source_row_id = ? AND claim_hash != ?
        """,
        (SOURCE_TABLE, source_row_id, claim_hash),
    )
    conn.execute(
        """
        INSERT INTO evidence_claims (
          paper_id, evidence_card_id, claim_type, claim_text, condition_concept_id,
          intervention_concept_id, answer_mode, source_table, source_row_id, generated_by,
          patient_answer_allowed, confidence, metadata_json, claim_hash, batch_id, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'rule', ?, 1.0, ?, ?, ?, ?, ?)
        ON CONFLICT(source_table, source_row_id, claim_hash) DO UPDATE SET
          paper_id = excluded.paper_id,
          evidence_card_id = excluded.evidence_card_id,
          claim_text = excluded.claim_text,
          condition_concept_id = excluded.condition_concept_id,
          intervention_concept_id = excluded.intervention_concept_id,
          answer_mode = excluded.answer_mode,
          patient_answer_allowed = excluded.patient_answer_allowed,
          confidence = excluded.confidence,
          metadata_json = excluded.metadata_json,
          batch_id = excluded.batch_id,
          updated_at = excluded.updated_at
        """,
        (
            policy.paper_id,
            policy.evidence_card_id,
            claim_type,
            claim_text,
            policy.condition_concept_id,
            policy.intervention_concept_id,
            policy.answer_mode,
            SOURCE_TABLE,
            source_row_id,
            0 if policy.answer_mode == "exclude" else 1,
            json.dumps(metadata, ensure_ascii=False, sort_keys=True),
            claim_hash,
            batch_id,
            now,
            now,
        ),
    )
    return "updated" if existing_rows else "inserted"
