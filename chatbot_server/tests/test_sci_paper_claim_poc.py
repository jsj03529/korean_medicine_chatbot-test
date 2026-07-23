from __future__ import annotations

import sqlite3

import pytest

from oneoff_db_batch.claim_poc import (
    ComponentLengthMismatch,
    StagedComponent,
    card_policy,
    ensure_claim_schema,
    split_staged_components,
    stable_claim_hash,
)


def test_split_staged_components_rejects_length_mismatch() -> None:
    row = {
        "source_csv_row_index": 9,
        "evidence_card_ids": "1|2",
        "intervention": "침",
        "use_categories": "patient_answer|review_required",
    }
    with pytest.raises(ComponentLengthMismatch, match="lengths"):
        split_staged_components(row)


def test_claim_hash_is_stable_for_whitespace_but_not_answer_mode() -> None:
    first = stable_claim_hash("  일부   연구에서  보고되었습니다. ", 12, "summary", "cautious")
    second = stable_claim_hash("일부 연구에서 보고되었습니다.", 12, "summary", "cautious")
    direct = stable_claim_hash("일부 연구에서 보고되었습니다.", 12, "summary", "direct")
    assert first == second
    assert first != direct


def test_hard_exclusion_overrides_cautious_category() -> None:
    conn = make_connection()
    conn.execute(
        "INSERT INTO medical_papers (id, pmid, article_type) VALUES (1, '100', '')"
    )
    conn.execute(
        """
        INSERT INTO evidence_cards (id, paper_id, use_category, exclusion_reasons_json, quality_flags_json)
        VALUES (10, 1, 'review_required', '["preclinical_or_animal_study"]', '[]')
        """
    )
    policy = card_policy(
        conn,
        source_paper_id=1,
        source_pmid="100",
        component=StagedComponent(10, "침", "review_required"),
        aliases={"침": ["acupuncture"]},
    )
    assert policy.answer_mode == "exclude"
    assert "preclinical_or_animal_study" in policy.answer_mode_reason


def test_card_policy_rejects_foreign_key_paper_mismatch() -> None:
    conn = make_connection()
    conn.execute("INSERT INTO medical_papers (id, pmid, article_type) VALUES (1, '100', '')")
    conn.execute(
        "INSERT INTO evidence_cards (id, paper_id, use_category, exclusion_reasons_json, quality_flags_json) VALUES (10, 1, 'patient_answer', '[]', '[]')"
    )
    with pytest.raises(ValueError, match="belongs to paper_id"):
        card_policy(
            conn,
            source_paper_id=2,
            source_pmid="100",
            component=StagedComponent(10, "침", "patient_answer"),
            aliases={"침": ["acupuncture"]},
        )


def test_ensure_claim_schema_creates_claim_table() -> None:
    conn = sqlite3.connect(":memory:")
    ensure_claim_schema(conn)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(evidence_claims)")}
    assert {"claim_hash", "batch_id", "answer_mode"}.issubset(columns)


def make_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE medical_papers (id INTEGER PRIMARY KEY, pmid TEXT, article_type TEXT);
        CREATE TABLE evidence_cards (
          id INTEGER PRIMARY KEY,
          paper_id INTEGER NOT NULL,
          use_category TEXT NOT NULL,
          exclusion_reasons_json TEXT NOT NULL,
          quality_flags_json TEXT NOT NULL
        );
        CREATE TABLE evidence_card_concepts (
          evidence_card_id INTEGER NOT NULL,
          concept_id TEXT NOT NULL,
          role TEXT NOT NULL
        );
        """
    )
    return conn
