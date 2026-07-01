from __future__ import annotations

import sqlite3
from pathlib import Path

from admission_chatbot.concept_dictionary import load_medical_concepts, match_concepts, sync_medical_concepts
from admission_chatbot.medical_evidence import load_evidence_queries_from_concepts
from admission_chatbot.storage import initialize_schema


def make_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    initialize_schema(conn)
    return conn


def test_load_medical_concepts_contains_required_interventions_and_codes() -> None:
    concepts = load_medical_concepts(Path("configs/medical_concepts.yaml"))
    by_id = {concept.concept_id: concept for concept in concepts}

    for concept_id in [
        "acupuncture",
        "moxibustion",
        "cupping",
        "chuna",
        "tbt",
        "acupotomy",
        "pharmacopuncture",
        "herbal_medicine",
        "thread_embedding",
    ]:
        assert concept_id in by_id
        assert by_id[concept_id].concept_type == "intervention"

    parkinson_codes = {(code.system, code.code) for code in by_id["parkinson_disease"].codes}
    assert ("KCD", "G20") in parkinson_codes
    assert ("ICD-10", "G20") in parkinson_codes


def test_sync_medical_concepts_stores_aliases_and_codes() -> None:
    conn = make_conn()
    concepts = load_medical_concepts(Path("configs/medical_concepts.yaml"))

    sync_medical_concepts(conn, concepts)

    assert conn.execute("SELECT COUNT(*) AS count FROM medical_concepts").fetchone()["count"] >= 10
    assert conn.execute(
        "SELECT COUNT(*) AS count FROM concept_aliases WHERE normalized_alias = ?",
        ("파킨슨병",),
    ).fetchone()["count"] == 1
    assert conn.execute(
        "SELECT COUNT(*) AS count FROM concept_codes WHERE system = ? AND code = ?",
        ("KCD", "G20"),
    ).fetchone()["count"] == 1


def test_match_concepts_extracts_condition_intervention_and_outcome() -> None:
    concepts = load_medical_concepts(Path("configs/medical_concepts.yaml"))

    matches = match_concepts("파킨슨 손떨림에 약침 근거가 있나요?", concepts, source="question")
    ids = {match.concept_id for match in matches}

    assert {"parkinson_disease", "tremor", "pharmacopuncture"} <= ids
    assert "acupuncture" not in ids


def test_short_korean_alias_does_not_match_inside_longer_intervention() -> None:
    concepts = load_medical_concepts(Path("configs/medical_concepts.yaml"))

    ids = {match.concept_id for match in match_concepts("약침 근거", concepts, source="question")}

    assert "pharmacopuncture" in ids
    assert "acupuncture" not in ids


def test_load_evidence_queries_from_concepts_generates_intervention_queries() -> None:
    queries = load_evidence_queries_from_concepts(Path("configs/medical_concepts.yaml"))
    by_id = {query.intervention_id: query for query in queries}

    assert "pharmacopuncture" in by_id
    assert '"Parkinson Disease"[Mesh]' in by_id["pharmacopuncture"].query
    assert "pharmacopuncture[tiab]" in by_id["pharmacopuncture"].query
