from __future__ import annotations

import sqlite3

from admission_chatbot.concept_dictionary import load_medical_concepts
from admission_chatbot.knowledge_graph import (
    sync_concepts_to_kg,
    sync_evidence_cards_to_knowledge_items,
    replace_item_concepts,
    search_knowledge_candidates,
    upsert_knowledge_item,
    upsert_knowledge_source,
)
from admission_chatbot.medical_evidence import build_evidence_card, upsert_evidence_card, upsert_medical_paper
from admission_chatbot.pubmed_client import PubMedPaper
from admission_chatbot.storage import initialize_schema


def make_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    initialize_schema(conn)
    return conn


def test_sync_concepts_to_kg_creates_concept_items_and_links() -> None:
    conn = make_conn()
    concepts = load_medical_concepts()

    synced = sync_concepts_to_kg(conn, concepts)

    assert synced == len(concepts)
    assert conn.execute("SELECT COUNT(*) AS count FROM knowledge_sources WHERE source_id = 'concept_dictionary'").fetchone()["count"] == 1
    assert conn.execute("SELECT COUNT(*) AS count FROM knowledge_items WHERE item_type = 'concept'").fetchone()["count"] == len(concepts)
    assert conn.execute(
        """
        SELECT COUNT(*) AS count
        FROM knowledge_item_concepts
        WHERE concept_id = 'parkinson_disease'
        """
    ).fetchone()["count"] == 1


def test_sync_evidence_cards_to_knowledge_items_is_idempotent() -> None:
    conn = make_conn()
    concepts = load_medical_concepts()
    sync_concepts_to_kg(conn, concepts)
    paper = PubMedPaper(
        pmid="900",
        doi="10.1000/kg",
        pmcid=None,
        title="Systematic review and meta-analysis of acupuncture for Parkinson disease",
        abstract="This systematic review evaluated acupuncture for Parkinson disease.",
        journal_title=None,
        publication_year=2025,
        article_type="Systematic Review; Meta-Analysis",
        source_url="https://pubmed.ncbi.nlm.nih.gov/900/",
    )
    card = build_evidence_card(
        paper,
        "Parkinson disease",
        "침",
        concepts=concepts,
        condition_id="parkinson_disease",
        intervention_id="acupuncture",
    )
    upsert_evidence_card(conn, upsert_medical_paper(conn, paper), card)

    first_count = sync_evidence_cards_to_knowledge_items(conn)
    first_relationships = conn.execute("SELECT COUNT(*) AS count FROM knowledge_relationships").fetchone()["count"]
    second_count = sync_evidence_cards_to_knowledge_items(conn)
    second_relationships = conn.execute("SELECT COUNT(*) AS count FROM knowledge_relationships").fetchone()["count"]

    assert first_count == 1
    assert second_count == 1
    assert conn.execute("SELECT COUNT(*) AS count FROM knowledge_items WHERE item_type = 'evidence_card'").fetchone()["count"] == 1
    assert first_relationships >= 1
    assert second_relationships == first_relationships


def test_search_knowledge_candidates_uses_source_priority() -> None:
    conn = make_conn()
    concepts = load_medical_concepts()
    sync_concepts_to_kg(conn, concepts)
    for source_id, source_type, priority in [
        ("pubmed_rct", "rct", 50),
        ("guideline", "guideline", 80),
        ("hospital_internal", "hospital_internal", 100),
    ]:
        upsert_knowledge_source(
            conn,
            source_id=source_id,
            source_type=source_type,
            display_name=source_id,
            priority=priority,
        )
        item_id = upsert_knowledge_item(
            conn,
            source_id=source_id,
            item_type="test",
            source_record_id=source_id,
            title=f"{source_id} acupuncture Parkinson evidence",
            body="acupuncture Parkinson disease",
            source_url=None,
            source_priority=priority,
            patient_answer_allowed=True,
            metadata={},
        )
        replace_item_concepts(
            conn,
            item_id,
            [
                {"concept_id": "parkinson_disease", "role": "condition", "match_source": "test"},
                {"concept_id": "acupuncture", "role": "intervention", "match_source": "test"},
            ],
        )

    candidates = search_knowledge_candidates(conn, "Parkinson disease acupuncture evidence", limit=3)

    assert [candidate.source_id for candidate in candidates] == ["hospital_internal", "guideline", "pubmed_rct"]


def test_search_knowledge_candidates_requires_all_requested_roles() -> None:
    conn = make_conn()
    concepts = load_medical_concepts()
    sync_concepts_to_kg(conn, concepts)
    upsert_knowledge_source(
        conn,
        source_id="pubmed_systematic_review",
        source_type="systematic_review",
        display_name="PubMed systematic review",
        priority=60,
    )
    parkinson_only_id = upsert_knowledge_item(
        conn,
        source_id="pubmed_systematic_review",
        item_type="test",
        source_record_id="parkinson_only",
        title="Parkinson disease review",
        body="Parkinson disease",
        source_url=None,
        source_priority=60,
        patient_answer_allowed=True,
        metadata={},
    )
    replace_item_concepts(
        conn,
        parkinson_only_id,
        [{"concept_id": "parkinson_disease", "role": "condition", "match_source": "test"}],
    )
    acupuncture_id = upsert_knowledge_item(
        conn,
        source_id="pubmed_systematic_review",
        item_type="test",
        source_record_id="acupuncture",
        title="Acupuncture for Parkinson disease review",
        body="acupuncture Parkinson disease",
        source_url=None,
        source_priority=60,
        patient_answer_allowed=True,
        metadata={},
    )
    replace_item_concepts(
        conn,
        acupuncture_id,
        [
            {"concept_id": "parkinson_disease", "role": "condition", "match_source": "test"},
            {"concept_id": "acupuncture", "role": "intervention", "match_source": "test"},
        ],
    )

    candidates = search_knowledge_candidates(conn, "Parkinson disease acupuncture evidence", limit=5)

    assert [candidate.title for candidate in candidates] == ["Acupuncture for Parkinson disease review"]


def test_review_required_is_not_returned_for_patient_answer_search() -> None:
    conn = make_conn()
    concepts = load_medical_concepts()
    sync_concepts_to_kg(conn, concepts)
    paper = PubMedPaper(
        pmid="901",
        doi=None,
        pmcid=None,
        title="Acupuncture-related therapies for Parkinson disease",
        abstract="This review discusses acupuncture, moxibustion, and cupping for Parkinson disease.",
        journal_title=None,
        publication_year=2025,
        article_type="Systematic Review",
        source_url="https://pubmed.ncbi.nlm.nih.gov/901/",
    )
    card = build_evidence_card(
        paper,
        "Parkinson disease",
        "부항",
        concepts=concepts,
        condition_id="parkinson_disease",
        intervention_id="cupping",
    )
    upsert_evidence_card(conn, upsert_medical_paper(conn, paper), card)
    sync_evidence_cards_to_knowledge_items(conn)

    patient_candidates = search_knowledge_candidates(conn, "Parkinson disease cupping evidence", limit=5)
    review_candidates = search_knowledge_candidates(
        conn,
        "Parkinson disease cupping evidence",
        limit=5,
        patient_answer_only=False,
    )

    assert patient_candidates == []
    assert review_candidates
    assert all(not candidate.patient_answer_allowed for candidate in review_candidates)


def test_retracted_publication_is_not_returned_for_patient_answer_search() -> None:
    conn = make_conn()
    concepts = load_medical_concepts()
    sync_concepts_to_kg(conn, concepts)
    paper = PubMedPaper(
        pmid="902",
        doi=None,
        pmcid=None,
        title="Systematic review and meta-analysis of moxibustion for Parkinson disease",
        abstract="This systematic review evaluated moxibustion for Parkinson disease.",
        journal_title=None,
        publication_year=2022,
        article_type="Journal Article; Retracted Publication",
        source_url="https://pubmed.ncbi.nlm.nih.gov/902/",
    )
    card = build_evidence_card(
        paper,
        "Parkinson disease",
        "뜸",
        concepts=concepts,
        condition_id="parkinson_disease",
        intervention_id="moxibustion",
    )
    upsert_evidence_card(conn, upsert_medical_paper(conn, paper), card)
    sync_evidence_cards_to_knowledge_items(conn)

    candidates = search_knowledge_candidates(conn, "Parkinson disease moxibustion evidence", limit=5)

    assert candidates == []
