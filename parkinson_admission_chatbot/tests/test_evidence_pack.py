from __future__ import annotations

import sqlite3

from admission_chatbot.concept_dictionary import load_medical_concepts, sync_medical_concepts
from admission_chatbot.evidence_pack import build_evidence_pack
from admission_chatbot.knowledge_graph import sync_concepts_to_kg, sync_evidence_cards_to_knowledge_items
from admission_chatbot.medical_evidence import build_evidence_card, upsert_evidence_card, upsert_medical_paper
from admission_chatbot.pubmed_client import PubMedPaper
from admission_chatbot.question_router import load_question_route_config
from admission_chatbot.storage import initialize_schema


def make_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    initialize_schema(conn)
    return conn


def route_keyword(route: str) -> str:
    config = load_question_route_config()
    return str(config.routes[route]["keywords"][0])


def route_required(route: str) -> str:
    config = load_question_route_config()
    return str(config.routes[route]["required_any"][0])


def insert_faq(conn, keyword: str) -> None:
    conn.execute(
        """
        INSERT INTO hospital_faqs (category, question, answer, source_url, retrieved_at, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            "admission",
            f"{keyword} same-day admission",
            f"{keyword} Same-day admission may be possible after clinical assessment.",
            "https://www.djuds.or.kr/faq",
            "2026-06-28T00:00:00+00:00",
            "2026-06-28T00:00:00+00:00",
        ),
    )


def concept_label(concepts, concept_id: str) -> str:
    for concept in concepts:
        if concept.concept_id == concept_id:
            return concept.preferred_label_ko
    raise AssertionError(f"Missing concept: {concept_id}")


def test_evidence_pack_contains_grounded_hospital_admin_item() -> None:
    conn = make_conn()
    query = route_keyword("hospital_admin")
    insert_faq(conn, query)

    pack = build_evidence_pack(conn, query)

    assert pack.answerable is True
    assert pack.route == "hospital_admin"
    assert pack.evidence_items
    assert pack.evidence_items[0].source_type == "hospital_public"
    assert pack.evidence_items[0].source_table == "hospital_faqs"
    assert pack.evidence_items[0].source_url == "https://www.djuds.or.kr/faq"
    assert pack.blocked_reasons == []


def test_evidence_pack_contains_patient_answer_medical_evidence() -> None:
    conn = make_conn()
    concepts = load_medical_concepts()
    sync_medical_concepts(conn, concepts)
    paper = PubMedPaper(
        pmid="700",
        doi="10.1000/pack",
        pmcid=None,
        title="Systematic review and meta-analysis of acupuncture for Parkinson disease",
        abstract="This systematic review evaluated acupuncture for Parkinson disease.",
        journal_title="Evidence Journal",
        publication_year=2025,
        article_type="Systematic Review; Meta-Analysis",
        source_url="https://pubmed.ncbi.nlm.nih.gov/700/",
    )
    card = build_evidence_card(
        paper,
        "Parkinson disease",
        concept_label(concepts, "acupuncture"),
        concepts=concepts,
        condition_id="parkinson_disease",
        intervention_id="acupuncture",
    )
    upsert_evidence_card(conn, upsert_medical_paper(conn, paper), card)

    pack = build_evidence_pack(conn, f"{route_keyword('medical_evidence')} Parkinson disease acupuncture")

    assert pack.answerable is True
    assert pack.route == "medical_evidence"
    assert pack.evidence_items[0].source_table == "evidence_cards"
    assert pack.evidence_items[0].use_category == "patient_answer"
    assert pack.evidence_items[0].pmid == "700"
    assert pack.evidence_items[0].doi == "10.1000/pack"
    assert pack.evidence_items[0].metadata["primary_match"] is True
    assert pack.evidence_items[0].metadata["retrieval_score"] > 0
    assert pack.evidence_items[0].metadata["match_reasons"]


def test_evidence_pack_preserves_kg_candidate_fields() -> None:
    conn = make_conn()
    concepts = load_medical_concepts()
    sync_concepts_to_kg(conn, concepts)
    paper = PubMedPaper(
        pmid="701",
        doi=None,
        pmcid=None,
        title="Randomized controlled trial of electroacupuncture for Parkinson disease",
        abstract="Patients with Parkinson disease were randomized to electroacupuncture.",
        journal_title=None,
        publication_year=2024,
        article_type="Randomized Controlled Trial",
        source_url="https://pubmed.ncbi.nlm.nih.gov/701/",
    )
    card = build_evidence_card(
        paper,
        "Parkinson disease",
        concept_label(concepts, "electroacupuncture"),
        concepts=concepts,
        condition_id="parkinson_disease",
        intervention_id="electroacupuncture",
    )
    upsert_evidence_card(conn, upsert_medical_paper(conn, paper), card)
    sync_evidence_cards_to_knowledge_items(conn)

    pack = build_evidence_pack(
        conn,
        f"{route_keyword('medical_evidence')} Parkinson disease electroacupuncture",
        include_review=True,
    )

    assert pack.answerable is True
    assert pack.review_items
    kg_items = [item for item in pack.review_items if item.source_table == "knowledge_items"]
    assert kg_items
    assert kg_items[0].kg_item_id is not None
    assert kg_items[0].source_priority is not None
    assert {"parkinson_disease", "electroacupuncture"} <= set(kg_items[0].matched_concept_ids)


def test_review_only_evidence_does_not_make_pack_answerable() -> None:
    conn = make_conn()
    paper = PubMedPaper(
        pmid="702",
        doi=None,
        pmcid=None,
        title="Narrative review of acupuncture for Parkinson disease",
        abstract="This review discusses acupuncture for Parkinson disease.",
        journal_title=None,
        publication_year=2023,
        article_type="Review",
        source_url="https://pubmed.ncbi.nlm.nih.gov/702/",
    )
    upsert_evidence_card(conn, upsert_medical_paper(conn, paper), build_evidence_card(paper, "Parkinson disease", "acupuncture"))

    pack = build_evidence_pack(conn, f"{route_keyword('medical_evidence')} Parkinson disease acupuncture", include_review=True)

    assert pack.answerable is False
    assert pack.evidence_items == []
    assert pack.blocked_reasons


def test_blocked_routes_return_only_blocked_reason() -> None:
    conn = make_conn()

    pack = build_evidence_pack(
        conn,
        f"{route_required('hospital_program_unknown')} {route_keyword('hospital_program_unknown')}",
    )

    assert pack.answerable is False
    assert pack.route == "hospital_program_unknown"
    assert pack.evidence_items == []
    assert pack.review_items == []
    assert pack.blocked_reasons
