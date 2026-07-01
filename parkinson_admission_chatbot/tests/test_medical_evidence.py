from __future__ import annotations

import sqlite3

from admission_chatbot.answering import answer_question
from admission_chatbot.concept_dictionary import load_medical_concepts, sync_medical_concepts
from admission_chatbot.medical_evidence import (
    build_evidence_card,
    extract_requested_interventions,
    has_sufficient_evidence,
    search_evidence,
    upsert_evidence_card,
    upsert_medical_paper,
)
from admission_chatbot.pubmed_client import PubMedPaper, parse_pubmed_xml
from admission_chatbot.storage import initialize_schema


def make_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    initialize_schema(conn)
    return conn


def test_parse_pubmed_xml_tolerates_missing_fields() -> None:
    papers = parse_pubmed_xml(
        """
        <PubmedArticleSet>
          <PubmedArticle>
            <MedlineCitation>
              <PMID>123</PMID>
              <Article>
                <ArticleTitle>Acupuncture for Parkinson disease</ArticleTitle>
              </Article>
            </MedlineCitation>
          </PubmedArticle>
        </PubmedArticleSet>
        """
    )

    assert len(papers) == 1
    assert papers[0].pmid == "123"
    assert papers[0].title == "Acupuncture for Parkinson disease"
    assert papers[0].abstract is None
    assert papers[0].source_url == "https://pubmed.ncbi.nlm.nih.gov/123/"


def test_medical_paper_dedup_prefers_doi_then_pmid() -> None:
    conn = make_conn()
    first = PubMedPaper(
        pmid="123",
        doi=None,
        pmcid=None,
        title="Initial title",
        abstract="Abstract",
        journal_title="Journal",
        publication_year=2024,
        article_type="Journal Article",
        source_url="https://pubmed.ncbi.nlm.nih.gov/123/",
    )
    second = PubMedPaper(
        pmid="123",
        doi="https://doi.org/10.1000/test",
        pmcid=None,
        title="Updated title",
        abstract="Updated abstract",
        journal_title="Journal",
        publication_year=2025,
        article_type="Journal Article",
        source_url="https://pubmed.ncbi.nlm.nih.gov/123/",
    )

    first_id = upsert_medical_paper(conn, first)
    second_id = upsert_medical_paper(conn, second)
    row_count = conn.execute("SELECT COUNT(*) AS count FROM medical_papers").fetchone()["count"]
    row = conn.execute("SELECT canonical_id_type, doi, title FROM medical_papers").fetchone()

    assert first_id == second_id
    assert row_count == 1
    assert row["canonical_id_type"] == "doi"
    assert row["doi"] == "10.1000/test"
    assert row["title"] == "Updated title"


def test_evidence_card_classifies_systematic_review_above_rct() -> None:
    review = PubMedPaper(
        pmid="1",
        doi=None,
        pmcid=None,
        title="Systematic review and meta-analysis of acupuncture for Parkinson disease",
        abstract="This systematic review evaluated acupuncture.",
        journal_title=None,
        publication_year=2023,
        article_type="Systematic Review; Meta-Analysis",
    )
    rct = PubMedPaper(
        pmid="2",
        doi=None,
        pmcid=None,
        title="Randomized controlled trial of acupuncture for Parkinson disease",
        abstract="Patients were randomized.",
        journal_title=None,
        publication_year=2022,
        article_type="Randomized Controlled Trial",
    )

    review_card = build_evidence_card(review, "Parkinson disease", "침")
    rct_card = build_evidence_card(rct, "Parkinson disease", "침")

    assert review_card.study_type == "systematic_review_or_meta_analysis"
    assert rct_card.study_type == "randomized_controlled_trial"
    assert review_card.evidence_score > rct_card.evidence_score
    assert review_card.answer_allowed is True
    assert review_card.use_category == "patient_answer"


def test_evidence_card_without_abstract_is_not_answer_allowed() -> None:
    paper = PubMedPaper(
        pmid="3",
        doi=None,
        pmcid=None,
        title="Randomized controlled trial of acupuncture for Parkinson disease",
        abstract=None,
        journal_title=None,
        publication_year=2021,
        article_type="Randomized Controlled Trial",
    )

    card = build_evidence_card(paper, "Parkinson disease", "침")

    assert card.answer_allowed is False
    assert card.use_category == "excluded"
    assert "missing_abstract" in card.exclusion_reasons
    assert "초록" in card.limitations


def test_evidence_card_protocol_is_not_answer_allowed() -> None:
    paper = PubMedPaper(
        pmid="4",
        doi=None,
        pmcid=None,
        title="Acupuncture for Early Parkinson's Motor Symptoms: A Multicenter Randomized Controlled Trial Protocol",
        abstract="This randomized controlled trial protocol describes planned recruitment.",
        journal_title=None,
        publication_year=2026,
        article_type="Journal Article",
    )

    card = build_evidence_card(paper, "Parkinson disease", "침")

    assert card.study_type == "study_protocol"
    assert card.answer_allowed is False
    assert card.use_category == "excluded"
    assert "excluded_study_type:study_protocol" in card.exclusion_reasons
    assert "프로토콜" in card.limitations


def test_evidence_card_requires_title_central_relevance() -> None:
    paper = PubMedPaper(
        pmid="5",
        doi=None,
        pmcid=None,
        title="The Integrative Role of Berberine in Gut Microbiota Modulation and Cardiometabolic Outcomes",
        abstract="This review briefly mentions Parkinson disease.",
        journal_title=None,
        publication_year=2026,
        article_type="Systematic Review",
    )

    card = build_evidence_card(paper, "Parkinson disease", "한약")

    assert card.study_type == "systematic_review_or_meta_analysis"
    assert card.answer_allowed is False
    assert card.use_category == "review_required"
    assert "abstract_match_only" in card.quality_flags
    assert "검토 필요" in card.limitations


def test_evidence_card_excludes_preclinical_animal_study_from_answer_allowed() -> None:
    paper = PubMedPaper(
        pmid="6",
        doi=None,
        pmcid=None,
        title="Moxibustion for Parkinson disease in rats: randomized controlled trial",
        abstract="This study used an MPTP rat model of Parkinson disease.",
        journal_title=None,
        publication_year=2024,
        article_type="Randomized Controlled Trial",
    )

    card = build_evidence_card(paper, "Parkinson disease", "뜸")

    assert card.study_type == "randomized_controlled_trial"
    assert card.answer_allowed is False
    assert card.use_category == "excluded"
    assert "preclinical_or_animal_study" in card.exclusion_reasons
    assert "동물실험" in card.limitations


def test_evidence_card_excludes_retracted_publication() -> None:
    paper = PubMedPaper(
        pmid="10",
        doi=None,
        pmcid=None,
        title="Systematic review of moxibustion for Parkinson disease",
        abstract="This systematic review evaluated moxibustion for Parkinson disease.",
        journal_title=None,
        publication_year=2022,
        article_type="Journal Article; Retracted Publication",
    )

    card = build_evidence_card(paper, "Parkinson disease", "뜸")

    assert card.study_type == "systematic_review_or_meta_analysis"
    assert card.answer_allowed is False
    assert card.use_category == "excluded"
    assert "retracted_publication" in card.exclusion_reasons


def test_preclinical_detection_does_not_match_substrings_in_clinical_text() -> None:
    paper = PubMedPaper(
        pmid="7",
        doi=None,
        pmcid=None,
        title="Efficacy and Safety of Electroacupuncture on Insomnia in Parkinson's Disease: A Multicentre, Randomized, Controlled Trial",
        abstract="Patients with Parkinson disease were randomized in a multicentre controlled trial.",
        journal_title=None,
        publication_year=2025,
        article_type="Randomized Controlled Trial",
    )

    card = build_evidence_card(
        paper,
        "Parkinson disease",
        "전침",
        concepts=load_medical_concepts(),
        condition_id="parkinson_disease",
        intervention_id="electroacupuncture",
    )

    assert card.study_type == "randomized_controlled_trial"
    assert card.answer_allowed is True
    assert card.use_category == "patient_answer"


def test_narrative_review_is_supporting_reference_not_patient_answer() -> None:
    paper = PubMedPaper(
        pmid="8",
        doi=None,
        pmcid=None,
        title="Narrative review of acupuncture for Parkinson disease",
        abstract="This review discusses acupuncture for Parkinson disease.",
        journal_title=None,
        publication_year=2025,
        article_type="Review",
    )

    card = build_evidence_card(paper, "Parkinson disease", "침")

    assert card.study_type == "narrative_review"
    assert card.answer_allowed is False
    assert card.use_category == "supporting_reference"


def test_abstract_only_relevance_requires_review() -> None:
    concepts = load_medical_concepts()
    paper = PubMedPaper(
        pmid="9",
        doi=None,
        pmcid=None,
        title="Clinical effects of traditional therapy for neurologic symptoms",
        abstract="This systematic review evaluated acupuncture for Parkinson disease.",
        journal_title=None,
        publication_year=2025,
        article_type="Systematic Review",
    )

    card = build_evidence_card(
        paper,
        "Parkinson disease",
        "침",
        concepts=concepts,
        condition_id="parkinson_disease",
        intervention_id="acupuncture",
    )

    assert card.study_type == "systematic_review_or_meta_analysis"
    assert card.answer_allowed is False
    assert card.use_category == "review_required"


def test_search_evidence_demotes_patient_answer_without_direct_title_match() -> None:
    conn = make_conn()
    concepts = load_medical_concepts()
    sync_medical_concepts(conn, concepts)
    paper = PubMedPaper(
        pmid="99",
        doi=None,
        pmcid=None,
        title="Clinical effects of traditional therapy for neurologic symptoms",
        abstract="This systematic review evaluated acupuncture for Parkinson disease.",
        journal_title=None,
        publication_year=2025,
        article_type="Systematic Review",
        source_url="https://pubmed.ncbi.nlm.nih.gov/99/",
    )
    card = build_evidence_card(
        paper,
        "Parkinson disease",
        "침",
        concepts=concepts,
        condition_id="parkinson_disease",
        intervention_id="acupuncture",
    )
    card_id = upsert_evidence_card(conn, upsert_medical_paper(conn, paper), card)
    conn.execute(
        """
        UPDATE evidence_cards
        SET use_category = 'patient_answer',
            answer_allowed = 1,
            quality_flags_json = '["abstract_match"]'
        WHERE id = ?
        """,
        (card_id,),
    )

    hits = search_evidence(conn, "파킨슨병에 침 치료 근거가 있나요?")

    assert hits == []


def test_search_evidence_and_answer_question_returns_cited_sources() -> None:
    conn = make_conn()
    paper = PubMedPaper(
        pmid="456",
        doi="10.1000/evidence",
        pmcid="PMC123",
        title="Systematic review of acupuncture for Parkinson disease",
        abstract="This systematic review evaluated acupuncture for Parkinson disease.",
        journal_title="Evidence Journal",
        publication_year=2024,
        article_type="Systematic Review; Meta-Analysis",
        source_url="https://pubmed.ncbi.nlm.nih.gov/456/",
    )
    paper_id = upsert_medical_paper(conn, paper)
    upsert_evidence_card(conn, paper_id, build_evidence_card(paper, "Parkinson disease", "침"))

    hits = search_evidence(conn, "파킨슨병에 침 치료 근거가 있나요?")
    answer = answer_question(conn, "파킨슨병에 침 치료 근거가 있나요?")

    assert has_sufficient_evidence(hits) is True
    assert answer.answerable is True
    assert answer.route == "medical_evidence"
    assert answer.sources[0].pmid == "456"
    assert answer.sources[0].doi == "10.1000/evidence"
    assert "pubmed.ncbi.nlm.nih.gov" in answer.sources[0].source_url


def test_search_evidence_filters_by_requested_intervention() -> None:
    conn = make_conn()
    acupuncture = PubMedPaper(
        pmid="100",
        doi=None,
        pmcid=None,
        title="Systematic review of acupuncture for Parkinson disease",
        abstract="This systematic review evaluated acupuncture for Parkinson disease.",
        journal_title=None,
        publication_year=2024,
        article_type="Systematic Review",
        source_url="https://pubmed.ncbi.nlm.nih.gov/100/",
    )
    herbal = PubMedPaper(
        pmid="101",
        doi=None,
        pmcid=None,
        title="Systematic review of herbal medicine for Parkinson disease",
        abstract="This systematic review evaluated herbal medicine for Parkinson disease.",
        journal_title=None,
        publication_year=2024,
        article_type="Systematic Review",
        source_url="https://pubmed.ncbi.nlm.nih.gov/101/",
    )
    upsert_evidence_card(conn, upsert_medical_paper(conn, acupuncture), build_evidence_card(acupuncture, "Parkinson disease", "침"))
    upsert_evidence_card(conn, upsert_medical_paper(conn, herbal), build_evidence_card(herbal, "Parkinson disease", "한약"))

    hits = search_evidence(conn, "파킨슨병에 한약 치료 근거가 있나요?")

    assert extract_requested_interventions("파킨슨병에 한약 치료 근거가 있나요?") == {"한약"}
    assert hits
    assert all(hit.intervention == "한약" for hit in hits)


def test_search_evidence_requires_primary_intervention_for_specific_question() -> None:
    conn = make_conn()
    concepts = load_medical_concepts()
    sync_medical_concepts(conn, concepts)
    paper = PubMedPaper(
        pmid="102",
        doi=None,
        pmcid=None,
        title="Acupuncture-related therapies for Parkinson disease: a randomized controlled trial",
        abstract="This trial mentions acupuncture, moxibustion, and cupping for Parkinson disease.",
        journal_title=None,
        publication_year=2026,
        article_type="Randomized Controlled Trial",
        source_url="https://pubmed.ncbi.nlm.nih.gov/102/",
    )
    upsert_evidence_card(
        conn,
        upsert_medical_paper(conn, paper),
        build_evidence_card(
            paper,
            "Parkinson disease",
            "침",
            concepts=concepts,
            condition_id="parkinson_disease",
            intervention_id="acupuncture",
        ),
    )

    hits = search_evidence(conn, "파킨슨병에 부항 치료 근거가 있나요?")

    assert hits == []


def test_evidence_card_stores_concept_links() -> None:
    conn = make_conn()
    concepts = load_medical_concepts()
    sync_medical_concepts(conn, concepts)
    paper = PubMedPaper(
        pmid="200",
        doi=None,
        pmcid=None,
        title="Pharmacopuncture for tremor in Parkinson disease: a randomized controlled trial",
        abstract="This randomized trial evaluated pharmacopuncture for tremor in Parkinson disease.",
        journal_title=None,
        publication_year=2024,
        article_type="Randomized Controlled Trial",
        source_url="https://pubmed.ncbi.nlm.nih.gov/200/",
    )
    card = build_evidence_card(
        paper,
        "Parkinson disease",
        "약침",
        concepts=concepts,
        condition_id="parkinson_disease",
        intervention_id="pharmacopuncture",
    )
    card_id = upsert_evidence_card(conn, upsert_medical_paper(conn, paper), card)

    linked = {
        row["concept_id"]
        for row in conn.execute(
            "SELECT concept_id FROM evidence_card_concepts WHERE evidence_card_id = ?",
            (card_id,),
        )
    }

    assert {"parkinson_disease", "pharmacopuncture", "tremor"} <= linked


def test_load_evidence_queries_supports_non_parkinson_condition() -> None:
    from pathlib import Path

    from admission_chatbot.medical_evidence import load_evidence_queries_from_concepts

    queries = load_evidence_queries_from_concepts(Path("configs/medical_concepts.yaml"), condition_id="low_back_pain")
    acupuncture_query = next(query for query in queries if query.intervention_id == "acupuncture")

    assert acupuncture_query.condition_id == "low_back_pain"
    assert acupuncture_query.condition == "low back pain"
    assert '"Low Back Pain"[Mesh]' in acupuncture_query.query
    assert '"Acupuncture Therapy"[Mesh]' in acupuncture_query.query


def test_search_evidence_uses_requested_condition_not_parkinson_fallback() -> None:
    conn = make_conn()
    concepts = load_medical_concepts()
    sync_medical_concepts(conn, concepts)
    parkinson_paper = PubMedPaper(
        pmid="801",
        doi=None,
        pmcid=None,
        title="Systematic review of acupuncture for Parkinson disease",
        abstract="This systematic review evaluated acupuncture for Parkinson disease.",
        journal_title=None,
        publication_year=2024,
        article_type="Systematic Review",
        source_url="https://pubmed.ncbi.nlm.nih.gov/801/",
    )
    low_back_paper = PubMedPaper(
        pmid="802",
        doi=None,
        pmcid=None,
        title="Systematic review of acupuncture for low back pain",
        abstract="This systematic review evaluated acupuncture for low back pain.",
        journal_title=None,
        publication_year=2024,
        article_type="Systematic Review",
        source_url="https://pubmed.ncbi.nlm.nih.gov/802/",
    )
    upsert_evidence_card(
        conn,
        upsert_medical_paper(conn, parkinson_paper),
        build_evidence_card(
            parkinson_paper,
            "Parkinson disease",
            "침",
            concepts=concepts,
            condition_id="parkinson_disease",
            intervention_id="acupuncture",
        ),
    )
    upsert_evidence_card(
        conn,
        upsert_medical_paper(conn, low_back_paper),
        build_evidence_card(
            low_back_paper,
            "low back pain",
            "침",
            concepts=concepts,
            condition_id="low_back_pain",
            intervention_id="acupuncture",
        ),
    )

    hits = search_evidence(conn, "요통에 침 치료 근거가 있나요?")

    assert hits
    assert all(hit.condition == "low back pain" for hit in hits)
    assert {hit.pmid for hit in hits} == {"802"}
