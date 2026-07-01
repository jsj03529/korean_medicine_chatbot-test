from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml

from admission_chatbot.concept_dictionary import (
    ConceptMatch,
    MedicalConcept,
    build_pubmed_or_query,
    concept_by_id,
    concepts_by_type,
    load_medical_concepts,
    match_concepts,
    role_for_type,
)
from admission_chatbot.pubmed_client import MedicalEvidenceLog, PubMedPaper

POLICY_VERSION = "medical_evidence_policy_v2"
PATIENT_ANSWER_STUDY_TYPES = {"systematic_review_or_meta_analysis", "randomized_controlled_trial"}
SUPPORTING_STUDY_TYPES = {"clinical_trial", "observational_study", "narrative_review"}
EXCLUDED_STUDY_TYPES = {"unknown", "study_protocol", "case_report"}


@dataclass(frozen=True)
class EvidenceQuery:
    condition: str
    condition_id: str
    intervention_id: str
    intervention_label: str
    query: str


@dataclass(frozen=True)
class EvidenceCardDraft:
    condition: str
    intervention: str
    study_type: str
    ebm_level: str
    evidence_score: int
    summary: str
    limitations: str
    answer_allowed: bool
    use_category: str = "excluded"
    quality_flags: list[str] = field(default_factory=list)
    exclusion_reasons: list[str] = field(default_factory=list)
    policy_version: str = POLICY_VERSION
    condition_concept_id: str | None = None
    intervention_concept_id: str | None = None
    concept_matches: list[ConceptMatch] = field(default_factory=list)


@dataclass(frozen=True)
class EvidenceHit:
    paper_id: int
    title: str
    abstract: str | None
    journal_title: str | None
    publication_year: int | None
    article_type: str | None
    pmid: str | None
    doi: str | None
    pmcid: str | None
    source_url: str
    retrieved_at: str
    condition: str
    intervention: str
    study_type: str
    ebm_level: str
    evidence_score: int
    summary: str
    limitations: str
    use_category: str = "excluded"
    quality_flags: list[str] = field(default_factory=list)
    exclusion_reasons: list[str] = field(default_factory=list)
    policy_version: str = POLICY_VERSION
    concept_ids: list[str] = field(default_factory=list)


def load_evidence_queries(path: Path) -> list[EvidenceQuery]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    condition = payload.get("condition", {})
    condition_query = str(condition.get("query", ""))
    condition_label = str(condition.get("label", "Parkinson disease"))
    article_type_filter = str(payload.get("article_type_filter", ""))
    queries: list[EvidenceQuery] = []
    for intervention_id, config in (payload.get("interventions", {}) or {}).items():
        intervention_query = str(config.get("query", ""))
        label = str(config.get("label_ko") or config.get("label_en") or intervention_id)
        query = f"({condition_query}) AND ({intervention_query})"
        if article_type_filter:
            query = f"{query} AND ({article_type_filter})"
        queries.append(
            EvidenceQuery(
                condition=condition_label,
                condition_id=str(condition.get("id", "parkinson_disease")),
                intervention_id=str(intervention_id),
                intervention_label=label,
                query=query,
            )
        )
    return queries


def load_evidence_queries_from_concepts(
    path: Path,
    condition_id: str = "parkinson_disease",
) -> list[EvidenceQuery]:
    concepts = load_medical_concepts(path)
    condition = concept_by_id(concepts, condition_id)
    if condition is None:
        raise ValueError(f"Condition concept not found: {condition_id}")
    condition_query = build_pubmed_or_query(condition.pubmed_terms)
    article_type_filter = (
        '"systematic review"[pt] OR meta-analysis[pt] OR randomized controlled trial[pt] '
        'OR clinical trial[pt] OR review[pt] OR journal article[pt]'
    )
    queries: list[EvidenceQuery] = []
    for intervention in concepts_by_type(concepts, "intervention"):
        if not intervention.pubmed_terms:
            continue
        query = f"({condition_query}) AND ({build_pubmed_or_query(intervention.pubmed_terms)}) AND ({article_type_filter})"
        queries.append(
            EvidenceQuery(
                condition=condition.preferred_label_en,
                condition_id=condition.concept_id,
                intervention_id=intervention.concept_id,
                intervention_label=intervention.preferred_label_ko,
                query=query,
            )
        )
    return queries


def upsert_medical_paper(conn: sqlite3.Connection, paper: PubMedPaper) -> int:
    canonical_type, canonical_value = canonical_key(paper)
    now = datetime.now(UTC).isoformat()
    doi = normalize_doi(paper.doi)
    pmid = normalize_pmid(paper.pmid)
    pmcid = normalize_pmcid(paper.pmcid)
    source_url = paper.source_url or (f"https://pubmed.ncbi.nlm.nih.gov/{paper.pmid}/" if paper.pmid else "")
    existing_id = find_existing_paper_id(conn, doi=doi, pmid=pmid, pmcid=pmcid)
    if existing_id is not None:
        conn.execute(
            """
            UPDATE medical_papers SET
                canonical_id_type = ?,
                canonical_id_value = ?,
                doi = ?,
                pmid = ?,
                pmcid = ?,
                title = ?,
                abstract = ?,
                journal_title = ?,
                publication_year = ?,
                article_type = ?,
                authors_json = ?,
                source_url = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                canonical_type,
                canonical_value,
                doi,
                pmid,
                pmcid,
                paper.title,
                paper.abstract,
                paper.journal_title,
                paper.publication_year,
                paper.article_type,
                json.dumps(paper.authors, ensure_ascii=False),
                source_url,
                now,
                existing_id,
            ),
        )
        return existing_id

    conn.execute(
        """
        INSERT INTO medical_papers (
            canonical_id_type, canonical_id_value, doi, pmid, pmcid, title, abstract,
            journal_title, publication_year, article_type, authors_json, source_url,
            created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(canonical_id_type, canonical_id_value) DO UPDATE SET
            doi = excluded.doi,
            pmid = excluded.pmid,
            pmcid = excluded.pmcid,
            title = excluded.title,
            abstract = excluded.abstract,
            journal_title = excluded.journal_title,
            publication_year = excluded.publication_year,
            article_type = excluded.article_type,
            authors_json = excluded.authors_json,
            source_url = excluded.source_url,
            updated_at = excluded.updated_at
        """,
        (
            canonical_type,
            canonical_value,
            doi,
            pmid,
            pmcid,
            paper.title,
            paper.abstract,
            paper.journal_title,
            paper.publication_year,
            paper.article_type,
            json.dumps(paper.authors, ensure_ascii=False),
            source_url,
            now,
            now,
        ),
    )
    row = conn.execute(
        "SELECT id FROM medical_papers WHERE canonical_id_type = ? AND canonical_id_value = ?",
        (canonical_type, canonical_value),
    ).fetchone()
    if row is None:
        raise RuntimeError("Failed to upsert medical paper.")
    return int(row["id"])


def upsert_evidence_card(conn: sqlite3.Connection, paper_id: int, card: EvidenceCardDraft) -> int:
    now = datetime.now(UTC).isoformat()
    conn.execute(
        """
        INSERT INTO evidence_cards (
            paper_id, condition, intervention, study_type, ebm_level, evidence_score,
            summary, limitations, answer_allowed, use_category, quality_flags_json,
            exclusion_reasons_json, policy_version, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(paper_id, condition, intervention) DO UPDATE SET
            study_type = excluded.study_type,
            ebm_level = excluded.ebm_level,
            evidence_score = excluded.evidence_score,
            summary = excluded.summary,
            limitations = excluded.limitations,
            answer_allowed = excluded.answer_allowed,
            use_category = excluded.use_category,
            quality_flags_json = excluded.quality_flags_json,
            exclusion_reasons_json = excluded.exclusion_reasons_json,
            policy_version = excluded.policy_version,
            updated_at = excluded.updated_at
        """,
        (
            paper_id,
            card.condition,
            card.intervention,
            card.study_type,
            card.ebm_level,
            card.evidence_score,
            card.summary,
            card.limitations,
            1 if card.answer_allowed else 0,
            card.use_category,
            json.dumps(card.quality_flags, ensure_ascii=False),
            json.dumps(card.exclusion_reasons, ensure_ascii=False),
            card.policy_version,
            now,
            now,
        ),
    )
    row = conn.execute(
        """
        SELECT id FROM evidence_cards
        WHERE paper_id = ? AND condition = ? AND intervention = ?
        """,
        (paper_id, card.condition, card.intervention),
    ).fetchone()
    if row is None:
        raise RuntimeError("Failed to upsert evidence card.")
    evidence_card_id = int(row["id"])
    replace_evidence_card_concepts(conn, evidence_card_id, card.concept_matches)
    return evidence_card_id


def replace_evidence_card_concepts(
    conn: sqlite3.Connection,
    evidence_card_id: int,
    matches: list[ConceptMatch],
) -> None:
    now = datetime.now(UTC).isoformat()
    conn.execute("DELETE FROM evidence_card_concepts WHERE evidence_card_id = ?", (evidence_card_id,))
    seen: set[tuple[str, str]] = set()
    for match in matches:
        key = (match.concept_id, match.role)
        if key in seen:
            continue
        seen.add(key)
        conn.execute(
            """
            INSERT INTO evidence_card_concepts (
                evidence_card_id, concept_id, role, match_source, matched_text, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                evidence_card_id,
                match.concept_id,
                match.role,
                match.match_source,
                match.matched_text,
                now,
            ),
        )


def save_medical_evidence_logs(conn: sqlite3.Connection, logs: list[MedicalEvidenceLog]) -> None:
    for log in logs:
        conn.execute(
            """
            INSERT INTO medical_evidence_logs (source, endpoint, url, status_code, error, retrieved_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (log.source, log.endpoint, log.url, log.status_code, log.error, log.retrieved_at),
        )


def build_evidence_card(
    paper: PubMedPaper,
    condition: str,
    intervention: str,
    concepts: list[MedicalConcept] | None = None,
    condition_id: str | None = None,
    intervention_id: str | None = None,
) -> EvidenceCardDraft:
    study_type, ebm_level, base_score = classify_study(paper)
    has_abstract = bool(paper.abstract and paper.abstract.strip())
    evidence_score = base_score + (5 if has_abstract else 0)
    evidence_score = max(0, min(100, evidence_score))
    title_relevant = is_title_relevant(paper, intervention, concepts, condition_id, intervention_id)
    abstract_relevant = is_abstract_relevant(paper, concepts, condition_id, intervention_id)
    preclinical = is_preclinical_or_animal_study(paper)
    retracted = is_retracted_publication(paper)
    broad_multi_intervention = is_broad_multi_intervention_paper(paper, concepts or [], intervention_id)
    concept_matches = build_card_concept_matches(paper, concepts or [], condition_id, intervention_id)
    use_category, quality_flags, exclusion_reasons = classify_evidence_use(
        study_type=study_type,
        has_abstract=has_abstract,
        title_relevant=title_relevant,
        abstract_relevant=abstract_relevant,
        preclinical=preclinical,
        retracted=retracted,
        broad_multi_intervention=broad_multi_intervention,
    )
    answer_allowed = use_category == "patient_answer"
    summary = build_summary(paper, condition, intervention, study_type)
    limitations = build_limitations(
        has_abstract=has_abstract,
        study_type=study_type,
        title_relevant=title_relevant,
        abstract_relevant=abstract_relevant,
        preclinical=preclinical,
        retracted=retracted,
        broad_multi_intervention=broad_multi_intervention,
        use_category=use_category,
    )
    return EvidenceCardDraft(
        condition=condition,
        intervention=intervention,
        study_type=study_type,
        ebm_level=ebm_level,
        evidence_score=evidence_score,
        summary=summary,
        limitations=limitations,
        answer_allowed=answer_allowed,
        use_category=use_category,
        quality_flags=quality_flags,
        exclusion_reasons=exclusion_reasons,
        policy_version=POLICY_VERSION,
        condition_concept_id=condition_id,
        intervention_concept_id=intervention_id,
        concept_matches=concept_matches,
    )


def classify_evidence_use(
    *,
    study_type: str,
    has_abstract: bool,
    title_relevant: bool,
    abstract_relevant: bool,
    preclinical: bool,
    retracted: bool,
    broad_multi_intervention: bool,
) -> tuple[str, list[str], list[str]]:
    quality_flags: list[str] = []
    exclusion_reasons: list[str] = []

    if has_abstract:
        quality_flags.append("has_abstract")
    else:
        exclusion_reasons.append("missing_abstract")
    if title_relevant:
        quality_flags.append("direct_title_match")
    elif abstract_relevant:
        quality_flags.append("abstract_match_only")
    else:
        exclusion_reasons.append("insufficient_condition_or_intervention_relevance")
    if preclinical:
        exclusion_reasons.append("preclinical_or_animal_study")
    if retracted:
        exclusion_reasons.append("retracted_publication")
    if broad_multi_intervention:
        quality_flags.append("broad_multi_intervention")
    if study_type in PATIENT_ANSWER_STUDY_TYPES:
        quality_flags.append("high_level_study_type")

    if retracted or preclinical or not has_abstract or study_type in EXCLUDED_STUDY_TYPES:
        if study_type in EXCLUDED_STUDY_TYPES:
            exclusion_reasons.append(f"excluded_study_type:{study_type}")
        return "excluded", dedupe(quality_flags), dedupe(exclusion_reasons)

    if not title_relevant:
        if abstract_relevant:
            return "review_required", dedupe(quality_flags), dedupe(exclusion_reasons)
        return "excluded", dedupe(quality_flags), dedupe(exclusion_reasons)

    if broad_multi_intervention:
        return "review_required", dedupe(quality_flags), dedupe(exclusion_reasons)

    if study_type in PATIENT_ANSWER_STUDY_TYPES:
        return "patient_answer", dedupe(quality_flags), dedupe(exclusion_reasons)

    if study_type in SUPPORTING_STUDY_TYPES:
        return "supporting_reference", dedupe(quality_flags), dedupe(exclusion_reasons)

    return "review_required", dedupe(quality_flags), dedupe(exclusion_reasons)


def classify_study(paper: PubMedPaper) -> tuple[str, str, int]:
    text = " ".join([paper.article_type or "", paper.title, paper.abstract or ""]).lower()
    title = paper.title.lower()
    if "protocol" in title or "study protocol" in text or "trial protocol" in text:
        return "study_protocol", "protocol_not_evidence", 25
    if any(term in text for term in ["systematic review", "meta-analysis", "meta analysis"]):
        return "systematic_review_or_meta_analysis", "level_1", 90
    if any(term in text for term in ["randomized controlled trial", "randomised controlled trial", "randomized"]):
        return "randomized_controlled_trial", "level_2", 80
    if "clinical trial" in text:
        return "clinical_trial", "level_3", 65
    if any(term in text for term in ["cohort", "case-control", "cross-sectional", "observational"]):
        return "observational_study", "level_4", 50
    if "case report" in text:
        return "case_report", "level_5", 30
    if "review" in text:
        return "narrative_review", "level_5", 35
    return "unknown", "unclassified", 20


def search_evidence(conn: sqlite3.Connection, query: str, limit: int = 5) -> list[EvidenceHit]:
    terms = extract_evidence_terms(query)
    concepts = load_medical_concepts()
    query_matches = match_concepts(query, concepts, source="question")
    requested_by_role = concept_ids_by_role(query_matches)
    requested_intervention_ids = {match.concept_id for match in query_matches if match.concept_type == "intervention"}
    requested_intervention_labels = {
        concept.preferred_label_ko
        for concept in concepts
        if concept.concept_id in requested_intervention_ids
    }
    legacy_requested_interventions = extract_requested_interventions(query)
    if not terms:
        return []
    rows = conn.execute(
        """
        SELECT
            p.id AS paper_id, p.title, p.abstract, p.journal_title, p.publication_year,
            p.article_type, p.pmid, p.doi, p.pmcid, p.source_url,
            c.id AS card_id,
            c.condition, c.intervention, c.study_type, c.ebm_level, c.evidence_score,
            c.summary, c.limitations, c.use_category, c.quality_flags_json,
            c.exclusion_reasons_json, c.policy_version, c.updated_at AS retrieved_at
        FROM evidence_cards c
        JOIN medical_papers p ON p.id = c.paper_id
        WHERE c.use_category = 'patient_answer'
          AND COALESCE(p.article_type, '') NOT LIKE '%Retracted Publication%'
        ORDER BY c.evidence_score DESC, p.publication_year DESC
        """
    ).fetchall()
    hits: list[tuple[int, EvidenceHit]] = []
    for row in rows:
        card_concepts = get_evidence_card_concept_ids(conn, int(row["card_id"]))
        requested_labels = requested_intervention_labels or legacy_requested_interventions
        if requested_labels and row["intervention"] not in requested_labels:
            continue
        if card_concepts:
            if requested_intervention_ids and not requested_intervention_ids.intersection(card_concepts):
                continue
            if not card_satisfies_requested_roles(card_concepts, requested_by_role):
                continue
        searchable = " ".join(
            str(value or "")
            for value in [
                row["title"],
                row["abstract"],
                row["journal_title"],
                row["article_type"],
                row["condition"],
                row["intervention"],
                row["study_type"],
            ]
        ).lower()
        score = sum(1 for term in terms if term.lower() in searchable)
        if score:
            hits.append((score, row_to_evidence_hit(row, concept_ids=card_concepts)))
    hits.sort(key=lambda item: (item[1].evidence_score, item[0], item[1].publication_year or 0), reverse=True)
    return [hit for _, hit in hits[:limit]]


def has_sufficient_evidence(hits: list[EvidenceHit]) -> bool:
    return bool(hits and hits[0].evidence_score >= 65)


def build_medical_evidence_answer(hits: list[EvidenceHit]) -> str:
    if not has_sufficient_evidence(hits):
        return "현재 Medical Evidence KB만으로는 이 질문에 충분히 답할 수 있는 근거가 부족합니다."
    top = hits[:3]
    lines = ["현재 KB에 저장된 논문 근거에서는 다음과 같은 연구들이 확인됩니다."]
    for index, hit in enumerate(top, start=1):
        year = f" ({hit.publication_year})" if hit.publication_year else ""
        lines.append(
            f"{index}. {hit.title}{year}: {hit.study_type}, {hit.ebm_level}. {hit.summary}"
        )
    lines.append("이 답변은 초록과 PubMed 메타데이터 기반이며, 개인별 치료 효과나 치료 결정은 담당 의료진과 상의해야 합니다.")
    return "\n".join(lines)


def row_to_evidence_hit(row: sqlite3.Row, concept_ids: set[str] | None = None) -> EvidenceHit:
    return EvidenceHit(
        paper_id=int(row["paper_id"]),
        title=row["title"],
        abstract=row["abstract"],
        journal_title=row["journal_title"],
        publication_year=row["publication_year"],
        article_type=row["article_type"],
        pmid=row["pmid"],
        doi=row["doi"],
        pmcid=row["pmcid"],
        source_url=row["source_url"],
        retrieved_at=row["retrieved_at"],
        condition=row["condition"],
        intervention=row["intervention"],
        study_type=row["study_type"],
        ebm_level=row["ebm_level"],
        evidence_score=int(row["evidence_score"]),
        summary=row["summary"],
        limitations=row["limitations"],
        use_category=row["use_category"],
        quality_flags=json.loads(row["quality_flags_json"] or "[]"),
        exclusion_reasons=json.loads(row["exclusion_reasons_json"] or "[]"),
        policy_version=row["policy_version"],
        concept_ids=sorted(concept_ids or set()),
    )


def build_summary(paper: PubMedPaper, intervention: str, study_type: str) -> str:
    year = f"{paper.publication_year}년 " if paper.publication_year else ""
    return f"{year}{study_type}로 분류된 논문에서 {intervention} 관련 파킨슨병 근거가 보고되었습니다."


def build_limitations(
    *,
    has_abstract: bool,
    study_type: str,
    title_relevant: bool = True,
    abstract_relevant: bool = False,
    preclinical: bool = False,
    retracted: bool = False,
    broad_multi_intervention: bool = False,
    use_category: str = "excluded",
) -> str:
    limitations: list[str] = []
    if not has_abstract:
        limitations.append("초록이 없어 환자 답변 근거로 사용하지 않습니다.")
    if study_type == "unknown":
        limitations.append("연구유형을 명확히 분류하지 못했습니다.")
    if study_type == "study_protocol":
        limitations.append("연구 프로토콜은 결과 논문이 아니므로 환자 답변 근거로 사용하지 않습니다.")
    if not title_relevant:
        if abstract_relevant:
            limitations.append("제목 기준 관련성은 약하지만 초록에서 관련성이 확인되어 검토 필요 근거로 분류합니다.")
        else:
            limitations.append("질환/중재 관련성이 충분히 직접적이지 않아 환자 답변 근거에서 제외합니다.")
    if preclinical:
        limitations.append("동물실험, 세포실험 또는 전임상 연구로 판단되어 환자 답변 근거에서 제외합니다.")
    if retracted:
        limitations.append("철회된 논문으로 표시되어 환자 답변 근거에서 제외합니다.")
    if study_type == "case_report":
        limitations.append("증례보고는 환자-facing 일반 답변 근거에서 제외합니다.")
    if broad_multi_intervention:
        limitations.append("여러 중재가 섞인 광범위 논문으로 특정 중재 답변에는 운영자 검토가 필요합니다.")
    if use_category == "supporting_reference":
        limitations.append("배경 참고 근거로만 사용하며 환자-facing 답변 본문에는 사용하지 않습니다.")
    if use_category == "review_required":
        limitations.append("자동 분류상 운영자 검토가 필요하여 환자-facing 답변에는 사용하지 않습니다.")
    if not limitations:
        limitations.append("초록/메타데이터 기반 자동 분류이므로 원문 비판적 검토가 필요합니다.")
    return " ".join(limitations)


def is_preclinical_or_animal_study(paper: PubMedPaper) -> bool:
    text = " ".join([paper.title, paper.abstract or "", paper.article_type or ""]).lower()
    preclinical_patterns = [
        r"\b(mouse|mice|rat|rats|murine|zebrafish|rodent|rodents)\b",
        r"\b(mptp|6[- ]?ohda|rotenone|paraquat|sh-sy5y|pc12|bv2)\b",
        r"\b(in vitro|cell culture|cell line|animal model|rodent model|preclinical|pre-clinical)\b",
    ]
    return any(re.search(pattern, text) for pattern in preclinical_patterns)


def is_retracted_publication(paper: PubMedPaper) -> bool:
    text = " ".join([paper.article_type or "", paper.title, paper.abstract or ""]).lower()
    return "retracted publication" in text or "retraction of publication" in text


def is_condition_central(paper: PubMedPaper) -> bool:
    title = paper.title.lower()
    return "parkinson" in title


def is_intervention_central(paper: PubMedPaper, intervention: str) -> bool:
    title = paper.title.lower()
    signals = {
        "침": ["acupuncture", "electroacupuncture", "needle"],
        "한약": ["herbal", "herb", "plant-derived", "berberine", "astragalus", "cordyceps", "jiao-tai-wan", "formula"],
        "전통의학": ["traditional", "chinese medicine", "korean medicine", "plant-derived", "herbal"],
        "재활": ["rehabilitation", "exercise", "movement", "physical therapy"],
    }
    return any(signal in title for signal in signals.get(intervention, []))


def is_title_relevant(
    paper: PubMedPaper,
    intervention: str,
    concepts: list[MedicalConcept] | None,
    condition_id: str | None,
    intervention_id: str | None,
) -> bool:
    if not concepts:
        return is_condition_central(paper) and is_intervention_central(paper, intervention)
    title_matches = match_concepts(paper.title, concepts, source="title")
    matched_ids = {match.concept_id for match in title_matches}
    condition_ok = condition_id in matched_ids if condition_id else any(match.concept_type == "condition" for match in title_matches)
    intervention_ok = (
        intervention_id in matched_ids
        if intervention_id
        else any(match.concept_type == "intervention" for match in title_matches)
    )
    return bool(condition_ok and intervention_ok)


def is_abstract_relevant(
    paper: PubMedPaper,
    concepts: list[MedicalConcept] | None,
    condition_id: str | None,
    intervention_id: str | None,
) -> bool:
    if not paper.abstract:
        return False
    if not concepts:
        text = paper.abstract.lower()
        return "parkinson" in text
    abstract_matches = match_concepts(paper.abstract, concepts, source="abstract")
    matched_ids = {match.concept_id for match in abstract_matches}
    condition_ok = condition_id in matched_ids if condition_id else any(match.concept_type == "condition" for match in abstract_matches)
    intervention_ok = (
        intervention_id in matched_ids
        if intervention_id
        else any(match.concept_type == "intervention" for match in abstract_matches)
    )
    return bool(condition_ok and intervention_ok)


def is_broad_multi_intervention_paper(
    paper: PubMedPaper,
    concepts: list[MedicalConcept],
    intervention_id: str | None,
) -> bool:
    if not concepts:
        text = f"{paper.title} {paper.abstract or ''}".lower()
        return "acupuncture-related" in text or "various acupuncture" in text
    text = " ".join([paper.title, paper.abstract or ""])
    matches = match_concepts(text, concepts, source="title_abstract")
    intervention_ids = {
        match.concept_id
        for match in matches
        if match.concept_type == "intervention" and match.concept_id != intervention_id
    }
    broad_terms = [
        "acupuncture-related",
        "acupuncture related",
        "various acupuncture",
        "multiple acupuncture",
        "non-pharmacological",
        "complementary and alternative medicine",
    ]
    has_broad_term = any(term in text.lower() for term in broad_terms)
    return has_broad_term and bool(intervention_ids)


def build_card_concept_matches(
    paper: PubMedPaper,
    concepts: list[MedicalConcept],
    condition_id: str | None,
    intervention_id: str | None,
) -> list[ConceptMatch]:
    if not concepts:
        return []
    text = " ".join([paper.title, paper.abstract or ""])
    matches = match_concepts(text, concepts, source="title_abstract")
    forced: list[ConceptMatch] = []
    for concept_id in [condition_id, intervention_id]:
        if not concept_id:
            continue
        concept = concept_by_id(concepts, concept_id)
        if concept is None:
            continue
        forced.append(
            ConceptMatch(
                concept_id=concept.concept_id,
                concept_type=concept.concept_type,
                role=role_for_type(concept.concept_type),
                matched_text=concept.preferred_label_ko or concept.preferred_label_en,
                match_source="query_axis",
            )
        )
    return dedupe_concept_matches([*forced, *matches])


def dedupe_concept_matches(matches: list[ConceptMatch]) -> list[ConceptMatch]:
    output: list[ConceptMatch] = []
    seen: set[tuple[str, str]] = set()
    for match in matches:
        key = (match.concept_id, match.role)
        if key not in seen:
            seen.add(key)
            output.append(match)
    return output


def get_evidence_card_concept_ids(conn: sqlite3.Connection, evidence_card_id: int) -> set[str]:
    return {
        str(row["concept_id"])
        for row in conn.execute(
            "SELECT concept_id FROM evidence_card_concepts WHERE evidence_card_id = ?",
            (evidence_card_id,),
        ).fetchall()
    }


def concept_ids_by_role(matches: list[ConceptMatch]) -> dict[str, set[str]]:
    grouped: dict[str, set[str]] = {}
    for match in matches:
        grouped.setdefault(match.role, set()).add(match.concept_id)
    return grouped


def card_satisfies_requested_roles(card_concepts: set[str], requested_by_role: dict[str, set[str]]) -> bool:
    for role, requested_ids in requested_by_role.items():
        if requested_ids and not requested_ids.intersection(card_concepts):
            return False
    return True


def extract_evidence_terms(query: str) -> list[str]:
    terms: list[str] = []
    concepts = load_medical_concepts()
    matched_ids = {match.concept_id for match in match_concepts(query, concepts, source="question")}
    for concept in concepts:
        if concept.concept_id in matched_ids:
            terms.extend(concept.match_terms)
    terms.extend(token for token in re.split(r"[^0-9A-Za-z가-힣]+", query) if len(token) >= 2)
    return dedupe(terms)


def extract_requested_interventions(query: str) -> set[str]:
    normalized = query.lower()
    mapping = {
        "침": ["침", "침술", "전침", "acupuncture", "electroacupuncture"],
        "한약": ["한약", "herbal", "herbal medicine"],
        "전통의학": ["전통의학", "traditional medicine", "korean medicine", "chinese medicine"],
        "재활": ["재활", "rehabilitation", "exercise"],
    }
    requested: set[str] = set()
    for intervention, aliases in mapping.items():
        if any(alias.lower() in normalized for alias in aliases):
            requested.add(intervention)
    return requested


def canonical_key(paper: PubMedPaper) -> tuple[str, str]:
    doi = normalize_doi(paper.doi)
    if doi:
        return "doi", doi
    pmid = normalize_pmid(paper.pmid)
    if pmid:
        return "pmid", pmid
    pmcid = normalize_pmcid(paper.pmcid)
    if pmcid:
        return "pmcid", pmcid
    raise ValueError("Medical paper requires DOI, PMID, or PMCID.")


def find_existing_paper_id(conn: sqlite3.Connection, doi: str | None, pmid: str | None, pmcid: str | None) -> int | None:
    checks = [("doi", doi), ("pmid", pmid), ("pmcid", pmcid)]
    for column, value in checks:
        if not value:
            continue
        row = conn.execute(f"SELECT id FROM medical_papers WHERE {column} = ?", (value,)).fetchone()
        if row is not None:
            return int(row["id"])
    return None


def normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = value.strip().lower()
    cleaned = re.sub(r"^https?://(dx\.)?doi\.org/", "", cleaned)
    return cleaned or None


def normalize_pmid(value: str | None) -> str | None:
    if not value:
        return None
    digits = re.sub(r"\D", "", value)
    return digits or None


def normalize_pmcid(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = value.strip().upper()
    if cleaned and not cleaned.startswith("PMC"):
        cleaned = f"PMC{cleaned}"
    return cleaned or None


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


# Normalized UTF-8 general-evidence overrides. These keep the public function
# names stable while removing earlier Parkinson-specific/mojibake text.

def build_medical_evidence_answer(hits: list[EvidenceHit]) -> str:
    if not has_sufficient_evidence(hits):
        return "현재 Medical Evidence KB만으로는 이 질문에 충분히 답할 수 있는 근거가 부족합니다."
    top = hits[:3]
    lines = ["현재 KB에 저장된 논문 근거에서는 다음 연구들이 확인됩니다."]
    for index, hit in enumerate(top, start=1):
        year = f" ({hit.publication_year})" if hit.publication_year else ""
        lines.append(f"{index}. {hit.title}{year}: {hit.study_type}, {hit.ebm_level}. {hit.summary}")
    lines.append("이 답변은 초록과 PubMed 메타데이터 기반이며, 개인별 치료 효과나 치료 결정은 담당 의료진과 상의해야 합니다.")
    return "\n".join(lines)


def build_summary(paper: PubMedPaper, condition: str, intervention: str, study_type: str) -> str:
    year = f"{paper.publication_year}년 " if paper.publication_year else ""
    return f"{year}{study_type}로 분류된 논문에서 {condition}에 대한 {intervention} 관련 근거가 보고되었습니다."


def build_limitations(
    *,
    has_abstract: bool,
    study_type: str,
    title_relevant: bool = True,
    abstract_relevant: bool = False,
    preclinical: bool = False,
    retracted: bool = False,
    broad_multi_intervention: bool = False,
    use_category: str = "excluded",
) -> str:
    limitations: list[str] = []
    if not has_abstract:
        limitations.append("초록이 없어 환자 답변 근거로 사용하지 않습니다.")
    if study_type == "unknown":
        limitations.append("연구유형이 명확히 분류되지 않았습니다.")
    if study_type == "study_protocol":
        limitations.append("연구 프로토콜은 결과 논문이 아니므로 환자 답변 근거로 사용하지 않습니다.")
    if not title_relevant:
        if abstract_relevant:
            limitations.append("제목 기준 관련성은 약하지만 초록에서 관련성이 확인되어 검토 필요 근거로 분류합니다.")
        else:
            limitations.append("질환/중재 관련성이 충분히 직접적이지 않아 환자 답변 근거에서 제외합니다.")
    if preclinical:
        limitations.append("동물실험, 세포실험 또는 전임상 연구로 판단되어 환자 답변 근거에서 제외합니다.")
    if retracted:
        limitations.append("철회된 논문으로 표시되어 환자 답변 근거에서 제외합니다.")
    if study_type == "case_report":
        limitations.append("증례보고는 환자-facing 일반 답변 근거에서 제외합니다.")
    if broad_multi_intervention:
        limitations.append("여러 중재가 섞인 광범위 논문으로 특정 중재 답변에는 운영자 검토가 필요합니다.")
    if use_category == "supporting_reference":
        limitations.append("배경 참고 근거로만 사용하며 환자-facing 답변 본문에는 사용하지 않습니다.")
    if use_category == "review_required":
        limitations.append("자동 분류 해석 검토가 필요하여 환자-facing 답변에는 사용하지 않습니다.")
    if not limitations:
        limitations.append("초록/메타데이터 기반 자동 분류이므로 원문 비판적 검토가 필요합니다.")
    return " ".join(limitations)


def is_condition_central(paper: PubMedPaper, condition: str = "") -> bool:
    text = paper.title.lower()
    terms = normalized_label_terms(condition) or [
        "parkinson",
        "stroke",
        "facial palsy",
        "bell palsy",
        "low back pain",
        "back pain",
        "neck pain",
        "knee osteoarthritis",
        "insomnia",
        "depression",
        "anxiety",
        "headache",
        "migraine",
        "dyspepsia",
    ]
    return any(term in text for term in terms)


def is_intervention_central(paper: PubMedPaper, intervention: str) -> bool:
    title = paper.title.lower()
    signals = {
        "침": ["acupuncture", "needle therapy"],
        "전침": ["electroacupuncture", "electro-acupuncture"],
        "뜸": ["moxibustion"],
        "부항": ["cupping"],
        "추나": ["chuna", "tuina", "manual therapy"],
        "턱관절균형요법": ["temporomandibular joint balancing therapy", "tbt"],
        "도침": ["acupotomy", "needle knife", "acupotome"],
        "약침": ["pharmacopuncture", "herbal acupuncture", "aqua acupuncture"],
        "한약": ["herbal", "herb", "traditional herbal medicine", "formula"],
        "매선": ["thread embedding", "catgut embedding", "embedding acupuncture"],
    }
    return any(signal in title for signal in signals.get(intervention, normalized_label_terms(intervention)))


def is_title_relevant(
    paper: PubMedPaper,
    intervention: str,
    concepts: list[MedicalConcept] | None,
    condition_id: str | None,
    intervention_id: str | None,
) -> bool:
    if not concepts:
        return is_condition_central(paper) and is_intervention_central(paper, intervention)
    title_matches = match_concepts(paper.title, concepts, source="title")
    matched_ids = {match.concept_id for match in title_matches}
    condition_ok = condition_id in matched_ids if condition_id else any(match.concept_type == "condition" for match in title_matches)
    intervention_ok = (
        intervention_id in matched_ids
        if intervention_id
        else any(match.concept_type == "intervention" for match in title_matches)
    )
    return bool(condition_ok and intervention_ok)


def is_abstract_relevant(
    paper: PubMedPaper,
    concepts: list[MedicalConcept] | None,
    condition_id: str | None,
    intervention_id: str | None,
) -> bool:
    if not paper.abstract:
        return False
    if not concepts:
        text = paper.abstract.lower()
        return any(
            term in text
            for term in [
                "parkinson",
                "stroke",
                "facial palsy",
                "bell palsy",
                "low back pain",
                "back pain",
                "neck pain",
                "knee osteoarthritis",
                "insomnia",
                "depression",
                "anxiety",
                "headache",
                "migraine",
                "dyspepsia",
            ]
        )
    abstract_matches = match_concepts(paper.abstract, concepts, source="abstract")
    matched_ids = {match.concept_id for match in abstract_matches}
    condition_ok = condition_id in matched_ids if condition_id else any(match.concept_type == "condition" for match in abstract_matches)
    intervention_ok = (
        intervention_id in matched_ids
        if intervention_id
        else any(match.concept_type == "intervention" for match in abstract_matches)
    )
    return bool(condition_ok and intervention_ok)


def extract_evidence_terms(query: str) -> list[str]:
    terms: list[str] = []
    concepts = load_medical_concepts()
    matched_ids = {match.concept_id for match in match_concepts(query, concepts, source="question")}
    for concept in concepts:
        if concept.concept_id in matched_ids:
            terms.extend(concept.match_terms)
    terms.extend(token for token in re.split(r"[^0-9A-Za-z가-힣]+", query) if len(token) >= 2)
    return dedupe(terms)


def extract_requested_interventions(query: str) -> set[str]:
    concepts = load_medical_concepts()
    return {
        concept.preferred_label_ko
        for concept in concepts
        if concept.concept_type == "intervention"
        and any(match.concept_id == concept.concept_id for match in match_concepts(query, [concept], source="question"))
    }


def normalized_label_terms(label: str) -> list[str]:
    raw = label.lower()
    stripped = re.sub(r"[^0-9a-z가-힣]+", " ", raw)
    terms = [term for term in stripped.split() if len(term) >= 2]
    if raw.strip():
        terms.append(raw.strip())
    return dedupe(terms)


def build_card_concept_matches(
    paper: PubMedPaper,
    concepts: list[MedicalConcept],
    condition_id: str | None,
    intervention_id: str | None,
) -> list[ConceptMatch]:
    if not concepts:
        return []
    text = " ".join([paper.title, paper.abstract or ""])
    raw_matches = match_concepts(text, concepts, source="title_abstract")
    filtered_matches = [
        match
        for match in raw_matches
        if not (
            match.concept_type == "condition"
            and condition_id is not None
            and match.concept_id != condition_id
        )
    ]
    forced: list[ConceptMatch] = []
    for concept_id in [condition_id, intervention_id]:
        if not concept_id:
            continue
        concept = concept_by_id(concepts, concept_id)
        if concept is None:
            continue
        forced.append(
            ConceptMatch(
                concept_id=concept.concept_id,
                concept_type=concept.concept_type,
                role=role_for_type(concept.concept_type),
                matched_text=concept.preferred_label_ko or concept.preferred_label_en,
                match_source="query_axis",
            )
        )
    return dedupe_concept_matches([*forced, *filtered_matches])


def search_evidence(conn: sqlite3.Connection, query: str, limit: int = 5) -> list[EvidenceHit]:
    terms = extract_evidence_terms(query)
    concepts = load_medical_concepts()
    query_matches = match_concepts(query, concepts, source="question")
    requested_by_role = concept_ids_by_role(query_matches)
    requested_intervention_ids = {match.concept_id for match in query_matches if match.concept_type == "intervention"}
    requested_intervention_labels = {
        concept.preferred_label_ko
        for concept in concepts
        if concept.concept_id in requested_intervention_ids
    }
    legacy_requested_interventions = extract_requested_interventions(query)
    if not terms:
        return []
    rows = conn.execute(
        """
        SELECT
            p.id AS paper_id, p.title, p.abstract, p.journal_title, p.publication_year,
            p.article_type, p.pmid, p.doi, p.pmcid, p.source_url,
            c.id AS card_id,
            c.condition, c.intervention, c.study_type, c.ebm_level, c.evidence_score,
            c.summary, c.limitations, c.use_category, c.quality_flags_json,
            c.exclusion_reasons_json, c.policy_version, c.updated_at AS retrieved_at
        FROM evidence_cards c
        JOIN medical_papers p ON p.id = c.paper_id
        WHERE c.use_category = 'patient_answer'
          AND COALESCE(p.article_type, '') NOT LIKE '%Retracted Publication%'
        ORDER BY c.evidence_score DESC, p.publication_year DESC
        """
    ).fetchall()
    hits: list[tuple[int, EvidenceHit]] = []
    for row in rows:
        quality_flags = json.loads(row["quality_flags_json"] or "[]")
        if "direct_title_match" not in quality_flags:
            continue
        card_concepts = get_evidence_card_concept_ids(conn, int(row["card_id"]))
        requested_labels = requested_intervention_labels or legacy_requested_interventions
        if requested_labels and row["intervention"] not in requested_labels:
            continue
        if card_concepts:
            if requested_intervention_ids and not requested_intervention_ids.intersection(card_concepts):
                continue
            if not card_satisfies_requested_roles(card_concepts, requested_by_role):
                continue
        searchable = " ".join(
            str(value or "")
            for value in [
                row["title"],
                row["abstract"],
                row["journal_title"],
                row["article_type"],
                row["condition"],
                row["intervention"],
                row["study_type"],
            ]
        ).lower()
        score = sum(1 for term in terms if term.lower() in searchable)
        if score:
            hits.append((score, row_to_evidence_hit(row, concept_ids=card_concepts)))
    hits.sort(key=lambda item: (item[1].evidence_score, item[0], item[1].publication_year or 0), reverse=True)
    return [hit for _, hit in hits[:limit]]


def extract_evidence_terms(query: str) -> list[str]:
    terms: list[str] = []
    concepts = load_medical_concepts()
    matched_ids = {match.concept_id for match in match_concepts(query, concepts, source="question")}
    for concept in concepts:
        if concept.concept_id in matched_ids:
            terms.extend(concept.match_terms)
    terms.extend(token for token in re.split(r"[^0-9A-Za-z가-힣]+", query) if len(token) >= 2)
    return dedupe(terms)


def normalized_label_terms(label: str) -> list[str]:
    raw = label.lower()
    stripped = re.sub(r"[^0-9a-z가-힣]+", " ", raw)
    terms = [term for term in stripped.split() if len(term) >= 2]
    if raw.strip():
        terms.append(raw.strip())
    return dedupe(terms)


# Retrieval Quality Gate v1 overrides.
# Keep these definitions at the end of the module so older compatibility
# helpers above cannot accidentally relax patient-facing evidence retrieval.


def search_evidence(conn: sqlite3.Connection, query: str, limit: int = 5) -> list[EvidenceHit]:
    terms = extract_evidence_terms(query)
    concepts = load_medical_concepts()
    query_matches = match_concepts(query, concepts, source="question")
    requested_by_role = concept_ids_by_role(query_matches)
    requested_condition_ids = {match.concept_id for match in query_matches if match.concept_type == "condition"}
    requested_intervention_ids = {match.concept_id for match in query_matches if match.concept_type == "intervention"}
    requested_intervention_labels = {
        concept.preferred_label_ko
        for concept in concepts
        if concept.concept_id in requested_intervention_ids
    }
    legacy_requested_interventions = extract_requested_interventions(query)
    if not terms:
        return []

    rows = conn.execute(
        """
        SELECT
            p.id AS paper_id, p.title, p.abstract, p.journal_title, p.publication_year,
            p.article_type, p.pmid, p.doi, p.pmcid, p.source_url,
            c.id AS card_id,
            c.condition, c.intervention, c.study_type, c.ebm_level, c.evidence_score,
            c.summary, c.limitations, c.use_category, c.quality_flags_json,
            c.exclusion_reasons_json, c.policy_version, c.updated_at AS retrieved_at
        FROM evidence_cards c
        JOIN medical_papers p ON p.id = c.paper_id
        WHERE c.use_category = 'patient_answer'
          AND COALESCE(p.article_type, '') NOT LIKE '%Retracted Publication%'
        ORDER BY c.evidence_score DESC, p.publication_year DESC
        """
    ).fetchall()

    hits: list[tuple[int, EvidenceHit]] = []
    for row in rows:
        quality_flags = json.loads(row["quality_flags_json"] or "[]")
        if "direct_title_match" not in quality_flags:
            continue

        card_concepts = get_evidence_card_concept_ids(conn, int(row["card_id"]))
        if requested_condition_ids and not card_matches_requested_conditions(
            card_concepts,
            requested_condition_ids,
            str(row["condition"] or ""),
            concepts,
        ):
            continue
        if requested_intervention_ids and not card_matches_requested_interventions(
            card_concepts,
            requested_intervention_ids,
            str(row["intervention"] or ""),
            concepts,
        ):
            continue

        requested_labels = requested_intervention_labels or legacy_requested_interventions
        if requested_labels and row["intervention"] not in requested_labels:
            continue
        if card_concepts and not card_satisfies_requested_roles(card_concepts, requested_by_role):
            continue

        searchable = " ".join(
            str(value or "")
            for value in [
                row["title"],
                row["abstract"],
                row["journal_title"],
                row["article_type"],
                row["condition"],
                row["intervention"],
                row["study_type"],
            ]
        ).lower()
        retrieval_score = sum(1 for term in terms if term.lower() in searchable)
        if retrieval_score:
            hits.append((retrieval_score, row_to_evidence_hit(row, concept_ids=card_concepts)))

    hits.sort(key=lambda item: (item[1].evidence_score, item[0], item[1].publication_year or 0), reverse=True)
    return [hit for _, hit in hits[:limit]]


def card_matches_requested_conditions(
    card_concepts: set[str],
    requested_condition_ids: set[str],
    condition_label: str,
    concepts: list[MedicalConcept],
) -> bool:
    if card_concepts:
        return bool(card_concepts.intersection(requested_condition_ids))
    requested_labels = {
        concept.preferred_label_en.lower()
        for concept in concepts
        if concept.concept_id in requested_condition_ids
    } | {
        concept.preferred_label_ko.lower()
        for concept in concepts
        if concept.concept_id in requested_condition_ids
    }
    return condition_label.lower() in requested_labels


def card_matches_requested_interventions(
    card_concepts: set[str],
    requested_intervention_ids: set[str],
    intervention_label: str,
    concepts: list[MedicalConcept],
) -> bool:
    if card_concepts:
        return bool(card_concepts.intersection(requested_intervention_ids))
    requested_labels = {
        concept.preferred_label_ko.lower()
        for concept in concepts
        if concept.concept_id in requested_intervention_ids
    } | {
        concept.preferred_label_en.lower()
        for concept in concepts
        if concept.concept_id in requested_intervention_ids
    }
    return intervention_label.lower() in requested_labels


def extract_evidence_terms(query: str) -> list[str]:
    terms: list[str] = []
    concepts = load_medical_concepts()
    matched_ids = {match.concept_id for match in match_concepts(query, concepts, source="question")}
    for concept in concepts:
        if concept.concept_id in matched_ids:
            terms.extend(concept.match_terms)
    terms.extend(token for token in re.split(r"[^0-9A-Za-z가-힣]+", query) if len(token) >= 2)
    return dedupe(terms)


def normalized_label_terms(label: str) -> list[str]:
    raw = label.lower()
    stripped = re.sub(r"[^0-9a-z가-힣]+", " ", raw)
    terms = [term for term in stripped.split() if len(term) >= 2]
    if raw.strip():
        terms.append(raw.strip())
    return dedupe(terms)
