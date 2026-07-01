from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from admission_chatbot.config import load_settings
from admission_chatbot.concept_dictionary import load_medical_concepts, sync_medical_concepts
from admission_chatbot.medical_evidence import (
    build_evidence_card,
    load_evidence_queries_from_concepts,
    save_medical_evidence_logs,
    upsert_evidence_card,
    upsert_medical_paper,
)
from admission_chatbot.pubmed_client import PubMedClient
from admission_chatbot.storage import connect, initialize_schema


DEFAULT_RETMAX_BY_INTERVENTION = {
    "acupuncture": 50,
    "electroacupuncture": 40,
    "moxibustion": 40,
    "cupping": 40,
    "chuna": 40,
    "tbt": 20,
    "acupotomy": 40,
    "pharmacopuncture": 40,
    "herbal_medicine": 80,
    "thread_embedding": 30,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect a balanced test evidence dataset by intervention concept.")
    parser.add_argument("--mindate", default="2010")
    parser.add_argument("--maxdate", default="2026")
    parser.add_argument("--condition", default="parkinson_disease")
    parser.add_argument(
        "--interventions",
        nargs="*",
        default=[],
        help="Optional intervention concept_ids. Defaults to all intervention concepts in the test profile.",
    )
    parser.add_argument("--retmax", type=int, default=None, help="Override retmax for every intervention.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = load_settings(PROJECT_ROOT)
    if not settings.ncbi_email:
        raise SystemExit("NCBI_EMAIL is required. Add it to .env before running PubMed ingestion.")

    concept_path = PROJECT_ROOT / "configs" / "medical_concepts.yaml"
    concepts = load_medical_concepts(concept_path)
    queries = load_evidence_queries_from_concepts(concept_path, condition_id=args.condition)
    query_by_id = {query.intervention_id: query for query in queries}
    selected_ids = args.interventions or list(DEFAULT_RETMAX_BY_INTERVENTION)
    missing = [concept_id for concept_id in selected_ids if concept_id not in query_by_id]
    if missing:
        raise SystemExit(f"Unknown or non-queryable intervention concept_ids: {', '.join(missing)}")

    conn = connect(settings.database_url, PROJECT_ROOT)
    initialize_schema(conn)
    sync_medical_concepts(conn, concepts)
    client = PubMedClient(
        email=settings.ncbi_email,
        tool_name=settings.ncbi_tool_name,
        api_key=settings.ncbi_api_key or None,
        sleep_seconds=settings.request_sleep_seconds,
        max_retries=settings.max_retries,
    )

    results = []
    try:
        for intervention_id in selected_ids:
            query = query_by_id[intervention_id]
            retmax = args.retmax if args.retmax is not None else DEFAULT_RETMAX_BY_INTERVENTION.get(intervention_id, 30)
            pmids = client.search(query.query, retmax=retmax, mindate=args.mindate, maxdate=args.maxdate)
            papers = client.fetch_details(pmids)
            for paper in papers:
                paper_id = upsert_medical_paper(conn, paper)
                card = build_evidence_card(
                    paper,
                    condition=query.condition,
                    intervention=query.intervention_label,
                    concepts=concepts,
                    condition_id=query.condition_id,
                    intervention_id=query.intervention_id,
                )
                upsert_evidence_card(conn, paper_id, card)
            conn.commit()
            results.append(summarize_intervention(conn, query.intervention_label, intervention_id, len(pmids), len(papers), retmax))
        save_medical_evidence_logs(conn, client.logs)
        conn.commit()
    finally:
        conn.close()

    report = {
        "condition": args.condition,
        "mindate": args.mindate,
        "maxdate": args.maxdate,
        "interventions": results,
    }
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def summarize_intervention(
    conn,
    intervention_label: str,
    intervention_id: str,
    fetched_pmids: int,
    fetched_papers: int,
    retmax: int,
) -> dict:
    rows = conn.execute(
        """
        SELECT
            p.title,
            p.publication_year,
            p.pmid,
            c.study_type,
            c.ebm_level,
            c.evidence_score,
            c.answer_allowed,
            c.use_category,
            c.exclusion_reasons_json,
            c.limitations
        FROM evidence_cards c
        JOIN medical_papers p ON p.id = c.paper_id
        WHERE c.intervention = ?
        ORDER BY c.answer_allowed DESC, c.evidence_score DESC, p.publication_year DESC
        """,
        (intervention_label,),
    ).fetchall()
    study_counts = Counter(str(row["study_type"]) for row in rows)
    category_counts = Counter(str(row["use_category"]) for row in rows)
    answer_allowed_rows = [row for row in rows if int(row["answer_allowed"]) == 1]
    preclinical_excluded = [
        row for row in rows if "preclinical_or_animal_study" in str(row["exclusion_reasons_json"] or "")
    ]
    return {
        "intervention_id": intervention_id,
        "intervention": intervention_label,
        "retmax": retmax,
        "fetched_pmids": fetched_pmids,
        "fetched_papers": fetched_papers,
        "stored_cards_total": len(rows),
        "answer_allowed_total": len(answer_allowed_rows),
        "preclinical_excluded_total": len(preclinical_excluded),
        "study_type_counts": dict(sorted(study_counts.items())),
        "use_category_counts": dict(sorted(category_counts.items())),
        "top_answer_allowed": [
            {
                "title": row["title"],
                "year": row["publication_year"],
                "pmid": row["pmid"],
                "study_type": row["study_type"],
                "score": row["evidence_score"],
            }
            for row in answer_allowed_rows[:3]
        ],
    }


if __name__ == "__main__":
    raise SystemExit(main())
