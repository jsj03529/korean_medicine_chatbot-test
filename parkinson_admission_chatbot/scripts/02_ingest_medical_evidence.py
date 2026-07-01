from __future__ import annotations

import argparse
import json
import sys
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest PubMed metadata into the Medical Evidence KB.")
    parser.add_argument("--retmax", type=int, default=50)
    parser.add_argument("--mindate", default="2015")
    parser.add_argument("--maxdate", default="2026")
    parser.add_argument("--intervention", default="all", help="Intervention concept_id from configs/medical_concepts.yaml, or all.")
    parser.add_argument("--condition", default="parkinson_disease", help="Condition concept_id from configs/medical_concepts.yaml.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = load_settings(PROJECT_ROOT)
    if not settings.ncbi_email:
        raise SystemExit("NCBI_EMAIL is required. Add it to .env before running PubMed ingestion.")

    concept_path = PROJECT_ROOT / "configs" / "medical_concepts.yaml"
    concepts = load_medical_concepts(concept_path)
    queries = load_evidence_queries_from_concepts(concept_path, condition_id=args.condition)
    if args.intervention != "all":
        queries = [query for query in queries if query.intervention_id == args.intervention]
    if not queries:
        raise SystemExit(f"No evidence queries matched intervention={args.intervention!r}.")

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

    summary = {"concepts": len(concepts), "queries": 0, "pmids": 0, "papers": 0, "evidence_cards": 0}
    try:
        for query in queries:
            pmids = client.search(query.query, retmax=args.retmax, mindate=args.mindate, maxdate=args.maxdate)
            papers = client.fetch_details(pmids)
            summary["queries"] += 1
            summary["pmids"] += len(pmids)
            summary["papers"] += len(papers)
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
                summary["evidence_cards"] += 1
        save_medical_evidence_logs(conn, client.logs)
        conn.commit()
    finally:
        conn.close()

    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
