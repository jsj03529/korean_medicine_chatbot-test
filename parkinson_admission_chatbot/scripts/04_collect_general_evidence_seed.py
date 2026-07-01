from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from admission_chatbot.config import load_settings
from admission_chatbot.concept_dictionary import concept_by_id, concepts_by_type, load_medical_concepts, sync_medical_concepts
from admission_chatbot.medical_evidence import (
    EvidenceQuery,
    build_evidence_card,
    load_evidence_queries_from_concepts,
    save_medical_evidence_logs,
    upsert_evidence_card,
    upsert_medical_paper,
)
from admission_chatbot.pubmed_client import PubMedClient
from admission_chatbot.storage import connect, initialize_schema


DEFAULT_CONDITIONS = [
    "parkinson_disease",
    "stroke",
    "facial_palsy",
    "low_back_pain",
    "neck_pain",
    "knee_osteoarthritis",
    "insomnia",
    "depression_anxiety",
    "headache_migraine",
    "functional_dyspepsia",
]

DEFAULT_INTERVENTIONS = [
    "acupuncture",
    "electroacupuncture",
    "moxibustion",
    "cupping",
    "chuna",
    "tbt",
    "acupotomy",
    "pharmacopuncture",
    "herbal_medicine",
    "thread_embedding",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect a small multi-condition Korean medicine evidence seed dataset.")
    parser.add_argument("--mindate", default="2015")
    parser.add_argument("--maxdate", default="2026")
    parser.add_argument("--retmax-per-query", type=int, default=10)
    parser.add_argument("--max-queries", type=int, default=30)
    parser.add_argument("--conditions", nargs="*", default=[], help="Condition concept_ids. Defaults to the general seed profile.")
    parser.add_argument("--interventions", nargs="*", default=[], help="Intervention concept_ids. Defaults to the general seed profile.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned PubMed queries without DB writes or API calls.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    concept_path = PROJECT_ROOT / "configs" / "medical_concepts.yaml"
    concepts = load_medical_concepts(concept_path)
    selected_conditions = args.conditions or DEFAULT_CONDITIONS
    selected_interventions = args.interventions or DEFAULT_INTERVENTIONS
    validate_concept_ids(concepts, selected_conditions, "condition")
    validate_concept_ids(concepts, selected_interventions, "intervention")
    queries = build_seed_queries(concept_path, selected_conditions, selected_interventions, args.max_queries)

    if args.dry_run:
        return print_json(
            {
                "dry_run": True,
                "mindate": args.mindate,
                "maxdate": args.maxdate,
                "retmax_per_query": args.retmax_per_query,
                "max_queries": args.max_queries,
                "planned_queries": [query_as_dict(query) for query in queries],
                "planned_query_count": len(queries),
            }
        )

    settings = load_settings(PROJECT_ROOT)
    if not settings.ncbi_email:
        raise SystemExit("NCBI_EMAIL is required. Add it to .env before live PubMed ingestion.")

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

    per_query_results: list[dict] = []
    try:
        for query in queries:
            pmids = client.search(query.query, retmax=args.retmax_per_query, mindate=args.mindate, maxdate=args.maxdate)
            papers = client.fetch_details(pmids)
            category_counts: Counter[str] = Counter()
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
                category_counts[card.use_category] += 1
            conn.commit()
            per_query_results.append(
                {
                    **query_as_dict(query, include_query=False),
                    "fetched_pmids": len(pmids),
                    "fetched_papers": len(papers),
                    "use_category_counts": dict(sorted(category_counts.items())),
                }
            )
        save_medical_evidence_logs(conn, client.logs)
        conn.commit()
        report = {
            "dry_run": False,
            "mindate": args.mindate,
            "maxdate": args.maxdate,
            "retmax_per_query": args.retmax_per_query,
            "query_count": len(queries),
            "results": per_query_results,
            "stored_summary": summarize_stored_cards(conn),
        }
    finally:
        conn.close()

    return print_json(report)


def validate_concept_ids(concepts, concept_ids: list[str], concept_type: str) -> None:
    valid = {concept.concept_id for concept in concepts_by_type(concepts, concept_type)}
    missing = [concept_id for concept_id in concept_ids if concept_id not in valid]
    if missing:
        raise SystemExit(f"Unknown {concept_type} concept_ids: {', '.join(missing)}")


def build_seed_queries(
    concept_path: Path,
    condition_ids: list[str],
    intervention_ids: list[str],
    max_queries: int,
) -> list[EvidenceQuery]:
    output: list[EvidenceQuery] = []
    for condition_id in condition_ids:
        queries = load_evidence_queries_from_concepts(concept_path, condition_id=condition_id)
        query_by_intervention = {query.intervention_id: query for query in queries}
        for intervention_id in intervention_ids:
            query = query_by_intervention.get(intervention_id)
            if query is not None:
                output.append(query)
            if len(output) >= max_queries:
                return output
    return output


def query_as_dict(query: EvidenceQuery, include_query: bool = True) -> dict:
    payload = {
        "condition_id": query.condition_id,
        "condition": query.condition,
        "intervention_id": query.intervention_id,
        "intervention": query.intervention_label,
    }
    if include_query:
        payload["query"] = query.query
    return payload


def summarize_stored_cards(conn) -> list[dict]:
    grouped: dict[tuple[str, str], dict] = defaultdict(lambda: {"use_category_counts": {}})
    rows = conn.execute(
        """
        SELECT condition, intervention, use_category, COUNT(*) AS count
        FROM evidence_cards
        GROUP BY condition, intervention, use_category
        ORDER BY condition, intervention, use_category
        """
    ).fetchall()
    for row in rows:
        key = (row["condition"], row["intervention"])
        item = grouped[key]
        item["condition"] = row["condition"]
        item["intervention"] = row["intervention"]
        item["use_category_counts"][row["use_category"]] = int(row["count"])
    return list(grouped.values())


def print_json(payload: dict) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
