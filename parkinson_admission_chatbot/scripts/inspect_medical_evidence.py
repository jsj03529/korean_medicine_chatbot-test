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
from admission_chatbot.concept_dictionary import concept_by_id, load_medical_concepts
from admission_chatbot.storage import connect, initialize_schema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect Medical Evidence KB policy categories.")
    parser.add_argument("--condition", help="Condition concept_id or stored label.")
    parser.add_argument("--intervention", help="Intervention concept_id or stored Korean label.")
    parser.add_argument(
        "--category",
        choices=["patient_answer", "supporting_reference", "review_required", "excluded"],
        help="Filter detail rows by use category.",
    )
    parser.add_argument("--limit", type=int, default=10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = load_settings(PROJECT_ROOT)
    concepts = load_medical_concepts(PROJECT_ROOT / "configs" / "medical_concepts.yaml")
    condition_label = resolve_concept_label(args.condition, concepts) if args.condition else None
    intervention_label = resolve_intervention_label(args.intervention, concepts) if args.intervention else None

    conn = connect(settings.database_url, PROJECT_ROOT)
    initialize_schema(conn)
    report = {
        "summary": summarize(conn, condition_label, intervention_label),
        "top_exclusion_reasons": top_exclusion_reasons(conn, condition_label, intervention_label),
        "top_patient_answer": list_cards(conn, condition_label, intervention_label, "patient_answer", args.limit),
        "top_review_required": list_cards(conn, condition_label, intervention_label, "review_required", args.limit),
    }
    if args.category:
        report["filtered_cards"] = list_cards(conn, condition_label, intervention_label, args.category, args.limit)
    conn.close()

    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def resolve_intervention_label(intervention: str, concepts) -> str:
    concept = concept_by_id(concepts, intervention)
    if concept is not None:
        return concept.preferred_label_ko
    return intervention


def resolve_concept_label(concept_value: str, concepts) -> str:
    concept = concept_by_id(concepts, concept_value)
    if concept is not None:
        return concept.preferred_label_en if concept.concept_type == "condition" else concept.preferred_label_ko
    return concept_value


def summarize(conn, condition_label: str | None, intervention_label: str | None) -> list[dict]:
    where_parts: list[str] = []
    params: list[str] = []
    if condition_label:
        where_parts.append("condition = ?")
        params.append(condition_label)
    if intervention_label:
        where_parts.append("intervention = ?")
        params.append(intervention_label)
    where = f"WHERE {' AND '.join(where_parts)}" if where_parts else ""
    rows = conn.execute(
        f"""
        SELECT condition, intervention, use_category, COUNT(*) AS count
        FROM evidence_cards
        {where}
        GROUP BY condition, intervention, use_category
        ORDER BY condition, intervention, use_category
        """,
        tuple(params),
    ).fetchall()
    grouped: dict[tuple[str, str], dict[str, int | str]] = {}
    for row in rows:
        key = (row["condition"], row["intervention"])
        item = grouped.setdefault(key, {"condition": row["condition"], "intervention": row["intervention"]})
        item[row["use_category"]] = int(row["count"])
    return list(grouped.values())


def top_exclusion_reasons(conn, condition_label: str | None, intervention_label: str | None) -> list[dict]:
    where_parts: list[str] = []
    params: list[str] = []
    if condition_label:
        where_parts.append("condition = ?")
        params.append(condition_label)
    if intervention_label:
        where_parts.append("intervention = ?")
        params.append(intervention_label)
    where = f"WHERE {' AND '.join(where_parts)}" if where_parts else ""
    rows = conn.execute(
        f"SELECT exclusion_reasons_json FROM evidence_cards {where}",
        tuple(params),
    ).fetchall()
    counter: Counter[str] = Counter()
    for row in rows:
        for reason in json.loads(row["exclusion_reasons_json"] or "[]"):
            counter[str(reason)] += 1
    return [{"reason": reason, "count": count} for reason, count in counter.most_common(20)]


def list_cards(conn, condition_label: str | None, intervention_label: str | None, category: str, limit: int) -> list[dict]:
    where = ["c.use_category = ?"]
    params: list[str | int] = [category]
    if condition_label:
        where.append("c.condition = ?")
        params.append(condition_label)
    if intervention_label:
        where.append("c.intervention = ?")
        params.append(intervention_label)
    params.append(limit)
    rows = conn.execute(
        f"""
        SELECT
            c.condition,
            c.intervention,
            c.study_type,
            c.ebm_level,
            c.evidence_score,
            c.quality_flags_json,
            c.exclusion_reasons_json,
            c.limitations,
            p.title,
            p.publication_year,
            p.pmid,
            p.doi,
            p.source_url
        FROM evidence_cards c
        JOIN medical_papers p ON p.id = c.paper_id
        WHERE {' AND '.join(where)}
        ORDER BY c.evidence_score DESC, p.publication_year DESC
        LIMIT ?
        """,
        tuple(params),
    ).fetchall()
    return [
        {
            "intervention": row["intervention"],
            "condition": row["condition"],
            "title": row["title"],
            "year": row["publication_year"],
            "pmid": row["pmid"],
            "doi": row["doi"],
            "source_url": row["source_url"],
            "study_type": row["study_type"],
            "ebm_level": row["ebm_level"],
            "score": row["evidence_score"],
            "quality_flags": json.loads(row["quality_flags_json"] or "[]"),
            "exclusion_reasons": json.loads(row["exclusion_reasons_json"] or "[]"),
            "limitations": row["limitations"],
        }
        for row in rows
    ]


if __name__ == "__main__":
    raise SystemExit(main())
