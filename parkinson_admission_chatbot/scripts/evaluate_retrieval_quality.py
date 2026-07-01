from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from admission_chatbot.config import load_settings
from admission_chatbot.evidence_pack import EvidencePack, EvidencePackItem, build_evidence_pack
from admission_chatbot.storage import connect, initialize_schema


DEFAULT_GOLD_PATH = PROJECT_ROOT / "configs" / "retrieval_quality_gold.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality against gold questions.")
    parser.add_argument("--config", type=Path, default=DEFAULT_GOLD_PATH)
    parser.add_argument("--question", help="Evaluate only a matching gold question id or exact question text.")
    parser.add_argument("--limit", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = load_settings(PROJECT_ROOT)
    conn = connect(settings.database_url, PROJECT_ROOT)
    initialize_schema(conn)
    gold_questions = load_gold_questions(args.config)
    if args.question:
        gold_questions = [
            item
            for item in gold_questions
            if item.get("id") == args.question or item.get("question") == args.question
        ]
    results = []
    for item in gold_questions:
        pack = build_evidence_pack(conn, item["question"], limit=args.limit, include_review=True)
        results.append(evaluate_gold_item(item, pack))
    conn.close()

    passed = sum(1 for result in results if result["passed"])
    output = {
        "config": str(args.config),
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "results": results,
    }
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if output["failed"] == 0 else 1


def load_gold_questions(path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    questions = data.get("questions") or []
    if not isinstance(questions, list):
        raise ValueError("retrieval quality config must contain a questions list.")
    return questions


def evaluate_gold_item(gold: dict[str, Any], pack: EvidencePack) -> dict[str, Any]:
    failures: list[str] = []
    expected_route = gold.get("expected_route")
    if expected_route and pack.route != expected_route:
        failures.append(f"route expected {expected_route}, got {pack.route}")

    if "expected_answerable" in gold and bool(pack.answerable) != bool(gold["expected_answerable"]):
        failures.append(f"answerable expected {gold['expected_answerable']}, got {pack.answerable}")

    evidence_tables = {item.source_table for item in pack.evidence_items}
    required_tables = set(gold.get("required_source_tables") or [])
    if required_tables and evidence_tables.isdisjoint(required_tables):
        failures.append(f"required source table missing: one of {sorted(required_tables)}")

    forbidden_tables = set(gold.get("forbidden_source_tables") or [])
    forbidden_present = sorted(evidence_tables.intersection(forbidden_tables))
    if forbidden_present:
        failures.append(f"forbidden source table selected: {forbidden_present}")

    evidence_concepts = collect_item_concepts(pack.evidence_items)
    required_concepts = set(gold.get("required_concepts") or [])
    missing_concepts = sorted(required_concepts - evidence_concepts)
    if missing_concepts:
        failures.append(f"required concepts missing: {missing_concepts}")

    forbidden_concepts = set(gold.get("forbidden_concepts") or [])
    forbidden_concepts_present = sorted(evidence_concepts.intersection(forbidden_concepts))
    if forbidden_concepts_present:
        failures.append(f"forbidden concepts selected: {forbidden_concepts_present}")

    return {
        "id": gold.get("id"),
        "question": gold.get("question"),
        "passed": not failures,
        "failures": failures,
        "route": pack.route,
        "answerable": pack.answerable,
        "selected_evidence": [summarize_item(item) for item in pack.evidence_items],
        "review_evidence": [summarize_item(item) for item in pack.review_items],
        "blocked_reasons": pack.blocked_reasons,
    }


def collect_item_concepts(items: list[EvidencePackItem]) -> set[str]:
    concepts: set[str] = set()
    for item in items:
        concepts.update(item.concept_ids)
        concepts.update(item.matched_concept_ids)
        concepts.update(item.metadata.get("concept_ids") or [])
        concepts.update(item.metadata.get("matched_concept_ids") or [])
    return concepts


def summarize_item(item: EvidencePackItem) -> dict[str, Any]:
    data = asdict(item)
    keep_keys = {
        "item_id",
        "source_type",
        "source_table",
        "title",
        "source_url",
        "score",
        "patient_answer_allowed",
        "pmid",
        "doi",
        "publication_year",
        "study_type",
        "use_category",
        "concept_ids",
        "kg_item_id",
        "source_priority",
        "matched_concept_ids",
        "metadata",
    }
    return {key: data[key] for key in keep_keys if key in data}


if __name__ == "__main__":
    raise SystemExit(main())
