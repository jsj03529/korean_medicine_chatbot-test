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

from admission_chatbot.oasis_probe import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect OASIS metadata probe JSONL.")
    parser.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=PROJECT_ROOT / "data" / "oasis_probe" / "oasis_metadata_probe.jsonl",
    )
    parser.add_argument("--limit", type=int, default=10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.path.exists():
        raise SystemExit(f"OASIS probe file not found: {args.path}")
    rows = read_jsonl(args.path)
    missing_counts: Counter[str] = Counter()
    concept_counts: Counter[str] = Counter()
    doi_values: Counter[str] = Counter()
    oasis_ids: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    for row in rows:
        for field_name in ["oasis_id", "title", "journal", "publication_year", "abstract", "doi"]:
            if not row.get(field_name):
                missing_counts[field_name] += 1
        if row.get("doi"):
            doi_values[str(row["doi"])] += 1
        if row.get("oasis_id"):
            oasis_ids[str(row["oasis_id"])] += 1
        for match in row.get("concept_matches", []) or []:
            concept_counts[str(match.get("concept_id"))] += 1
        card = row.get("proposed_evidence_card") or {}
        category_counts[str(card.get("use_category", "unknown"))] += 1
    report = {
        "path": str(args.path),
        "rows": len(rows),
        "missing_counts": dict(sorted(missing_counts.items())),
        "concept_counts": dict(concept_counts.most_common()),
        "proposed_use_category_counts": dict(sorted(category_counts.items())),
        "duplicate_doi_candidates": {key: count for key, count in doi_values.items() if count > 1},
        "duplicate_oasis_id_candidates": {key: count for key, count in oasis_ids.items() if count > 1},
        "sample_records": [
            {
                "oasis_id": row.get("oasis_id"),
                "title": row.get("title"),
                "year": row.get("publication_year"),
                "doi": row.get("doi"),
                "concept_ids": [match.get("concept_id") for match in row.get("concept_matches", []) or []],
                "parse_warnings": row.get("parse_warnings", []),
            }
            for row in rows[: args.limit]
        ],
    }
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
