"""Summarize the shadow evidence_claims projection without touching runtime retrieval."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

from claim_poc import PROJECT_ROOT


DEFAULT_SQLITE = PROJECT_ROOT / "data" / "db" / "chatbot.sqlite"


def main() -> None:
    parser = argparse.ArgumentParser(description="Report integrity and coverage for SCI_Paper evidence_claims.")
    parser.add_argument("--sqlite", type=Path, default=DEFAULT_SQLITE)
    parser.add_argument("--batch-id", help="Restrict the report to one projected batch.")
    parser.add_argument("--output", type=Path, help="Optional JSON report path.")
    args = parser.parse_args()
    with sqlite3.connect(args.sqlite) as conn:
        conn.row_factory = sqlite3.Row
        report = build_report(conn, batch_id=args.batch_id)
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


def build_report(conn: sqlite3.Connection, *, batch_id: str | None = None) -> dict[str, Any]:
    where, params = claim_filter(batch_id)
    total = scalar(conn, f"SELECT count(*) FROM evidence_claims {where}", params)
    claim_types = grouped_counts(conn, f"SELECT claim_type, count(*) n FROM evidence_claims {where} GROUP BY claim_type", params)
    answer_modes = grouped_counts(conn, f"SELECT answer_mode, count(*) n FROM evidence_claims {where} GROUP BY answer_mode", params)
    interventions = grouped_counts(
        conn,
        f"""
        SELECT coalesce(intervention_concept_id, '<unmapped>') value, count(*) n
        FROM evidence_claims {where}
        GROUP BY coalesce(intervention_concept_id, '<unmapped>')
        ORDER BY n DESC, value
        """,
        params,
    )
    conditions = grouped_counts(
        conn,
        f"""
        SELECT coalesce(condition_concept_id, '<unmapped>') value, count(*) n
        FROM evidence_claims {where}
        GROUP BY coalesce(condition_concept_id, '<unmapped>')
        ORDER BY n DESC, value
        """,
        params,
    )
    fk_missing = scalar(
        conn,
        f"""
        SELECT count(*)
        FROM evidence_claims ec
        LEFT JOIN medical_papers p ON p.id = ec.paper_id
        LEFT JOIN evidence_cards c ON c.id = ec.evidence_card_id
        {where.replace('WHERE ', 'WHERE ', 1)}
          AND (p.id IS NULL OR c.id IS NULL OR c.paper_id != ec.paper_id)
        """,
        params,
    )
    duplicate_groups = scalar(
        conn,
        f"""
        SELECT count(*) FROM (
          SELECT source_table, source_row_id, claim_hash
          FROM evidence_claims {where}
          GROUP BY source_table, source_row_id, claim_hash
          HAVING count(*) > 1
        )
        """,
        params,
    )
    traceable = 0
    original_interventions: Counter[str] = Counter()
    mapping_sources: Counter[str] = Counter()
    rows = conn.execute(f"SELECT metadata_json FROM evidence_claims {where}", params).fetchall()
    for row in rows:
        try:
            metadata = json.loads(row["metadata_json"] or "{}")
        except json.JSONDecodeError:
            metadata = {}
        if metadata.get("pmid") and metadata.get("source_csv_row_index") is not None:
            traceable += 1
        if metadata.get("intervention_mapping_source") == "unmapped":
            original_interventions[str(metadata.get("original_intervention") or "<empty>")] += 1
        mapping_sources[str(metadata.get("intervention_mapping_source") or "<missing>")] += 1

    non_exclude = sum(answer_modes.get(mode, 0) for mode in ("direct", "supportive", "cautious"))
    return {
        "batch_id": batch_id,
        "total_claims": total,
        "claim_type_counts": claim_types,
        "answer_mode_counts": answer_modes,
        "direct_supportive_cautious_claims": non_exclude,
        "exclude_claims": answer_modes.get("exclude", 0),
        "exclude_ratio": round(answer_modes.get("exclude", 0) / total, 4) if total else 0.0,
        "intervention_concept_counts": interventions,
        "condition_concept_counts": conditions,
        "foreign_key_missing": fk_missing,
        "duplicate_groups": duplicate_groups,
        "source_traceable_claims": traceable,
        "source_traceability_rate": round(traceable / total, 4) if total else 0.0,
        "mapping_source_counts": dict(sorted(mapping_sources.items())),
        "unmapped_original_interventions": dict(original_interventions.most_common()),
    }


def claim_filter(batch_id: str | None) -> tuple[str, tuple[Any, ...]]:
    return ("WHERE batch_id = ?", (batch_id,)) if batch_id else ("WHERE 1 = 1", ())


def scalar(conn: sqlite3.Connection, sql: str, params: tuple[Any, ...]) -> int:
    return int(conn.execute(sql, params).fetchone()[0])


def grouped_counts(conn: sqlite3.Connection, sql: str, params: tuple[Any, ...]) -> dict[str, int]:
    return {str(row[0]): int(row[1]) for row in conn.execute(sql, params).fetchall()}


if __name__ == "__main__":
    main()
