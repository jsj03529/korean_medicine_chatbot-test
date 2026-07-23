"""Project a staged SCI_Paper snapshot into evidence_claims for shadow use only."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

from claim_poc import (
    PROJECT_ROOT,
    ComponentLengthMismatch,
    card_policy,
    claim_fields,
    ensure_claim_schema,
    load_intervention_aliases,
    split_staged_components,
    upsert_claim,
)


DEFAULT_SQLITE = PROJECT_ROOT / "data" / "db" / "chatbot.sqlite"
STAGING_TABLE = "staging_sci_paper_raw"


def main() -> None:
    parser = argparse.ArgumentParser(description="Create/update shadow evidence_claims from a staged SCI_Paper batch.")
    parser.add_argument("--sqlite", type=Path, default=DEFAULT_SQLITE)
    parser.add_argument("--batch-id", help="Defaults to the most recently loaded staging batch.")
    parser.add_argument("--error-report", type=Path, help="Write validation errors as JSONL.")
    parser.add_argument(
        "--no-fail-fast",
        action="store_true",
        help="Record invalid rows and continue. The default stops on the first validation failure.",
    )
    args = parser.parse_args()

    if not args.sqlite.exists():
        raise RuntimeError(f"SQLite database does not exist: {args.sqlite}")
    with sqlite3.connect(args.sqlite) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        ensure_claim_schema(conn)
        batch_id = args.batch_id or latest_batch_id(conn)
        if not batch_id:
            raise RuntimeError(f"No rows found in {STAGING_TABLE}; load a SCI_Paper snapshot first.")
        summary = sync_batch(
            conn,
            batch_id=batch_id,
            fail_fast=not args.no_fail_fast,
            error_report=args.error_report,
        )
        conn.commit()
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    if summary["errors"] and not args.no_fail_fast:
        raise SystemExit(1)


def latest_batch_id(conn: sqlite3.Connection) -> str | None:
    try:
        row = conn.execute(
            f"""
            SELECT batch_id
            FROM {STAGING_TABLE}
            WHERE batch_id IS NOT NULL
            ORDER BY loaded_at DESC, rowid DESC
            LIMIT 1
            """
        ).fetchone()
    except sqlite3.OperationalError as exc:
        raise RuntimeError(f"Staging table {STAGING_TABLE} does not exist; run load_sci_paper_staging.py first.") from exc
    return str(row["batch_id"]) if row else None


def sync_batch(
    conn: sqlite3.Connection,
    *,
    batch_id: str,
    fail_fast: bool,
    error_report: Path | None = None,
) -> dict[str, Any]:
    aliases = load_intervention_aliases()
    rows = conn.execute(
        f"""
        SELECT * FROM {STAGING_TABLE}
        WHERE batch_id = ?
        ORDER BY source_csv_row_index, rowid
        """,
        (batch_id,),
    ).fetchall()
    if not rows:
        raise RuntimeError(f"No staging rows found for batch_id={batch_id}")

    counters: Counter[str] = Counter()
    errors: list[dict[str, Any]] = []
    for row in rows:
        counters["source_rows"] += 1
        try:
            components = split_staged_components(row)
            for component in components:
                counters["components"] += 1
                policy = card_policy(
                    conn,
                    source_paper_id=int(row["paper_id"]),
                    source_pmid=str(row["pmid"]) if row["pmid"] is not None else None,
                    component=component,
                    aliases=aliases,
                )
                counters[f"answer_mode:{policy.answer_mode}"] += 1
                if policy.intervention_concept_id is None:
                    counters["unmapped_intervention_components"] += 1
                    counters[f"unmapped_intervention:{component.original_intervention}"] += 1
                for claim_type, claim_text in claim_fields(row):
                    source_row_id = (
                        f"SCI_Paper:{row['source_csv_row_index']}:{policy.evidence_card_id}:{claim_type}"
                    )
                    metadata = claim_metadata(row, component, policy)
                    result = upsert_claim(
                        conn,
                        policy=policy,
                        claim_type=claim_type,
                        claim_text=claim_text,
                        source_row_id=source_row_id,
                        batch_id=batch_id,
                        metadata=metadata,
                    )
                    counters["claims"] += 1
                    counters[f"claim_type:{claim_type}"] += 1
                    counters[f"claim_answer_mode:{policy.answer_mode}"] += 1
                    counters[result] += 1
        except (ComponentLengthMismatch, ValueError, TypeError) as exc:
            error = {
                "batch_id": batch_id,
                "source_csv_row_index": row["source_csv_row_index"],
                "pmid": row["pmid"],
                "error": str(exc),
            }
            errors.append(error)
            counters["errors"] += 1
            if fail_fast:
                write_errors(error_report, errors)
                raise RuntimeError(json.dumps(error, ensure_ascii=False)) from exc

    write_errors(error_report, errors)
    return {
        "batch_id": batch_id,
        "source_rows": counters["source_rows"],
        "components": counters["components"],
        "claims_processed": counters["claims"],
        "inserted": counters["inserted"],
        "updated": counters["updated"],
        "errors": counters["errors"],
        "claim_types": compact_counter(counters, "claim_type:"),
        "answer_modes": compact_counter(counters, "claim_answer_mode:"),
        "unmapped_intervention_components": counters["unmapped_intervention_components"],
        "unmapped_interventions": compact_counter(counters, "unmapped_intervention:"),
    }


def claim_metadata(row: sqlite3.Row, component, policy) -> dict[str, Any]:
    return {
        "pmid": row["pmid"],
        "doi": row["doi"],
        "pmcid": row["pmcid"],
        "publication_year": row["publication_year"],
        "study_type": row["study_type"],
        "journal_title": row["journal_title"],
        "original_intervention": component.original_intervention,
        "original_use_category": component.source_use_category,
        "sqlite_use_category": policy.use_category,
        "source_csv_row_index": row["source_csv_row_index"],
        "answer_mode_reason": policy.answer_mode_reason,
        "quality_flags": policy.quality_flags,
        "exclusion_reasons": policy.exclusion_reasons,
        "condition_concept_ids": policy.condition_concept_ids,
        "intervention_concept_ids": policy.intervention_concept_ids,
        "intervention_mapping_source": policy.intervention_mapping_source,
    }


def compact_counter(counter: Counter[str], prefix: str) -> dict[str, int]:
    return {
        key.removeprefix(prefix): value
        for key, value in sorted(counter.items())
        if key.startswith(prefix)
    }


def write_errors(path: Path | None, errors: list[dict[str, Any]]) -> None:
    if path is None or not errors:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(error, ensure_ascii=False) + "\n" for error in errors), encoding="utf-8")


if __name__ == "__main__":
    main()
