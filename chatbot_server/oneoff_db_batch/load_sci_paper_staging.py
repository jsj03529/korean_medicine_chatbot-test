from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = Path(__file__).resolve().parent / "out" / "sci_paper.jsonl"
DEFAULT_SQLITE = PROJECT_ROOT / "data" / "db" / "chatbot.sqlite"
STAGING_TABLE = "staging_sci_paper_raw"


COLUMNS = [
    "batch_id",
    "loaded_at",
    "source_csv_row_index",
    "paper_id",
    "evidence_card_ids",
    "pmid",
    "doi",
    "pmcid",
    "title",
    "intervention",
    "study_type",
    "publication_year",
    "journal_title",
    "use_categories",
    "summary_sentence",
    "mechanism_sentence",
    "clinical_effect_sentence",
    "raw_json",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Load exported SCI_Paper JSONL into a local SQLite staging table.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--sqlite", type=Path, default=DEFAULT_SQLITE)
    parser.add_argument(
        "--batch-id",
        help="Snapshot identifier. Defaults to a stable hash of the input JSONL, so reruns are idempotent.",
    )
    parser.add_argument(
        "--replace-batch",
        action="store_true",
        help="Delete and reload only rows belonging to the selected batch ID.",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise RuntimeError(f"Input JSONL does not exist: {args.input}")
    if not args.sqlite.exists():
        raise RuntimeError(f"SQLite database does not exist: {args.sqlite}")

    with sqlite3.connect(args.sqlite) as conn:
        create_staging_table(conn)
        input_text = args.input.read_text(encoding="utf-8")
        batch_id = args.batch_id or default_batch_id(input_text)
        deleted = 0
        if args.replace_batch:
            deleted = conn.execute(f"delete from {STAGING_TABLE} where batch_id = ?", (batch_id,)).rowcount
        loaded_at = datetime.now(UTC).isoformat()
        rows = [
            row_tuple(json.loads(line), batch_id=batch_id, loaded_at=loaded_at)
            for line in input_text.splitlines()
            if line.strip()
        ]
        changes_before = conn.total_changes
        conn.executemany(
            f"""
            insert or ignore into {STAGING_TABLE} ({", ".join(COLUMNS)})
            values ({", ".join("?" for _ in COLUMNS)})
            """,
            rows,
        )
        inserted = conn.total_changes - changes_before
        conn.commit()

    action = "replaced" if args.replace_batch else "appended"
    print(
        f"{action} batch_id={batch_id} attempted={len(rows)} inserted={inserted} "
        f"skipped={len(rows) - inserted} deleted_same_batch={deleted} into {args.sqlite}:{STAGING_TABLE}"
    )


def create_staging_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        f"""
        create table if not exists {STAGING_TABLE} (
          id integer primary key autoincrement,
          batch_id text,
          loaded_at text,
          source_csv_row_index integer,
          paper_id integer,
          evidence_card_ids text,
          pmid integer,
          doi text,
          pmcid text,
          title text,
          intervention text,
          study_type text,
          publication_year integer,
          journal_title text,
          use_categories text,
          summary_sentence text,
          mechanism_sentence text,
          clinical_effect_sentence text,
          raw_json text
        )
        """
    )
    existing = {row[1] for row in conn.execute(f"pragma table_info({STAGING_TABLE})")}
    additions = {
        "batch_id": "text",
        "loaded_at": "text",
        "raw_json": "text",
    }
    for column, definition in additions.items():
        if column not in existing:
            conn.execute(f"alter table {STAGING_TABLE} add column {column} {definition}")
    conn.execute(
        f"""
        create unique index if not exists idx_{STAGING_TABLE}_batch_source
        on {STAGING_TABLE}(batch_id, source_csv_row_index, pmid)
        """
    )


def default_batch_id(input_text: str) -> str:
    digest = hashlib.sha256(input_text.encode("utf-8")).hexdigest()[:16]
    return f"sci-paper-{digest}"


def row_tuple(row: dict[str, Any], *, batch_id: str, loaded_at: str) -> tuple[Any, ...]:
    values = {
        "batch_id": batch_id,
        "loaded_at": loaded_at,
        **row,
        "raw_json": json.dumps(row, ensure_ascii=False, sort_keys=True),
    }
    return tuple(values.get(column) for column in COLUMNS)


if __name__ == "__main__":
    main()
