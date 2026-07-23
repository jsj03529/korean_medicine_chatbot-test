from __future__ import annotations

import argparse
import json
import os
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from psycopg import connect
from psycopg.rows import dict_row


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "out" / "sci_paper.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export public.SCI_Paper from Supabase to JSONL.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    url = os.environ.get("DATABASE_URL", "")
    if not url:
        raise RuntimeError("DATABASE_URL is not configured")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    with connect(url, row_factory=dict_row, connect_timeout=10) as conn:
        with conn.cursor() as cur, args.output.open("w", encoding="utf-8") as output:
            cur.execute(
                """
                select *
                from public."SCI_Paper"
                order by source_csv_row_index nulls last, paper_id nulls last, pmid nulls last
                """
            )
            for row in cur:
                output.write(json.dumps(dict(row), ensure_ascii=False, default=json_default) + "\n")
                rows_written += 1

    print(f"wrote {rows_written} rows to {args.output}")


def json_default(value: Any) -> str | int | float:
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return str(value)


if __name__ == "__main__":
    main()
