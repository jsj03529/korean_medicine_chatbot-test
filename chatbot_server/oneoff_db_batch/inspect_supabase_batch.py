from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from psycopg import connect
from psycopg.rows import dict_row


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RUNTIME_SCHEMA = {
    "chat_sessions": ["id", "started_at", "last_active_at", "created_at"],
    "chat_messages": ["id", "session_id", "role", "content", "route", "answerable", "metadata", "created_at"],
    "unanswered_questions": [
        "id",
        "session_id",
        "question",
        "category",
        "status",
        "patient_context",
        "backend_reason",
        "expert_answer",
        "route",
        "blocked_reasons",
        "evidence_pack",
        "created_at",
        "updated_at",
    ],
    "review_events": ["id", "question_id", "from_status", "to_status", "actor_id", "note", "created_at"],
    "admin_users": ["user_id", "email", "active", "created_at", "updated_at"],
    "approved_answers": [
        "id",
        "question_id",
        "generalized_question",
        "generalized_answer",
        "promoted_knowledge_item_id",
        "approved_by",
        "approved_at",
    ],
}


def database_url() -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    url = os.environ.get("DATABASE_URL", "")
    if not url:
        raise RuntimeError("DATABASE_URL is not configured")
    return url


def main() -> None:
    with connect(database_url(), row_factory=dict_row, connect_timeout=10) as conn:
        with conn.cursor() as cur:
            print_connection_info(cur)
            tables = list_public_tables(cur)
            columns = list_public_columns(cur)
            compare_runtime_schema(tables, columns)
            print_row_counts(cur, tables)
            inspect_sci_paper(cur, tables, columns)


def print_connection_info(cur: Any) -> None:
    cur.execute("select current_database() as db, current_schema() as schema, version() as version")
    row = cur.fetchone()
    print("CONNECTION_OK")
    print(f"database={row['db']} schema={row['schema']}")
    print(f"version={str(row['version']).split(',')[0]}")


def list_public_tables(cur: Any) -> list[str]:
    cur.execute(
        """
        select table_name
        from information_schema.tables
        where table_schema = 'public' and table_type = 'BASE TABLE'
        order by table_name
        """
    )
    tables = [row["table_name"] for row in cur.fetchall()]
    print("\nPUBLIC_TABLES")
    for table in tables:
        print(f"- {table}")
    return tables


def list_public_columns(cur: Any) -> dict[str, list[dict[str, Any]]]:
    cur.execute(
        """
        select table_name, column_name, data_type, is_nullable, column_default
        from information_schema.columns
        where table_schema = 'public'
        order by table_name, ordinal_position
        """
    )
    columns: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in cur.fetchall():
        columns[row["table_name"]].append(dict(row))
    return columns


def compare_runtime_schema(tables: list[str], columns: dict[str, list[dict[str, Any]]]) -> None:
    column_names = {table: [column["column_name"] for column in table_columns] for table, table_columns in columns.items()}
    mismatch = False
    print("\nRUNTIME_SCHEMA_COMPARISON")
    for table, expected_columns in EXPECTED_RUNTIME_SCHEMA.items():
        actual_columns = column_names.get(table, [])
        missing = [column for column in expected_columns if column not in actual_columns]
        extra = [column for column in actual_columns if column not in expected_columns]
        status = "OK" if not missing else "MISSING_COLUMNS"
        if table not in tables:
            status = "MISSING_TABLE"
        if status != "OK":
            mismatch = True
        print(f"- {table}: {status}")
        if missing:
            print(f"  missing={missing}")
        if extra:
            print(f"  extra={extra}")
    print(f"SCHEMA_HAS_BLOCKING_MISMATCH={mismatch}")


def print_row_counts(cur: Any, tables: list[str]) -> None:
    print("\nROW_COUNTS")
    for table in tables:
        cur.execute(f'select count(*) as n from public."{table}"')
        print(f"- {table}: {cur.fetchone()['n']}")


def inspect_sci_paper(cur: Any, tables: list[str], columns: dict[str, list[dict[str, Any]]]) -> None:
    if "SCI_Paper" not in tables:
        return

    print("\nSCI_Paper_COLUMNS")
    for column in columns["SCI_Paper"]:
        default = column["column_default"]
        default_text = "" if default is None else str(default).replace("\n", " ")[:80]
        print(
            f"- {column['column_name']} | {column['data_type']} | "
            f"nullable={column['is_nullable']} | default={default_text}"
        )

    cur.execute(
        """
        select
          count(*) as total,
          count(distinct pmid) as distinct_pmid,
          count(*) filter (where pmid is null) as null_pmid,
          min(publication_year) as min_year,
          max(publication_year) as max_year
        from public."SCI_Paper"
        """
    )
    print("\nSCI_Paper_SUMMARY")
    print(dict(cur.fetchone()))

    for column in ["intervention", "study_type", "use_categories"]:
        cur.execute(
            f"""
            select coalesce({column}::text, '<null>') as value, count(*) as n
            from public."SCI_Paper"
            group by {column}
            order by n desc, value
            limit 20
            """
        )
        print(f"\nSCI_Paper_BY_{column}")
        for row in cur.fetchall():
            print(dict(row))


if __name__ == "__main__":
    main()
