"""Apply ordered SQL migrations to the configured Supabase Postgres database."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

from dotenv import load_dotenv
from psycopg import connect


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MIGRATIONS_DIR = PROJECT_ROOT / "migrations"
load_dotenv(PROJECT_ROOT / ".env")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", help="Apply migrations through this filename, inclusive.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    paths = sorted(MIGRATIONS_DIR.glob("[0-9][0-9][0-9]_*.sql"))
    if args.through:
        paths = [path for path in paths if path.name <= args.through]
    if not paths:
        raise RuntimeError("no migration files found")
    if args.dry_run:
        for path in paths:
            print(path.name)
        return

    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise RuntimeError("DATABASE_URL is required")
    with connect(database_url, connect_timeout=20, prepare_threshold=None) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                create table if not exists app_schema_migrations (
                    name text primary key,
                    sha256 text not null,
                    applied_at timestamptz not null default now()
                )
                """
            )
        conn.commit()
        for path in paths:
            sql = path.read_text(encoding="utf-8")
            digest = hashlib.sha256(sql.encode("utf-8")).hexdigest()
            with conn.cursor() as cur:
                cur.execute("select sha256 from app_schema_migrations where name = %s", (path.name,))
                row = cur.fetchone()
            if row:
                if row[0] != digest:
                    raise RuntimeError(f"applied migration changed on disk: {path.name}")
                print(f"skip {path.name}")
                continue
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(sql)
                    cur.execute(
                        "insert into app_schema_migrations (name, sha256) values (%s, %s)",
                        (path.name, digest),
                    )
            print(f"applied {path.name}")


if __name__ == "__main__":
    main()
