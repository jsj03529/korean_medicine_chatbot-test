"""Atomically activate one validated Supabase hybrid retrieval build."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from psycopg import connect
from psycopg.rows import dict_row


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def main() -> None:
    parser = argparse.ArgumentParser(description="Retire the current active build and atomically activate one shadow build.")
    parser.add_argument("--build-key", required=True)
    args = parser.parse_args()
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise RuntimeError("DATABASE_URL is required")

    with connect(
        database_url,
        row_factory=dict_row,
        connect_timeout=20,
        prepare_threshold=None,
    ) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id::text, status FROM retrieval_builds WHERE build_key = %s FOR UPDATE",
                    (args.build_key,),
                )
                target = cur.fetchone()
                if target is None:
                    raise RuntimeError(f"Retrieval build not found: {args.build_key}")
                cur.execute("SELECT activate_retrieval_build(%s::uuid)", (target["id"],))
                cur.execute(
                    """
                    SELECT id::text, build_key, status, embedding_model,
                           embedding_dimensions, activated_at::text
                    FROM retrieval_builds
                    WHERE status = 'active'
                    """
                )
                active = cur.fetchone()
                if active is None or active["id"] != target["id"]:
                    raise RuntimeError("Retrieval build activation verification failed")
    print(json.dumps(active, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
