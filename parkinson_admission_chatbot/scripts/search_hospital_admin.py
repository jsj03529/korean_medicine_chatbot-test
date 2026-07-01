from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from admission_chatbot.config import load_settings
from admission_chatbot.hospital_search import search_hospital_admin
from admission_chatbot.storage import connect, initialize_schema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search structured public hospital KB.")
    parser.add_argument("query", help="Hospital admin/public guidance question.")
    parser.add_argument("--limit", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = load_settings(PROJECT_ROOT)
    conn = connect(settings.database_url, PROJECT_ROOT)
    initialize_schema(conn)
    result = search_hospital_admin(conn, args.query, limit=args.limit)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps({"answerable": result.answerable, "route": result.route, "message": result.message}, ensure_ascii=False))
    for hit in result.hits:
        payload = asdict(hit)
        payload["body"] = payload["body"][:300]
        print(json.dumps(payload, ensure_ascii=False))
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
