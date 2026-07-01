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
from admission_chatbot.knowledge_graph import search_knowledge_candidates
from admission_chatbot.storage import connect, initialize_schema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search pseudo-KG knowledge candidates.")
    parser.add_argument("query")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument(
        "--include-review",
        action="store_true",
        help="Include non-patient-answer KG items for operator review.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = load_settings(PROJECT_ROOT)
    conn = connect(settings.database_url, PROJECT_ROOT)
    initialize_schema(conn)
    candidates = search_knowledge_candidates(
        conn,
        args.query,
        limit=args.limit,
        patient_answer_only=not args.include_review,
    )
    conn.close()
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps([asdict(candidate) for candidate in candidates], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
