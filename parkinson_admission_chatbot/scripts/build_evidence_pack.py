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
from admission_chatbot.evidence_pack import build_evidence_pack
from admission_chatbot.storage import connect, initialize_schema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a grounded evidence pack for future LLM answer generation.")
    parser.add_argument("question", help="User question.")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument(
        "--include-review",
        action="store_true",
        help="Include non-patient-answer KG candidates for operator review.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = load_settings(PROJECT_ROOT)
    conn = connect(settings.database_url, PROJECT_ROOT)
    initialize_schema(conn)
    pack = build_evidence_pack(conn, args.question, limit=args.limit, include_review=args.include_review)
    conn.close()
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(asdict(pack), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
