from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from admission_chatbot.config import load_settings
from admission_chatbot.evidence_pack import build_evidence_pack
from admission_chatbot.llm_answer import generated_answer_asdict, generate_answer_from_pack
from admission_chatbot.storage import connect, initialize_schema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a grounded Korean answer from an evidence pack.")
    parser.add_argument("question", help="User question.")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument(
        "--include-review",
        action="store_true",
        help="Include review-only items in the evidence pack for diagnostics; they are not used as answer evidence.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the evidence pack and prompt without calling the OpenAI API.",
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
    try:
        answer = generate_answer_from_pack(pack, settings, dry_run=args.dry_run)
    except (RuntimeError, ValueError) as exc:
        print(
            json.dumps(
                {
                    "answerable": False,
                    "route": pack.route,
                    "answer": str(exc),
                    "citations": [],
                    "safety_notes": [],
                    "model": settings.openai_model,
                    "used_evidence_item_ids": [],
                    "blocked_reasons": [str(exc)],
                    "dry_run": args.dry_run,
                    "prompt": None,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 2
    print(json.dumps(generated_answer_asdict(answer), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
