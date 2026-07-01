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
from admission_chatbot.concept_dictionary import load_medical_concepts, sync_medical_concepts
from admission_chatbot.internal_import import import_internal_knowledge, load_internal_knowledge_rows
from admission_chatbot.storage import connect, initialize_schema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import curated hospital internal knowledge into the pseudo-KG.")
    parser.add_argument("path", type=Path, help="CSV or JSONL import file.")
    parser.add_argument("--dry-run", action="store_true", help="Validate only and do not write to the database.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = load_internal_knowledge_rows(args.path)
    concepts = load_medical_concepts(PROJECT_ROOT / "configs" / "medical_concepts.yaml")
    if args.dry_run:
        result = import_internal_knowledge(conn=None, rows=rows, concepts=concepts, dry_run=True)
    else:
        settings = load_settings(PROJECT_ROOT)
        conn = connect(settings.database_url, PROJECT_ROOT)
        initialize_schema(conn)
        sync_medical_concepts(conn, concepts)
        result = import_internal_knowledge(conn=conn, rows=rows, concepts=concepts, dry_run=False)
        conn.commit()
        conn.close()

    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
    return 1 if result.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
