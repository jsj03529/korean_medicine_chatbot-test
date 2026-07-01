from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from admission_chatbot.config import load_settings
from admission_chatbot.concept_dictionary import load_medical_concepts
from admission_chatbot.knowledge_graph import sync_concepts_to_kg, sync_evidence_cards_to_knowledge_items
from admission_chatbot.storage import connect, initialize_schema


def main() -> int:
    settings = load_settings(PROJECT_ROOT)
    concepts = load_medical_concepts(PROJECT_ROOT / "configs" / "medical_concepts.yaml")
    conn = connect(settings.database_url, PROJECT_ROOT)
    initialize_schema(conn)
    concept_items = sync_concepts_to_kg(conn, concepts)
    evidence_items = sync_evidence_cards_to_knowledge_items(conn)
    conn.commit()
    counts = {
        table: conn.execute(f"SELECT COUNT(*) AS count FROM {table}").fetchone()["count"]
        for table in [
            "knowledge_sources",
            "knowledge_items",
            "knowledge_item_concepts",
            "knowledge_relationships",
        ]
    }
    conn.close()

    report = {
        "synced_concept_items": concept_items,
        "synced_evidence_items": evidence_items,
        "counts": counts,
    }
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
