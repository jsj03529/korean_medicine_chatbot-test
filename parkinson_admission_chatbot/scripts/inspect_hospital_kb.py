from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from admission_chatbot.config import load_settings
from admission_chatbot.storage import connect, initialize_schema


def main() -> int:
    settings = load_settings(PROJECT_ROOT)
    conn = connect(settings.database_url, PROJECT_ROOT)
    initialize_schema(conn)
    conn.row_factory = sqlite3.Row
    print("source_documents")
    for row in conn.execute(
        """
        SELECT source_id, content_type, title, length(raw_text) AS chars, retrieved_at
        FROM source_documents
        ORDER BY id
        """
    ):
        print(dict(row))
    print("chunk_counts")
    for row in conn.execute(
        """
        SELECT content_type, COUNT(*) AS chunks
        FROM document_chunks
        GROUP BY content_type
        ORDER BY content_type
        """
    ):
        print(dict(row))
    print("structured_counts")
    for table in (
        "hospital_faqs",
        "hospital_staff_schedules",
        "hospital_admin_sections",
        "hospital_fee_items",
        "medical_concepts",
        "concept_aliases",
        "concept_codes",
        "medical_papers",
        "evidence_cards",
        "evidence_card_concepts",
        "medical_evidence_logs",
    ):
        row = conn.execute(f"SELECT COUNT(*) AS count FROM {table}").fetchone()
        print({table: row["count"]})
    print("faq_samples")
    for row in conn.execute(
        """
        SELECT category, question, substr(answer, 1, 120) AS answer_sample
        FROM hospital_faqs
        ORDER BY id
        LIMIT 5
        """
    ):
        print(dict(row))
    print("staff_samples")
    for row in conn.execute(
        """
        SELECT doctor_name, center, department, room, phone, substr(schedule_text, 1, 120) AS schedule_sample
        FROM hospital_staff_schedules
        ORDER BY id
        LIMIT 5
        """
    ):
        print(dict(row))
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
