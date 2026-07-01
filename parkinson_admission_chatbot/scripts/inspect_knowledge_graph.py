from __future__ import annotations

import json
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
    report = {
        "table_counts": table_counts(conn),
        "source_summary": source_summary(conn),
        "concept_summary": concept_summary(conn),
        "relationship_summary": relationship_summary(conn),
        "top_patient_answer_candidates": top_candidates(conn),
    }
    conn.close()
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def table_counts(conn) -> dict:
    return {
        table: conn.execute(f"SELECT COUNT(*) AS count FROM {table}").fetchone()["count"]
        for table in [
            "knowledge_sources",
            "knowledge_items",
            "knowledge_item_concepts",
            "knowledge_relationships",
        ]
    }


def source_summary(conn) -> list[dict]:
    rows = conn.execute(
        """
        SELECT
            ks.source_id,
            ks.source_type,
            ks.priority,
            COUNT(ki.id) AS item_count,
            SUM(CASE WHEN ki.patient_answer_allowed THEN 1 ELSE 0 END) AS patient_answer_count
        FROM knowledge_sources ks
        LEFT JOIN knowledge_items ki ON ki.source_id = ks.source_id
        GROUP BY ks.source_id, ks.source_type, ks.priority
        ORDER BY ks.priority DESC, ks.source_id
        """
    ).fetchall()
    return [dict(row) for row in rows]


def concept_summary(conn) -> list[dict]:
    rows = conn.execute(
        """
        SELECT
            kic.concept_id,
            kic.role,
            COUNT(DISTINCT kic.item_id) AS item_count
        FROM knowledge_item_concepts kic
        GROUP BY kic.concept_id, kic.role
        ORDER BY item_count DESC, kic.concept_id
        LIMIT 30
        """
    ).fetchall()
    return [dict(row) for row in rows]


def relationship_summary(conn) -> list[dict]:
    rows = conn.execute(
        """
        SELECT predicate, COUNT(*) AS count
        FROM knowledge_relationships
        GROUP BY predicate
        ORDER BY count DESC, predicate
        """
    ).fetchall()
    return [dict(row) for row in rows]


def top_candidates(conn) -> list[dict]:
    rows = conn.execute(
        """
        SELECT
            ki.title,
            ki.source_id,
            ks.source_type,
            ki.source_priority,
            ki.source_url,
            ki.metadata_json
        FROM knowledge_items ki
        JOIN knowledge_sources ks ON ks.source_id = ki.source_id
        WHERE ki.patient_answer_allowed = 1
        ORDER BY ki.source_priority DESC, ki.id DESC
        LIMIT 10
        """
    ).fetchall()
    return [
        {
            "title": row["title"],
            "source_id": row["source_id"],
            "source_type": row["source_type"],
            "source_priority": row["source_priority"],
            "source_url": row["source_url"],
            "metadata": json.loads(row["metadata_json"] or "{}"),
        }
        for row in rows
    ]


if __name__ == "__main__":
    raise SystemExit(main())
