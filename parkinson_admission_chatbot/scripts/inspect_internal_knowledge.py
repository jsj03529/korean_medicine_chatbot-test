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
from admission_chatbot.internal_import import INTERNAL_SOURCE_TYPES
from admission_chatbot.storage import connect, initialize_schema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect imported hospital internal KG items.")
    parser.add_argument("--limit", type=int, default=20, help="Maximum item rows to display.")
    return parser.parse_args()


def placeholders(values: set[str]) -> str:
    return ",".join("?" for _ in values)


def main() -> int:
    args = parse_args()
    settings = load_settings(PROJECT_ROOT)
    conn = connect(settings.database_url, PROJECT_ROOT)
    initialize_schema(conn)
    source_types = sorted(INTERNAL_SOURCE_TYPES)
    params = tuple(source_types)
    source_summary = [
        dict(row)
        for row in conn.execute(
            f"""
            SELECT source_type, COUNT(*) AS source_count
            FROM knowledge_sources
            WHERE source_type IN ({placeholders(INTERNAL_SOURCE_TYPES)})
            GROUP BY source_type
            ORDER BY source_type
            """,
            params,
        ).fetchall()
    ]
    summary_rows = conn.execute(
        f"""
        SELECT ks.source_type, ki.patient_answer_allowed, ki.metadata_json
        FROM knowledge_items ki
        JOIN knowledge_sources ks ON ks.source_id = ki.source_id
        WHERE ks.source_type IN ({placeholders(INTERNAL_SOURCE_TYPES)})
        """,
        params,
    ).fetchall()
    item_summary: dict[str, dict[str, int]] = {}
    for row in summary_rows:
        metadata = json.loads(row["metadata_json"] or "{}")
        source_type = row["source_type"]
        item_summary.setdefault(
            source_type,
            {"items": 0, "patient_answer_allowed": 0, "needs_review": 0, "internal_only": 0},
        )
        item_summary[source_type]["items"] += 1
        if row["patient_answer_allowed"]:
            item_summary[source_type]["patient_answer_allowed"] += 1
        if metadata.get("needs_review"):
            item_summary[source_type]["needs_review"] += 1
        if metadata.get("internal_only"):
            item_summary[source_type]["internal_only"] += 1
    rows = conn.execute(
        f"""
        SELECT
            ks.source_type,
            ki.source_id,
            ki.item_type,
            ki.title,
            ki.patient_answer_allowed,
            ki.metadata_json,
            ki.updated_at
        FROM knowledge_items ki
        JOIN knowledge_sources ks ON ks.source_id = ki.source_id
        WHERE ks.source_type IN ({placeholders(INTERNAL_SOURCE_TYPES)})
        ORDER BY ki.patient_answer_allowed DESC, ks.priority DESC, ki.updated_at DESC
        LIMIT ?
        """,
        (*params, args.limit),
    ).fetchall()
    items: list[dict] = []
    for row in rows:
        metadata = json.loads(row["metadata_json"] or "{}")
        source_type = row["source_type"]
        items.append(
            {
                "source_type": source_type,
                "source_id": row["source_id"],
                "item_type": row["item_type"],
                "title": row["title"],
                "patient_answer_allowed": bool(row["patient_answer_allowed"]),
                "needs_review": bool(metadata.get("needs_review")),
                "internal_only": bool(metadata.get("internal_only")),
                "approved_by": metadata.get("approved_by"),
                "approved_at": metadata.get("approved_at"),
                "source_file": metadata.get("source_file"),
                "updated_at": row["updated_at"],
            }
        )
    conn.close()
    sys.stdout.reconfigure(encoding="utf-8")
    print(
        json.dumps(
            {
                "source_summary": source_summary,
                "item_summary": item_summary,
                "items": items,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
