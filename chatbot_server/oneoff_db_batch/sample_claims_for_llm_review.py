"""Export a deterministic stratified claim sample for optional offline LLM review."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from claim_poc import PROJECT_ROOT


DEFAULT_SQLITE = PROJECT_ROOT / "data" / "db" / "chatbot.sqlite"
MODES = ("direct", "supportive", "cautious", "exclude")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a 120-claim stratified JSONL sample; no LLM API call is made.")
    parser.add_argument("--sqlite", type=Path, default=DEFAULT_SQLITE)
    parser.add_argument("--batch-id")
    parser.add_argument("--per-mode", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with sqlite3.connect(args.sqlite) as conn:
        conn.row_factory = sqlite3.Row
        rows = sample_claims(conn, batch_id=args.batch_id, per_mode=args.per_mode)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(dict(row), ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    print(f"wrote {len(rows)} claims to {args.output}; no LLM API call was made")


def sample_claims(conn: sqlite3.Connection, *, batch_id: str | None, per_mode: int) -> list[sqlite3.Row]:
    output: list[sqlite3.Row] = []
    for mode in MODES:
        where = "ec.answer_mode = ?"
        params: list[object] = [mode]
        if batch_id:
            where += " AND ec.batch_id = ?"
            params.append(batch_id)
        output.extend(
            conn.execute(
                f"""
                SELECT ec.id, ec.claim_text, ec.claim_type, ec.answer_mode,
                       ec.condition_concept_id, ec.intervention_concept_id,
                       ec.metadata_json, p.title, p.abstract, p.article_type
                FROM evidence_claims ec
                JOIN medical_papers p ON p.id = ec.paper_id
                WHERE {where}
                ORDER BY ((ec.id * 1103515245 + 12345) & 2147483647), ec.id
                LIMIT ?
                """,
                [*params, per_mode],
            ).fetchall()
        )
    return output


if __name__ == "__main__":
    main()
