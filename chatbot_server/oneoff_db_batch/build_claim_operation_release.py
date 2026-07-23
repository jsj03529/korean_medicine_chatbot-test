"""Build an immutable runtime SQLite release containing claims and approved operating knowledge.

This is an offline publishing step.  It copies a source KB to a new path and
enriches only the copy; request-time code never runs this script or writes the
KB.  The output path must not already exist.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
ONEOFF_ROOT = PROJECT_ROOT / "oneoff_db_batch"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(ONEOFF_ROOT) not in sys.path:
    sys.path.insert(0, str(ONEOFF_ROOT))

from admission_chatbot.concept_dictionary import load_medical_concepts, sync_medical_concepts
from admission_chatbot.internal_import import (
    import_internal_knowledge,
    kg_source_id,
    load_internal_knowledge_rows,
)
from claim_poc import ensure_claim_schema
from load_sci_paper_staging import COLUMNS, create_staging_table, row_tuple
from sync_sci_paper_claims import sync_batch


DEFAULT_SOURCE_SQLITE = PROJECT_ROOT / "data" / "db" / "chatbot.sqlite"
DEFAULT_PUBLIC_CSV = PROJECT_ROOT / "data" / "imports" / "templates" / "patient_operation_public_web_seed.csv"
DEFAULT_OPERATOR_CSV = PROJECT_ROOT / "data" / "imports" / "templates" / "patient_operation_operator_seed.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a non-overwriting runtime KB release with claims and approved operating knowledge.")
    parser.add_argument("--source-sqlite", type=Path, default=DEFAULT_SOURCE_SQLITE)
    parser.add_argument("--output-sqlite", type=Path, required=True)
    parser.add_argument("--sci-jsonl", type=Path, required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--public-csv", type=Path, default=DEFAULT_PUBLIC_CSV)
    parser.add_argument("--operator-csv", type=Path, default=DEFAULT_OPERATOR_CSV)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()

    manifest_path = args.manifest or args.output_sqlite.with_suffix(".manifest.json")
    validate_paths(args.source_sqlite, args.output_sqlite, args.sci_jsonl, args.public_csv, args.operator_csv, manifest_path)
    manifest = build_release(
        source_sqlite=args.source_sqlite,
        output_sqlite=args.output_sqlite,
        sci_jsonl=args.sci_jsonl,
        batch_id=args.batch_id,
        public_csv=args.public_csv,
        operator_csv=args.operator_csv,
    )
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def validate_paths(
    source_sqlite: Path,
    output_sqlite: Path,
    sci_jsonl: Path,
    public_csv: Path,
    operator_csv: Path,
    manifest_path: Path,
) -> None:
    for path, label in [
        (source_sqlite, "source SQLite"),
        (sci_jsonl, "SCI JSONL"),
        (public_csv, "public operating CSV"),
        (operator_csv, "operator operating CSV"),
    ]:
        if not path.exists():
            raise SystemExit(f"{label} does not exist: {path}")
    if output_sqlite.resolve() == source_sqlite.resolve():
        raise SystemExit("output SQLite must be a new file, not the source SQLite")
    if output_sqlite.exists():
        raise SystemExit(f"refusing to overwrite existing output SQLite: {output_sqlite}")
    if manifest_path.exists():
        raise SystemExit(f"refusing to overwrite existing manifest: {manifest_path}")


def build_release(
    *,
    source_sqlite: Path,
    output_sqlite: Path,
    sci_jsonl: Path,
    batch_id: str,
    public_csv: Path,
    operator_csv: Path,
) -> dict[str, Any]:
    """Create a new release file and return a publish manifest.  Source is never opened writable."""
    output_sqlite.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_sqlite, output_sqlite)
    try:
        with sqlite3.connect(output_sqlite) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            staging_loaded = load_staging_snapshot(conn, sci_jsonl, batch_id)
            ensure_claim_schema(conn)
            claim_summary = sync_batch(conn, batch_id=batch_id, fail_fast=True)
            concepts = load_medical_concepts()
            sync_medical_concepts(conn, concepts)
            operating_rows = [*load_internal_knowledge_rows(public_csv), *load_internal_knowledge_rows(operator_csv)]
            operating_import = import_internal_knowledge(conn, operating_rows, concepts=concepts, dry_run=False)
            if operating_import.errors or operating_import.imported_items != len(operating_rows):
                raise ValueError(f"operating seed import failed: {operating_import.as_dict()}")
            manifest = release_manifest(
                conn,
                batch_id,
                staging_loaded,
                claim_summary,
                operating_import.as_dict(),
                {kg_source_id(row.values) for row in operating_rows},
            )
            conn.commit()
        return manifest
    except Exception:
        # The output is a newly-created release artifact.  Preserve it for diagnosis
        # rather than deleting it implicitly; the caller can inspect or remove it.
        raise


def load_staging_snapshot(conn: sqlite3.Connection, path: Path, batch_id: str) -> int:
    create_staging_table(conn)
    loaded_rows = [
        row_tuple(json.loads(line), batch_id=batch_id, loaded_at="release_build")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    before = conn.total_changes
    conn.executemany(
        f"""
        INSERT INTO staging_sci_paper_raw ({", ".join(COLUMNS)})
        VALUES ({", ".join("?" for _ in COLUMNS)})
        """,
        loaded_rows,
    )
    inserted = conn.total_changes - before
    if inserted != len(loaded_rows):
        raise ValueError(f"staging load mismatch: inserted={inserted}, expected={len(loaded_rows)}")
    return inserted


def release_manifest(
    conn: sqlite3.Connection,
    batch_id: str,
    staging_loaded: int,
    claim_summary: dict[str, Any],
    operating_import: dict[str, Any],
    operating_source_ids: set[str],
) -> dict[str, Any]:
    claim_count = int(conn.execute("SELECT count(*) FROM evidence_claims WHERE batch_id = ?", (batch_id,)).fetchone()[0])
    placeholders = ", ".join("?" for _ in operating_source_ids)
    approved_operation_count = int(
        conn.execute(
            f"""
            SELECT count(*)
            FROM knowledge_items ki
            JOIN knowledge_sources ks ON ks.source_id = ki.source_id
            WHERE ki.patient_answer_allowed = 1
              AND ki.source_id IN ({placeholders})
              AND ks.source_type IN ('hospital_internal', 'hospital_program', 'hospital_patient_education')
            """,
            tuple(sorted(operating_source_ids)),
        ).fetchone()[0]
    )
    if not claim_count:
        raise ValueError("release has no projected claims for the requested batch")
    if operating_import["patient_answer_allowed_count"] != operating_import["imported_items"]:
        raise ValueError("release includes operating rows that are not patient-answer eligible")
    return {
        "release_kind": "claim_operation_runtime_kb",
        "batch_id": batch_id,
        "staging_rows_loaded": staging_loaded,
        "claim_summary": claim_summary,
        "approved_operation_rows_imported": operating_import["imported_items"],
        "approved_operation_rows_in_kb": approved_operation_count,
        "runtime_contract": {
            "claim_operation_retrieval_enabled": True,
            "claim_operation_batch_id": batch_id,
            "kb_is_read_only_at_runtime": True,
        },
    }


if __name__ == "__main__":
    main()
