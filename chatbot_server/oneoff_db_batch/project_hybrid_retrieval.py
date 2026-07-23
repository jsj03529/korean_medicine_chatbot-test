"""Publish a deterministic shadow hybrid-retrieval build to Supabase Postgres."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any, Mapping, Sequence

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from openai import OpenAI
from psycopg import Connection, connect
from psycopg.rows import dict_row

from admission_chatbot.concept_dictionary import load_medical_concepts
from admission_chatbot.internal_import import load_internal_knowledge_rows, validate_internal_row
from admission_chatbot.retrieval_contract import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    validate_embedding_contract,
)
from hybrid_projection import (
    EmbeddingProvider,
    ProjectionBundle,
    RetrievalUnitRecord,
    embed_bundle,
    new_bundle,
    project_curated_answers,
    project_operation_rows,
    project_sqlite_claims,
    projection_report,
)


DEFAULT_PUBLIC_CSV = PROJECT_ROOT / "data" / "imports" / "templates" / "patient_operation_public_web_seed.csv"
DEFAULT_OPERATOR_CSV = PROJECT_ROOT / "data" / "imports" / "templates" / "patient_operation_operator_seed.csv"


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self, *, api_key: str, model: str = EMBEDDING_MODEL, dimensions: int = EMBEDDING_DIMENSIONS):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required to publish a retrieval build")
        validate_embedding_contract(model, dimensions)
        self.model = model
        self.dimensions = dimensions
        self.client = OpenAI(api_key=api_key)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self.client.embeddings.create(
            model=self.model,
            input=list(texts),
            dimensions=self.dimensions,
            encoding_format="float",
        )
        ordered = sorted(response.data, key=lambda item: item.index)
        return [list(item.embedding) for item in ordered]


def main() -> None:
    parser = argparse.ArgumentParser(description="Project claims, operations, and curated answers into a Supabase shadow retrieval build.")
    parser.add_argument("--source-sqlite", type=Path, required=True, help="Read-only release SQLite containing evidence_claims.")
    parser.add_argument("--claim-batch-id", required=True)
    parser.add_argument("--build-key", required=True)
    parser.add_argument("--public-csv", type=Path, default=DEFAULT_PUBLIC_CSV)
    parser.add_argument("--operator-csv", type=Path, default=DEFAULT_OPERATOR_CSV)
    parser.add_argument("--approved-answers-jsonl", type=Path, help="Optional offline replacement for Supabase approved_answers.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--embedding-batch-size", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true", help="Build and validate records without embeddings or Postgres writes.")
    args = parser.parse_args()

    validate_input_paths(args.source_sqlite, args.public_csv, args.operator_csv, args.approved_answers_jsonl)
    model = os.getenv("EMBEDDING_MODEL", EMBEDDING_MODEL).strip()
    dimensions = int(os.getenv("EMBEDDING_DIMENSIONS", str(EMBEDDING_DIMENSIONS)))
    validate_embedding_contract(model, dimensions)

    database_url = os.getenv("DATABASE_URL", "").strip()
    if not args.dry_run and not database_url:
        raise RuntimeError("DATABASE_URL is required unless --dry-run is used")

    approved_answers = load_approved_answers(args.approved_answers_jsonl, database_url, dry_run=args.dry_run)
    concepts = load_medical_concepts()
    operation_rows = [
        *load_internal_knowledge_rows(args.public_csv),
        *load_internal_knowledge_rows(args.operator_csv),
    ]
    validation_errors = [
        {"row": row.row_number, "error": error}
        for row in operation_rows
        for error in validate_internal_row(row, concepts)
    ]
    if validation_errors:
        raise ValueError(f"Operation CSV validation failed: {validation_errors}")

    bundle = new_bundle(args.build_key)
    with closing(open_sqlite_readonly(args.source_sqlite)) as sqlite_conn:
        project_sqlite_claims(bundle, sqlite_conn, batch_id=args.claim_batch_id, concepts=concepts)
    project_operation_rows(bundle, operation_rows)
    project_curated_answers(bundle, approved_answers, concepts=concepts)

    report = projection_report(
        bundle,
        known_concept_ids={concept.concept_id for concept in concepts},
        require_embeddings=False,
    )
    if not report["integrity"]["ok"]:
        write_manifest(args.manifest, complete_manifest(args, report, approved_answers))
        raise RuntimeError(f"Projection integrity failed: {report['integrity']['errors']}")

    if not args.dry_run:
        provider = OpenAIEmbeddingProvider(
            api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            model=model,
            dimensions=dimensions,
        )
        bundle = embed_bundle(bundle, provider, batch_size=args.embedding_batch_size)
        report = projection_report(
            bundle,
            known_concept_ids={concept.concept_id for concept in concepts},
            require_embeddings=True,
        )
        if not report["integrity"]["ok"]:
            write_manifest(args.manifest, complete_manifest(args, report, approved_answers))
            raise RuntimeError(f"Embedded projection integrity failed: {report['integrity']['errors']}")
        source_manifest = build_source_manifest(args, approved_answers)
        with connect(
            database_url,
            row_factory=dict_row,
            connect_timeout=20,
            prepare_threshold=None,
        ) as pg_conn:
            database_statistics = publish_shadow_build(pg_conn, bundle, report, source_manifest)
        report["database_statistics"] = database_statistics

    manifest = complete_manifest(args, report, approved_answers)
    write_manifest(args.manifest, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def load_approved_answers(path: Path | None, database_url: str, *, dry_run: bool) -> list[dict[str, Any]]:
    if path is not None:
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if dry_run:
        return []
    with connect(
        database_url,
        row_factory=dict_row,
        connect_timeout=20,
        prepare_threshold=None,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT aa.id::text, aa.question_id::text, aa.generalized_question,
                       aa.generalized_answer, aa.alternative_questions,
                       aa.approved_by::text, aa.approved_at::text,
                       uq.question AS original_question, uq.category
                FROM approved_answers aa
                JOIN unanswered_questions uq ON uq.id = aa.question_id
                WHERE uq.status = 'approved'
                ORDER BY aa.id
                """
            )
            return [dict(row) for row in cur.fetchall()]


def publish_shadow_build(
    conn: Connection,
    bundle: ProjectionBundle,
    report: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
) -> dict[str, int]:
    unit_keys = [unit.external_key for unit in bundle.units]
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute("SELECT status FROM retrieval_builds WHERE id = %s::uuid FOR UPDATE", (bundle.build_id,))
            existing = cur.fetchone()
            if existing and existing["status"] == "active":
                raise RuntimeError("Refusing to overwrite an active retrieval build")
            cur.execute(
                """
                INSERT INTO retrieval_builds (
                    id, build_key, status, embedding_model, embedding_dimensions,
                    source_manifest, statistics
                ) VALUES (%s::uuid, %s, 'building', %s, %s, %s::jsonb, %s::jsonb)
                ON CONFLICT (id) DO UPDATE SET
                    status = 'building',
                    embedding_model = excluded.embedding_model,
                    embedding_dimensions = excluded.embedding_dimensions,
                    source_manifest = excluded.source_manifest,
                    statistics = excluded.statistics,
                    updated_at = now()
                """,
                (
                    bundle.build_id,
                    bundle.build_key,
                    EMBEDDING_MODEL,
                    EMBEDDING_DIMENSIONS,
                    json.dumps({**source_manifest, "fingerprint": report["fingerprint"]}, ensure_ascii=False),
                    json.dumps(report["statistics"], ensure_ascii=False),
                ),
            )
            for document in sorted(bundle.documents.values(), key=lambda value: value.id):
                cur.execute(
                    """
                    INSERT INTO source_documents (
                        id, source_kind, external_key, source_version, title, source_url,
                        content_hash, metadata, active
                    ) VALUES (%s::uuid, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        title = excluded.title,
                        source_url = excluded.source_url,
                        content_hash = excluded.content_hash,
                        metadata = excluded.metadata,
                        active = excluded.active,
                        updated_at = now()
                    """,
                    (
                        document.id,
                        document.source_kind,
                        document.external_key,
                        document.source_version,
                        document.title,
                        document.source_url,
                        document.content_hash,
                        json.dumps(document.metadata, ensure_ascii=False),
                        document.active,
                    ),
                )
            for unit in bundle.units:
                upsert_unit(cur, unit)
            cur.execute(
                """
                DELETE FROM retrieval_units
                WHERE build_id = %s::uuid
                  AND NOT (external_key = ANY(%s::text[]))
                """,
                (bundle.build_id, unit_keys),
            )
            cur.execute(
                """
                DELETE FROM retrieval_unit_concepts
                WHERE unit_id IN (SELECT id FROM retrieval_units WHERE build_id = %s::uuid)
                """,
                (bundle.build_id,),
            )
            for link in sorted(set(bundle.concepts)):
                cur.execute(
                    """
                    INSERT INTO retrieval_unit_concepts (unit_id, concept_id, role)
                    VALUES (%s::uuid, %s, %s)
                    ON CONFLICT DO NOTHING
                    """,
                    (link.unit_id, link.concept_id, link.role),
                )
            cur.execute(
                """
                DELETE FROM retrieval_unit_facets
                WHERE unit_id IN (SELECT id FROM retrieval_units WHERE build_id = %s::uuid)
                """,
                (bundle.build_id,),
            )
            for link in sorted(set(bundle.facets)):
                cur.execute(
                    """
                    INSERT INTO retrieval_unit_facets (unit_id, facet_id)
                    VALUES (%s::uuid, %s)
                    ON CONFLICT DO NOTHING
                    """,
                    (link.unit_id, link.facet_id),
                )
            cur.execute(
                """
                SELECT count(*)::int AS units_total,
                       count(*) FILTER (WHERE active AND patient_answer_allowed)::int AS units_active,
                       count(embedding)::int AS units_embedded
                FROM retrieval_units
                WHERE build_id = %s::uuid
                """,
                (bundle.build_id,),
            )
            database_statistics = dict(cur.fetchone())
            if database_statistics["units_total"] != len(bundle.units):
                raise RuntimeError("Published unit count does not match projection")
            if database_statistics["units_embedded"] != report["statistics"]["units_embedded"]:
                raise RuntimeError("Published embedding count does not match projection")
            cur.execute(
                """
                UPDATE retrieval_builds
                SET status = 'shadow', statistics = %s::jsonb, updated_at = now()
                WHERE id = %s::uuid
                """,
                (json.dumps(report["statistics"], ensure_ascii=False), bundle.build_id),
            )
    return database_statistics


def upsert_unit(cur, unit: RetrievalUnitRecord) -> None:
    cur.execute(
        """
        INSERT INTO retrieval_units (
            id, build_id, document_id, parent_unit_id, external_key, unit_type,
            claim_type, operation_topic, question_pattern, retrieval_text, answer_text,
            answer_mode, sequence, patient_answer_allowed, active, effective_from,
            effective_to, verified_at, content_hash, metadata, embedding
        ) VALUES (
            %s::uuid, %s::uuid, %s::uuid, %s::uuid, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s::timestamptz,
            %s::timestamptz, %s::timestamptz, %s, %s::jsonb, %s::extensions.vector
        )
        ON CONFLICT (id) DO UPDATE SET
            document_id = excluded.document_id,
            parent_unit_id = excluded.parent_unit_id,
            unit_type = excluded.unit_type,
            claim_type = excluded.claim_type,
            operation_topic = excluded.operation_topic,
            question_pattern = excluded.question_pattern,
            retrieval_text = excluded.retrieval_text,
            answer_text = excluded.answer_text,
            answer_mode = excluded.answer_mode,
            sequence = excluded.sequence,
            patient_answer_allowed = excluded.patient_answer_allowed,
            active = excluded.active,
            effective_from = excluded.effective_from,
            effective_to = excluded.effective_to,
            verified_at = excluded.verified_at,
            content_hash = excluded.content_hash,
            metadata = excluded.metadata,
            embedding = excluded.embedding,
            updated_at = now()
        """,
        (
            unit.id,
            unit.build_id,
            unit.document_id,
            unit.parent_unit_id,
            unit.external_key,
            unit.unit_type,
            unit.claim_type,
            unit.operation_topic,
            unit.question_pattern,
            unit.retrieval_text,
            unit.answer_text,
            unit.answer_mode,
            unit.sequence,
            unit.patient_answer_allowed,
            unit.active,
            unit.effective_from,
            unit.effective_to,
            unit.verified_at,
            unit.content_hash,
            json.dumps(unit.metadata, ensure_ascii=False),
            vector_literal(unit.embedding),
        ),
    )


def vector_literal(values: Sequence[float] | None) -> str | None:
    if values is None:
        return None
    if len(values) != EMBEDDING_DIMENSIONS:
        raise ValueError(f"Expected {EMBEDDING_DIMENSIONS} embedding values, received {len(values)}")
    return "[" + ",".join(format(float(value), ".9g") for value in values) + "]"


def open_sqlite_readonly(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def validate_input_paths(source_sqlite: Path, public_csv: Path, operator_csv: Path, approved_jsonl: Path | None) -> None:
    for path, label in (
        (source_sqlite, "source SQLite"),
        (public_csv, "public operation CSV"),
        (operator_csv, "operator operation CSV"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")
    if approved_jsonl is not None and not approved_jsonl.exists():
        raise FileNotFoundError(f"approved answers JSONL not found: {approved_jsonl}")


def complete_manifest(args, report: Mapping[str, Any], approved_answers: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        **report,
        "mode": "dry_run" if args.dry_run else "published_shadow",
        "source_manifest": build_source_manifest(args, approved_answers),
    }


def build_source_manifest(args, approved_answers: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "source_sqlite": file_manifest(args.source_sqlite),
        "claim_batch_id": args.claim_batch_id,
        "public_csv": file_manifest(args.public_csv),
        "operator_csv": file_manifest(args.operator_csv),
        "approved_answers_source": (
            file_manifest(args.approved_answers_jsonl)
            if args.approved_answers_jsonl
            else ("omitted_in_dry_run" if args.dry_run else "supabase")
        ),
        "approved_answer_rows": len(approved_answers),
    }


def file_manifest(path: Path) -> dict[str, str]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "sha256": digest.hexdigest()}


def write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
