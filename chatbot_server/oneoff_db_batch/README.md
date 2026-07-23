# One-off Supabase Batch Tools

This directory is intentionally separated from the Vercel runtime API.

## Supabase v2 migration and shadow build

Apply the ordered migrations:

```bash
uv run python oneoff_db_batch/apply_supabase_migrations.py
```

Project release SQLite claims, verified operation CSVs, and the eight curated reference answers into an immutable shadow build:

```bash
uv run python oneoff_db_batch/project_hybrid_retrieval.py \
  --source-sqlite /path/to/chatbot.claim-operation.sqlite \
  --claim-batch-id sci-paper-claim-poc-v1 \
  --build-key supabase-v2-YYYYMMDD-v1 \
  --approved-answers-jsonl data/imports/templates/patient_curated_answer_seed.jsonl \
  --manifest reports/hybrid_retrieval/supabase-v2-YYYYMMDD-v1.manifest.json
```

Keep `RETRIEVAL_BUILD_STATUS=shadow` in Preview. Activation and the switch to `active` are separate release steps.

The connected Supabase database currently contains a batch table named
`SCI_Paper`, not the runtime tables expected by the chatbot backend
(`chat_sessions`, `chat_messages`, `unanswered_questions`, and related admin
tables).

Use these scripts only for inspection/export/staging of that external batch
data. Do not import them from `app/`.

## Commands

Inspect runtime-schema mismatch and the batch table:

```bash
uv run python oneoff_db_batch/inspect_supabase_batch.py
```

Export `SCI_Paper` to JSONL:

```bash
uv run python oneoff_db_batch/export_sci_paper_jsonl.py
```

Load the exported JSONL into a local SQLite staging table:

```bash
uv run python oneoff_db_batch/load_sci_paper_staging.py
```

The staging loader writes only to `staging_sci_paper_raw`. It does not modify
runtime KB tables such as `medical_papers` or `evidence_cards`.

## Combined Shadow Answer Report

`combined_shadow_answer.py` is a validation-only step for the eight Parkinson
benchmark questions. It keeps approved hospital-operation facts and paper
claims separate in its report, and refuses to write to
`data/db/chatbot.sqlite`.

Run the claim projection and report against a disposable copy only:

```bash
TASK_TMP=$(mktemp -d -t combined-shadow.XXXXXX)
cp data/db/chatbot.sqlite "$TASK_TMP/chatbot.sqlite"
PYTHONPATH=src uv run python oneoff_db_batch/load_sci_paper_staging.py \
  --sqlite "$TASK_TMP/chatbot.sqlite" --input /path/to/sci_paper.jsonl \
  --batch-id combined-shadow-YYYYMMDD
PYTHONPATH=src uv run python oneoff_db_batch/sync_sci_paper_claims.py \
  --sqlite "$TASK_TMP/chatbot.sqlite" --batch-id combined-shadow-YYYYMMDD
PYTHONPATH=src uv run python oneoff_db_batch/combined_shadow_answer.py \
  --sqlite "$TASK_TMP/chatbot.sqlite" --batch-id combined-shadow-YYYYMMDD \
  --output "$TASK_TMP/combined-shadow-report.json"
```

The report includes the current-answer baseline from the comparison Markdown
when available, combined retrieval candidates, a deterministic shadow answer,
per-question `needs_source`, and two safety-route checks. It does not call an
LLM, change `evidence_pack`, or make the imported rows available to runtime
RAG.

## Runtime KB Release Build

`build_claim_operation_release.py` is the only supported bridge from the
validated shadow inputs to a runtime-readable KB. It copies the source SQLite
to a **new** output file, projects the specified SCI batch, imports the
approved public/operator operating seeds, and writes a manifest. It refuses to
overwrite an existing file.

```bash
PYTHONPATH=src uv run python oneoff_db_batch/build_claim_operation_release.py \
  --source-sqlite data/db/chatbot.sqlite \
  --output-sqlite /path/to/chatbot.claim-operation.sqlite \
  --sci-jsonl /path/to/sci_paper.jsonl \
  --batch-id combined-shadow-YYYYMMDD
```

To use that release at runtime, set all three values together:

```text
KB_SQLITE_PATH=/path/to/chatbot.claim-operation.sqlite
CLAIM_OPERATION_RETRIEVAL_ENABLED=true
CLAIM_OPERATION_BATCH_ID=combined-shadow-YYYYMMDD
```

The application opens the release in read-only immutable mode. The feature
flag defaults to `false`; enabling it without a batch ID is rejected during
settings validation.

## Runtime Schema

For the chatbot API itself, apply:

```text
migrations/001_runtime_tables.sql
```

to Supabase. The current `SCI_Paper` data is a separate evidence batch and
needs a deliberate mapping/review step before it can be promoted into the KB.

## Supabase Hybrid Projection

Apply `migrations/001_runtime_tables.sql` and then
`migrations/002_hybrid_retrieval.sql`. Hybrid retrieval v1 is fixed to
`text-embedding-3-small` with 1536 dimensions. Changing either value requires a
new migration and retrieval build.

First validate a release without calling OpenAI or writing Supabase:

```bash
PYTHONPATH=src uv run python oneoff_db_batch/project_hybrid_retrieval.py \
  --source-sqlite /path/to/chatbot.claim-operation.sqlite \
  --claim-batch-id release-YYYYMMDD \
  --build-key hybrid-YYYYMMDD \
  --manifest /tmp/hybrid-YYYYMMDD.manifest.json \
  --dry-run
```

To include curated answers in an offline dry-run, provide a JSONL export with
`--approved-answers-jsonl`. A publish run reads `approved_answers` from the
configured `DATABASE_URL`, generates embeddings using `OPENAI_API_KEY`, and
upserts the complete build as `shadow` in one transaction:

```bash
PYTHONPATH=src uv run python oneoff_db_batch/project_hybrid_retrieval.py \
  --source-sqlite /path/to/chatbot.claim-operation.sqlite \
  --claim-batch-id release-YYYYMMDD \
  --build-key hybrid-YYYYMMDD \
  --manifest /tmp/hybrid-YYYYMMDD.manifest.json
```

Do not activate the build until shadow evaluation passes. Activation retires
the existing active build and promotes the selected shadow build atomically:

```bash
PYTHONPATH=src uv run python oneoff_db_batch/activate_hybrid_retrieval_build.py \
  --build-key hybrid-YYYYMMDD
```

These scripts do not change the SQLite runtime adapter or the current answer
path.

## Hybrid Retrieval Runtime

The runtime implementation is isolated behind two mutually exclusive flags.
Start with a published `shadow` build:

```text
HYBRID_RETRIEVAL_ENABLED=false
HYBRID_RETRIEVAL_SHADOW_ENABLED=true
HYBRID_RETRIEVAL_BUILD_KEY=hybrid-YYYYMMDD
HYBRID_RERANK_ENABLED=true
HYBRID_SHADOW_STORE_QUESTION_TEXT=false
```

In shadow mode, the API still answers with the existing SQLite Evidence Pack.
The Supabase QueryPlan, keyword/vector candidates, rerank decisions, selected
slots, and baseline comparison are written to `retrieval_shadow_runs`. With
`HYBRID_SHADOW_STORE_QUESTION_TEXT=false`, the question, standalone question,
conversation summary, and question fields inside the baseline pack are not
stored; only the question hash and chat-message reference identify the run.

`GET /health` reports the configured build, expected status, active unit count,
and missing embedding count. A missing build key, wrong build status, embedding
contract mismatch, empty build, or missing embedding makes hybrid health fail.

After evaluation and `activate_hybrid_retrieval_build.py`, switch modes:

```text
HYBRID_RETRIEVAL_ENABLED=true
HYBRID_RETRIEVAL_SHADOW_ENABLED=false
HYBRID_RETRIEVAL_BUILD_KEY=hybrid-YYYYMMDD
```

Active mode uses the assembled Supabase Evidence Pack. A planner, embedding,
reranker, Supabase, or build-contract error falls back to the complete existing
SQLite pack; partial results from the two pipelines are never mixed.

## Hybrid Shadow Evaluation

Evaluate the published shadow build before activation. The fixed dataset checks
the eight benchmark questions, confusing near-neighbor questions, named
interventions, and safety gates. `--generate-answers` also generates the eight
benchmark answers and compares them with the human reference answers. The
evaluation does not activate the build or change runtime flags.

```bash
PYTHONPATH=src uv run python oneoff_db_batch/evaluate_hybrid_retrieval.py \
  --build-key hybrid-YYYYMMDD \
  --output reports/hybrid_retrieval/hybrid-YYYYMMDD.evaluation.json \
  --generate-answers \
  --store-shadow-runs
```

Only use `activate_hybrid_retrieval_build.py` after the report passes every
retrieval threshold and contains no unsupported operating fact or clinical
effect.
