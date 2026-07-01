# parkinson-admission-chatbot

MVP knowledge-base tooling for a Parkinson-focused admission inquiry chatbot.

This project is intentionally separate from the legacy `kmed_paper_collector` output. The current MVP focuses on public hospital website information, safe question routing, grounded hospital-admin answers, and PubMed metadata-based medical evidence cards.

## Current Scope

Implemented now:

- Public hospital page ingestion and structured KB extraction
- Rule-based question routing
- Keyword search over structured public hospital KB
- Evidence sufficiency checks for hospital admin answers
- Medical concept dictionary for conditions, symptoms/outcomes, and Korean medicine interventions
- PubMed metadata ingestion for Parkinson-related and general Korean medicine seed evidence
- Rule-based Evidence Card generation with EBM-style levels and evidence scores
- Medical Evidence Policy v2 categories for patient-answer, supporting, review-required, and excluded evidence
- SQLite pseudo-KG tables for concept-linked knowledge items and source-priority retrieval
- CSV/JSONL import foundation for approved hospital internal documents
- OASIS metadata probe for small-sample Korean medicine article inspection
- Answer Evidence Pack generation for future LLM answer input
- LLM answer draft generation from grounded Evidence Packs
- Template-based answers with source URL, PMID/DOI/PMCID when available, and retrieval timestamp
- Safety refusals for unavailable internal program details, personal medical advice, urgent/red-flag questions, and out-of-scope questions

Deferred:

- Full-text PDF/JATS download
- Publisher crawling
- Vector search
- LLM router
- PDF/DOCX/HWP/OCR/LLM summarization for internal documents

## Setup

Install:

```bash
pip install -r requirements.txt
```

For PubMed ingestion, add these values to `.env`:

```bash
NCBI_EMAIL=your-email@example.com
NCBI_TOOL_NAME=parkinson_admission_chatbot
NCBI_API_KEY=
```

`NCBI_EMAIL` is required. `NCBI_API_KEY` is optional but recommended.

For OASIS metadata probe, add:

```bash
OASIS_USERNAME=your-oasis-id
OASIS_PASSWORD=your-oasis-password
OASIS_BASE_URL=https://oasis.kiom.re.kr
```

The OASIS probe is a small metadata inspection tool. It does not download PDFs, ingest DB rows, or promote records to patient-facing answers.

For OpenAI answer generation, add:

```bash
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-5.4-mini
OPENAI_MAX_OUTPUT_TOKENS=700
OPENAI_TEMPERATURE=0.2
```

`OPENAI_API_KEY` is required only for live LLM answer generation. Dry-run prompt inspection and unit tests do not require it.

## Usage

Ingest public hospital pages:

```bash
python scripts/01_ingest_hospital_public_site.py
```

Ingest Parkinson medical evidence metadata from PubMed:

```bash
python scripts/02_ingest_medical_evidence.py --retmax 50 --mindate 2015 --maxdate 2026
python scripts/02_ingest_medical_evidence.py --intervention pharmacopuncture --retmax 10 --mindate 2020 --maxdate 2026
```

The ingestion script builds PubMed queries from `configs/medical_concepts.yaml`. The concept dictionary includes Parkinson disease plus seed conditions such as stroke, facial palsy, low back pain, neck pain, knee osteoarthritis, insomnia, depression/anxiety, headache/migraine, and functional dyspepsia. Intervention concepts include acupuncture, electroacupuncture, moxibustion, cupping, Chuna, TBT, acupotomy, pharmacopuncture, herbal medicine, and thread embedding.

Collect a broader test evidence dataset across intervention concepts:

```bash
python scripts/03_collect_test_evidence_dataset.py --mindate 2010 --maxdate 2026
```

Collect a small multi-condition general evidence seed:

```bash
python scripts/04_collect_general_evidence_seed.py --dry-run
python scripts/04_collect_general_evidence_seed.py --conditions low_back_pain insomnia --interventions acupuncture herbal_medicine --retmax-per-query 5
```

The general seed collector limits work with `--retmax-per-query`, `--max-queries`, `--conditions`, and `--interventions`. Dry-run mode prints PubMed queries without API calls or DB writes.

Inspect stored KB counts:

```bash
python scripts/inspect_hospital_kb.py
python scripts/inspect_medical_evidence.py
python scripts/inspect_medical_evidence.py --condition low_back_pain
python scripts/inspect_medical_evidence.py --intervention electroacupuncture --category patient_answer --limit 20
python scripts/inspect_medical_evidence.py --condition insomnia --intervention acupuncture --category patient_answer
```

Sync and inspect the pseudo-KG layer:

```bash
python scripts/sync_knowledge_graph.py
python scripts/inspect_knowledge_graph.py
python scripts/search_knowledge_graph.py "파킨슨병에 전침 근거가 있나요?"
python scripts/search_knowledge_graph.py "Parkinson disease electroacupuncture evidence" --include-review
```

Validate or import curated hospital internal documents:

```bash
python scripts/import_internal_knowledge.py data/imports/templates/hospital_internal_knowledge_template.csv --dry-run
python scripts/import_internal_knowledge.py data/imports/hospital_internal_knowledge.csv
python scripts/inspect_internal_knowledge.py
```

See `docs/INTERNAL_DOCUMENT_GUIDE.md` before preparing meeting materials. Internal rows become patient-facing candidates only when they are not review-required, not internal-only, and include approval metadata.

Probe OASIS metadata without DB ingestion:

```bash
python scripts/probe_oasis_metadata.py --query 파킨슨 --limit 10
python scripts/probe_oasis_metadata.py --config configs/oasis_probe.yaml
python scripts/inspect_oasis_probe.py data/oasis_probe/oasis_metadata_probe.jsonl
```

If OASIS requires CAPTCHA, additional authentication, or JavaScript-only search behavior, the probe stops and prints diagnostics instead of attempting a bypass.

Build a grounded evidence pack for future LLM answer generation:

```bash
python scripts/build_evidence_pack.py "?뚰궓?⑤퀝??移?移섎즺 洹쇨굅媛 ?덈굹??"
python scripts/build_evidence_pack.py "?뚰궓???낆썝 ?꾨줈洹몃옩?먯꽌???대뼡 移섎즺瑜??섎굹??" --include-review
```

The evidence pack is read-only. It does not call an LLM, does not write to the database, and does not include OASIS probe artifacts.

Recommended evidence pack examples:

```bash
python scripts/build_evidence_pack.py "당일 입원 가능한가요?"
python scripts/build_evidence_pack.py "요통에 침 치료 근거가 있나요?" --include-review
```

Evaluate retrieval quality against gold questions:

```bash
python scripts/evaluate_retrieval_quality.py
python scripts/evaluate_retrieval_quality.py --question "불면에 침 치료 근거가 있나요?"
```

The evaluator is read-only. It checks route, answerability, selected evidence tables, required concepts, forbidden concepts, and review evidence diagnostics from `configs/retrieval_quality_gold.yaml`.

Generate an LLM answer draft from the evidence pack:

```bash
python scripts/generate_answer.py "파킨슨병에 침 치료 근거가 있나요?" --dry-run
python scripts/generate_answer.py "당일 입원 가능한가요?" --dry-run
python scripts/generate_answer.py "파킨슨 입원 프로그램에서는 어떤 치료를 하나요?" --dry-run
```

Remove `--dry-run` to call the OpenAI Responses API. The generator returns JSON with `answerable`, `route`, `answer`, `citations`, `safety_notes`, `model`, `used_evidence_item_ids`, and `blocked_reasons`. If the evidence pack is not answerable or the route is unsafe/unavailable, the generator does not call the LLM.

With `gpt-5.4-mini`, a typical evidence-pack answer using a few thousand input tokens and a short output is expected to cost only a small number of KRW per call, but actual cost depends on token count and current OpenAI pricing.

Recommended dry-run examples:

```bash
python scripts/generate_answer.py "불면에 침 치료 근거가 있나요?" --dry-run
python scripts/generate_answer.py "당일 입원 가능한가요?" --dry-run
python scripts/generate_answer.py "파킨슨 입원 프로그램에서는 어떤 치료를 하나요?" --dry-run
```

Generate a safe template answer:

```bash
python scripts/answer_question.py "당일 입원 가능한가요?"
python scripts/answer_question.py "뇌신경센터 교수님 진료시간 알려줘"
python scripts/answer_question.py "파킨슨병에 침 치료 근거가 있나요?"
python scripts/answer_question.py "파킨슨 입원 프로그램에서는 어떤 치료를 하나요?"
```

Run tests:

```bash
pytest
```

## Safety Rule

Public hospital pages may answer administrative and public guidance questions only when a grounded source exists.

Medical evidence answers are based on PubMed metadata and abstracts stored in the local Evidence KB. They must cite papers and must not produce patient-specific treatment decisions.

General medical evidence is still seed-level. A condition/intervention pair may be present in the DB but remain non-answerable when all records are `review_required`, `supporting_reference`, or `excluded`.

Medical Evidence Policy v2 allows patient-facing answers only from Evidence Cards categorized as `patient_answer`. `supporting_reference` and `review_required` records remain available for inspection, but they do not make a question answerable.

KCD/ICD/MeSH codes are stored as mappings on medical concepts. They are not used as the primary concept id; internal `concept_id` values are the stable keys for retrieval and Evidence Card linking.

The pseudo-KG layer uses the same stable concept ids and applies source priority before future LLM answer generation. It is implemented with SQLite relationship tables for the MVP; Neo4j/RDF and embedding retrieval are deferred.

OASIS probe outputs are review artifacts only. Records default to `review_required` when EBM/study-type metadata is absent, and they are not inserted into `medical_papers`, `evidence_cards`, or KG tables in this phase.

LLM answer generation may use only the `evidence_items` in an answerable Evidence Pack. `review_items`, OASIS probe artifacts, and unavailable internal program assumptions must not be used as answer evidence.

Retrieval Quality Gate v1 keeps `review_items` for diagnostics but allows patient-facing answers only from high-confidence candidates. Hospital FAQ question matches outrank answer/body-only matches, staff and fee tables are boosted only for matching intents, and Medical Evidence retrieval requires requested condition/intervention concepts plus `direct_title_match` on `patient_answer` cards.

The system must not use public website pages or general literature to invent internal Parkinson admission programs. Parkinson-specific inpatient program details require approved imported internal documents; otherwise the system returns that the current KB does not contain those internal program details.
