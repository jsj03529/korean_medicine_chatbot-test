# Code Spec

## Current Implementation

This repo currently implements the hospital public website ingestion layer, a structured hospital-admin search layer, deterministic question routing, PubMed metadata ingestion, rule-based Evidence Cards, evidence sufficiency checks, and template-based safe answers.

## Tables

### `source_documents`

Stores the latest fetched snapshot per configured source page.

- `source_id`
- `source_url`
- `content_type`
- `title`
- `raw_text`
- `content_hash`
- `retrieved_at`
- `patient_answer_allowed`

### `document_chunks`

Stores chunked text for search/RAG.

- `document_id`
- `chunk_index`
- `text`
- `char_start`
- `char_end`
- `source_url`
- `content_type`
- `patient_answer_allowed`

### `ingestion_logs`

Stores fetch and parsing status.

- `source_id`
- `source_url`
- `status`
- `status_code`
- `error`
- `retrieved_at`

### `hospital_faqs`

Stores FAQ entries as question/answer rows.

- `category`
- `question`
- `answer`
- `source_url`
- `retrieved_at`

### `hospital_staff_schedules`

Stores public staff and schedule snippets.

- `doctor_name`
- `center`
- `department`
- `room`
- `phone`
- `schedule_text`
- `notice_text`
- `source_url`
- `retrieved_at`

### `hospital_admin_sections`

Stores section-level public guidance.

- `section_title`
- `body`
- `content_type`
- `source_url`
- `retrieved_at`

### `hospital_fee_items`

Stores public non-covered fee rows. The original price string is authoritative.

- `category`
- `subcategory`
- `code`
- `item_name`
- `price_text`
- `min_price`
- `max_price`
- `note`
- `source_url`
- `retrieved_at`
- `needs_review`

### `medical_papers`

Stores PubMed metadata for Parkinson-related medical evidence.

- `canonical_id_type`
- `canonical_id_value`
- `doi`
- `pmid`
- `pmcid`
- `title`
- `abstract`
- `journal_title`
- `publication_year`
- `article_type`
- `authors_json`
- `source_url`

Canonical key priority is DOI, then PMID, then PMCID. Existing rows are also matched by DOI/PMID/PMCID before insert to avoid duplicate papers when identifiers are enriched later.

### `medical_concepts`

Stores the medical concept dictionary.

- `concept_id`
- `concept_type`
- `preferred_label_ko`
- `preferred_label_en`
- `pubmed_terms_json`
- `patient_terms_json`

`concept_id` is the stable internal key. KCD/ICD/MeSH codes are mappings and must not replace `concept_id`.

### `concept_aliases`

Stores user-facing and literature-facing aliases for concept matching.

- `concept_id`
- `alias`
- `normalized_alias`

### `concept_codes`

Stores external code mappings.

- `concept_id`
- `system`
- `version`
- `code`
- `label`
- `source_url`

### `evidence_cards`

Stores one rule-generated evidence card per paper, condition, and intervention.

- `paper_id`
- `condition`
- `intervention`
- `study_type`
- `ebm_level`
- `evidence_score`
- `summary`
- `limitations`
- `answer_allowed`
- `use_category`
- `quality_flags_json`
- `exclusion_reasons_json`
- `policy_version`

`use_category` is the primary Medical Evidence Policy v2 gate. Allowed values are `patient_answer`, `supporting_reference`, `review_required`, and `excluded`. `answer_allowed` is kept for compatibility and must be true only when `use_category = patient_answer`.

### `evidence_card_concepts`

Links Evidence Cards to concepts.

- `evidence_card_id`
- `concept_id`
- `role`
- `match_source`
- `matched_text`

Roles include `condition`, `intervention`, and `outcome`.

### `medical_evidence_logs`

Stores PubMed request logs.

- `source`
- `endpoint`
- `url`
- `status_code`
- `error`
- `retrieved_at`

### `knowledge_sources`

Stores source classes used by the pseudo-KG retrieval layer.

- `source_id`
- `source_type`
- `display_name`
- `priority`
- `base_url`
- `metadata_json`

### `knowledge_items`

Stores KG-searchable knowledge units such as evidence cards, future guideline sections, textbook sections, hospital program documents, and concept dictionary seed rows.

- `source_id`
- `item_type`
- `source_record_id`
- `title`
- `body`
- `source_url`
- `source_priority`
- `patient_answer_allowed`
- `metadata_json`

### `knowledge_item_concepts`

Links KG items to concept dictionary ids.

- `item_id`
- `concept_id`
- `role`
- `match_source`
- `weight`

### `knowledge_relationships`

Stores pseudo-KG edges between concepts/items.

- `subject_type`
- `subject_id`
- `predicate`
- `object_type`
- `object_id`
- `evidence_item_id`
- `confidence`
- `metadata_json`

## Ingestion Policy

- Fetch only URLs listed in `configs/hospital_sources.yaml`.
- Do not crawl arbitrary links from the hospital site.
- FAQ pagination links under `/faq` on the same allowed domain may be followed.
- Keep `source_url` and `retrieved_at` for every stored chunk.
- Mark public hospital website chunks as administrative/public guidance only.
- Replace structured rows for a source on each successful ingestion.
- Keep `ingestion_logs` as an append-only history.

## Answering Policy

- A hospital-specific answer must cite a hospital source chunk.
- A medical evidence answer must cite an evidence card or paper metadata.
- If no relevant source is found, answer that the current KB does not contain the information.
- Fees, times, phone numbers, dates, and rules must come from structured/source-grounded data only.
- Parkinson-specific inpatient program details require internal approved documents. If those documents are absent, route as `hospital_program_unknown` and do not infer treatment details.

## Medical Evidence Ingestion

`scripts/02_ingest_medical_evidence.py` reads `configs/medical_concepts.yaml`, generates PubMed queries from the selected condition concept and intervention concepts, searches PubMed through ESearch, fetches PubMed XML through EFetch, stores metadata, creates Evidence Cards, and links cards to matched concepts. The default condition remains `parkinson_disease`.

It requires `NCBI_EMAIL`. `NCBI_API_KEY` is optional.

The ingestion scope is metadata and abstracts only. It does not download PDFs, parse full text, crawl publisher pages, or bypass access controls.

Current intervention concepts include acupuncture, electroacupuncture, moxibustion, cupping, Chuna, TBT, acupotomy, pharmacopuncture, herbal medicine, and thread embedding.

`scripts/04_collect_general_evidence_seed.py` expands the same ingestion path to multiple condition concepts. It supports:

- `--conditions`
- `--interventions`
- `--retmax-per-query`
- `--max-queries`
- `--dry-run`

The general seed profile includes Parkinson disease, stroke, facial palsy, low back pain, neck pain, knee osteoarthritis, insomnia, depression/anxiety, headache/migraine, and functional dyspepsia. The collector is intentionally bounded and is used to validate condition/intervention retrieval, not to build a complete evidence corpus.

## OASIS Metadata Probe v1

OASIS support is currently a small metadata probe, not a production evidence ingestion pipeline.

Configuration:

- `configs/oasis_probe.yaml`
- `.env`: `OASIS_USERNAME`, `OASIS_PASSWORD`, `OASIS_BASE_URL`

Scripts:

- `scripts/probe_oasis_metadata.py`
- `scripts/inspect_oasis_probe.py`

Probe output is JSONL at `data/oasis_probe/oasis_metadata_probe.jsonl` by default. Each row keeps OASIS metadata fields such as title, authors, journal, year, abstract, keywords, DOI, detail URL, PDF URL presence, raw parsed metadata, parse warnings, concept matches, and a proposed Evidence Card policy stub.

OASIS probe rows are not written to `medical_papers`, `evidence_cards`, `knowledge_items`, or answer retrieval tables. When OASIS does not provide EBM/study-type metadata, the proposed card defaults to:

- `study_type = unknown`
- `ebm_level = unclassified`
- `use_category = review_required`
- `answer_allowed = false`
- `quality_flags = ["source_has_no_ebm_metadata"]`

The probe must stop on CAPTCHA, additional authentication, or unparseable JS-only search behavior. It must not bypass access controls or download PDF files.

## EBM Rule

Evidence Card classification uses PubMed `article_type`, title, and abstract:

- systematic review or meta-analysis: `level_1`, high score
- randomized controlled trial: `level_2`
- clinical trial: `level_3`
- observational study: `level_4`
- case report or narrative review: `level_5`
- unknown: `unclassified`

`evidence_score` is used for ranking and sufficiency checks only. It must not be shown as a definitive clinical quality score.

## Medical Evidence Policy v2

Evidence Cards are categorized before they can be used for patient-facing answers:

- `patient_answer`: systematic review/meta-analysis or randomized controlled trial, abstract present, direct disease/intervention relevance, not preclinical.
- `supporting_reference`: narrative review or lower-level clinical/observational evidence that may help internal review but is not used in patient-facing answer text.
- `review_required`: abstract-only relevance, broad multi-intervention papers, or otherwise ambiguous metadata requiring human review.
- `excluded`: missing abstract, animal/cell/preclinical study, protocol, case report, unknown study type, or insufficient disease/intervention relevance.

Medical evidence answer retrieval uses only `patient_answer` cards. `supporting_reference` and `review_required` cards are inspectable but do not make a question answerable.

Evidence Card concept links keep the query-axis condition as the primary condition. Other matched condition-like terms in an abstract are not promoted to condition links for that card, reducing cross-condition leakage during retrieval. Symptoms and outcomes may still be linked when matched.

## Knowledge Graph v1

The pseudo-KG layer mirrors selected structured data into `knowledge_items` and concept/relationship tables. It does not replace `medical_papers` or `evidence_cards`; those remain the source of PubMed metadata and evidence quality policy.

Default source priority is:

1. `hospital_internal`
2. `hospital_program`
3. `hospital_doctor_paper`
4. `hospital_doctor_material`
5. `hospital_patient_education`
6. `guideline`
7. `textbook`
8. `systematic_review`
9. `rct`
10. `supporting_reference`
11. `hospital_public`

Current sync behavior:

- concept dictionary entries become non-patient-answer KG seed items.
- PubMed `evidence_cards` become KG evidence items.
- only `use_category = patient_answer` evidence cards are marked `patient_answer_allowed`.
- review-required/supporting/excluded records remain searchable for operator review only when explicitly requested.

## Hospital Internal Document Import v1

Internal document import is a curated CSV/JSONL pipeline into the pseudo-KG. It does not parse PDF, DOCX, HWP, OCR output, or LLM summaries.

Supported `document_type` values:

- `hospital_internal`
- `hospital_program`
- `hospital_doctor_material`
- `hospital_patient_education`

Required import fields:

- `source_id`
- `document_type`
- `title`
- `body`
- `patient_answer_allowed`
- `needs_review`
- `internal_only`
- `source_file`
- `last_updated`

Recommended import fields:

- `department`
- `doctor_name`
- `program_name`
- `approved_by`
- `approved_at`
- `condition_concepts`
- `symptom_concepts`
- `intervention_concepts`
- `source_url`
- `notes`

Each valid row is upserted into `knowledge_items`. The effective KG source id combines `source_id` and `document_type` so that the same document bundle can contain multiple internal source classes without overwriting source metadata. The item dedupe key is based on `source_id + document_type + title`.

Patient-facing eligibility is stricter than the raw import flag. `patient_answer_allowed` becomes effective only when:

- `patient_answer_allowed=true`
- `needs_review=false`
- `internal_only=false`
- `approved_by` is present
- `approved_at` is present

Rows that fail this eligibility gate remain searchable only when operator tooling requests non-patient-answer candidates. Rows with unknown concept ids are skipped and reported as import errors.

## Question Routing

Question routing is configured in `configs/question_routes.yaml`.

Route output:

- `route`
- `reason`
- `matched_terms`

Supported routes:

- `hospital_admin`: public hospital administrative guidance
- `hospital_program_unknown`: Parkinson-specific hospital program details that require missing internal documents
- `medical_evidence`: medical evidence questions deferred to the future Evidence KB
- `personal_medical_advice`: patient-specific diagnosis, treatment, medication, or prescription questions
- `urgent_or_red_flag`: emergency or acute deterioration signals
- `out_of_scope`: not covered by the current KB

Route priority is fixed as urgent/red-flag, personal medical advice, missing hospital program details, medical evidence, hospital admin, then out-of-scope.

## Search And Sufficiency

`scripts/search_hospital_admin.py` performs keyword search over structured public hospital KB tables.

It returns:

- `answerable`
- `route`
- `message`
- source hits with `source_table`, `source_url`, `retrieved_at`, and text snippet

The search layer treats a hospital-admin answer as sufficient only when the best hit has:

- positive keyword score
- non-empty body
- `source_url`
- `retrieved_at`

If these are not present, it returns an insufficient-evidence message rather than generating an answer.

## Answer Schema

`scripts/answer_question.py` returns JSON:

- `answerable`
- `route`
- `answer`
- `sources`
- `retrieved_at`

Each source includes:

- `source_table`
- `title`
- `source_url`
- `retrieved_at`
- `snippet`

`hospital_admin` and `medical_evidence` generate template answers when sufficient grounded sources exist. Other routes return a refusal or deferral message without inventing content.

For `medical_evidence`, each source includes paper title, PubMed source URL, PMID/DOI/PMCID when available, publication year, and study type. The source must come from a `patient_answer` Evidence Card.

## Answer Evidence Pack v1

`scripts/build_evidence_pack.py` creates a read-only structured evidence package for future LLM answer generation. It does not call an LLM and does not write to the database.

Internal function:

- `build_evidence_pack(conn, question, limit=5, include_review=False)`

Top-level output:

- `question`
- `route`
- `route_reason`
- `matched_terms`
- `concept_matches`
- `answerable`
- `evidence_items`
- `review_items`
- `blocked_reasons`

Each evidence item includes common fields:

- `item_id`
- `source_type`
- `source_table`
- `title`
- `body`
- `snippet`
- `source_url`
- `retrieved_at`
- `score`
- `patient_answer_allowed`

Medical evidence fields are included when available:

- `pmid`
- `doi`
- `pmcid`
- `publication_year`
- `study_type`
- `ebm_level`
- `evidence_score`
- `use_category`
- `limitations`
- `concept_ids`

KG fields are included when available:

- `kg_item_id`
- `source_priority`
- `matched_concept_ids`
- `metadata`

Answerability policy:

- `hospital_admin` is answerable only when grounded hospital KB hits satisfy source URL, retrieved timestamp, non-empty body, and positive score.
- `medical_evidence` is answerable only when existing Evidence Card retrieval finds sufficient `use_category = patient_answer` evidence.
- `include_review=true` exposes operator review candidates but must not turn `answerable` true by itself.
- unsafe or unavailable routes return no evidence items and populate `blocked_reasons`.
- OASIS probe JSONL is not included in Evidence Pack v1.

For medical evidence questions with explicit condition concepts, retrieval must satisfy the requested condition and intervention roles. For example, a low-back-pain question must not be answered from Parkinson disease evidence simply because both cards mention acupuncture.

## Evidence Retrieval Quality Gate v1

Retrieval Quality Gate v1 tightens which candidates may enter `evidence_items` before LLM answer generation.

Hospital public KB ranking:

- FAQ `question` matches are weighted above `answer` or body-only matches.
- `hospital_admin_sections.section_title` matches are weighted above section body matches.
- `hospital_staff_schedules` receives an intent bonus only for staff, doctor, center, phone, or clinic-hour questions.
- `hospital_fee_items` receives an intent bonus only for cost, fee, price, or herbal-medicine price questions.
- Low-score or non-primary candidates are kept out of answer evidence and may appear only as review/diagnostic candidates when the caller requests review output.

Medical Evidence gate:

- Patient-facing evidence uses only `evidence_cards.use_category = 'patient_answer'`.
- If the question contains a condition concept, the selected card must match that condition concept.
- If the question contains an intervention concept, the selected card must match that primary/query-axis intervention.
- Outcome-only overlap is not enough to answer a question when the condition differs.
- A `patient_answer` card without `direct_title_match` is excluded from answer evidence and should remain review-only.

Each Evidence Pack item can include retrieval diagnostics in `metadata`:

- `retrieval_score`
- `match_reasons`
- `excluded_candidate_reasons`
- `primary_match`
- `query_intent`, for hospital KB hits
- `quality_flags` and `policy_version`, for medical evidence hits

Gold-question evaluation is configured in `configs/retrieval_quality_gold.yaml` and executed with `scripts/evaluate_retrieval_quality.py`. The evaluator is read-only and checks route, answerability, required/forbidden source tables, required/forbidden concepts, selected evidence, review evidence, and blocked reasons.

## LLM Answer Generator v1

`scripts/generate_answer.py` builds an Evidence Pack and optionally sends the answerable `evidence_items` to the OpenAI Responses API.

Configuration:

- `OPENAI_API_KEY`
- `OPENAI_MODEL`, default `gpt-5.4-mini`
- `OPENAI_MAX_OUTPUT_TOKENS`, default `700`
- `OPENAI_TEMPERATURE`, default `0.2`

Internal function:

- `generate_answer_from_pack(pack, settings, dry_run=False)`

Top-level output:

- `answerable`
- `route`
- `answer`
- `citations`
- `safety_notes`
- `model`
- `used_evidence_item_ids`
- `blocked_reasons`
- `dry_run`
- `prompt`, only for dry-run diagnostics

Citation output:

- `source_index`
- `item_id`
- `source_type`
- `source_table`
- `title`
- `source_url`
- `retrieved_at`
- `pmid`
- `doi`
- `pmcid`
- `publication_year`
- `study_type`

LLM call policy:

- If `answerable=false`, do not call the LLM.
- If route is `personal_medical_advice`, `urgent_or_red_flag`, `hospital_program_unknown`, or `out_of_scope`, do not call the LLM.
- Send only `evidence_items` to the LLM. Do not send `review_items` as answer evidence.
- The model must answer in Korean, use only supplied evidence, cite bracketed source numbers, and avoid diagnosis, prescription, medication changes, or unsupported hospital program details.
- Model-returned citation ids are validated against the Evidence Pack. Unknown citation ids are ignored and allowed evidence ids are retained.

Dry-run behavior:

- `--dry-run` creates the Evidence Pack and prompt without requiring `OPENAI_API_KEY`.
- Dry-run is intended for prompt inspection and automated tests.
