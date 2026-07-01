# MVP Architecture

## Goal

Build a Parkinson-focused admission inquiry chatbot that can answer with grounded sources and refuse to invent unavailable information.

## Knowledge Sources

1. Public hospital website KB
   - Admission/discharge guide
   - FAQ
   - staff/hours
   - non-covered fee page

2. Medical evidence KB
   - Parkinson-related and general Korean medicine seed paper metadata
   - Evidence cards
   - EBM scores
   - OASIS metadata probe artifacts for future Korean medicine evidence ingestion review

3. Future hospital clinical KB
   - Internal program documents
   - professor papers
   - reviewed patient education material

The third source has an import-ready CSV/JSONL path. Actual content is still unavailable until hospital documents are received and approved.

## Runtime Flow

```text
user question
  -> route question
  -> retrieve only allowed KBs
  -> optionally search pseudo-KG candidates
  -> build evidence pack for future LLM input
  -> evidence sufficiency check
  -> template answer or LLM answer draft with citations, or refuse
```

## Current Answer Flow

```text
user question
  -> rule-based router from configs/question_routes.yaml
  -> hospital_admin questions search structured public hospital KB
  -> medical_evidence questions search Evidence Cards
  -> sufficiency check requires source_url, retrieved_at, body, score
  -> template answer with sources
  -> unavailable or unsafe routes return refusal messages
```

## Evidence Pack Flow

```text
user question
  -> deterministic route
  -> concept dictionary matching
  -> route-specific retrieval
     - hospital_admin: structured public hospital KB
     - medical_evidence: patient_answer Evidence Cards plus KG candidates
     - unsafe/unavailable routes: blocked reason only
  -> answerability gate
  -> structured evidence pack JSON
```

Evidence Pack v1 is the bridge to future LLM answer generation. It packages sources and policy decisions, but it does not generate natural language with an LLM and does not change the existing template answer flow.

## LLM Answer Draft Flow

```text
user question
  -> build Evidence Pack
  -> if answerable=false or route is unsafe/unavailable: deterministic refusal, no LLM call
  -> if answerable=true: send only evidence_items to OpenAI Responses API
  -> model returns Korean JSON answer draft
  -> validate cited evidence ids against the pack
  -> return answer, citations, safety notes, model, and blocked reasons
```

The LLM layer is deliberately downstream of routing and sufficiency checks. It does not choose the KB, broaden retrieval, inspect OASIS probe artifacts, or promote review-only evidence. `review_items` may be shown in operator tooling, but they are not answer evidence.

## Current Public Hospital KB Flow

```text
configured public URLs
  -> fetch designated pages only
  -> extract raw text chunks
  -> parse structured rows
     - FAQ Q/A
     - admission/discharge sections
     - staff schedules
     - non-covered fee rows
  -> keyword search over structured rows
  -> return grounded hits or refusal
```

## Current Medical Evidence KB Flow

```text
medical concept dictionary
  -> selected condition/intervention PubMed terms
  -> ESearch PMID list
  -> EFetch PubMed XML metadata
  -> normalize DOI/PMID/PMCID
  -> upsert medical_papers
  -> generate rule-based evidence_cards
  -> assign Medical Evidence Policy v2 use_category
  -> link evidence_cards to condition/intervention/outcome concepts
  -> medical_evidence route extracts question concepts and searches patient_answer cards
  -> answer with paper citations or insufficient-evidence refusal
```

The medical evidence path now supports a bounded general seed profile across multiple conditions. It is still metadata/abstract based and conservative: condition/intervention pairs that only have `review_required` or `excluded` cards remain non-answerable.

## Retrieval Quality Gate

```text
question
  -> deterministic route
  -> route-specific retrieval
  -> intent/concept quality gate
  -> Evidence Pack evidence_items
  -> optional LLM answer generation
```

The quality gate runs before answer generation. It is deliberately stricter than raw search:

- hospital FAQ question/title matches outrank body-only matches
- hospital staff and fee tables are boosted only when the question intent matches those tables
- medical evidence must match requested condition concepts, not just shared outcomes
- medical evidence must match the requested primary intervention concept
- patient-answer cards without `direct_title_match` are withheld from `evidence_items`
- excluded or ambiguous candidates can remain in `review_items` for operator inspection

Gold-question evaluation is the current replacement for production click/answer logs. `scripts/evaluate_retrieval_quality.py` runs read-only checks from `configs/retrieval_quality_gold.yaml` and reports pass/fail reasons per question.

## OASIS Probe Flow

```text
OASIS credentials in .env
  -> requests.Session login
  -> small configured keyword search
  -> detail page metadata parsing
  -> JSONL probe artifact
  -> concept dictionary matching
  -> review_required Evidence Card proposal only
```

OASIS probe output is not synced into the SQLite evidence tables or KG. It exists to inspect whether OASIS metadata can support a future ingestion schema. PDF download, CAPTCHA/2FA bypass, and patient-facing answer use are outside the current flow.

## Current Pseudo-KG Flow

```text
medical concept dictionary
  -> sync concepts into medical_concepts and KG seed items
  -> PubMed evidence_cards sync into knowledge_items
  -> approved internal CSV/JSONL rows can sync into knowledge_items
  -> evidence_card_concepts sync into knowledge_item_concepts
  -> internal document concept fields sync into knowledge_item_concepts
  -> condition/intervention/outcome edges sync into knowledge_relationships
  -> KG search matches question concepts and sorts by source priority
```

The pseudo-KG is implemented in SQLite tables. It is a structured retrieval layer, not a graph database replacement. Neo4j/RDF and embeddings are deferred until the source and concept model is stable.

## Concept Dictionary

The medical concept dictionary is the source of truth for user-facing medical terms. It stores conditions, symptoms/outcomes, and interventions with Korean labels, English labels, aliases, PubMed terms, and code mappings.

Internal `concept_id` values are stable retrieval keys. KCD, ICD, and MeSH codes are stored as mappings for interoperability, not as primary ids.

The current seed condition set includes Parkinson disease, stroke, facial palsy, low back pain, neck pain, knee osteoarthritis, insomnia, depression/anxiety, headache/migraine, and functional dyspepsia. Fatigue, nausea, pain, sleep disturbance, mood/depression, and motor symptoms remain symptom/outcome concepts rather than primary condition axes.

## Routing Classes

- `hospital_admin`
- `medical_evidence`
- `hospital_program_unknown`
- `personal_medical_advice`
- `urgent_or_red_flag`
- `out_of_scope`

The current implementation uses deterministic keyword rules. This is intentional for the MVP: route behavior must be inspectable before an LLM router is introduced.

## Source Priority

KG retrieval sorts grounded candidates by concept match and source priority. The default priority is:

1. hospital internal material
2. hospital program material
3. hospital doctor papers/material
4. hospital patient education material
5. guidelines
6. textbooks
7. systematic reviews/meta-analyses
8. randomized controlled trials
9. supporting references
10. public hospital administrative material

Hospital internal material is import-ready but unavailable for patient answers until approved, non-internal, non-review-required rows are imported.

## Internal Document Import Flow

```text
curated CSV/JSONL from hospital meeting
  -> validate required fields and document_type
  -> validate concept ids against medical_concepts
  -> calculate effective patient_answer_allowed
  -> upsert knowledge_sources and knowledge_items
  -> link condition/symptom/intervention concepts
  -> inspect imported internal knowledge
```

The import layer is deliberately manual and auditable. It does not infer treatment content from source files, and it does not promote internal-only or unapproved material to patient-facing answers.

## Evidence Policy

Medical evidence answers use PubMed metadata and abstracts only. Evidence score and EBM level are automatic sorting/sufficiency aids, not a final clinical quality judgment.

Medical Evidence Policy v2 separates evidence use into four categories:

- `patient_answer`: allowed for patient-facing template answers.
- `supporting_reference`: retained for internal review and background, not answer generation.
- `review_required`: retained for manual review when metadata relevance is ambiguous.
- `excluded`: not usable for patient-facing answers.

The retrieval policy is intentionally conservative: `medical_evidence` answers search only `patient_answer` cards. If a question has only supporting or review-required evidence, the system returns an insufficient-evidence refusal.

Patient-specific diagnosis, medication changes, treatment selection, or prognosis must still route to refusal and clinician consultation guidance.

## Non-Negotiable Policy

Hospital-specific treatment program details require approved hospital documents. Public website pages are not enough to invent Parkinson admission program details.

If a user asks about Parkinson inpatient program details before approved internal documents exist, the system must say that the current KB does not contain those internal program details.
