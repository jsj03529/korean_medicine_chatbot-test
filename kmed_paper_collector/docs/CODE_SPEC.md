# Code Spec

This document is the implementation contract for the local codebase. Update it whenever a phase changes public behavior, schema, command-line options, or external API usage.

## Current Phase

Implemented:

- Phase 1: PubMed metadata search and SQLite storage.
- Phase 2: Open Access location resolution with Europe PMC and Unpaywall.
- Phase 3: SCI/SCIE whitelist filtering with a local CSV.

Not implemented:

- Phase 4: OA full-text XML/PDF download.
- Phase 5: JATS/PDF text extraction.
- Future: EBM evidence scoring.

## Public Commands

### `scripts/01_search_papers.py`

Searches PubMed by configured topic and saves metadata.

Required:

- `.env` contains `NCBI_EMAIL`.

Important options:

- `--topic acupuncture` or `--topic all`
- `--mindate 2020`
- `--maxdate 2026`
- `--retmax 100`
- `--oa-only`

### `scripts/03_resolve_oa.py`

Resolves legal OA metadata for existing `papers` rows. This command does not download full text.

External sources:

- Europe PMC: always used.
- Unpaywall: used only when `UNPAYWALL_EMAIL` is configured and `--skip-unpaywall` is not set.

Important options:

- `--limit 20`
- `--only-scie`
- `--skip-unpaywall`

### `scripts/02_filter_scie.py`

Checks saved `papers` rows against a local SCI/SCIE whitelist CSV and updates `papers.is_scie` plus `papers.scie_check_status`.

Important options:

- `--scie-csv configs/scie_journals_sample.csv`
- `--limit 20`

CSV contract:

- Required columns: `journal_title`, `issn`, `eissn`, `index`
- ISSN/eISSN matching is authoritative.
- Journal title-only matching does not mark a paper as SCIE when ISSN is missing or conflicting.

### `scripts/run_pipeline.py`

Runs Phase 1 search, and optionally Phase 2 OA resolution.

Important options:

- Phase 1 only: `--topic acupuncture --mindate 2020 --maxdate 2026 --retmax 20`
- Phase 1 + Phase 2: add `--resolve-oa`
- Phase 1 + Phase 3: add `--filter-scie`
- Europe PMC only: add `--skip-unpaywall`

## Data Model Contract

### `papers`

Core metadata from PubMed:

- `doi`, `pmid`, `pmcid`
- `title`, `abstract`
- `journal_title`, `issn`, `eissn`
- `publication_year`, `article_type`, `authors_json`

Deduplication:

- Prefer DOI as canonical identifier.
- Fallback to PMID.
- Fallback to PMCID.
- If a DOI is discovered later for a PMID-only row, the canonical key is promoted to DOI.

Phase 2 OA summary fields:

- `is_open_access`
- `oa_source`
- `license`
- `landing_url`
- `pdf_url`
- `xml_url`

Summary selection priority:

1. OA locations with `xml_url`
2. OA locations with `pdf_url`
3. OA locations with `landing_url`
4. Any OA location

For equal URL quality, Europe PMC is preferred over Unpaywall.

Phase 3 SCIE fields:

- `is_scie`
- `scie_check_status`

SCIE statuses:

- `matched`: paper ISSN/eISSN matched the whitelist.
- `not_matched`: paper had ISSN/eISSN, but no whitelist match was found.
- `missing_issn`: paper had no ISSN/eISSN, so no authoritative check was possible.
- `ambiguous`: journal title matched but ISSN did not, or multiple whitelist rows matched.

### `oa_locations`

Stores source-level OA resolution results. A pipeline rerun replaces rows for the same `(paper_id, source)` pair, so results remain idempotent.

Fields:

- `paper_id`
- `is_open_access`
- `oa_status`
- `license`
- `landing_url`
- `pdf_url`
- `xml_url`
- `source`

## External API Contract

### Europe PMC

Endpoint:

- `https://www.ebi.ac.uk/europepmc/webservices/rest/search`

Query priority:

1. `DOI:"{doi}"`
2. `EXT_ID:{pmid} AND SRC:MED`
3. `PMCID:{pmcid}`

The client reads:

- `isOpenAccess`
- `license`
- `fullTextUrlList.fullTextUrl[].url`
- `fullTextUrlList.fullTextUrl[].documentStyle`
- `fullTextUrlList.fullTextUrl[].availabilityCode`

### Unpaywall

Endpoint:

- `https://api.unpaywall.org/v2/{doi}?email={UNPAYWALL_EMAIL}`

The client reads:

- `is_oa`
- `oa_status`
- `best_oa_location.license`
- `best_oa_location.url_for_landing_page`
- `best_oa_location.url_for_pdf`

Unpaywall 404 is stored as non-OA `oa_status=not_found`.

## Safety Policy

Phase 2 only stores OA metadata. It must not:

- Download XML or PDF files.
- Infer paid publisher PDF URLs.
- Crawl publisher pages.
- Use login, cookie, session, institutional, or mirror access.
- Use Sci-Hub or unofficial PDF sources.

Full-text download belongs to Phase 4 and must use only explicit OA XML/PDF URLs stored by Phase 2.

## Future EBM Scoring Contract

EBM scoring is not implemented yet. The intended approach is:

- Use PubMed `article_type` as the primary structured signal.
- Use title/abstract rule-based signals for `protocol`, `case report`, `retrospective`, `cross-sectional`, animal studies, and in vitro studies.
- Use an AI model only as an optional secondary classifier for ambiguous `Journal Article` rows.

Future fields should be added without overwriting raw PubMed metadata:

- `ebm_level`
- `ebm_score`
- `study_design`
- `ebm_basis`
- `ebm_confidence`
- `ebm_reason`
