# kmed-paper-collector

Pipeline for collecting Korean medicine related paper metadata from PubMed and resolving legal Open Access locations.

## Scope

Implemented:

- Topic-based PubMed query generation
- PubMed ESearch and EFetch integration
- Metadata parsing for DOI, PMID, PMCID, title, abstract, journal, ISSN/eISSN, year, article type, and authors
- SQLite storage
- DOI/PMID/PMCID based idempotent upsert
- Topic association without duplicating papers
- Europe PMC OA location resolution
- Unpaywall OA location resolution
- SCI/SCIE whitelist filtering by ISSN/eISSN

Not implemented:

- XML/PDF full-text download
- JATS/PDF text extraction
- EBM evidence scoring

This tool does not bypass paid access, publisher login, cookies, institutional authentication, or unofficial PDF mirrors.

## Environment

Recommended:

```bash
conda create -n kmed-papers python=3.12
conda activate kmed-papers
pip install -r requirements.txt
```

Create `.env` from `.env.example` and set:

```env
NCBI_EMAIL=your-email@example.com
NCBI_API_KEY=
NCBI_TOOL_NAME=kmed_paper_collector
UNPAYWALL_EMAIL=your-email@example.com
DATABASE_URL=sqlite:///data/db/papers.sqlite
```

`NCBI_EMAIL` is required for live PubMed API calls. `NCBI_API_KEY` is optional but recommended.
`UNPAYWALL_EMAIL` is optional. If absent, Phase 2 uses Europe PMC only.

## Usage

Search one topic:

```bash
python scripts/01_search_papers.py --topic acupuncture --mindate 2020 --maxdate 2026 --retmax 100
```

Run the Phase 1 pipeline:

```bash
python scripts/run_pipeline.py --topic all --mindate 2020 --maxdate 2026 --retmax 100
```

Resolve OA locations for already-saved papers:

```bash
python scripts/03_resolve_oa.py --limit 20
```

Check SCI/SCIE whitelist status:

```bash
python scripts/02_filter_scie.py --scie-csv configs/scie_journals_sample.csv
```

Run search and OA resolution together:

```bash
python scripts/run_pipeline.py --topic acupuncture --mindate 2020 --maxdate 2026 --retmax 20 --resolve-oa
```

Run search, SCIE filtering, and OA resolution together:

```bash
python scripts/run_pipeline.py --topic acupuncture --mindate 2020 --maxdate 2026 --retmax 20 --filter-scie --resolve-oa
```

The SQLite database is created at:

```text
data/db/papers.sqlite
```

## Database Summary

Actively used:

- `papers`
- `paper_topics`
- `api_logs`
- `oa_locations`

Forward-compatible tables are also created:

- `fulltext_records`

Duplicate handling prefers DOI, then PMID, then PMCID. If the same paper is found under multiple topics, only one `papers` row is kept and additional topic rows are added to `paper_topics`.

OA resolution updates `oa_locations` and the summary OA fields on `papers`. It does not download XML or PDF files.

SCIE filtering updates `papers.is_scie` and `papers.scie_check_status`. The local CSV must contain:

```csv
journal_title,issn,eissn,index
```

See `docs/CODE_SPEC.md` for the current code contract.

## Tests

```bash
pytest
```
