# Kanpo Research Workspace

This workspace contains Korean medicine literature and admission-chatbot prototypes.

## Projects

- `parkinson_admission_chatbot/`: current active project. It builds a grounded hospital admission chatbot prototype with public hospital KB ingestion, PubMed medical evidence, pseudo-KG retrieval, evidence packs, and LLM answer generation.
- `kmed_paper_collector/`: legacy/reference project for the earlier Korean medicine paper collection pipeline.

## Current Focus

The active roadmap is centered on `parkinson_admission_chatbot`:

1. Public hospital information KB
2. Medical Evidence KB and Evidence Card policy
3. Pseudo-KG concept/source-priority retrieval
4. Evidence Pack and retrieval quality gates
5. LLM answer draft generation with grounded citations

OASIS ingestion, full-text PDF/JATS processing, vector DB, production answer logs, and real hospital internal document imports are deferred until their source and governance requirements are clear.

## Local Data Policy

Do not commit local credentials, generated databases, probe outputs, caches, or downloaded artifacts.

Important local-only files include:

- `.env`
- `data/db/*.sqlite`
- `data/oasis_probe/*.jsonl`
- `__pycache__/`
- `.pytest_cache/`

Use `.env.example` files as the committed configuration templates.

## Useful Commands

```bash
cd parkinson_admission_chatbot
python -m pytest
python scripts/evaluate_retrieval_quality.py
python scripts/build_evidence_pack.py "당일 입원 가능한가요?"
python scripts/generate_answer.py "불면에 침 치료 근거가 있나요?" --dry-run
```
