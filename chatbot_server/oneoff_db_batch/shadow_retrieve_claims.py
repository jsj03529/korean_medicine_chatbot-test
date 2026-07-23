"""Lexical/concept shadow retrieval for claims; intentionally not wired into EvidencePack."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from claim_poc import PROJECT_ROOT, load_intervention_aliases, normalize_text


DEFAULT_SQLITE = PROJECT_ROOT / "data" / "db" / "chatbot.sqlite"
QUESTIONS = [
    "입원 시 필요한 준비물품 알려줘",
    "입원 절차는 어떻게 돼?",
    "파킨슨 치료에 관한 프로그램은 어떤 것이 있고, 가격은 어떻게 되는지 알려줘",
    "파킨슨 환자들은 어떤 운동이 효과적이야?",
    "병원 앞에 맨발 걷기 등 시설 이용이 가능한지 가능하다면 이용 시간이 어떻게 되는지, 파킨슨에 어떤 효과가 있는지 알려줘",
    "파킨슨 환자들에게 어떤 음식이 좋아?",
    "병원에서 여러가지 치료를 받고 있는데 이게 진짜 파킨슨에 좋은 건지",
    "사후 관리가 어떻게 이루어지는지",
]
HOSPITAL_OPERATION_QUESTION_INDEXES = {1, 2, 3, 5, 8}
STOP_TERMS = {
    "알려줘", "어떻게", "어떤", "있는지", "있고", "되는지", "환자", "환자들", "파킨슨", "파킨슨병",
    "정말", "진짜", "여러가지", "이루어지는지", "가능하다면", "도움이", "좋은", "좋아",
}


@dataclass(frozen=True)
class ShadowHit:
    score: float
    title: str
    pmid: str | None
    evidence_card_id: int | None
    claim_type: str
    answer_mode: str
    intervention: str | None
    claim_text_prefix: str


def main() -> None:
    parser = argparse.ArgumentParser(description="Run shadow-only claim retrieval for the eight benchmark questions.")
    parser.add_argument("--sqlite", type=Path, default=DEFAULT_SQLITE)
    parser.add_argument("--batch-id", help="Restrict to one claim projection batch.")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--output", type=Path, help="Optional JSON report path.")
    args = parser.parse_args()
    with sqlite3.connect(args.sqlite) as conn:
        conn.row_factory = sqlite3.Row
        report = shadow_report(conn, batch_id=args.batch_id, limit=args.limit)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


def shadow_report(conn: sqlite3.Connection, *, batch_id: str | None, limit: int) -> dict[str, Any]:
    return {
        "scope": "shadow-only; evidence_pack and runtime answer generation are not used",
        "batch_id": batch_id,
        "questions": [
            {
                "question": question,
                "requires_hospital_operation_data": index in HOSPITAL_OPERATION_QUESTION_INDEXES,
                "claim_retrieval_status": (
                    "not_applicable_hospital_operation_data_required"
                    if index in HOSPITAL_OPERATION_QUESTION_INDEXES
                    else "searched"
                ),
                "hits": (
                    []
                    if index in HOSPITAL_OPERATION_QUESTION_INDEXES
                    else [asdict(hit) for hit in retrieve_claims(conn, question, batch_id=batch_id, limit=limit)]
                ),
            }
            for index, question in enumerate(QUESTIONS, start=1)
        ],
    }


def retrieve_claims(
    conn: sqlite3.Connection,
    question: str,
    *,
    batch_id: str | None = None,
    limit: int = 10,
) -> list[ShadowHit]:
    where = "ec.answer_mode IN ('direct', 'supportive', 'cautious')"
    params: list[Any] = []
    if batch_id:
        where += " AND ec.batch_id = ?"
        params.append(batch_id)
    rows = conn.execute(
        f"""
        SELECT ec.claim_text, ec.claim_type, ec.answer_mode, ec.evidence_card_id,
               ec.intervention_concept_id, ec.condition_concept_id, ec.metadata_json,
               p.title, p.pmid
        FROM evidence_claims ec
        JOIN medical_papers p ON p.id = ec.paper_id
        WHERE {where}
        """,
        params,
    ).fetchall()
    aliases = load_intervention_aliases()
    question_terms = lexical_terms(question)
    question_concepts = {
        concept_id
        for alias, ids in aliases.items()
        if alias and alias in normalize_text(question)
        for concept_id in ids
    }
    scored: list[ShadowHit] = []
    for row in rows:
        try:
            metadata = json.loads(row["metadata_json"] or "{}")
        except json.JSONDecodeError:
            metadata = {}
        searchable = normalize_text(
            " ".join(
                [
                    str(row["claim_text"] or ""),
                    str(row["title"] or ""),
                    str(metadata.get("original_intervention") or ""),
                ]
            )
        )
        matched_terms = [term for term in question_terms if normalize_text(term) in searchable]
        concept_score = 3 if row["intervention_concept_id"] in question_concepts else 0
        condition_score = 2 if "파킨슨" in question and row["condition_concept_id"] == "parkinson_disease" else 0
        if not matched_terms and not concept_score:
            continue
        mode_bonus = {"direct": 0.3, "supportive": 0.2, "cautious": 0.1}[row["answer_mode"]]
        score = len(matched_terms) + concept_score + condition_score + mode_bonus
        scored.append(
            ShadowHit(
                score=round(score, 2),
                title=str(row["title"]),
                pmid=str(row["pmid"]) if row["pmid"] is not None else None,
                evidence_card_id=int(row["evidence_card_id"]) if row["evidence_card_id"] is not None else None,
                claim_type=str(row["claim_type"]),
                answer_mode=str(row["answer_mode"]),
                intervention=str(metadata.get("original_intervention") or row["intervention_concept_id"] or "") or None,
                claim_text_prefix=str(row["claim_text"])[:220],
            )
        )
    return sorted(scored, key=lambda hit: (-hit.score, hit.answer_mode, hit.title))[:limit]


def lexical_terms(question: str) -> list[str]:
    tokens = re.findall(r"[0-9A-Za-z가-힣-]{2,}", question)
    terms = [token for token in tokens if token not in STOP_TERMS]
    return list(dict.fromkeys(terms))


if __name__ == "__main__":
    main()
