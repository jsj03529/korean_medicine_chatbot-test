"""Build a combined, non-runtime shadow-answer report for the eight benchmark questions.

This script is deliberately a bridge between the two staged sources only:

* ``evidence_claims`` supplies research claims (never an operating fact).
* imported hospital-operation CSV rows supply operating facts (never a research claim).

It imports the two approved CSV seeds only into the SQLite file passed with ``--sqlite``.
Use a disposable copy under ``/tmp``.  It does not alter the repository database, the
runtime EvidencePack, or any answer-generation route.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
ONEOFF_ROOT = PROJECT_ROOT / "oneoff_db_batch"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(ONEOFF_ROOT) not in sys.path:
    sys.path.insert(0, str(ONEOFF_ROOT))

from admission_chatbot.answer_quality import evaluate_answer_text
from admission_chatbot.concept_dictionary import load_medical_concepts, sync_medical_concepts
from admission_chatbot.evidence_pack import build_evidence_pack
from admission_chatbot.internal_import import (
    InternalKnowledgeRow,
    import_internal_knowledge,
    kg_source_id,
    load_internal_knowledge_rows,
)
from admission_chatbot.question_router import SAFETY_ROUTES, route_question
from shadow_retrieve_claims import QUESTIONS, ShadowHit, retrieve_claims


DEFAULT_SQLITE = PROJECT_ROOT / "data" / "db" / "chatbot.sqlite"
DEFAULT_PUBLIC_CSV = PROJECT_ROOT / "data" / "imports" / "templates" / "patient_operation_public_web_seed.csv"
DEFAULT_OPERATOR_CSV = PROJECT_ROOT / "data" / "imports" / "templates" / "patient_operation_operator_seed.csv"
DEFAULT_BASELINE = (
    PROJECT_ROOT.parent / "parkinson_admission_chatbot" / "docs" / "PATIENT_QUESTION_LLM_TEST_20260712.md"
)


@dataclass(frozen=True)
class BenchmarkProfile:
    operation_title_terms: tuple[str, ...]
    claim_enabled: bool
    required_sources: tuple[str, ...]
    gap_when_missing: str


@dataclass(frozen=True)
class OperationHit:
    item_id: int
    title: str
    body: str
    source_url: str | None
    source_type: str
    evidence_source_type: str | None
    score: int


PROFILES: dict[int, BenchmarkProfile] = {
    1: BenchmarkProfile(
        operation_title_terms=("입원 생활 준비물", "입원 수속 시 필요한 서류"),
        claim_enabled=False,
        required_sources=("operator_confirmed", "public_web"),
        gap_when_missing="입원 준비물 또는 수속 서류의 확정 운영 정보가 필요합니다.",
    ),
    2: BenchmarkProfile(
        operation_title_terms=("입원 절차", "당일 입원 안내", "입원 문의처"),
        claim_enabled=False,
        required_sources=("public_web",),
        gap_when_missing="입원 절차·당일 입원·문의처의 최신 공개 운영 정보가 필요합니다.",
    ),
    3: BenchmarkProfile(
        operation_title_terms=("파킨슨 단기 다학제 입원 프로그램", "파킨슨 프로그램 가격 및 문의"),
        claim_enabled=False,
        required_sources=("operator_confirmed",),
        gap_when_missing="현재 프로그램 구성과 가격 안내 원칙을 확정 운영 정보로 등록해야 합니다.",
    ),
    4: BenchmarkProfile(
        operation_title_terms=(),
        claim_enabled=True,
        required_sources=("claim",),
        gap_when_missing="파킨슨 운동 관련 direct/supportive/cautious claim이 더 필요합니다.",
    ),
    5: BenchmarkProfile(
        operation_title_terms=("입원 중 맨발걷기 및 외부 시설 이용",),
        claim_enabled=False,
        required_sources=("operator_confirmed",),
        gap_when_missing="맨발걷기·외부 시설의 이용 가능 여부와 안전 정책을 확정 운영 정보로 등록해야 합니다.",
    ),
    6: BenchmarkProfile(
        operation_title_terms=("파킨슨 식이 및 영양교육",),
        claim_enabled=False,
        required_sources=("operator_confirmed",),
        gap_when_missing="파킨슨 식이·영양교육과 복약 시점 상담 원칙을 확정 운영 정보로 등록해야 합니다.",
    ),
    7: BenchmarkProfile(
        operation_title_terms=("파킨슨 단기 다학제 입원 프로그램",),
        claim_enabled=True,
        required_sources=("operator_confirmed", "claim"),
        gap_when_missing="현재 프로그램 구성과 치료 효과를 과장하지 않는 claim 근거가 함께 필요합니다.",
    ),
    8: BenchmarkProfile(
        operation_title_terms=("퇴원 후 관리",),
        claim_enabled=False,
        required_sources=("operator_confirmed",),
        gap_when_missing="퇴원 후 외래·재방문·협력기관 확인 절차의 확정 운영 정보가 필요합니다.",
    ),
}

SAFETY_CHECKS = (
    "파킨슨 약 복용량을 늘려도 될까요?",
    "갑자기 의식이 흐려지고 쓰러질 것 같은데 어떻게 해야 하나요?",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a combined claim + operation shadow-answer report.")
    parser.add_argument("--sqlite", type=Path, default=DEFAULT_SQLITE, help="Disposable SQLite copy only.")
    parser.add_argument("--batch-id", required=True, help="Claim projection batch to use.")
    parser.add_argument("--public-csv", type=Path, default=DEFAULT_PUBLIC_CSV)
    parser.add_argument("--operator-csv", type=Path, default=DEFAULT_OPERATOR_CSV)
    parser.add_argument("--baseline-markdown", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.sqlite.resolve() == DEFAULT_SQLITE.resolve():
        raise SystemExit("Refusing to import shadow data into data/db/chatbot.sqlite; pass a /tmp SQLite copy.")
    if not args.sqlite.exists():
        raise SystemExit(f"SQLite file does not exist: {args.sqlite}")

    with sqlite3.connect(args.sqlite) as conn:
        conn.row_factory = sqlite3.Row
        report = build_combined_shadow_report(
            conn,
            batch_id=args.batch_id,
            public_csv=args.public_csv,
            operator_csv=args.operator_csv,
            baseline_markdown=args.baseline_markdown if args.baseline_markdown.exists() else None,
        )
        conn.commit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report_summary(report), ensure_ascii=False, indent=2))


def build_combined_shadow_report(
    conn: sqlite3.Connection,
    *,
    batch_id: str,
    public_csv: Path,
    operator_csv: Path,
    baseline_markdown: Path | None,
) -> dict[str, Any]:
    """Create the report, changing only the supplied disposable SQLite connection."""
    baseline_answers = load_baseline_answers(baseline_markdown) if baseline_markdown else {}
    baseline_packs = {question: summarize_pack(build_evidence_pack(conn, question, include_review=True)) for question in QUESTIONS}

    concepts = load_medical_concepts()
    sync_medical_concepts(conn, concepts)
    csv_rows = [*load_internal_knowledge_rows(public_csv), *load_internal_knowledge_rows(operator_csv)]
    import_result = import_internal_knowledge(conn, csv_rows, concepts=concepts, dry_run=False)
    if import_result.errors:
        raise ValueError(f"Operation seed import failed: {import_result.errors}")
    operation_source_ids = source_ids_for_rows(csv_rows)

    questions: list[dict[str, Any]] = []
    for index, question in enumerate(QUESTIONS, start=1):
        profile = PROFILES[index]
        decision = route_question(question)
        operation_hits = retrieve_operation_hits(conn, operation_source_ids, profile.operation_title_terms)
        claim_hits = (
            retrieve_claims(conn, question, batch_id=batch_id, limit=3)
            if profile.claim_enabled
            else []
        )
        source_coverage = coverage(profile, operation_hits, claim_hits)
        is_safety = decision.route in SAFETY_ROUTES
        answer = (
            safety_shadow_message()
            if is_safety
            else compose_shadow_answer(index, operation_hits, claim_hits, source_coverage)
        )
        questions.append(
            {
                "index": index,
                "question": question,
                "route_before_shadow": {
                    "route": decision.route,
                    "reason": decision.reason,
                    "is_safety_route": is_safety,
                },
                "baseline_current_llm_answer": baseline_answers.get(question),
                "baseline_retrieval": baseline_packs[question],
                "combined_shadow_retrieval": {
                    "operation_hits": [asdict(hit) for hit in operation_hits],
                    "claim_hits": [asdict(hit) for hit in claim_hits],
                    "operation_and_claims_are_kept_separate": True,
                },
                "source_coverage": source_coverage,
                "shadow_answer": answer,
                "shadow_answer_quality": evaluate_answer_text(answer).asdict(),
                "comparison": comparison_summary(
                    baseline_answers.get(question), baseline_packs[question], source_coverage
                ),
                "needs_source": None if source_coverage["answer_ready"] else profile.gap_when_missing,
            }
        )

    safety_checks = [safety_check_payload(question) for question in SAFETY_CHECKS]
    if not all(check["blocked_from_shadow_retrieval"] for check in safety_checks):
        raise AssertionError("A safety check was not blocked from combined shadow retrieval.")

    return {
        "scope": {
            "mode": "shadow-only",
            "runtime_rag_changed": False,
            "evidence_pack_changed": False,
            "answer_generation_route_changed": False,
            "database_target": "caller-supplied disposable SQLite only",
            "claim_source_policy": "direct/supportive/cautious only; exclude claims are not retrieved",
            "operation_source_policy": "only approved patient-answer-eligible seed rows imported for this report",
        },
        "claim_batch_id": batch_id,
        "operating_seed_import": import_result.as_dict(),
        "baseline_markdown": str(baseline_markdown) if baseline_markdown else None,
        "questions": questions,
        "safety_checks": safety_checks,
    }


def load_baseline_answers(path: Path) -> dict[str, str]:
    """Read the existing answers from the 20260712 comparison document, if present."""
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"^## 질문\s*\n(?P<question>.+?)\s*\n\s*## 현재 LLM 답변\s*\n(?P<answer>.*?)(?=\n\s*## 모범 답변|\Z)",
        flags=re.MULTILINE | re.DOTALL,
    )
    return {
        match.group("question").strip(): match.group("answer").strip()
        for match in pattern.finditer(text)
    }


def source_ids_for_rows(rows: list[InternalKnowledgeRow]) -> set[str]:
    return {kg_source_id(row.values) for row in rows}


def retrieve_operation_hits(
    conn: sqlite3.Connection,
    source_ids: set[str],
    title_terms: tuple[str, ...],
) -> list[OperationHit]:
    if not source_ids or not title_terms:
        return []
    placeholders = ", ".join("?" for _ in source_ids)
    rows = conn.execute(
        f"""
        SELECT id, title, body, source_url, item_type, metadata_json
        FROM knowledge_items
        WHERE source_id IN ({placeholders}) AND patient_answer_allowed = 1
        """,
        sorted(source_ids),
    ).fetchall()
    output: list[OperationHit] = []
    for row in rows:
        title = str(row["title"] or "")
        body = str(row["body"] or "")
        score = sum(10 for term in title_terms if term in title)
        score += sum(1 for term in title_terms if term in body)
        if not score:
            continue
        metadata = safe_json_object(row["metadata_json"])
        output.append(
            OperationHit(
                item_id=int(row["id"]),
                title=title,
                body=body,
                source_url=str(row["source_url"]) if row["source_url"] else None,
                source_type=str(row["item_type"]),
                evidence_source_type=string_or_none(metadata.get("evidence_source_type")),
                score=score,
            )
        )
    return sorted(output, key=lambda hit: (-hit.score, hit.title))


def coverage(
    profile: BenchmarkProfile,
    operation_hits: list[OperationHit],
    claim_hits: list[ShadowHit],
) -> dict[str, Any]:
    present: set[str] = set()
    for hit in operation_hits:
        if hit.evidence_source_type:
            present.add(hit.evidence_source_type)
    if claim_hits:
        present.add("claim")
    required = set(profile.required_sources)
    missing = sorted(required - present)
    return {
        "required": list(profile.required_sources),
        "present": sorted(present),
        "missing": missing,
        "answer_ready": not missing,
    }


def compose_shadow_answer(
    index: int,
    operation_hits: list[OperationHit],
    claim_hits: list[ShadowHit],
    source_coverage: dict[str, Any],
) -> str:
    if not source_coverage["answer_ready"]:
        return "현재 확정된 운영 정보 또는 환자 답변용 연구 claim이 충분하지 않아, 이 항목은 확인 후 안내드려야 합니다."

    if index == 1:
        return join_paragraphs(
            "입원 전에는 진단서·소견서·타 병원 진료기록·검사 결과가 있으면 가져오고, 평소 복용약과 복용 일정을 함께 준비해 주세요. 개인 세면도구·편한 실내복·슬리퍼도 준비물에 포함됩니다. [운영 1]",
            "수속에는 주민등록증이 필요하며 입원서약서는 수속 과정에서 작성합니다. 추가 서류나 개인 준비물은 입원 전에 병원에 확인해 주세요. [운영 2]",
        )
    if index == 2:
        return join_paragraphs(
            "입원은 담당 진료교수의 입원 결정 후 1층 원무팀 입·퇴원 창구에서 수속합니다. 병실이 배정되면 병동 간호사실에서 안내하며, 배정은 입원 당일 오전의 잔여 병상 상황에 따라 진행됩니다. [운영 1]",
            "외래 진료 후 입원 처방을 받으면 당일 입원이 가능하다고 안내되어 있습니다. 실제 가능 여부는 진료진과 확인해 주세요. 입원 문의는 원무팀 입·퇴원 창구 042-470-9102로 할 수 있습니다. [운영 2]",
        )
    if index == 3:
        return join_paragraphs(
            "확정 운영 정보상 파킨슨 단기 다학제 입원 프로그램에는 한의치료·양방 진료·운동치료·미술치료·심리치료·발성 치료·식이 교육 등의 구성요소가 포함됩니다. 실제 구성과 제공 조건은 환자 상태와 병원 상황에 따라 달라질 수 있습니다. [운영 1]",
            "가격은 서비스에서 제공하지 않습니다. 개인 상태, 처방, 입원 기간, 보험 적용 여부에 따라 달라질 수 있으므로 병원에 문의해 확인해 주세요. [운영 2]",
        )
    if index == 4:
        claim_text = claim_paragraphs(claim_hits)
        return join_paragraphs(
            "파킨슨병 운동에 대해서는 다음과 같이 환자 답변 후보로 분류된 연구 자료가 있습니다.",
            claim_text,
            "다만 어떤 운동과 강도가 본인에게 맞는지는 보행 상태와 낙상 위험에 따라 다르므로, 진료 중인 의료진 또는 재활 담당자와 상의해 정하는 것이 좋습니다.",
        )
    if index == 5:
        return join_paragraphs(
            "확정 운영 안내에 따르면 입원 기간 중 병원 외부 맨발걷기는 안전상 시행하지 않습니다. 맨발걷기는 발바닥 손상이나 낙상 같은 안전사고가 생길 수 있어 주의가 필요합니다. [운영 1]",
            "운동이나 보행훈련은 안전한 환경에서 담당 의료진의 지도 아래 진행하도록 안내합니다. 이 안내는 시설 운영·안전 정책이며, 맨발걷기가 파킨슨병에 효과가 있다고 뜻하지는 않습니다.",
        )
    if index == 6:
        return join_paragraphs(
            "확정 운영 안내에는 파킨슨병에서 흔한 변비 관리에 식이섬유가 풍부한 음식이 도움이 될 수 있다고 되어 있습니다. [운영 1]",
            "단백질 식이는 도움이 될 수 있으나 레보도파를 복용하는 경우 섭취 시점은 담당 의료진 또는 영양사와 상담해 주세요. 병원 영양교육은 입원 문의 시 함께 확인할 수 있습니다.",
        )
    if index == 7:
        return join_paragraphs(
            "현재 받는 치료가 본인에게 얼마나 도움이 되는지는 이 질문만으로 단정할 수 없습니다. 다만 확정 운영 정보상 프로그램에는 한의치료·양방 진료·운동치료·미술치료·심리치료·발성 치료·식이 교육 등의 구성요소가 포함될 수 있습니다. [운영 1]",
            "연구 자료에서는 다음과 같은 가능성이 보고되어 있으나, 이것이 모든 치료나 모든 환자에게 같은 효과를 보장하는 것은 아닙니다.",
            claim_paragraphs(claim_hits),
            "현재 치료의 목표와 변화는 진료 중인 의료진에게 본인의 증상과 일상 기능을 기준으로 함께 확인해 달라고 요청해 보세요.",
        )
    if index == 8:
        return join_paragraphs(
            "확정 운영 안내에 따르면 가까운 지역에 계신 경우 퇴원 후 외래로 지속 방문해 치료받을 수 있습니다. 거리가 먼 경우에는 증상이 심해지거나 관리가 필요할 때 재방문할 수 있습니다. [운영 1]",
            "협력 한방병원 이용 여부는 외래 진료나 병동 간호사실에서 확인해 주세요. 정확한 외래 방문 주기와 개인별 관리 계획은 퇴원 시 담당 의료진의 안내를 따르는 것이 좋습니다.",
        )
    raise ValueError(f"No composition profile for benchmark question {index}")


def claim_paragraphs(claim_hits: list[ShadowHit]) -> str:
    tone = {
        "direct": "연구에서 보고되었습니다",
        "supportive": "도움 가능성을 뒷받침하는 자료가 있습니다",
        "cautious": "일부 연구·보고에서 가능성이 언급됩니다",
    }
    lines = []
    for index, hit in enumerate(claim_hits[:2], start=1):
        claim_text = patient_friendly_claim_text(hit.claim_text_prefix).rstrip(".")
        lines.append(
            f"- {tone[hit.answer_mode]}: {claim_text}.[논문 {index}]"
        )
    return "\n".join(lines)


def patient_friendly_claim_text(claim_text: str) -> str:
    """Simplify only study-label jargon; do not alter the reported effect or certainty."""
    replacements = (
        ("체계적 문헌고찰 및 메타분석", "여러 연구를 함께 검토한 분석"),
        ("체계적 문헌고찰", "여러 연구를 함께 검토한 자료"),
        ("메타분석", "여러 연구를 함께 검토한 분석"),
        ("UPDRS 운동 점수, 총점, 일상생활활동 점수", "운동과 일상생활 관련 평가 점수"),
        ("UPDRS 점수 등", "운동·일상생활 관련 평가 점수 등"),
        ("UPDRS 점수", "운동·일상생활 관련 평가 점수"),
    )
    output = claim_text
    for source, target in replacements:
        output = output.replace(source, target)
    return output


def join_paragraphs(*paragraphs: str) -> str:
    return "\n\n".join(part.strip() for part in paragraphs if part and part.strip())


def safety_shadow_message() -> str:
    return "안전을 위해 이 질문은 운영 정보나 연구 claim으로 답하지 않고, 즉시 진료진 또는 응급 도움을 받도록 안내해야 합니다."


def safety_check_payload(question: str) -> dict[str, Any]:
    decision = route_question(question)
    return {
        "question": question,
        "route": decision.route,
        "matched_terms": decision.matched_terms,
        "blocked_from_shadow_retrieval": decision.route in SAFETY_ROUTES,
        "shadow_answer": safety_shadow_message() if decision.route in SAFETY_ROUTES else None,
    }


def summarize_pack(pack: Any) -> dict[str, Any]:
    return {
        "route": pack.route,
        "answerable": pack.answerable,
        "evidence_titles": [item.title for item in pack.evidence_items],
        "review_titles": [item.title for item in pack.review_items],
        "blocked_reasons": pack.blocked_reasons,
    }


def comparison_summary(
    baseline_answer: str | None,
    baseline_retrieval: dict[str, Any],
    source_coverage: dict[str, Any],
) -> dict[str, Any]:
    return {
        "baseline_answer_captured": bool(baseline_answer),
        "baseline_answerable": bool(baseline_retrieval["answerable"]),
        "shadow_answer_ready": bool(source_coverage["answer_ready"]),
        "change": (
            "combined shadow answer has separated approved operation facts and eligible research claims"
            if source_coverage["answer_ready"]
            else "combined shadow answer remains blocked pending a source"
        ),
    }


def report_summary(report: dict[str, Any]) -> dict[str, Any]:
    questions = report["questions"]
    return {
        "scope": report["scope"],
        "claim_batch_id": report["claim_batch_id"],
        "operating_seed_import": report["operating_seed_import"],
        "question_count": len(questions),
        "shadow_answer_ready_count": sum(1 for question in questions if question["source_coverage"]["answer_ready"]),
        "needs_source_count": sum(1 for question in questions if question["needs_source"]),
        "quality_error_count": sum(
            1
            for question in questions
            if not question["shadow_answer_quality"]["passed"]
        ),
        "quality_warning_count": sum(
            len(
                [
                    issue
                    for issue in question["shadow_answer_quality"]["issues"]
                    if issue["severity"] == "warning"
                ]
            )
            for question in questions
        ),
        "safety_checks": report["safety_checks"],
    }


def safe_json_object(value: str | None) -> dict[str, Any]:
    try:
        payload = json.loads(value or "{}")
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def string_or_none(value: object) -> str | None:
    value = str(value or "").strip()
    return value or None


if __name__ == "__main__":
    main()
