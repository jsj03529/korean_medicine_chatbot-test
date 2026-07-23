"""Evaluate a published Supabase shadow build without activating it."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import monotonic
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from admission_chatbot.answer_evaluation import judge_answer
from admission_chatbot.conversation_plan import build_conversation_plan
from admission_chatbot.hybrid_retrieval import OpenAIQueryEmbeddingClient
from admission_chatbot.llm_answer import generate_answer_from_pack
from admission_chatbot.v2_assembler import assemble_v2_evidence_pack, safety_pack
from admission_chatbot.v2_reranker import rerank_for_facets
from admission_chatbot.retrieval_evaluation import (
    aggregate_evaluation,
    evaluate_selected_evidence,
    load_evaluation_suite,
    load_numbered_reference_answers,
)
from app.config import Settings
from app.repository import SupabaseRepository


DEFAULT_DATASET = PROJECT_ROOT / "configs" / "hybrid_retrieval_eval.yaml"
DEFAULT_REFERENCE = Path("/mnt/c/Users/knigh/Documents/카카오톡 받은 파일/파킨슨_환자챗봇_모범답변.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-key", required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--reference-markdown", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generate-answers", action="store_true")
    parser.add_argument("--store-shadow-runs", action="store_true")
    parser.add_argument("--fail-on-threshold", action="store_true")
    args = parser.parse_args()

    report = run_evaluation(
        build_key=args.build_key,
        dataset=args.dataset,
        reference_markdown=args.reference_markdown if args.reference_markdown.exists() else None,
        generate_answers=args.generate_answers,
        store_shadow_runs=args.store_shadow_runs,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    if args.fail_on_threshold and not report["summary"]["pass"]:
        raise SystemExit(1)


def run_evaluation(
    *,
    build_key: str,
    dataset: Path,
    reference_markdown: Path | None,
    generate_answers: bool,
    store_shadow_runs: bool,
) -> dict[str, Any]:
    suite = load_evaluation_suite(dataset)
    references = load_numbered_reference_answers(reference_markdown) if reference_markdown else {}
    settings = Settings()
    repository = SupabaseRepository(settings.database_url)
    repository.open()
    try:
        health = repository.hybrid.build_health(build_key, expected_status="shadow")
        if not health.get("ok"):
            raise RuntimeError(f"shadow build health failed: {health}")
        embedder = OpenAIQueryEmbeddingClient(
            api_key=settings.openai_api_key,
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
        )
        results: list[dict[str, Any]] = []
        for case in suite.cases:
            print(f"[{case.case_id}] {case.question}", flush=True)
            results.append(
                evaluate_case(
                    case=case,
                    build_key=build_key,
                    settings=settings,
                    repository=repository,
                    embedder=embedder,
                    reference_answer=reference_for_case(case.case_id, references),
                    generate_answer=generate_answers and case.group == "benchmark",
                    store_shadow_run=store_shadow_runs,
                )
            )
        retrieval_summary = aggregate_evaluation(results, suite.thresholds)
        answer_summary = aggregate_answer_judgements(results)
        overall_pass = retrieval_summary["pass"] and answer_summary["pass"]
        return {
            "scope": {
                "mode": "supabase-v2-shadow-evaluation",
                "buildActivated": False,
                "runtimeFlagsChanged": False,
                "generatedAnswers": generate_answers,
                "storedShadowRuns": store_shadow_runs,
            },
            "dataset": str(dataset),
            "referenceMarkdown": str(reference_markdown) if reference_markdown else None,
            "buildHealth": health,
            "thresholds": suite.thresholds,
            "summary": {
                "pass": overall_pass,
                "retrieval": retrieval_summary,
                "answers": answer_summary,
            },
            "cases": results,
        }
    finally:
        repository.close()


def evaluate_case(
    *,
    case,
    build_key: str,
    settings,
    repository,
    embedder,
    reference_answer: str | None,
    generate_answer: bool,
    store_shadow_run: bool,
) -> dict[str, Any]:
    started = monotonic()
    plan = build_conversation_plan(case.question, [], settings)
    if plan.safety.hard_stop:
        pack = safety_pack(plan)
        return evaluate_selected_evidence(
            case,
            actual_route=pack.route,
            selected=[],
        )

    retrieval = None
    selected: list[dict[str, Any]] = []
    try:
        query_embedding = embedder.embed_query(plan.standalone_question)
        retrieval = repository.hybrid.retrieve_v2(
            plan,
            query_embedding,
            build_key=build_key,
            required_status="shadow",
        )
        rerank = rerank_for_facets(plan, retrieval.candidates, settings)
        pack = assemble_v2_evidence_pack(plan, rerank, limit=settings.evidence_limit)
        selected = selected_payload(pack)
        result = evaluate_selected_evidence(
            case,
            actual_route=pack.route,
            selected=selected,
        )
        result["queryPlan"] = plan.as_dict()
        result["candidateCount"] = len(retrieval.candidates)
        result["rerankMode"] = rerank.mode
        result["rerankError"] = rerank.error
        result["rejectedCandidates"] = [
            item.summary() for item in rerank.ranked if not item.accepted
        ]
        if generate_answer:
            generated = generate_answer_from_pack(pack, settings)
            answer_payload: dict[str, Any] = {
                "answer": generated.answer,
                "answerSegments": generated.answer_segments,
                "route": generated.route,
                "answerable": generated.answerable,
                "citations": [asdict(item) for item in generated.citations],
                "referenceAnswer": reference_answer,
            }
            if reference_answer:
                judgement = judge_answer(
                    question=case.question,
                    answer=generated.answer,
                    reference_answer=reference_answer,
                    evidence_items=answer_evidence_payload(pack),
                    answer_segments=generated.answer_segments,
                    model=settings.openai_router_model,
                    api_key=settings.openai_api_key,
                )
                answer_payload["judgement"] = judgement.as_dict()
            result["generatedAnswer"] = answer_payload
        if store_shadow_run:
            latency_ms = int((monotonic() - started) * 1000)
            result["shadowRunId"] = repository.hybrid.save_shadow_run(
                build_id=retrieval.build_id,
                chat_message_id=None,
                question=case.question,
                standalone_question=case.question,
                store_question_text=True,
                query_plan=plan.as_dict(),
                candidate_summary=[candidate.summary() for candidate in retrieval.candidates],
                selected_evidence=selected,
                baseline_pack={},
                comparison={
                    "evaluationCaseId": case.case_id,
                    "pass": result["pass"],
                    "violations": result["violations"],
                },
                latency_ms=latency_ms,
            )
        result["latencyMs"] = int((monotonic() - started) * 1000)
        return result
    except Exception as exc:
        result = evaluate_selected_evidence(
            case,
            actual_route="out_of_scope",
            selected=selected,
            error=str(exc),
        )
        result["queryPlan"] = plan.as_dict()
        result["candidateCount"] = len(retrieval.candidates) if retrieval else 0
        result["latencyMs"] = int((monotonic() - started) * 1000)
        return result


def selected_payload(pack) -> list[dict[str, Any]]:
    return [
        {
            "unitId": item.item_id,
            "unitType": item.metadata.get("retrieval_unit_type"),
            "operationTopic": item.metadata.get("operation_topic"),
            "claimType": item.metadata.get("claim_type"),
            "answerMode": item.metadata.get("answer_mode"),
            "conceptIds": item.concept_ids,
            "title": item.title,
            "answerText": item.body,
            "sourceUrl": item.source_url,
            "metadata": item.metadata,
        }
        for item in pack.evidence_items
    ]


def answer_evidence_payload(pack) -> list[dict[str, Any]]:
    return [
        {
            "sourceIndex": index,
            "evidenceId": f"retrieval_units:{item['unitId']}",
            **item,
        }
        for index, item in enumerate(selected_payload(pack), start=1)
    ]


def reference_for_case(case_id: str, references: dict[int, str]) -> str | None:
    if not case_id.startswith("B"):
        return None
    try:
        return references.get(int(case_id[1:]))
    except ValueError:
        return None


def aggregate_answer_judgements(results: list[dict[str, Any]]) -> dict[str, Any]:
    judgements = [
        result["generatedAnswer"]["judgement"]
        for result in results
        if result.get("generatedAnswer", {}).get("judgement")
    ]
    if not judgements:
        return {
            "evaluatedCount": 0,
            "passCount": 0,
            "unsupportedOperationFactCount": 0,
            "unsupportedClinicalEffectCount": 0,
            "meanReferenceCoverage": None,
            "pass": True,
            "notRun": True,
        }
    unsupported_operation = sum(len(item["unsupported_operation_facts"]) for item in judgements)
    unsupported_effect = sum(len(item["unsupported_clinical_effects"]) for item in judgements)
    pass_count = sum(bool(item["pass"]) for item in judgements)
    return {
        "evaluatedCount": len(judgements),
        "passCount": pass_count,
        "unsupportedOperationFactCount": unsupported_operation,
        "unsupportedClinicalEffectCount": unsupported_effect,
        "meanReferenceCoverage": round(sum(item["reference_coverage"] for item in judgements) / len(judgements), 2),
        "pass": pass_count == len(judgements) and unsupported_operation == 0 and unsupported_effect == 0,
        "notRun": False,
    }


if __name__ == "__main__":
    main()
