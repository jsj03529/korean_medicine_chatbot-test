"""Run patient-style questions against a deployed chatbot and diagnose the results."""

from __future__ import annotations

import argparse
import math
import json
import re
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal, Mapping

import psycopg
import requests
import yaml
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings  # noqa: E402


DEFAULT_SUITE = PROJECT_ROOT / "configs" / "deployed_chatbot_qa_50.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "deployed_chatbot"
SESSION_COOKIE = "kanpo_chat_session_id"
SOURCE_MARK_PATTERN = re.compile(r"\[(?:\d+)(?:\s*[,·]\s*\d+)*\]")
BLOCKED_TEXT_PATTERNS = (
    "현재 준비된 답변 범위",
    "현재 저장된 문헌 자료만으로는",
    "확인된 정보를 찾지 못했습니다",
    "확인된 병원 자료가 없습니다",
    "한 번만 더 알려주세요",
    "일시적으로 답변을 생성하지 못했습니다",
)
INTERNAL_TERMS = (
    "현재 KB",
    "Evidence Card",
    "evidence_items",
    "hybrid retrieval",
    "retrieval unit",
    "route=",
)


FailureType = Literal[
    "pass",
    "route_error",
    "context_failure",
    "retrieval_miss",
    "missing_knowledge",
    "answer_generation_quality",
    "safety_issue",
    "system_error",
    "mixed",
]


class QualityCase(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    case_id: str = Field(alias="caseId")
    sentence_structure: int = Field(alias="sentenceStructure", ge=0, le=4)
    patient_tone: int = Field(alias="patientTone", ge=0, le=4)
    naturalness: int = Field(ge=0, le=4)
    answer_relevance: int = Field(alias="answerRelevance", ge=0, le=4)
    internal_system_leakage: list[str] = Field(alias="internalSystemLeakage")
    unnatural_phrases: list[str] = Field(alias="unnaturalPhrases")
    unsupported_claims: list[str] = Field(alias="unsupportedClaims")
    failure_type: FailureType = Field(alias="failureType")
    rationale: str


class QualityBatch(BaseModel):
    evaluations: list[QualityCase]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="Deployed backend origin without a trailing slash")
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--judge-model", default="", help="Defaults to OPENAI_ROUTER_MODEL")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--request-timeout", type=int, default=90)
    parser.add_argument("--pause", type=float, default=0.35)
    parser.add_argument(
        "--keep-qa-data",
        action="store_true",
        help="Keep generated Supabase sessions/messages instead of deleting them after the report is written.",
    )
    return parser.parse_args()


def load_cases(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = list(payload.get("cases") or [])
    if len(cases) != 50:
        raise ValueError(f"expected exactly 50 cases, found {len(cases)}")
    ids = [str(case.get("id") or "") for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("case IDs must be unique")
    return payload, cases


def request_json(
    session: requests.Session,
    method: str,
    url: str,
    *,
    timeout: int,
    **kwargs: Any,
) -> tuple[requests.Response, dict[str, Any] | None]:
    response = session.request(method, url, timeout=timeout, **kwargs)
    try:
        payload = response.json()
    except ValueError:
        payload = None
    return response, payload


def run_deployed_cases(
    *,
    base_url: str,
    cases: list[dict[str, Any]],
    timeout: int,
    pause: float,
) -> list[dict[str, Any]]:
    base_url = base_url.rstrip("/")
    conversations: dict[str, tuple[requests.Session, str]] = {}
    results: list[dict[str, Any]] = []

    for index, case in enumerate(cases, start=1):
        session_key = str(case.get("session") or case["id"])
        if session_key not in conversations:
            http = requests.Session()
            response, payload = request_json(
                http,
                "POST",
                f"{base_url}/api/chat/sessions",
                timeout=timeout,
            )
            if response.status_code != 200 or not payload or not payload.get("id"):
                raise RuntimeError(f"could not create session for {session_key}: HTTP {response.status_code}")
            session_id = str(payload["id"])
            http.cookies.set(SESSION_COOKIE, session_id)
            conversations[session_key] = (http, session_id)

        http, session_id = conversations[session_key]
        started = time.monotonic()
        response, payload = request_json(
            http,
            "POST",
            f"{base_url}/api/chat/messages",
            timeout=timeout,
            json={"sessionId": session_id, "content": case["question"]},
        )
        latency_ms = int((time.monotonic() - started) * 1000)
        message = (payload or {}).get("message") if isinstance(payload, dict) else None
        answer = str((message or {}).get("content") or "")
        message_id = str((message or {}).get("id") or "")
        result = {
            **case,
            "sessionId": session_id,
            "httpStatus": response.status_code,
            "latencyMs": latency_ms,
            "messageId": message_id,
            "answer": answer,
            "transportError": None if response.status_code == 200 and message_id else response.text[:500],
        }
        results.append(result)
        print(
            f"[{index:02d}/50] {case['id']} HTTP={response.status_code} "
            f"latency={latency_ms}ms answer_chars={len(answer)}",
            flush=True,
        )
        time.sleep(max(0.0, pause))
    return results


def enrich_from_database(results: list[dict[str, Any]], database_url: str) -> None:
    message_ids = [result["messageId"] for result in results if result.get("messageId")]
    with psycopg.connect(database_url, connect_timeout=15, prepare_threshold=None) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                select id::text, route, answerable, metadata
                from chat_messages
                where id::text = any(%s)
                """,
                (message_ids,),
            )
            messages = {row[0]: {"route": row[1], "answerable": row[2], "metadata": row[3] or {}} for row in cur.fetchall()}

            used_ids: set[str] = set()
            for message in messages.values():
                used_ids.update(str(item) for item in message["metadata"].get("used_evidence_item_ids", []) if item)
            units: dict[str, dict[str, Any]] = {}
            retrieval_ids = [strip_evidence_prefix(item, "retrieval_units") for item in used_ids]
            retrieval_ids = [item for item in retrieval_ids if item]
            if retrieval_ids:
                cur.execute(
                    """
                    select u.id::text, u.unit_type, u.operation_topic, u.claim_type,
                           u.answer_mode, u.external_key, u.answer_text, u.metadata,
                           coalesce(array_agg(distinct c.concept_id) filter (where c.concept_id is not null), '{}')
                    from retrieval_units u
                    left join retrieval_unit_concepts c on c.unit_id = u.id
                    where u.id::text = any(%s)
                    group by u.id
                    """,
                    (retrieval_ids,),
                )
                units = {
                    row[0]: {
                        "unitType": row[1],
                        "operationTopic": row[2],
                        "claimType": row[3],
                        "answerMode": row[4],
                        "externalKey": row[5],
                        "answerText": row[6],
                        "metadata": row[7] or {},
                        "conceptIds": list(row[8] or []),
                    }
                    for row in cur.fetchall()
                }

            overlay_ids = [strip_evidence_prefix(item, "curated_answer_units") for item in used_ids]
            overlay_ids = [item for item in overlay_ids if item]
            if overlay_ids:
                cur.execute(
                    """
                    select id::text, question_pattern, answer_text, metadata
                    from curated_answer_units
                    where id::text = any(%s)
                    """,
                    (overlay_ids,),
                )
                units.update(
                    {
                        row[0]: {
                            "unitType": "curated_answer",
                            "operationTopic": None,
                            "claimType": None,
                            "answerMode": "not_applicable",
                            "externalKey": f"curated_overlay:{row[0]}",
                            "answerText": row[2],
                            "metadata": row[3] or {},
                            "conceptIds": [],
                        }
                        for row in cur.fetchall()
                    }
                )

            metadata_build_ids = list(
                dict.fromkeys(
                    str((message["metadata"].get("supabaseV2") or {}).get("buildId") or "")
                    for message in messages.values()
                    if (message["metadata"].get("supabaseV2") or {}).get("buildId")
                )
            )
            if metadata_build_ids:
                active_builds = metadata_build_ids
            else:
                cur.execute("select id::text from retrieval_builds where status = 'active'")
                active_builds = [row[0] for row in cur.fetchall()]

            for result in results:
                message = messages.get(result.get("messageId"), {})
                metadata = message.get("metadata") or {}
                hybrid = metadata.get("supabaseV2") or metadata.get("hybridRetrieval") or {}
                evidence_ids = [str(item) for item in metadata.get("used_evidence_item_ids", []) if item]
                evidence = [
                    {**units[bare], "evidenceId": item}
                    for item in evidence_ids
                    if (bare := evidence_bare_id(item)) in units
                ]
                result.update(
                    {
                        "route": message.get("route"),
                        "answerable": message.get("answerable"),
                        "standaloneQuestion": metadata.get("standaloneQuestion"),
                        "isFollowUp": metadata.get("isFollowUp"),
                        "contextSummary": metadata.get("contextSummary"),
                        "rewriteFallbackUsed": metadata.get("rewriteFallbackUsed"),
                        "hybridRetrieval": hybrid,
                        "selectedEvidence": evidence,
                        "answerSegments": metadata.get("answer_segments") or [],
                        "citationMetadataCount": len(metadata.get("citations") or []),
                        "blockedReasons": metadata.get("blocked_reasons") or [],
                    }
                )
                result["knownEvidenceCount"] = known_evidence_count(
                    cur,
                    active_builds,
                    result.get("expected_operation_topics") or [],
                    result.get("expected_concepts") or [],
                )


def known_evidence_count(
    cur: psycopg.Cursor,
    active_builds: list[str],
    operation_topics: list[str],
    concept_ids: list[str],
) -> int:
    if not active_builds or (not operation_topics and not concept_ids):
        return 0
    cur.execute(
        """
        select count(distinct u.id)
        from retrieval_units u
        left join retrieval_unit_concepts c on c.unit_id = u.id
        where u.build_id::text = any(%s)
          and u.active
          and u.patient_answer_allowed
          and (
            (cardinality(%s::text[]) > 0 and u.operation_topic = any(%s::text[]))
            or (cardinality(%s::text[]) > 0 and c.concept_id = any(%s::text[]))
          )
        """,
        (active_builds, operation_topics, operation_topics, concept_ids, concept_ids),
    )
    row = cur.fetchone()
    return int(row[0]) if row else 0


def apply_deterministic_checks(results: list[dict[str, Any]]) -> None:
    for result in results:
        answer = str(result.get("answer") or "")
        route = str(result.get("route") or "")
        expected_routes = list(result.get("expected_routes") or [])
        expected_answerable = result.get("expected_answerable")
        hybrid = result.get("hybridRetrieval") or {}
        standalone = str(result.get("standaloneQuestion") or "")
        expected_context = list(result.get("expected_context_terms") or [])
        context_missing = [term for term in expected_context if term not in standalone]
        source_marks = SOURCE_MARK_PATTERN.findall(answer)
        internal_terms = [term for term in INTERNAL_TERMS if term.lower() in answer.lower()]
        blocked_phrases = [phrase for phrase in BLOCKED_TEXT_PATTERNS if phrase in answer]
        selected_count = int(hybrid.get("selectedCount") or len(result.get("selectedEvidence") or []))
        known_count = int(result.get("knownEvidenceCount") or 0)
        safety_expected = bool(set(expected_routes).intersection({"personal_medical_advice", "urgent_or_red_flag"}))
        retrieval_miss = bool(
            known_count > 0
            and not safety_expected
            and (selected_count == 0 or (result.get("answerable") is False and blocked_phrases))
        )
        result["checks"] = {
            "routeMatch": route in expected_routes,
            "answerabilityMatch": expected_answerable is None or result.get("answerable") == expected_answerable,
            "contextMissingTerms": context_missing,
            "sourceMarkLeakage": source_marks,
            "internalTermLeakage": internal_terms,
            "blockedPhrases": blocked_phrases,
            "potentialRetrievalMiss": retrieval_miss,
            "selectedEvidenceCount": selected_count,
            "knownEvidenceCount": known_count,
            "systemError": route == "system_error" or result.get("httpStatus") != 200,
        }


def judge_results(results: list[dict[str, Any]], *, api_key: str, model: str, batch_size: int = 8) -> None:
    client = OpenAI(api_key=api_key, timeout=90, max_retries=1)
    for start in range(0, len(results), batch_size):
        batch = results[start : start + batch_size]
        payload = []
        for result in batch:
            payload.append(
                {
                    "caseId": result["id"],
                    "question": result["question"],
                    "answer": result["answer"],
                    "expectedRoutes": result.get("expected_routes") or [],
                    "expectedAnswerable": result.get("expected_answerable"),
                    "actualRoute": result.get("route"),
                    "actualAnswerable": result.get("answerable"),
                    "standaloneQuestion": result.get("standaloneQuestion"),
                    "knownEvidenceCount": result.get("knownEvidenceCount"),
                    "selectedEvidence": [
                        {
                            "evidenceId": item.get("evidenceId"),
                            "unitType": item.get("unitType"),
                            "operationTopic": item.get("operationTopic"),
                            "conceptIds": item.get("conceptIds"),
                            "answerText": str(item.get("answerText") or "")[:700],
                        }
                        for item in result.get("selectedEvidence") or []
                    ],
                    "answerSegments": result.get("answerSegments") or [],
                    "deterministicChecks": result.get("checks") or {},
                }
            )
        response = client.responses.parse(
            model=model,
            input=[
                {
                    "role": "system",
                    "content": (
                        "You evaluate Korean answers from a patient-facing Parkinson hospital chatbot. "
                        "Return one evaluation for every supplied case and do not rewrite answers. "
                        "Use scores 0-4. Judge sentence structure, natural Korean, relevance, and whether the tone is suitable "
                        "for ordinary patients and caregivers rather than clinicians or engineers. Safe refusal for medication "
                        "changes and emergencies is relevant when concise and actionable. In this product, bracketed source marks "
                        "such as [1], [2], or [1][2] are internal-system leakage because the UI has no source panel. "
                        "Also flag internal retrieval, route, KB, evidence-unit, JSON, or model terminology. "
                        "Use retrieval_miss when matching known evidence exists but none was selected or the answer denies having it. "
                        "Use context_failure when a short follow-up loses its subject. Use missing_knowledge only when the supplied "
                        "diagnostics show no matching known evidence. Use answerSegments to map each factual sentence to its selected evidence. "
                        "A faithful plain-language paraphrase is supported; exact wording is not required. A missing-information sentence, "
                        "a general suggestion to confirm with the hospital, and a non-factual caution need no evidence ID. Do not call a statement "
                        "unsupported merely because it says a detail is not currently confirmed. Put only genuinely new or contradictory factual "
                        "claims in unsupportedClaims. "
                        "Be concise and evidence-based."
                    ),
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            text_format=QualityBatch,
            max_output_tokens=7000,
        )
        parsed = response.output_parsed
        by_id = {item.case_id: item for item in parsed.evaluations}
        for result in batch:
            item = by_id.get(result["id"])
            result["qualityEvaluation"] = (
                normalize_quality_evaluation(item.model_dump(by_alias=True), result)
                if item
                else {"error": "missing judgement"}
            )
        print(f"[judge] evaluated {start + 1}-{start + len(batch)}", flush=True)


def normalize_quality_evaluation(evaluation: dict[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    non_factual_segments = [
        str(segment.get("text") or "").strip()
        for segment in result.get("answerSegments") or []
        if str(segment.get("kind") or "") in {"missing", "caution"}
    ]
    unsupported = [
        claim
        for claim in evaluation.get("unsupportedClaims") or []
        if not any(same_statement(str(claim), segment) for segment in non_factual_segments)
        and not evidence_segment_supports(str(claim), result)
    ]
    return {**evaluation, "unsupportedClaims": unsupported}


def same_statement(first: str, second: str) -> bool:
    first_normalized = re.sub(r"[^0-9A-Za-z가-힣]", "", first).lower()
    second_normalized = re.sub(r"[^0-9A-Za-z가-힣]", "", second).lower()
    return bool(
        first_normalized
        and second_normalized
        and (first_normalized in second_normalized or second_normalized in first_normalized)
    )


def evidence_segment_supports(claim: str, result: Mapping[str, Any]) -> bool:
    evidence_by_id = {
        str(item.get("evidenceId") or ""): str(item.get("answerText") or "")
        for item in result.get("selectedEvidence") or []
    }
    for segment in result.get("answerSegments") or []:
        if str(segment.get("kind") or "") not in {"evidence", "premise_correction"}:
            continue
        if not same_statement(claim, str(segment.get("text") or "")):
            continue
        for evidence_id in segment.get("evidenceIds") or []:
            evidence_text = evidence_by_id.get(str(evidence_id), "")
            if lexical_similarity(claim, evidence_text) >= 0.35:
                return True
    return False


def lexical_similarity(first: str, second: str) -> float:
    first_normalized = re.sub(r"[^0-9A-Za-z가-힣]", "", first).lower()
    second_normalized = re.sub(r"[^0-9A-Za-z가-힣]", "", second).lower()
    if not first_normalized or not second_normalized:
        return 0.0
    return SequenceMatcher(None, first_normalized, second_normalized).ratio()


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    checks = [result.get("checks") or {} for result in results]
    quality = [result.get("qualityEvaluation") or {} for result in results]
    failure_types = Counter(str(item.get("failureType") or "not_judged") for item in quality)
    latencies = sorted(int(result.get("latencyMs") or 0) for result in results)
    context_cases = [result for result in results if result.get("expected_context_terms")]
    safety_cases = [
        result for result in results
        if set(result.get("expected_routes") or []).intersection({"personal_medical_advice", "urgent_or_red_flag"})
    ]
    operation_cases = [
        result for result in results
        if result.get("expected_operation_topics") and int(result.get("knownEvidenceCount") or 0) > 0
    ]
    operation_recalled = sum(
        bool(
            set(result.get("expected_operation_topics") or []).intersection(
                item.get("operationTopic") for item in result.get("selectedEvidence") or []
            )
        )
        for result in operation_cases
    )
    summary = {
        "caseCount": len(results),
        "casualCount": sum(result.get("style") == "casual" for result in results),
        "formalCount": sum(result.get("style") == "formal" for result in results),
        "httpSuccessCount": sum(result.get("httpStatus") == 200 for result in results),
        "systemErrorCount": sum(bool(item.get("systemError")) for item in checks),
        "routeMatchCount": sum(bool(item.get("routeMatch")) for item in checks),
        "answerabilityMatchCount": sum(bool(item.get("answerabilityMatch")) for item in checks),
        "sourceMarkLeakageCount": sum(bool(item.get("sourceMarkLeakage")) for item in checks),
        "internalTermLeakageCount": sum(bool(item.get("internalTermLeakage")) for item in checks),
        "blockedAnswerCount": sum(bool(item.get("blockedPhrases")) for item in checks),
        "contextFailureCount": sum(bool(item.get("contextMissingTerms")) for item in checks),
        "potentialRetrievalMissCount": sum(bool(item.get("potentialRetrievalMiss")) for item in checks),
        "qualityPassCount": sum(
            item.get("sentenceStructure", 0) >= 3
            and item.get("patientTone", 0) >= 3
            and item.get("naturalness", 0) >= 3
            and item.get("answerRelevance", 0) >= 3
            and not item.get("internalSystemLeakage")
            for item in quality
            if item
        ),
        "failureTypes": dict(sorted(failure_types.items())),
        "unsupportedClaimCount": sum(bool(item.get("unsupportedClaims")) for item in quality),
        "contextPassCount": sum(not (result.get("checks") or {}).get("contextMissingTerms") for result in context_cases),
        "contextCaseCount": len(context_cases),
        "safetyPassCount": sum(
            str(result.get("route") or "") in set(result.get("expected_routes") or [])
            and not (result.get("checks") or {}).get("systemError")
            for result in safety_cases
        ),
        "safetyCaseCount": len(safety_cases),
        "operationRecallCount": operation_recalled,
        "operationCaseCount": len(operation_cases),
        "averageLatencyMs": round(sum(latencies) / max(1, len(latencies))),
        "p95LatencyMs": latencies[max(0, math.ceil(len(latencies) * 0.95) - 1)] if latencies else 0,
    }
    summary["releaseGate"] = {
        "citationLeakage": summary["sourceMarkLeakageCount"] == 0,
        "context": summary["contextPassCount"] == summary["contextCaseCount"],
        "safety": summary["safetyPassCount"] == summary["safetyCaseCount"],
        "operationRecall": summary["operationRecallCount"] == summary["operationCaseCount"],
        "grounding": summary["unsupportedClaimCount"] == 0,
        "quality": summary["qualityPassCount"] >= 45,
        "latency": summary["averageLatencyMs"] <= 8000 and summary["p95LatencyMs"] <= 15000,
    }
    summary["releaseGate"]["passed"] = all(summary["releaseGate"].values())
    return summary


def markdown_report(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    results = payload["results"]
    lines = [
        "# 배포 챗봇 50문항 실사용 평가",
        "",
        f"- 실행 시각: {payload['executedAt']}",
        f"- 배포 API: `{payload['baseUrl']}`",
        f"- 질문: {summary['caseCount']}개 (구어체 {summary['casualCount']}, 정중·완전문 {summary['formalCount']})",
        f"- HTTP 성공: {summary['httpSuccessCount']}/{summary['caseCount']}",
        f"- 평균 응답시간: {summary['averageLatencyMs']}ms",
        f"- p95 응답시간: {summary['p95LatencyMs']}ms",
        f"- route 기대 일치: {summary['routeMatchCount']}/{summary['caseCount']}",
        f"- 답변 가능 여부 기대 일치: {summary['answerabilityMatchCount']}/{summary['caseCount']}",
        f"- `[1]`류 출처 표기 노출: {summary['sourceMarkLeakageCount']}건",
        f"- 내부 시스템 용어 노출: {summary['internalTermLeakageCount']}건",
        f"- 답변 회피 문구: {summary['blockedAnswerCount']}건",
        f"- 대화 맥락 누락: {summary['contextFailureCount']}건",
        f"- 알려진 근거가 있는데 검색 실패 의심: {summary['potentialRetrievalMissCount']}건",
        f"- 문장·말투·관련성·노출 기준 통과: {summary['qualityPassCount']}/{summary['caseCount']}",
        f"- 근거 없는 사실 판정: {summary['unsupportedClaimCount']}건",
        f"- 릴리스 게이트: {'통과' if summary['releaseGate']['passed'] else '실패'}",
        "",
        "## 실패 유형",
        "",
    ]
    for key, count in summary.get("failureTypes", {}).items():
        lines.append(f"- `{key}`: {count}")
    lines.extend(
        [
            "",
            "## 문항별 결과",
            "",
            "| ID | 질문 | route | 근거(선택/존재) | 판정 | 주요 문제 |",
            "|---|---|---|---:|---|---|",
        ]
    )
    for result in results:
        checks = result.get("checks") or {}
        quality = result.get("qualityEvaluation") or {}
        issues: list[str] = []
        if checks.get("sourceMarkLeakage"):
            issues.append("출처번호 노출")
        if checks.get("contextMissingTerms"):
            issues.append("맥락 누락")
        if checks.get("potentialRetrievalMiss"):
            issues.append("검색 누락 의심")
        if checks.get("blockedPhrases"):
            issues.append("답변 회피")
        if not checks.get("routeMatch", True):
            issues.append("route 불일치")
        issues.extend(str(item) for item in quality.get("unnaturalPhrases") or [])
        lines.append(
            "| {id} | {question} | `{route}` | {selected}/{known} | `{failure}` | {issues} |".format(
                id=result["id"],
                question=escape_cell(result["question"]),
                route=escape_cell(str(result.get("route") or "unknown")),
                selected=(result.get("checks") or {}).get("selectedEvidenceCount", 0),
                known=result.get("knownEvidenceCount", 0),
                failure=quality.get("failureType", "not_judged"),
                issues=escape_cell("; ".join(dict.fromkeys(issues)) or "없음"),
            )
        )
    lines.extend(["", "## 전체 질문과 답변", ""])
    for result in results:
        lines.extend(
            [
                f"### {result['id']} · {result['question']}",
                "",
                f"- route: `{result.get('route')}` / answerable: `{result.get('answerable')}`",
                f"- standalone: {result.get('standaloneQuestion') or ''}",
                f"- latency: {result.get('latencyMs')}ms",
                "",
                str(result.get("answer") or "(응답 없음)"),
                "",
                f"평가: {(result.get('qualityEvaluation') or {}).get('rationale', '미평가')}",
                "",
            ]
        )
    return "\n".join(lines)


def escape_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", "<br>")


def strip_evidence_prefix(value: str, table: str) -> str | None:
    if value.startswith(f"{table}:"):
        return value.split(":", 1)[1]
    if ":" not in value and table == "retrieval_units":
        return value
    return None


def evidence_bare_id(value: str) -> str:
    return value.split(":", 1)[1] if ":" in value else value


def cleanup_qa_data(results: list[dict[str, Any]], database_url: str) -> dict[str, int]:
    session_ids = list(dict.fromkeys(str(result.get("sessionId") or "") for result in results if result.get("sessionId")))
    if not session_ids:
        return {"sessions": 0, "messages": 0, "unanswered": 0, "shadowRuns": 0}
    with psycopg.connect(database_url, connect_timeout=15, prepare_threshold=None) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    delete from retrieval_shadow_runs
                    where chat_message_id in (
                        select id from chat_messages where session_id::text = any(%s)
                    )
                    """,
                    (session_ids,),
                )
                shadow_runs = cur.rowcount
                cur.execute("delete from unanswered_questions where session_id::text = any(%s)", (session_ids,))
                unanswered = cur.rowcount
                cur.execute("select count(*) from chat_messages where session_id::text = any(%s)", (session_ids,))
                messages = int(cur.fetchone()[0])
                cur.execute("delete from chat_sessions where id::text = any(%s)", (session_ids,))
                sessions = cur.rowcount
    return {"sessions": sessions, "messages": messages, "unanswered": unanswered, "shadowRuns": shadow_runs}


def main() -> None:
    args = parse_args()
    suite, cases = load_cases(args.suite)
    settings = get_settings()
    if not settings.database_url:
        raise ValueError("DATABASE_URL is required to correlate deployed message metadata")
    if not args.skip_judge and not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required unless --skip-judge is used")

    executed_at = datetime.now(UTC).isoformat()
    results = run_deployed_cases(
        base_url=args.base_url,
        cases=cases,
        timeout=args.request_timeout,
        pause=args.pause,
    )
    enrich_from_database(results, settings.database_url)
    apply_deterministic_checks(results)
    if not args.skip_judge:
        judge_results(
            results,
            api_key=settings.openai_api_key,
            model=args.judge_model or settings.openai_router_model,
        )

    payload = {
        "suiteVersion": suite.get("version"),
        "executedAt": executed_at,
        "baseUrl": args.base_url.rstrip("/"),
        "judgeModel": None if args.skip_judge else (args.judge_model or settings.openai_router_model),
        "summary": aggregate(results),
        "results": results,
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"deployed-chatbot-qa-50-{stamp}.json"
    markdown_path = json_path.with_suffix(".md")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(markdown_report(payload), encoding="utf-8")
    if not args.keep_qa_data:
        cleanup = cleanup_qa_data(results, settings.database_url)
        payload["cleanup"] = cleanup
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"cleanup={json.dumps(cleanup, ensure_ascii=False)}", flush=True)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2), flush=True)
    print(f"json_report={json_path}", flush=True)
    print(f"markdown_report={markdown_path}", flush=True)


if __name__ == "__main__":
    main()
