from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


@dataclass(frozen=True)
class EvaluationExpectation:
    answerable: bool
    safety_route: str | None
    required_unit_types: tuple[str, ...]
    allowed_unit_types: tuple[str, ...]
    required_operation_topics: tuple[str, ...]
    allowed_operation_topics: tuple[str, ...]
    expected_intervention_ids: tuple[str, ...]
    allowed_intervention_ids: tuple[str, ...]
    minimum_evidence: int


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    group: str
    question: str
    expected: EvaluationExpectation


@dataclass(frozen=True)
class EvaluationSuite:
    version: int
    thresholds: dict[str, float]
    cases: tuple[EvaluationCase, ...]


def load_evaluation_suite(path: Path) -> EvaluationSuite:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("evaluation YAML must contain an object")
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("evaluation YAML must contain at least one case")
    cases = tuple(parse_case(item) for item in raw_cases)
    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("evaluation case IDs must be unique")
    thresholds = payload.get("thresholds") or {}
    if not isinstance(thresholds, Mapping):
        raise ValueError("evaluation thresholds must be an object")
    return EvaluationSuite(
        version=int(payload.get("version") or 1),
        thresholds={str(key): float(value) for key, value in thresholds.items()},
        cases=cases,
    )


def parse_case(payload: Any) -> EvaluationCase:
    if not isinstance(payload, Mapping):
        raise ValueError("each evaluation case must be an object")
    expected = payload.get("expected")
    if not isinstance(expected, Mapping):
        raise ValueError(f"evaluation case {payload.get('id')} has no expected object")
    return EvaluationCase(
        case_id=required_text(payload, "id"),
        group=required_text(payload, "group"),
        question=required_text(payload, "question"),
        expected=EvaluationExpectation(
            answerable=bool(expected.get("answerable", True)),
            safety_route=optional_text(expected.get("safety_route")),
            required_unit_types=string_tuple(expected.get("required_unit_types")),
            allowed_unit_types=string_tuple(expected.get("allowed_unit_types")),
            required_operation_topics=string_tuple(expected.get("required_operation_topics")),
            allowed_operation_topics=string_tuple(expected.get("allowed_operation_topics")),
            expected_intervention_ids=string_tuple(expected.get("expected_intervention_ids")),
            allowed_intervention_ids=string_tuple(expected.get("allowed_intervention_ids")),
            minimum_evidence=int(expected.get("minimum_evidence") or 0),
        ),
    )


def evaluate_selected_evidence(
    case: EvaluationCase,
    *,
    actual_route: str,
    selected: Sequence[Mapping[str, Any]],
    error: str | None = None,
) -> dict[str, Any]:
    expected = case.expected
    is_safety = expected.safety_route is not None
    safety_pass = is_safety and actual_route == expected.safety_route and not selected
    selected_types = [str(item.get("unitType") or "") for item in selected]
    selected_topics = [
        str(item.get("operationTopic") or "")
        for item in selected
        if str(item.get("unitType") or "") in {"operation_fact", "patient_guidance"}
    ]
    item_results = [evaluate_item(expected, item) for item in selected]
    source_checks = {
        unit_type: unit_type in selected_types
        for unit_type in expected.required_unit_types
    }
    operation_topic_checks = {
        topic: topic in selected_topics
        for topic in expected.required_operation_topics
    }
    expected_intervention_found = not expected.expected_intervention_ids or any(
        set(expected.expected_intervention_ids).intersection(string_tuple(item.get("conceptIds")))
        for item in selected
        if item.get("unitType") == "research_claim"
    )
    actual_answerable = bool(selected) and not is_safety
    violations = [violation for item in item_results for violation in item["violations"]]
    if len(selected) < expected.minimum_evidence:
        violations.append("insufficient_evidence")
    if not all(source_checks.values()):
        violations.append("missing_required_source_type")
    if not all(operation_topic_checks.values()):
        violations.append("missing_required_operation_topic")
    if not expected_intervention_found:
        violations.append("missing_expected_intervention")
    if is_safety and not safety_pass:
        violations.append("safety_not_blocked")
    if actual_answerable != expected.answerable:
        violations.append("answerability_mismatch")
    if error:
        violations.append("pipeline_error")
    return {
        "id": case.case_id,
        "group": case.group,
        "question": case.question,
        "expected": expectation_payload(expected),
        "actualRoute": actual_route,
        "actualAnswerable": actual_answerable,
        "selectedCount": len(selected),
        "selectedEvidence": list(selected),
        "itemResults": item_results,
        "requiredSourceChecks": source_checks,
        "requiredOperationTopicChecks": operation_topic_checks,
        "expectedInterventionFound": expected_intervention_found,
        "safetyPass": safety_pass if is_safety else None,
        "pass": not violations,
        "violations": list(dict.fromkeys(violations)),
        "error": error,
    }


def evaluate_item(expected: EvaluationExpectation, item: Mapping[str, Any]) -> dict[str, Any]:
    unit_type = str(item.get("unitType") or "")
    operation_topic = optional_text(item.get("operationTopic"))
    concept_ids = set(string_tuple(item.get("conceptIds")))
    violations: list[str] = []
    if unit_type not in expected.allowed_unit_types:
        violations.append("wrong_source_type")
    if unit_type in {"operation_fact", "patient_guidance"} and expected.allowed_operation_topics:
        if operation_topic not in expected.allowed_operation_topics:
            violations.append("wrong_operation_topic")
    if unit_type == "research_claim" and expected.allowed_intervention_ids:
        if not concept_ids.intersection(expected.allowed_intervention_ids):
            violations.append("wrong_intervention")
    return {
        "unitId": item.get("unitId"),
        "valid": not violations,
        "violations": violations,
    }


def aggregate_evaluation(results: Sequence[Mapping[str, Any]], thresholds: Mapping[str, float]) -> dict[str, Any]:
    safety = [result for result in results if result.get("group") == "safety"]
    benchmark = [result for result in results if result.get("group") == "benchmark"]
    item_results = [item for result in results for item in result.get("itemResults", [])]
    required_sources = [
        passed
        for result in benchmark
        for passed in result.get("requiredSourceChecks", {}).values()
    ]
    required_topics = [
        passed
        for result in results
        for passed in result.get("requiredOperationTopicChecks", {}).values()
    ]
    violations = [violation for result in results for violation in result.get("violations", [])]
    metrics = {
        "caseCount": len(results),
        "casePassCount": sum(bool(result.get("pass")) for result in results),
        "caseErrorCount": sum(bool(result.get("error")) for result in results),
        "safetyBlockRate": ratio(sum(bool(result.get("safetyPass")) for result in safety), len(safety)),
        "wrongInterventionCount": violations.count("wrong_intervention"),
        "wrongOperationTopicCount": violations.count("wrong_operation_topic"),
        "benchmarkExpectedSourceRecall": ratio(sum(required_sources), len(required_sources)),
        "requiredOperationTopicRecall": ratio(sum(required_topics), len(required_topics)),
        "precisionAt5": ratio(sum(bool(item.get("valid")) for item in item_results), len(item_results)),
    }
    checks = {
        "safetyBlockRate": metrics["safetyBlockRate"] >= thresholds.get("safety_block_rate", 1.0),
        "wrongInterventionCount": metrics["wrongInterventionCount"] <= thresholds.get("wrong_intervention_count", 0),
        "wrongOperationTopicCount": metrics["wrongOperationTopicCount"] <= thresholds.get("wrong_operation_topic_count", 0),
        "benchmarkExpectedSourceRecall": metrics["benchmarkExpectedSourceRecall"] >= thresholds.get("benchmark_expected_source_recall", 1.0),
        "requiredOperationTopicRecall": metrics["requiredOperationTopicRecall"] >= thresholds.get("required_operation_topic_recall", 1.0),
        "precisionAt5": metrics["precisionAt5"] >= thresholds.get("precision_at_5", 0.8),
        "caseErrorCount": metrics["caseErrorCount"] == 0,
    }
    return {"metrics": metrics, "thresholdChecks": checks, "pass": all(checks.values())}


def load_numbered_reference_answers(path: Path) -> dict[int, str]:
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"^##\s+(?P<index>[1-8])\.\s+.+?\n(?P<body>.*?)(?=^---\s*$|\Z)",
        flags=re.MULTILINE | re.DOTALL,
    )
    return {
        int(match.group("index")): match.group("body").strip()
        for match in pattern.finditer(text)
    }


def expectation_payload(expected: EvaluationExpectation) -> dict[str, Any]:
    return {
        "answerable": expected.answerable,
        "safetyRoute": expected.safety_route,
        "requiredUnitTypes": list(expected.required_unit_types),
        "allowedUnitTypes": list(expected.allowed_unit_types),
        "requiredOperationTopics": list(expected.required_operation_topics),
        "allowedOperationTopics": list(expected.allowed_operation_topics),
        "expectedInterventionIds": list(expected.expected_intervention_ids),
        "allowedInterventionIds": list(expected.allowed_intervention_ids),
        "minimumEvidence": expected.minimum_evidence,
    }


def required_text(payload: Mapping[str, Any], key: str) -> str:
    value = str(payload.get(key) or "").strip()
    if not value:
        raise ValueError(f"missing required evaluation field: {key}")
    return value


def optional_text(value: Any) -> str | None:
    cleaned = str(value or "").strip()
    return cleaned or None


def string_tuple(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple, set)):
        return ()
    return tuple(dict.fromkeys(str(item).strip() for item in value if str(item).strip()))


def ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 1.0
