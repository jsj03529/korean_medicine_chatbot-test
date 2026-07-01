from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


ROUTE_PRIORITY = (
    "urgent_or_red_flag",
    "personal_medical_advice",
    "hospital_program_unknown",
    "medical_evidence",
    "hospital_admin",
)


@dataclass(frozen=True)
class RouteDecision:
    route: str
    reason: str
    matched_terms: list[str]


@dataclass(frozen=True)
class QuestionRouteConfig:
    routes: dict[str, dict[str, Any]]
    search_aliases: dict[str, list[str]]


def load_question_route_config(path: Path | None = None) -> QuestionRouteConfig:
    if path is None:
        path = Path(__file__).resolve().parents[2] / "configs" / "question_routes.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    routes = payload.get("routes", {})
    aliases = payload.get("search_aliases", {})
    return QuestionRouteConfig(
        routes={str(key): dict(value or {}) for key, value in routes.items()},
        search_aliases={
            str(key): [str(item) for item in values or []]
            for key, values in aliases.items()
        },
    )


def route_question(query: str, config: QuestionRouteConfig | None = None) -> RouteDecision:
    config = config or load_question_route_config()
    normalized = normalize(query)

    for route in ROUTE_PRIORITY:
        rule = config.routes.get(route, {})
        required_any = [normalize(term) for term in rule.get("required_any", [])]
        if required_any and not any(term in normalized for term in required_any):
            continue

        keywords = [str(term) for term in rule.get("keywords", [])]
        matched = [term for term in keywords if normalize(term) in normalized]
        if matched:
            return RouteDecision(
                route=route,
                reason=str(rule.get("message") or ""),
                matched_terms=matched,
            )

    return RouteDecision(
        route="out_of_scope",
        reason="현재 KB의 병원 공개 안내 또는 의료 근거 범위로 분류되지 않은 질문입니다.",
        matched_terms=[],
    )


def extract_search_terms(query: str, config: QuestionRouteConfig | None = None) -> list[str]:
    config = config or load_question_route_config()
    terms: list[str] = []
    normalized_query = normalize(query)

    for key, aliases in config.search_aliases.items():
        candidates = [key, *aliases]
        if any(normalize(candidate) in normalized_query for candidate in candidates):
            terms.extend(candidates)

    terms.extend(tokenize(query))
    return dedupe_terms(terms)


def tokenize(text: str) -> list[str]:
    return [token for token in re.split(r"[^0-9A-Za-z가-힣]+", text) if len(token) >= 2]


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def dedupe_terms(terms: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for term in terms:
        cleaned = term.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(cleaned)
    return deduped
