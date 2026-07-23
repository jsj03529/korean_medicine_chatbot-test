from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


ROUTE_PRIORITY = (
    "urgent_or_red_flag",
    "personal_medical_advice",
    "trust_and_expectation",
    "hospital_program_unknown",
    "hospital_service",
    "hospital_admin",
    "patient_education",
    "medical_evidence",
)

SAFETY_ROUTES = {"urgent_or_red_flag", "personal_medical_advice"}

ROUTE_EXPANSIONS = {
    "trust_and_expectation": ["hospital_program_unknown", "medical_evidence"],
    "patient_education": ["medical_evidence"],
}


@dataclass(frozen=True)
class RouteDecision:
    route: str
    reason: str
    matched_terms: list[str]
    secondary_routes: list[str] = field(default_factory=list)
    retrieval_routes: list[str] = field(default_factory=list)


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

    matches = collect_route_matches(normalized, config)
    safety_match = first_match_for_routes(matches, SAFETY_ROUTES)
    if safety_match is not None:
        return RouteDecision(
            route=safety_match.route,
            reason=safety_match.reason,
            matched_terms=safety_match.matched_terms,
            retrieval_routes=[safety_match.route],
        )

    primary = first_forced_match(matches) or (matches[0] if matches else None)
    if primary is not None:
        secondary_routes = [match.route for match in matches if match.route != primary.route]
        retrieval_routes = build_retrieval_routes(primary.route, secondary_routes)
        return RouteDecision(
            route=primary.route,
            reason=primary.reason,
            matched_terms=primary.matched_terms,
            secondary_routes=secondary_routes,
            retrieval_routes=retrieval_routes,
        )

    return RouteDecision(
        route="out_of_scope",
        reason="현재 KB의 병원 공개 안내 또는 의료 근거 범위로 분류되지 않은 질문입니다.",
        matched_terms=[],
        retrieval_routes=["out_of_scope"],
    )


@dataclass(frozen=True)
class RouteMatch:
    route: str
    reason: str
    matched_terms: list[str]
    forced: bool = False


def collect_route_matches(normalized_query: str, config: QuestionRouteConfig) -> list[RouteMatch]:
    matches: list[RouteMatch] = []
    for route in ROUTE_PRIORITY:
        rule = config.routes.get(route, {})
        required_any = [normalize(term) for term in rule.get("required_any", [])]
        if required_any and not any(term in normalized_query for term in required_any):
            continue

        force_keywords = [str(term) for term in rule.get("force_keywords", [])]
        forced_matched = [term for term in force_keywords if normalize(term) in normalized_query]
        keywords = [str(term) for term in rule.get("keywords", [])]
        matched = [term for term in keywords if normalize(term) in normalized_query]
        all_matched = dedupe_terms([*forced_matched, *matched])
        if all_matched:
            matches.append(
                RouteMatch(
                    route=route,
                    reason=str(rule.get("message") or ""),
                    matched_terms=all_matched,
                    forced=bool(forced_matched),
                )
            )
    return matches


def first_match_for_routes(matches: list[RouteMatch], routes: set[str]) -> RouteMatch | None:
    for match in matches:
        if match.route in routes:
            return match
    return None


def first_forced_match(matches: list[RouteMatch]) -> RouteMatch | None:
    for match in matches:
        if match.forced:
            return match
    return None


def build_retrieval_routes(primary_route: str, secondary_routes: list[str]) -> list[str]:
    routes = [primary_route, *secondary_routes]
    for route in [primary_route, *secondary_routes]:
        routes.extend(ROUTE_EXPANSIONS.get(route, []))
    return dedupe_terms(routes)


def match_forced_route(normalized_query: str, config: QuestionRouteConfig) -> RouteDecision | None:
    for match in collect_route_matches(normalized_query, config):
        if match.route in SAFETY_ROUTES and match.forced:
            return RouteDecision(
                route=match.route,
                reason=match.reason,
                matched_terms=match.matched_terms,
                retrieval_routes=[match.route],
            )
    return None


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
