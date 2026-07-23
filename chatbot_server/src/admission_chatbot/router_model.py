from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from admission_chatbot.question_router import RouteDecision, build_retrieval_routes, route_question


ALLOWED_ROUTES = {
    "hospital_admin",
    "hospital_program_unknown",
    "hospital_service",
    "medical_evidence",
    "patient_education",
    "personal_medical_advice",
    "urgent_or_red_flag",
    "trust_and_expectation",
    "out_of_scope",
}

SAFETY_RULE_ROUTES = {"urgent_or_red_flag", "personal_medical_advice"}
ROUTER_MODES = {"rule_only", "model_shadow", "model_fallback", "model_primary"}


@dataclass(frozen=True)
class ModelRouteDecision:
    route: str
    confidence: float
    reason: str
    detected_intents: list[str] = field(default_factory=list)
    safety_flags: list[str] = field(default_factory=list)
    needs_clarification: bool = False
    raw_output: str | None = None


@dataclass(frozen=True)
class HybridRouteDecision:
    final: RouteDecision
    rule: RouteDecision
    model: ModelRouteDecision | None
    mode: str
    used_model: bool
    model_error: str | None = None


class RouterLlmClient(Protocol):
    def create_response(self, *, model: str, input_messages: list[dict[str, str]], max_output_tokens: int) -> str:
        ...


@dataclass(frozen=True)
class OpenAIRouterClient:
    api_key: str

    def create_response(self, *, model: str, input_messages: list[dict[str, str]], max_output_tokens: int) -> str:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for live model routing.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("The openai package is required for model routing. Install requirements.txt.") from exc

        client = OpenAI(api_key=self.api_key)
        response = client.responses.create(
            model=model,
            input=input_messages,
            max_output_tokens=max_output_tokens,
            temperature=0,
        )
        output_text = getattr(response, "output_text", None)
        if output_text:
            return str(output_text)
        return str(response)


def route_question_hybrid(
    query: str,
    settings,
    *,
    mode: str | None = None,
    client: RouterLlmClient | None = None,
    confidence_threshold: float | None = None,
) -> HybridRouteDecision:
    selected_mode = mode or getattr(settings, "router_mode", "rule_only")
    if selected_mode not in ROUTER_MODES:
        raise ValueError(f"Unsupported router mode: {selected_mode}")

    rule_decision = route_question(query)
    threshold = confidence_threshold
    if threshold is None:
        threshold = float(getattr(settings, "router_confidence_threshold", 0.65))

    if selected_mode == "rule_only":
        return HybridRouteDecision(
            final=rule_decision,
            rule=rule_decision,
            model=None,
            mode=selected_mode,
            used_model=False,
        )

    model_decision: ModelRouteDecision | None = None
    model_error: str | None = None
    try:
        model_decision = route_question_with_model(query, settings, client=client)
    except Exception as exc:  # pragma: no cover - exercised through integration behavior.
        model_error = str(exc)

    final_decision = select_final_route(
        rule=rule_decision,
        model=model_decision,
        mode=selected_mode,
        confidence_threshold=threshold,
    )
    return HybridRouteDecision(
        final=final_decision,
        rule=rule_decision,
        model=model_decision,
        mode=selected_mode,
        used_model=model_decision is not None,
        model_error=model_error,
    )


def route_question_with_model(
    query: str,
    settings,
    *,
    client: RouterLlmClient | None = None,
) -> ModelRouteDecision:
    router_client = client or OpenAIRouterClient(api_key=getattr(settings, "openai_api_key", ""))
    raw_output = router_client.create_response(
        model=getattr(settings, "openai_router_model", getattr(settings, "openai_model", "gpt-5.4-mini")),
        input_messages=build_router_prompt(query),
        max_output_tokens=250,
    )
    return parse_model_route(raw_output)


def select_final_route(
    *,
    rule: RouteDecision,
    model: ModelRouteDecision | None,
    mode: str,
    confidence_threshold: float,
) -> RouteDecision:
    if mode == "model_shadow" or model is None:
        return rule
    if rule.route in SAFETY_RULE_ROUTES:
        return rule
    if model.route not in ALLOWED_ROUTES or model.confidence < confidence_threshold:
        return rule
    if mode == "model_primary":
        return model_route_decision(model, rule)
    if mode == "model_fallback" and rule.route == "out_of_scope":
        return model_route_decision(model, rule)
    return rule


def model_route_decision(model: ModelRouteDecision, rule: RouteDecision) -> RouteDecision:
    return RouteDecision(
        route=model.route,
        reason=model.reason,
        matched_terms=rule.matched_terms,
        retrieval_routes=build_retrieval_routes(model.route, []),
    )


def build_router_prompt(query: str) -> list[dict[str, str]]:
    routes = sorted(ALLOWED_ROUTES)
    system_prompt = (
        "You classify Korean patient or caregiver questions for a hospital chatbot. "
        "Return JSON only. Do not answer the question. "
        "Allowed route values are: " + ", ".join(routes) + ". "
        "Use urgent_or_red_flag for emergency or sudden severe symptoms. "
        "Use personal_medical_advice for individual diagnosis, medication changes, prescription decisions, "
        "or whether a treatment/admission is personally needed. "
        "Use hospital_admin for admission logistics, rooms, meals, caregiver stay, documents, billing, insurance, or schedules. "
        "Use hospital_service for public center, clinic, or doctor specialty questions. "
        "Use hospital_program_unknown for hospital Parkinson program details, treatment components, frequency, price, or follow-up. "
        "Use patient_education for general exercise, diet, medication education, or lifestyle principles. "
        "Use medical_evidence for literature evidence or treatment-effect questions. "
        "Use trust_and_expectation for whether treatment is meaningful, trustworthy, or not profit-driven. "
        "Return keys: route, confidence, reason, detected_intents, safety_flags, needs_clarification."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]


def parse_model_route(raw_output: str) -> ModelRouteDecision:
    payload = parse_json_object(raw_output)
    route = str(payload.get("route") or "out_of_scope")
    if route not in ALLOWED_ROUTES:
        route = "out_of_scope"
    return ModelRouteDecision(
        route=route,
        confidence=clamp_float(payload.get("confidence"), default=0.0),
        reason=str(payload.get("reason") or ""),
        detected_intents=normalize_string_list(payload.get("detected_intents")),
        safety_flags=normalize_string_list(payload.get("safety_flags")),
        needs_clarification=bool(payload.get("needs_clarification", False)),
        raw_output=raw_output,
    )


def parse_json_object(raw_output: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError:
        start = raw_output.find("{")
        end = raw_output.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return {}
        try:
            parsed = json.loads(raw_output[start : end + 1])
        except json.JSONDecodeError:
            return {}
    return parsed if isinstance(parsed, dict) else {}


def clamp_float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return min(max(parsed, 0.0), 1.0)


def normalize_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]
