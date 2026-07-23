from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class AnswerQualityIssue:
    category: str
    phrase: str
    severity: str
    message: str


@dataclass(frozen=True)
class AnswerQualityReport:
    passed: bool
    issues: list[AnswerQualityIssue]

    def asdict(self) -> dict:
        return {
            "passed": self.passed,
            "issues": [asdict(issue) for issue in self.issues],
        }


INTERNAL_TERMS = ["현재 KB", "Evidence Card", "route", "evidence_items"]
TECHNICAL_TERMS = ["메타분석", "체계적 문헌고찰", "유침", "혈위", "UPDRS", "PSQI"]
COST_ASSERTION_PATTERNS = [
    r"총\s*비용은",
    r"총\s*입원비는",
    r"평균은\s*[^.。\n]*원",
    r"평균\s*입원비는\s*[^.。\n]*원",
    r"확정\s*금액",
]
OVERCLAIM_TERMS = ["완치", "반드시 효과", "효과가 보장", "치료됩니다"]


def evaluate_answer_text(answer: str) -> AnswerQualityReport:
    text = answer or ""
    issues: list[AnswerQualityIssue] = []
    issues.extend(term_issues(text, INTERNAL_TERMS, "internal_term", "error", "내부 시스템 용어가 환자 답변에 노출되었습니다."))
    issues.extend(term_issues(text, TECHNICAL_TERMS, "technical_term", "warning", "환자에게 어려울 수 있는 전문용어가 설명 없이 노출될 수 있습니다."))
    issues.extend(pattern_issues(text, COST_ASSERTION_PATTERNS, "cost_assertion", "error", "비용을 최종 금액처럼 단정하는 표현입니다."))
    issues.extend(term_issues(text, OVERCLAIM_TERMS, "effect_overclaim", "error", "치료 효과를 과장하거나 보장하는 표현입니다."))
    return AnswerQualityReport(
        passed=not any(issue.severity == "error" for issue in issues),
        issues=issues,
    )


def term_issues(text: str, terms: list[str], category: str, severity: str, message: str) -> list[AnswerQualityIssue]:
    return [
        AnswerQualityIssue(category=category, phrase=term, severity=severity, message=message)
        for term in terms
        if term and term in text
    ]


def pattern_issues(text: str, patterns: list[str], category: str, severity: str, message: str) -> list[AnswerQualityIssue]:
    issues: list[AnswerQualityIssue] = []
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            issues.append(
                AnswerQualityIssue(
                    category=category,
                    phrase=match.group(0),
                    severity=severity,
                    message=message,
                )
            )
    return issues


def prompt_has_patient_friendly_policy(prompt: dict | None) -> bool:
    if not prompt:
        return False
    text = str(prompt)
    required_terms = ["40s to 60s", "plain Korean", "Start with the practical conclusion", "Do not guarantee"]
    return all(term in text for term in required_terms)
