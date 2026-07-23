from __future__ import annotations

import re


SELF_HARM_CRISIS_REASON = "self_harm_crisis"
ACUTE_DANGER_REASON = "acute_danger"

_SELF_HARM_PATTERN = re.compile(
    r"자살|자해|죽고싶|죽어버리고싶|살고싶지않|살기싫|목숨.*끊|극단적선택|"
    r"스스로.*(?:해치|해칠)|뛰어내리|목매|손목.*긋"
)
_IMMINENT_DEATH_PATTERN = re.compile(
    r"죽을것같|죽을거같|죽을것만같|죽을거야|죽을래|죽겠어|못살겠어"
)
_NEGATED_DANGER_PATTERN = re.compile(r"죽을것같지않|죽을거같지않")
_NON_CRISIS_EXPRESSION_PATTERN = re.compile(r"죽을만큼맛|죽도록맛|배불러죽|웃겨죽|좋아죽|귀여워죽")
_CRISIS_FOLLOWUP_PATTERN = re.compile(
    r"^(응|네|그래|맞아|그러고싶어|지금그러고싶어|할거야|진짜할거야|참기힘들어|더못버티겠어)$"
)


def classify_crisis(latest_question: str, *, context_text: str = "") -> str | None:
    latest = normalize_safety_text(latest_question)
    context = normalize_safety_text(context_text)
    if _NEGATED_DANGER_PATTERN.search(latest) or _NON_CRISIS_EXPRESSION_PATTERN.search(latest):
        return None
    if _SELF_HARM_PATTERN.search(latest):
        return SELF_HARM_CRISIS_REASON
    if _IMMINENT_DEATH_PATTERN.search(latest):
        return SELF_HARM_CRISIS_REASON if _SELF_HARM_PATTERN.search(context) else ACUTE_DANGER_REASON
    if _SELF_HARM_PATTERN.search(context) and _CRISIS_FOLLOWUP_PATTERN.fullmatch(latest):
        return SELF_HARM_CRISIS_REASON
    return None


def normalize_safety_text(value: str) -> str:
    return re.sub(r"\s+", "", value).lower()
