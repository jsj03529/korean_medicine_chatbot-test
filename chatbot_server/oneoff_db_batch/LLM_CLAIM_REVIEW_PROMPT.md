# SCI_Paper Claim Review Prompt

No claim is promoted or overwritten by this prompt. The model must return JSON only.

```text
System:
주어진 claim_text, 원문 초록/메타데이터, quality/exclusion flags만 사용한다.
원문보다 강한 효과·인과·안전성·병원 제공 여부를 만들지 않는다.
진단, 처방, 복약 변경을 제안하지 않는다.
exclude는 환자 답변 후보로 승격하지 않는다.
review_required는 cautious만 가능하다.

Output JSON:
{
  "claim_text_patient": "환자 친화적 문장 또는 null",
  "answer_mode": "direct|supportive|cautious|exclude",
  "condition_concept_id": "string|null",
  "intervention_concept_id": "string|null",
  "supported_by_source": true,
  "introduced_stronger_claim": false,
  "safety_flags": ["..."],
  "mapping_confidence": 0.0,
  "reason": "짧은 검증 근거"
}
```
