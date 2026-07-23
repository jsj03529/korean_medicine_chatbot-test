# 병원 운영 데이터 최소 스키마 및 입력 규칙

이 문서는 논문 `evidence_claims`와 분리된 병원 운영 사실을 준비하기 위한 초안이다. 이 단계에서는 SQLite 테이블을 만들거나 운영 검색에 연결하지 않는다.

## 최소 논리 스키마

```text
patient_guidance_items
- id
- guidance_type: admission_preparation | admission_process | facility_policy | nutrition_education | discharge_follow_up
- title, body
- condition_concept_id nullable
- source_id, source_file, source_section, source_url nullable
- current_status: active | inactive | conditional | unknown
- effective_from, effective_to nullable
- answer_caution, needs_source, metadata_json
- verified_by, verified_at, created_at, updated_at

hospital_contact_points
- id
- contact_type: admission | billing | clinic | ward | program
- display_name, contact_value, operating_hours
- source_id, source_file, source_url nullable
- current_status, effective_from, effective_to
- needs_source, verified_by, verified_at, metadata_json

program_components
- id
- program_name, component_name, component_type
- condition_concept_id nullable, intervention_concept_id nullable
- availability_status: active | inactive | conditional | unknown
- delivery_notes, price_policy: published | inquire | not_provided
- source_id, source_file, source_url nullable
- effective_from, effective_to, needs_source, verified_by, verified_at, metadata_json
```

`needs_source=true` 또는 `current_status=unknown`인 행은 환자 답변에 사용하지 않는다. 가격은 `published`인 확인된 공개 항목만 설명하고, 총액·보험 적용·개인 비용은 추정하지 않는다.

## 입력 템플릿

기존 `src/admission_chatbot/internal_import.py`의 CSV 형식을 그대로 사용한다.

- [patient_operation_public_web_seed.csv](../data/imports/templates/patient_operation_public_web_seed.csv): 공식 공개 페이지에서 확인한 입·퇴원 절차, 수속 서류, 문의처, 퇴원 절차, 파킨슨 관련 진료 안내 후보다. 각 행에 원문 URL과 확인일이 있다.
- [patient_operation_operator_seed.csv](../data/imports/templates/patient_operation_operator_seed.csv): 운영자가 확정한 모범답안을 옮긴 파일이다. 각 행은 `operator_confirmed`, `active` 상태로 환자 답변 후보가 될 수 있다.
- [patient_operation_knowledge_template.csv](../data/imports/templates/patient_operation_knowledge_template.csv): 새 항목을 추가할 때 쓰는 빈 예시다.

- `public_web_seed`는 공개 사실용 후보이며, URL·확인일과 함께 저장했다. 변경 가능 정보는 답변 시 재확인을 안내한다.
- 운영자 확정 답변은 `evidence_source_type=operator_confirmed`로 출처를 명시한다. 이는 논문 근거나 공개 웹 사실과 다른 운영 안내 출처이며, 실제 정책 변경 시 운영자가 직접 갱신한다.
- 논문 효과 문장이나 `evidence_claims` 내용을 이 CSV에 복사하지 않는다.
- `intervention_concepts`에는 세미콜론(`;`)으로 구분한 concept ID만 넣고, `source_url`에는 비어 있거나 `http(s)` 원문 URL만 넣는다. import 검증은 concept ID 목록이나 일반 문자열이 `source_url`에 들어오면 실패한다.

## 의료진 공개 진료질환 용어

[hospital_service_term_mappings.yaml](../configs/hospital_service_term_mappings.yaml)은 공개 의료진 페이지의 용어를 현재 concept에 **정확 일치**로만 연결하는 후보 목록이다. 예를 들어 `파킨슨/파킨슨병`, `떨림`, `보행 장애`는 기존 concept으로 연결하지만, `기억력 저하`, `치매`, `어지럼증` 등은 가까운 concept으로 억지 매핑하지 않고 `needs_concept_or_policy`로 남긴다.

## 모범질문 readiness 기준

| 질문 | 필요한 운영 데이터 | 현재 상태 |
|---|---|---|
| 입원 준비물 | 공개 수속 서류는 준비됨; 생활 준비물은 운영자 확인 | partial |
| 입원 절차 | 공개 절차·당일 입원 조건 준비됨 | public-web-ready |
| 프로그램·가격 | 운영자 확정 프로그램 구성·가격 안내, 문의처 | operator-confirmed-ready |
| 효과적인 운동 | 병원 운영 데이터 불필요; generic exercise concept와 논문 claim 사용 가능 | claim-ready, 병원 프로그램 언급은 needs_source |
| 맨발걷기·시설 | 운영자 확정 시설 안전 정책; 시설 시간은 별도 확인 필요 | partial |
| 음식·영양 | 운영자 확정 영양교육 안내; 개별 식이·복약 조정은 안전 라우트 | operator-confirmed-ready |
| 치료가 도움이 되는지 | 논문 claim + 운영자 확정 프로그램 구성 | claim-ready |
| 사후관리 | 공개 퇴원 절차와 운영자 확정 사후관리 안내 | operator-confirmed-ready |

## 검증 계획

1. CSV dry-run에서 필수 필드, concept ID, 상태값을 검증한다.
2. 공개 웹 행은 `source_url`, `last_updated`, `status_checked_by`, `status_checked_at`을 가진다. 운영자 확정 행은 `evidence_source_type=operator_confirmed`와 확정일을 가지며, 정책이 바뀌면 운영자가 갱신한다.
3. 모범질문 8개마다 필요한 `guidance_type` 또는 `program_components`가 `active/conditional`인지 확인한다.
4. `needs_source=true`, `unknown`, `internal_only=true` 행이 환자 답변 후보가 아닌지 확인한다.
5. 시설·가격·연락처는 원문과 대조하고, 환자별 입원·치료·복약 결정 문구가 없는지 검토한다.
