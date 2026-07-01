# Internal Document Import Guide

이 문서는 오프라인 미팅에서 받을 병원 내부 자료를 KG에 넣기 위한 최소 작성 기준이다.

## 목적

내부 문서는 병원 프로그램, 의료진 작성 자료, 환자 교육자료처럼 공개 홈페이지보다 우선순위가 높은 지식이다. 단, 환자-facing 답변에 쓰려면 문서 내용뿐 아니라 공개 가능 범위와 승인 메타데이터가 필요하다.

## 지원 포맷

1차 지원 포맷은 CSV와 JSONL이다.

템플릿:

```bash
data/imports/templates/hospital_internal_knowledge_template.csv
```

실제 import 대상 파일 예:

```bash
data/imports/hospital_internal_knowledge.csv
```

## 필수 필드

- `source_id`: 자료 묶음 id. 예: `neuro_parkinson_program_2026`
- `document_type`: `hospital_internal`, `hospital_program`, `hospital_doctor_material`, `hospital_patient_education` 중 하나
- `title`: 지식 항목 제목
- `body`: 답변 근거로 사용할 본문
- `patient_answer_allowed`: 환자 답변 후보로 허용 요청 여부
- `needs_review`: 추가 검토 필요 여부
- `internal_only`: 내부 전용 여부
- `source_file`: 원본 파일명
- `last_updated`: 자료 최종 갱신일

## 권장 필드

- `department`: 부서/센터명
- `doctor_name`: 의료진명
- `program_name`: 프로그램명
- `approved_by`: 승인자
- `approved_at`: 승인일
- `condition_concepts`: 질환 concept id. 예: `parkinson_disease`
- `symptom_concepts`: 증상/결과 concept id. 예: `gait_disturbance;sleep_disturbance`
- `intervention_concepts`: 중재 concept id. 예: `acupuncture;herbal_medicine`
- `source_url`: 공개 가능한 원문 URL이 있을 때만 입력
- `notes`: 운영자 메모

## 환자 답변 허용 규칙

`patient_answer_allowed=true`만으로는 환자-facing 답변 후보가 되지 않는다.

환자 답변 후보가 되려면 모두 만족해야 한다.

- `patient_answer_allowed=true`
- `needs_review=false`
- `internal_only=false`
- `approved_by`가 비어 있지 않음
- `approved_at`이 비어 있지 않음

하나라도 만족하지 않으면 KG에는 저장되지만 환자 답변 후보에서는 제외된다.

## 숫자 정보 주의

비용, 기간, 횟수, 입원일수, 검사 수치 같은 숫자 정보는 원문 문장을 그대로 `body`에 남긴다. 숫자만 따로 요약하거나 범위를 줄여 쓰지 않는다.

## Concept ID

현재 사용할 수 있는 주요 concept id:

- 질환: `parkinson_disease`
- 증상/결과: `tremor`, `gait_disturbance`, `rigidity`, `bradykinesia`, `dysphagia`, `sleep_disturbance`, `mood_depression`, `fatigue`, `motor_symptoms`
- 중재: `acupuncture`, `electroacupuncture`, `moxibustion`, `cupping`, `chuna`, `tbt`, `acupotomy`, `pharmacopuncture`, `herbal_medicine`, `thread_embedding`

알 수 없는 concept id가 있으면 해당 row는 import에서 skip되고 error에 기록된다.

## 실행

검증만 수행:

```bash
python scripts/import_internal_knowledge.py data/imports/hospital_internal_knowledge.csv --dry-run
```

DB에 적재:

```bash
python scripts/import_internal_knowledge.py data/imports/hospital_internal_knowledge.csv
```

적재 상태 확인:

```bash
python scripts/inspect_internal_knowledge.py
```
