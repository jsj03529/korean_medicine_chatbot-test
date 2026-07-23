# 서버리스 백엔드 재설계 점검

작성일: 2026-07-22

## 목적

프론트엔드 mock service를 실제 백엔드 API로 교체하기 위해 현재 백엔드 구조를 점검하고, 서버리스 배포에 적합한 재설계 방향과 챗봇 운영 기능 추가 범위를 정리한다.

참조 문서:

- `/mnt/e/nerumi/lab/kanpo/chatbot_front/docs/frontend-api-requirements.md`

## 프론트엔드 요구사항 요약

프론트엔드가 요구하는 API는 크게 환자 채팅 API와 관리자 검토 API로 나뉜다.

환자 채팅 API:

- `POST /api/chat/sessions`
- `GET /api/chat/suggested-questions`
- `POST /api/chat/messages`

관리자 검토 API:

- `GET /api/admin/unanswered-questions`
- `PATCH /api/admin/unanswered-questions/{questionId}/expert-answer`
- `PATCH /api/admin/unanswered-questions/{questionId}/status`

프론트엔드는 환자용 채팅 세션 ID를 `kanpo_chat_session_id` cookie에 UUID 문자열로 저장한다. 백엔드는 session cookie 또는 요청 body의 `sessionId`를 사용해 대화를 식별해야 한다.

프론트엔드는 미답변 여부를 판단하지 않는다. 답변 불가, 정책상 보류, 근거 확인 필요 여부는 백엔드가 판단하고 관리자 API에 노출해야 한다.

전문가 답변 승인 후 지식 기반 반영은 백엔드 책임이다.

## 현재 백엔드 상태

현재 백엔드는 API 서버가 아니라 CLI/라이브러리 중심 구조다.

구현되어 있는 주요 기능:

- 질문 라우팅
- 병원 공개자료 검색
- 의료 근거 검색
- evidence pack 생성
- LLM 답변 생성
- 안전 route 차단
- 내부 지식 import 및 승인 조건 검증
- SQLite 기반 KB 저장
- 병원 공개자료 ingest
- PubMed/OASIS 등 배치성 수집 도구

운영 API로 부족한 기능:

- HTTP API 레이어
- 채팅 세션 저장
- 채팅 메시지 저장
- 미답변/검토 대상 질문 저장
- 관리자 검토 상태 변경
- 전문가 답변 저장
- 승인된 전문가 답변의 지식 기반 반영
- 관리자 인증/권한 검사
- 서버리스에 적합한 DB 연결 계층

## 서버리스 적합성 평가

현재 상태 그대로는 서버리스 배포에 적합하지 않다.

가장 큰 제약은 SQLite 파일 기반 DB 구조다. 현재 `DATABASE_URL`은 `sqlite:///data/db/chatbot.sqlite` 형태이고, `src/admission_chatbot/storage.py`는 SQLite만 지원한다.

서버리스 환경에서는 로컬 파일시스템을 영속 저장소로 전제하기 어렵고, 여러 인스턴스가 같은 SQLite 파일을 안정적으로 공유하기도 어렵다. 운영 환경에서는 관리형 DB로 전환하는 것이 적절하다.

또한 병원 사이트 ingest, PubMed 수집, OASIS probe, KG sync 같은 작업은 request-response API에 넣으면 안 된다. 이 작업들은 배치 작업, 관리자 작업, 또는 cron job으로 분리해야 한다.

반면 답변 런타임 자체는 서버리스 API로 전환 가능하다. `build_evidence_pack()`과 `generate_answer_from_pack()` 중심의 답변 생성 흐름은 API 서비스 계층에서 재사용할 수 있다.

## 현재 코드상 주의점

`src/admission_chatbot/answering.py`에는 과거 template 답변 흐름과 중복 함수 정의가 남아 있다. 운영 API는 이 파일보다 `src/admission_chatbot/evidence_pack.py`와 `src/admission_chatbot/llm_answer.py`를 중심으로 구성하는 것이 적절하다.

`src/admission_chatbot/storage.py`는 SQLite 전용이다. 서버리스 운영 DB를 쓰려면 DB 추상화 또는 Postgres용 저장소 계층이 필요하다.

현재 DB에는 운영에 필요한 KB 데이터가 이미 존재한다.

- `medical_papers`: 1852건
- `evidence_cards`: 2226건
- `knowledge_items`: 396건
- `hospital_admin_sections`: 229건
- `hospital_service_lines`: 87건
- `hospital_staff_profiles`: 18건
- `hospital_staff_schedules`: 30건
- `hospital_fee_items`: 15건

이 데이터는 운영 DB로 이관해야 한다.

## 권장 아키텍처

런타임 API와 배치 파이프라인을 분리한다.

런타임 API:

- 채팅 세션 생성/조회
- 사용자 메시지 저장
- 답변 생성
- assistant 메시지 저장
- 답변 불가 질문 저장
- 관리자 검토 목록 조회
- 전문가 답변 저장
- 검토 상태 변경
- 승인 답변의 지식 기반 반영

배치 파이프라인:

- 병원 공개자료 ingest
- PubMed 수집
- OASIS probe
- 내부 문서 import
- KG sync
- 품질 평가 스크립트

권장 서비스 계층:

- `ChatService`
- `AnswerGenerationService`
- `ReviewService`
- `KnowledgePromotionService`
- `SuggestedQuestionService`

권장 DB:

- 운영: Supabase/Postgres 또는 관리형 Postgres
- 로컬 개발/테스트: SQLite 유지 가능

## 권장 요청 처리 흐름

`POST /api/chat/messages` 처리 흐름:

1. `sessionId` 검증 또는 생성
2. 사용자 메시지 저장
3. `build_evidence_pack()` 실행
4. 답변 가능 여부 판단
5. 답변 가능하면 `generate_answer_from_pack()` 실행
6. assistant 메시지 저장
7. 답변 불가 또는 검토 필요이면 `unanswered_questions`에 저장
8. 프론트 요구사항에 맞춰 assistant message 1개 반환

답변 불가/검토 대상 저장 기준:

- safety route
- `answerable=false`
- `blocked_reasons` 존재
- `review_items`는 있으나 환자 답변 근거가 부족한 경우
- 개인 복약/진료 판단 질문
- 병원 내부 프로그램 정보가 승인 자료 없이 필요한 경우

## 추가 DB 테이블

최소 추가 테이블:

```sql
chat_sessions
chat_messages
unanswered_questions
review_events
```

확장 권장 테이블:

```sql
approved_answers
knowledge_promotion_jobs
api_request_logs
```

`chat_sessions`:

```text
id
started_at
last_active_at
created_at
```

`chat_messages`:

```text
id
session_id
role
content
route
answerable
created_at
metadata_json
```

`unanswered_questions`:

```text
id
session_id
question
category
status
patient_context
backend_reason
expert_answer
route
blocked_reasons_json
evidence_pack_json
created_at
updated_at
```

`review_events`:

```text
id
question_id
from_status
to_status
actor_id
note
created_at
```

## 프론트 API 매핑

`POST /api/chat/sessions`

- 세션을 생성하고 `id`, `startedAt`을 반환한다.
- 초기 v1에서는 프론트가 UUID를 만들 수 있으므로 필수는 아니지만, 운영에서는 백엔드 생성이 더 안전하다.

`GET /api/chat/suggested-questions`

- 정적 설정 또는 DB 기반 추천 질문을 반환한다.
- v1은 고정 리스트로 시작 가능하다.

`POST /api/chat/messages`

- 요청 `content`가 비어 있으면 `400 VALIDATION_ERROR`.
- 사용자 메시지와 assistant 메시지를 모두 저장한다.
- 응답은 프론트 계약대로 assistant `message` 하나를 반환한다.

`GET /api/admin/unanswered-questions`

- `category`, `status`, `q` 필터를 지원한다.
- `unanswered_questions`에서 목록을 반환한다.

`PATCH /api/admin/unanswered-questions/{questionId}/expert-answer`

- 전문가 답변을 저장한다.
- 답변이 비어 있지 않으면 상태를 `draft`로 둘 수 있다.
- 응답은 갱신된 `question` 객체를 반환한다.

`PATCH /api/admin/unanswered-questions/{questionId}/status`

- 상태를 `new`, `draft`, `approved`, `on_hold`, `rejected` 중 하나로 변경한다.
- `approved` 처리 시 지식 기반 반영 작업을 실행하거나 큐에 넣는다.

## 승인 답변의 지식 기반 반영

전문가 답변이 `approved`가 되면 백엔드는 이를 환자 답변 후보 지식으로 반영해야 한다.

권장 방식:

- `knowledge_items`에 `hospital_patient_education` 또는 `hospital_internal` source type으로 upsert
- `patient_answer_allowed=true`
- `needs_review=false`
- `approved_by`, `approved_at` metadata 기록
- 원 질문, 세션 ID, 검토 ID를 metadata에 보존

단, 개인 맞춤 상담성 답변은 그대로 지식화하면 안 된다. 승인 전에 일반화된 FAQ/교육 문장으로 정리되어야 한다.

## 관리자 인증

프론트 mock에는 인증이 없지만 운영에서는 `/api/admin/*`에 인증이 필요하다.

v1 최소 요건:

- 관리자 API 인증 필수
- 관리자 권한 없는 요청은 `401` 또는 `403`
- 상태 변경과 승인 작업은 actor 기록

가능한 방식:

- Supabase Auth
- 배포 플랫폼의 protected route
- 별도 admin token

## 구현 우선순위

1단계: 서버리스 런타임 골격

- API 프레임워크 선택
- DB 연결 계층 분리
- Postgres/Supabase 스키마 설계
- 채팅 세션/메시지 저장
- `POST /api/chat/messages` 구현

2단계: 관리자 검토 워크플로우

- `unanswered_questions` 저장
- 목록 조회/필터
- 전문가 답변 저장
- 상태 변경
- 관리자 인증

3단계: 지식 기반 반영

- 승인 답변을 KG에 반영
- 승인 답변의 일반화/검증 정책 추가
- 변경 이력 저장

4단계: 배치 분리

- 병원 ingest, PubMed 수집, KG sync를 runtime API에서 분리
- cron 또는 수동 관리자 작업으로 운영
- 운영 DB 마이그레이션 절차 정리

5단계: 관측성과 안전장치

- API request log
- LLM 호출 log
- answerable/blocked 통계
- 관리자 검토 처리 시간
- 과장 표현/비용 단정/개인 의료 조언 품질 체크

## 결론

현재 답변 생성 엔진은 재사용 가능하다. 하지만 현재 저장소는 CLI 중심의 MVP 구조이므로 서버리스 운영 백엔드로 바로 배포하기에는 부족하다.

서버리스 운영을 위해서는 HTTP API 계층, 관리형 DB, 채팅/검토 테이블, 관리자 승인 워크플로우, 승인 답변의 KG 반영 기능을 추가해야 한다.

가장 현실적인 방향은 기존 수집/평가 파이프라인은 배치 도구로 유지하고, `evidence_pack.py`와 `llm_answer.py`를 런타임 서비스 계층에서 호출하는 구조로 재설계하는 것이다.
