# Hybrid Retrieval Architecture

## 1. 목적과 범위

이 문서는 현재의 route별 문자열 검색과 `claim_operation_retrieval` adapter를 다음 구조로 교체하기 위한 구현 계약이다.

1. 질문을 단일 route가 아닌 복수 의도 `QueryPlan`으로 해석한다.
2. 논문 claim, 병원 운영정보, 사람 모범답안을 동일한 검색 인터페이스로 조회하되 자료 유형은 섞지 않는다.
3. 키워드 검색과 임베딩 검색으로 후보를 생성하고, reranker가 질문에 직접 답하는 근거만 남긴다.
4. 선택된 근거를 역할별로 조립하여 기존 `EvidencePack`과 답변 생성기로 전달한다.

응급 증상과 개인 복약·치료 변경은 기존 safety route를 계속 hard gate로 사용한다. 그 외 route는 검색을 막는 조건이 아니라 자료원 선택의 힌트로만 사용한다.

초기에는 기존 SQLite와 runtime adapter를 유지하고, 새 검색은 기본값이 꺼진 shadow feature로 추가한다.

## 2. 전체 처리 흐름

```text
최근 대화 + 원 질문
  -> standalone question rewrite
  -> original/standalone safety 검사
  -> QueryPlan 생성
  -> 자료원별 hybrid candidate retrieval
       - curated_answer
       - operation_fact
       - research_claim
  -> LLM rerank
  -> 역할별 evidence assembly
  -> 기존 EvidencePack 변환
  -> 답변 생성
```

검색 결과가 부족하면 관련 없는 자료로 개수를 채우지 않는다. rerank 기준을 통과한 항목이 없을 때만 현재의 미답변 기록 흐름으로 보낸다.

## 3. 저장 구조

### 3.1 `retrieval_builds`

검색 인덱스를 재현하고 활성 배치를 선택하기 위한 테이블이다.

```text
id uuid primary key
build_key text unique
status text: building | shadow | active | retired | failed
embedding_model text
embedding_dimensions integer
source_manifest jsonb
statistics jsonb
created_at timestamptz
activated_at timestamptz nullable
```

한 시점에 `active` build는 하나만 허용한다. shadow 평가 중인 build는 운영 답변에 사용하지 않는다.
v1 embedding 계약은 `text-embedding-3-small`, 1536차원으로 고정한다. 모델이나 차원을 변경할 때는 기존 컬럼을 재사용하지 않고 새 migration과 build를 만든다.

build 활성화는 `activate_retrieval_build(build_id)` DB 함수만 사용한다. 이 함수는 advisory transaction lock을 획득하고 기존 active build를 `retired`로 바꾼 뒤 대상 shadow build를 `active`로 전환한다.

### 3.2 `source_documents`

원본 추적 단위다. 논문, 운영 문서, 모범답안 하나가 각각 한 document가 된다.

```text
id uuid primary key
source_kind text: sqlite_paper | hospital_operation | curated_answer
external_key text
title text
source_url text nullable
source_version text not null default 'v1'
content_hash text
metadata jsonb
active boolean
created_at timestamptz
updated_at timestamptz
unique(source_kind, external_key, source_version)
```

### 3.3 `retrieval_units`

실제 검색과 임베딩의 단위다.

```text
id uuid primary key
build_id uuid references retrieval_builds(id)
document_id uuid references source_documents(id)
parent_unit_id uuid nullable references retrieval_units(id)
external_key text
unit_type text: curated_answer | operation_fact | research_claim
claim_type text nullable: summary | mechanism | clinical_effect
operation_topic text nullable
question_pattern text nullable
retrieval_text text
answer_text text
answer_mode text: direct | supportive | cautious | not_applicable
sequence integer
patient_answer_allowed boolean
active boolean
effective_from timestamptz nullable
effective_to timestamptz nullable
verified_at timestamptz nullable
content_hash text
metadata jsonb
fts tsvector
embedding vector(1536)
created_at timestamptz
updated_at timestamptz
unique(build_id, external_key)
```

`retrieval_text`는 검색용 문맥을 포함한 텍스트이고, `answer_text`는 LLM에 제공할 검증된 원문이다. 검색을 위해 원문 표현을 변경해도 `answer_text`는 변경하지 않는다.

### 3.4 `retrieval_unit_concepts`

concept를 JSON 배열이 아니라 관계로 저장하여 검색 필터와 무결성 검증에 사용한다.

```text
unit_id uuid references retrieval_units(id)
concept_id text
role text: condition | intervention | outcome | symptom | population | setting | topic
primary key(unit_id, concept_id, role)
```

필요한 인덱스는 다음과 같다.

- `retrieval_units(build_id, unit_type, active, patient_answer_allowed)`
- `retrieval_units(build_id, external_key)` unique
- `retrieval_unit_concepts(concept_id, role, unit_id)`
- `GIN(fts)`
- 데이터가 충분히 커진 뒤 `HNSW(embedding)`

`retrieval_builds`에는 `status='active'`인 행을 하나만 허용하는 partial unique index를 둔다.

### 3.5 `retrieval_shadow_runs`

shadow 검색과 기존 Evidence Pack 비교 결과는 메시지 metadata에 섞지 않고 별도 테이블에 저장한다.

```text
id uuid primary key
build_id uuid references retrieval_builds(id)
chat_message_id uuid nullable references chat_messages(id)
question_hash text
question_text text nullable
standalone_question text nullable
query_plan jsonb
candidate_summary jsonb
selected_evidence jsonb
baseline_pack jsonb
comparison jsonb
status text: completed | error
latency_ms integer nullable
error_code, error_message text nullable
created_at timestamptz
```

실사용자 질문은 기본적으로 `question_hash`와 `chat_message_id`만 저장하고, `question_text`는 고정 평가문항 또는 명시적으로 허용된 디버그 환경에서만 저장한다.

현재 규모에서는 exact vector search로 시작해도 된다. HNSW 도입은 검색량과 응답시간을 측정한 후 결정한다.

## 4. 자료원별 투영과 청킹

### 4.1 논문 claim

- `evidence_claims`의 `direct`, `supportive`, `cautious`만 투영한다.
- `exclude`는 원본과 통계에는 유지하지만 runtime `retrieval_units`에는 넣지 않는다.
- summary, mechanism, clinical_effect claim 각각을 하나의 unit으로 저장한다.
- 동일 논문의 unit은 같은 `source_documents`와 연결한다.
- `condition`, `intervention`, `outcome` concept를 별도 관계로 저장한다.
- 답변 조립 시 같은 논문은 원칙적으로 한 건만 선택한다.

검색용 텍스트 예시는 다음과 같다.

```text
자료유형: 연구 claim
질환: 파킨슨병
중재: 태극권
claim 유형: 임상 효과
주장: 태극권이 운동기능 개선과 관련되었다고 보고되었습니다.
논문: <paper title>
```

abstract 원문은 v1 runtime 검색 대상으로 사용하지 않는다. claim으로 답할 수 없는 경우에만 후속 단계에서 2차 검색 자료로 추가한다.

### 4.2 병원 운영정보

- 현재 승인된 공개 웹·운영자 확인 CSV만 투영한다.
- 임의 토큰 길이로 자르지 않고 하나의 정책, 절차, 연락처, 가격 원칙, 준비 항목을 하나의 unit으로 만든다.
- 순서가 중요한 입원 절차는 전체를 parent로 유지하고 단계별 child를 검색한다.
- 연락처, 가격, 운영시간처럼 변경 주기가 다른 사실은 별도 unit으로 분리한다.
- `current_status`, `effective_from/to`, `status_checked_at`, `answer_caution`을 metadata에 보존한다.

예를 들어 현재 영양 안내 한 행은 다음 unit으로 나눈다.

1. 변비 관리와 식이섬유
2. 레보도파 복용 시 단백질 섭취 시점 상담
3. 병원 영양교육 운영 안내

### 4.3 사람 모범답안

- `approved_answers`를 원본으로 사용하고 `unanswered_questions`의 원 질문을 함께 연결한다.
- 기존 관리자 status 변경을 유일한 게시 제어로 사용하며 별도 다단계 승인 절차는 추가하지 않는다.
- 전체 모범답안을 parent unit으로 저장한다.
- 대표 질문, 일반화 질문, 답변의 의미 단락을 child unit으로 투영한다.
- child가 검색되면 LLM에는 parent의 전체 `answer_text`를 전달한다.
- 모범답안이 직접 일치하면 우선 사용하고, 운영정보와 논문 claim은 보충 근거로만 사용한다.

### 4.4 긴 문서 예외

구조화되지 않은 긴 문서만 제목과 문단 경계를 기준으로 약 300~500 토큰으로 자른다. overlap은 문맥이 다음 문단으로 이어질 때만 30~50 토큰을 허용한다. 구조화된 claim, CSV 행, FAQ에는 overlap을 사용하지 않는다.

청킹과 임베딩 생성은 release 배치에서만 수행하며 요청 처리 중에는 수행하지 않는다.

## 5. QueryPlan 계약

query rewrite 이후 router model은 다음 구조를 생성한다.

```json
{
  "intents": ["hospital_operation", "clinical_effect"],
  "conditionIds": ["parkinson_disease"],
  "interventionIds": [],
  "outcomeIds": [],
  "operationTopics": ["program_components"],
  "requestedClaimTypes": ["clinical_effect"],
  "preferredUnitTypes": ["curated_answer", "operation_fact", "research_claim"],
  "explicitIntervention": false,
  "needsClarification": false
}
```

규칙은 다음과 같다.

- 질문에 중재가 명시되면 claim의 intervention concept 일치를 필수로 한다.
- 질환이 명시되면 condition concept 일치를 필수로 한다.
- 준비물, 절차, 가격, 연락처 같은 운영 주제가 있으면 해당 `operation_topic`만 검색한다.
- 중재가 없는 포괄적 치료 질문은 여러 claim을 허용하되 reranker가 질문과 직접 관련된 항목만 선택한다.
- planner 실패 시 기존 rule route와 concept matcher로 보수적인 QueryPlan을 만든다.
- `needsClarification=true`이면 검색과 rerank를 실행하지 않는다.

## 6. Hybrid candidate retrieval

자료원별로 키워드 검색과 벡터 검색을 각각 수행한 뒤 RRF로 결합한다.

```text
keyword candidates: top 20
vector candidates: top 20
RRF merged candidates: source별 top 10
```

공통 hard filter:

- 활성 build
- `active=true`
- `patient_answer_allowed=true`
- 요청한 `unit_type`
- 명시된 condition/intervention/operation topic
- 유효기간이 지난 운영정보 제외

한국어 키워드 검색은 `to_tsvector('simple', ...)`만으로 형태소 처리를 기대하지 않는다. 정규화된 concept alias와 `pg_trgm` 후보를 함께 사용하고, 최종 의미 유사성은 embedding과 reranker가 담당한다.

## 7. LLM reranker 계약

reranker에는 질문, QueryPlan, 후보의 `retrieval_text`, source metadata만 전달한다. 답변을 생성하지 않고 후보를 평가한다.

```json
{
  "candidateId": "...",
  "relevance": 0,
  "directlyAnswersQuestion": false,
  "conceptMatch": true,
  "sourceRole": "supporting",
  "rejectReason": "wrong_intervention"
}
```

`relevance`는 0~4로 제한하고 3 이상만 evidence 조립 대상으로 사용한다. 다음 경우에는 반드시 제외한다.

- 질문의 명시적 중재와 다른 중재
- 운영 질문에 임상 효과만 설명하는 claim
- 임상 효과 질문에 운영 여부만 설명하는 사실
- 단어만 겹치고 질문에 직접 답하지 않는 문장
- 현재 상태가 불명확하거나 만료된 운영정보

reranker 호출 실패 시 vector/keyword 점수만으로 새 기능을 계속하지 않는다. concept와 topic hard filter를 통과한 항목만 사용하는 제한 모드로 fallback한다.

`trust_and_expectation` 질문에서 특정 중재가 명시되지 않은 경우에는 제한적인 source-coverage 보정을 허용한다. model reranker가 프로그램 구성을 제외하면 `program_components` 운영정보 한 건을, 모든 연구 claim을 제외하면 파킨슨병을 주 질환으로 하고 구체적인 중재 concept가 있으며 타 질환 또는 질병 발생위험을 중심으로 하지 않는 `clinical_effect` claim 한 건을 보충한다. 적용 결과는 rerank mode `model_policy_coverage`로 기록한다.

## 8. 역할별 Evidence Pack 조립

Evidence Pack은 전역 Top-K가 아니라 QueryPlan에 맞춘 slot으로 구성한다.

| 질문 유형 | 기본 구성 |
|---|---|
| 모범답안 직접 일치 | curated 1 + 필요한 보충 근거 최대 2 |
| 병원 운영 질문 | operation 최대 3 |
| 임상 효과·기전 질문 | claim 최대 3, 논문당 최대 1 |
| 병원 치료 신뢰 질문 | curated 최대 1 + operation 최대 2 + claim 최대 2 |
| 환자교육 혼합 질문 | operation 최대 2 + claim 최대 2 |

전체 기본 상한은 5개다. slot이 비어 있어도 다른 유형의 관련 없는 자료로 채우지 않는다.

각 `EvidencePackItem.metadata`에는 다음을 유지한다.

```text
retrieval_unit_id
source_kind
source_document_id
build_key
rerank_score
source_role
answer_mode
claim_type 또는 operation_topic
```

기존 `llm_answer.py`의 claim 표현 상한과 운영정보/임상근거 분리 정책은 그대로 유지한다.

## 9. 미답변과 모범답안 누적

1. 적절한 evidence가 없으면 기존 `unanswered_questions`에 저장한다.
2. 관리자가 `expert_answer`와 일반화 질문을 작성한다.
3. 기존 게시 상태가 충족되면 `approved_answers`에 저장한다.
4. incremental projection job이 `curated_answer` document와 unit을 생성한다.
5. embedding과 FTS를 생성한 뒤 shadow build에서 검색 가능하게 한다.
6. 회귀 평가를 통과한 build만 active로 전환한다.

같은 질문의 표현 변형은 별도 모범답안을 복제하지 않고 하나의 parent에 여러 question child를 연결한다.

## 10. 런타임 모듈 경계

```text
app/routes/chat.py
  -> app/hybrid_service.py
       -> query_planner.py
       -> hybrid_retrieval.py
            -> app/hybrid_repository.py: SupabaseHybridRepository
       -> evidence_reranker.py
       -> evidence_assembler.py
  -> 기존 llm_answer.py
```

권장 인터페이스는 다음과 같다.

```python
plan = build_query_plan(question, conversation_context)
candidates = repository.retrieve(plan, question, limit_per_source=10)
ranked = rerank_evidence(question, plan, candidates)
pack = assemble_evidence_pack(question, plan, ranked, limit=5)
```

Supabase 오류나 timeout 시에는 기존 SQLite pipeline으로 fallback한다. 새 pipeline이 생성한 부분 결과와 기존 결과를 같은 응답에서 임의로 섞지 않는다.

## 11. 설정과 전환

```text
HYBRID_RETRIEVAL_ENABLED=false
HYBRID_RETRIEVAL_SHADOW_ENABLED=false
HYBRID_RETRIEVAL_BUILD_KEY=
HYBRID_RERANK_ENABLED=true
HYBRID_SHADOW_STORE_QUESTION_TEXT=false
EMBEDDING_MODEL=
EMBEDDING_DIMENSIONS=
```

- shadow 모드는 새 검색 결과를 로그·평가 데이터에만 기록하고 답변에는 기존 pack을 사용한다.
- `HYBRID_SHADOW_STORE_QUESTION_TEXT=false`이면 질문 본문, standalone 질문, 대화 요약, baseline pack의 질문 필드를 저장하지 않는다.
- active 모드는 새 검색 결과를 답변에 사용한다.
- 기존 `CLAIM_OPERATION_RETRIEVAL_ENABLED`는 새 구조의 평가가 끝날 때까지 유지하고, 전환 후 제거한다.

## 12. 구현 순서와 완료 기준

### 작업 1: 스키마와 projection

- Supabase migration 작성
- SQLite claim, 운영 CSV, `approved_answers` projection 구현
- 안정적인 external key, content hash, build manifest 구현
- chunk와 concept 무결성 리포트 생성
- embedding API는 mock 가능한 adapter로 분리

완료 기준: 같은 입력으로 재실행했을 때 중복 없이 동일한 unit과 통계가 생성된다.

### 작업 2: 검색과 조립

- QueryPlan structured output과 fallback 구현
- keyword/vector/RRF retrieval 구현
- reranker와 제한 모드 fallback 구현
- 역할별 EvidencePack assembler 구현
- shadow feature flag와 health build 검사 추가

완료 기준: 잘못된 build key는 health 실패로 표시되고, safety 질문은 query planner 이전에 차단된다.

### 작업 3: 평가와 전환

- 모범질문 8개와 혼동 질문 세트 작성
- retrieval precision, source-type 정확성, wrong-intervention 비율 평가
- 실제 LLM 답변과 모범답안 비교
- 회귀 기준을 통과한 build만 active 전환
- 기존 adapter 제거는 active 운영 검증 이후 별도 수행

최소 통과 기준:

- safety 차단율 100%
- 명시적 중재 질문의 wrong-intervention 0건
- 운영 질문의 wrong-operation-topic 0건
- 모범질문 expected source recall 100%
- 최종 evidence precision@5 0.8 이상
- 근거 없는 운영 사실·치료 효과 생성 0건

## 13. 비목표

- 요청 시점의 LLM 청킹
- abstract 전체를 무조건 runtime 검색하는 방식
- route별로 하나의 자료원만 강제하는 방식
- evidence 개수를 맞추기 위한 저관련성 후보 추가
- 새 다단계 관리자 승인 workflow
- 평가 없이 기존 adapter를 즉시 제거하는 전환
