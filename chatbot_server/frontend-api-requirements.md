# Frontend API Requirements

작성일: 2026-07-22

이 문서는 현재 프론트엔드 mock service를 실제 백엔드 API로 교체할 때 필요한 API 계약을 정리한다. 현재 구현은 `src/services/chat-service.ts`, `src/services/admin-service.ts`, `src/types/chat.ts`의 mock 함수와 타입을 기준으로 한다.

## 공통 규칙

- 모든 시간 값은 ISO 8601 문자열을 사용한다.
- 환자용 채팅 세션 ID는 프론트엔드가 `kanpo_chat_session_id` cookie에 UUID 문자열로 저장한다.
- 백엔드는 session cookie 또는 요청 body의 `sessionId`를 사용해 대화를 식별한다.
- 프론트엔드는 미답변 여부를 판단하지 않는다. 백엔드가 검토 대상 질문을 분류해서 관리자 API에 노출한다.
- 전문가 답변 승인 후 지식 기반 반영은 백엔드가 처리한다.

## Types

```ts
type ChatRole = "assistant" | "user";

type ChatContact = {
  department: string;
  purpose: string;
  phone?: string | null;
  availableHours?: string | null;
  contactType?: string | null;
  validFrom?: string | null;
  validUntil?: string | null;
  sourceUrl?: string | null;
  topicCode?: string | null;
};

type ChatStructuredContent = {
  contacts: ChatContact[];
};

type ChatMessage = {
  id: string;
  sessionId: string;
  role: ChatRole;
  content: string;
  createdAt: string;
  structuredContent?: ChatStructuredContent | null;
};

type ChatSession = {
  id: string;
  startedAt: string;
};

type QuestionCategory = "hospital" | "kanpo" | "parkinson" | "other";

type ReviewStatus = "new" | "draft" | "approved" | "on_hold" | "rejected";

type UnansweredQuestion = {
  id: string;
  sessionId: string;
  question: string;
  category: QuestionCategory;
  status: ReviewStatus;
  createdAt: string;
  patientContext: string;
  backendReason: string;
  expertAnswer?: string;
  updatedAt?: string;
};
```

## Patient Chat APIs

### Start or Resolve Session

초기 버전에서는 프론트엔드가 UUID를 생성하고 cookie에 저장하므로 필수 API는 아니다. 백엔드에서 세션 생성을 관리하려면 아래 API를 제공한다.

`POST /api/chat/sessions`

Request:

```json
{}
```

Response:

```json
{
  "id": "7c1a4d3e-2c5f-4db6-9de2-34dd6c8b10ea",
  "startedAt": "2026-07-22T10:00:00+09:00"
}
```

### Get Suggested Questions

`GET /api/chat/suggested-questions`

Response:

```json
{
  "questions": [
    "입원 준비물은 무엇인가요?",
    "파킨슨병 한의학 안내를 받고 싶어요",
    "보호자가 확인할 행정 절차가 있나요?",
    "내원 상담은 어떻게 예약하나요?"
  ]
}
```

### Send Message

`POST /api/chat/messages`

Request:

```json
{
  "sessionId": "7c1a4d3e-2c5f-4db6-9de2-34dd6c8b10ea",
  "content": "입원 준비물은 무엇인가요?"
}
```

Response:

```json
{
  "message": {
    "id": "msg-2001",
    "sessionId": "7c1a4d3e-2c5f-4db6-9de2-34dd6c8b10ea",
    "role": "assistant",
    "content": "입원 준비물 안내 예시 응답입니다.",
    "structuredContent": {
      "contacts": [
        {
          "department": "원무팀 입·퇴원 창구",
          "purpose": "입원 문의",
          "phone": "042-470-9102",
          "contactType": "phone",
          "validFrom": "2026-07-23"
        }
      ]
    },
    "createdAt": "2026-07-22T10:01:00+09:00"
  }
}
```

Notes:

- `content`가 비어 있거나 공백뿐이면 `400`을 반환한다.
- 답변 불가/정책상 보류/근거 확인 필요 여부는 백엔드가 판단하고 저장한다.
- `structuredContent.contacts`는 선택 필드다. 연락처는 답변 본문에 섞지 않고 이 배열을 기준으로 담당 부서, 문의 목적, 전화 걸기 버튼을 표시한다.
- 연락처 값은 기준 데이터에서 조립하며 LLM 응답 문자열에서 추정하지 않는다.

## Admin Review APIs

### List Unanswered Questions

`GET /api/admin/unanswered-questions`

Query parameters:

- `category`: optional, `hospital | kanpo | parkinson | other`
- `status`: optional, `new | draft | approved | on_hold | rejected`
- `q`: optional, question text or session ID search string

Response:

```json
{
  "questions": [
    {
      "id": "uq-1001",
      "sessionId": "mock-session-81f0",
      "question": "파킨슨 환자가 입원 전에 복용 중인 약을 어떻게 정리해야 하나요?",
      "category": "hospital",
      "status": "new",
      "createdAt": "2026-07-22T09:10:00+09:00",
      "patientContext": "보호자가 입원 전 준비를 문의한 상황",
      "backendReason": "답변 보류 대상으로 분류됨"
    }
  ]
}
```

### Save Expert Answer

`PATCH /api/admin/unanswered-questions/{questionId}/expert-answer`

Request:

```json
{
  "expertAnswer": "재방문 간격은 상태와 치료 계획에 따라 의료진 안내를 기준으로 확인합니다."
}
```

Response:

```json
{
  "question": {
    "id": "uq-1001",
    "sessionId": "mock-session-81f0",
    "question": "파킨슨 환자가 입원 전에 복용 중인 약을 어떻게 정리해야 하나요?",
    "category": "hospital",
    "status": "draft",
    "createdAt": "2026-07-22T09:10:00+09:00",
    "patientContext": "보호자가 입원 전 준비를 문의한 상황",
    "backendReason": "답변 보류 대상으로 분류됨",
    "expertAnswer": "재방문 간격은 상태와 치료 계획에 따라 의료진 안내를 기준으로 확인합니다.",
    "updatedAt": "2026-07-22T10:15:00+09:00"
  }
}
```

Notes:

- 현재 프론트 mock은 답변을 저장하면 상태를 `draft`로 둔다.
- 실제 백엔드에서는 답변 저장과 상태 변경을 분리해도 되지만, 응답은 갱신된 `UnansweredQuestion`을 반환해야 한다.

### Update Review Status

`PATCH /api/admin/unanswered-questions/{questionId}/status`

Request:

```json
{
  "status": "approved"
}
```

Response:

```json
{
  "question": {
    "id": "uq-1001",
    "sessionId": "mock-session-81f0",
    "question": "파킨슨 환자가 입원 전에 복용 중인 약을 어떻게 정리해야 하나요?",
    "category": "hospital",
    "status": "approved",
    "createdAt": "2026-07-22T09:10:00+09:00",
    "patientContext": "보호자가 입원 전 준비를 문의한 상황",
    "backendReason": "답변 보류 대상으로 분류됨",
    "expertAnswer": "재방문 간격은 상태와 치료 계획에 따라 의료진 안내를 기준으로 확인합니다.",
    "updatedAt": "2026-07-22T10:20:00+09:00"
  }
}
```

Notes:

- `approved` 처리 이후 지식 기반 반영 여부와 방식은 백엔드 책임이다.
- 프론트엔드는 성공 응답으로 받은 `question` 객체를 기존 목록/상세 상태에 반영한다.

## Error Shape

모든 API는 실패 시 아래 형태를 반환한다.

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "content is required"
  }
}
```

권장 HTTP status:

- `400`: 요청 값 누락 또는 유효하지 않은 enum
- `401`: 관리자 인증이 추가된 뒤 인증 실패
- `403`: 관리자 권한 없음
- `404`: 질문 또는 세션 없음
- `500`: 서버 내부 오류

## Frontend Integration Notes

- 현재 `chat-service.ts`는 `getSuggestedQuestions`, `sendMessage`, `startNewSession`를 제공한다.
- 현재 `admin-service.ts`는 `getUnansweredQuestions`, `saveExpertAnswer`, `updateReviewStatus`를 제공한다.
- 실제 API 연결 시 컴포넌트는 유지하고 service 내부 구현을 `fetch` 호출로 교체한다.
- 관리자 인증은 v1 mock 범위에 없지만, 실제 운영에서는 `/api/admin/*`에 최소한의 인증/권한 검사가 필요하다.
