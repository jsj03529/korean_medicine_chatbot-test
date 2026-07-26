from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Iterable, Mapping


HOSPITAL_CONTACT_ROUTES = {
    "hospital_admin",
    "hospital_service",
    "hospital_program",
    "hospital_program_unknown",
    "trust_and_expectation",
}
BLOCKED_CONTACT_ROUTES = {
    "medical_evidence",
    "needs_clarification",
    "out_of_scope",
    "personal_medical_advice",
    "urgent_or_red_flag",
    "system_error",
}
PHONE_PATTERN = re.compile(r"(?<!\d)0\d{1,2}-\d{3,4}-\d{4}(?!\d)")
CONTACT_HEADING_PATTERN = re.compile(r"^\s*(담당\s*부서|문의|연락처|전화|상담\s*시간)\s*:?\s*$")
CONTACT_LABEL_PATTERN = re.compile(r"^\s*(담당\s*부서|문의|연락처|전화|진료\s*예약|입원\s*문의|상담\s*시간)\s*:")


@dataclass(frozen=True)
class HospitalDepartment:
    id: str
    name: str
    department_type: str
    description: str
    active: bool = True


@dataclass(frozen=True)
class DepartmentContact:
    id: str
    department_id: str
    contact_type: str
    contact_value: str
    label: str
    available_hours: str | None
    priority: int
    valid_from: str | None
    valid_until: str | None
    source_url: str | None
    active: bool = True


@dataclass(frozen=True)
class DepartmentTopic:
    department_id: str
    contact_id: str
    topic_type: str
    topic_code: str
    aliases: tuple[str, ...]
    routing_priority: int
    active: bool = True


@dataclass(frozen=True)
class ContactData:
    departments: dict[str, HospitalDepartment]
    contacts: dict[str, DepartmentContact]
    topics: tuple[DepartmentTopic, ...]


DEFAULT_DEPARTMENTS = {
    "neurology_center": HospitalDepartment(
        id="neurology_center",
        name="뇌신경센터",
        department_type="clinical",
        description="파킨슨 진료 문의 안내",
    ),
    "admission_desk": HospitalDepartment(
        id="admission_desk",
        name="원무팀 입·퇴원 창구",
        department_type="admission",
        description="입원 문의와 입·퇴원 수속 안내",
    ),
    "representative_desk": HospitalDepartment(
        id="representative_desk",
        name="병원 대표 상담",
        department_type="administration",
        description="세부 부서 연결이 필요한 일반 문의",
    ),
}

DEFAULT_CONTACTS = {
    "parkinson_clinic_phone": DepartmentContact(
        id="parkinson_clinic_phone",
        department_id="neurology_center",
        contact_type="phone",
        contact_value="042-470-9000",
        label="파킨슨 진료 문의",
        available_hours=None,
        priority=100,
        valid_from="2026-07-23",
        valid_until=None,
        source_url="https://www.djuds.or.kr/staff",
    ),
    "admission_phone": DepartmentContact(
        id="admission_phone",
        department_id="admission_desk",
        contact_type="phone",
        contact_value="042-470-9102",
        label="입원 문의",
        available_hours=None,
        priority=100,
        valid_from="2026-07-23",
        valid_until=None,
        source_url="https://www.djuds.or.kr/content/hd",
    ),
    "billing_representative_phone": DepartmentContact(
        id="billing_representative_phone",
        department_id="representative_desk",
        contact_type="phone",
        contact_value="042-470-9000",
        label="비용·보험 문의",
        available_hours=None,
        priority=80,
        valid_from="2026-07-23",
        valid_until=None,
        source_url="https://www.djuds.or.kr/staff",
    ),
    "document_representative_phone": DepartmentContact(
        id="document_representative_phone",
        department_id="representative_desk",
        contact_type="phone",
        contact_value="042-470-9000",
        label="서류 발급 문의",
        available_hours=None,
        priority=70,
        valid_from="2026-07-23",
        valid_until=None,
        source_url="https://www.djuds.or.kr/staff",
    ),
    "program_representative_phone": DepartmentContact(
        id="program_representative_phone",
        department_id="representative_desk",
        contact_type="phone",
        contact_value="042-470-9000",
        label="프로그램 일정 확인",
        available_hours=None,
        priority=70,
        valid_from="2026-07-23",
        valid_until=None,
        source_url="https://www.djuds.or.kr/staff",
    ),
    "general_representative_phone": DepartmentContact(
        id="general_representative_phone",
        department_id="representative_desk",
        contact_type="phone",
        contact_value="042-470-9000",
        label="대표 상담",
        available_hours=None,
        priority=10,
        valid_from="2026-07-23",
        valid_until=None,
        source_url="https://www.djuds.or.kr/staff",
    ),
}

DEFAULT_TOPICS = (
    DepartmentTopic(
        department_id="neurology_center",
        contact_id="parkinson_clinic_phone",
        topic_type="disease",
        topic_code="parkinson",
        aliases=("파킨슨", "파킨슨병", "떨림", "보행장애", "뇌신경센터"),
        routing_priority=110,
    ),
    DepartmentTopic(
        department_id="admission_desk",
        contact_id="admission_phone",
        topic_type="administrative",
        topic_code="admission",
        aliases=("입원", "입퇴원", "병실", "병동", "준비물", "수속", "퇴원", "보호자", "간병"),
        routing_priority=100,
    ),
    DepartmentTopic(
        department_id="representative_desk",
        contact_id="billing_representative_phone",
        topic_type="administrative",
        topic_code="billing",
        aliases=("비용", "가격", "입원비", "병원비", "비급여", "보험", "실손", "실비", "결제", "환급", "정산"),
        routing_priority=95,
    ),
    DepartmentTopic(
        department_id="representative_desk",
        contact_id="document_representative_phone",
        topic_type="administrative",
        topic_code="document_issue",
        aliases=("진단서", "소견서", "의무기록", "제증명", "서류", "기록"),
        routing_priority=90,
    ),
    DepartmentTopic(
        department_id="representative_desk",
        contact_id="program_representative_phone",
        topic_type="operation",
        topic_code="program_schedule",
        aliases=("프로그램", "일정", "스케줄", "운동치료", "미술치료", "심리치료", "영양교육", "식이 교육"),
        routing_priority=85,
    ),
    DepartmentTopic(
        department_id="representative_desk",
        contact_id="general_representative_phone",
        topic_type="administrative",
        topic_code="general_contact",
        aliases=("전화", "연락처", "문의", "예약", "상담", "내원"),
        routing_priority=20,
    ),
)

DEFAULT_CONTACT_DATA = ContactData(
    departments=DEFAULT_DEPARTMENTS,
    contacts=DEFAULT_CONTACTS,
    topics=DEFAULT_TOPICS,
)


def build_structured_content(
    *,
    question: str,
    route: str | None,
    standalone_question: str | None = None,
    pack: Any | None = None,
    metadata: Mapping[str, Any] | None = None,
    repository: Any | None = None,
) -> dict[str, Any] | None:
    contacts = route_contacts(
        question=question,
        route=route,
        standalone_question=standalone_question,
        pack=pack,
        metadata=metadata,
        repository=repository,
    )
    if not contacts:
        return None
    return {"contacts": contacts}


def route_contacts(
    *,
    question: str,
    route: str | None,
    standalone_question: str | None = None,
    pack: Any | None = None,
    metadata: Mapping[str, Any] | None = None,
    repository: Any | None = None,
) -> list[dict[str, Any]]:
    if route in BLOCKED_CONTACT_ROUTES:
        return []

    data = load_contact_data(repository)
    text = contact_routing_text(question, standalone_question=standalone_question, pack=pack, metadata=metadata)
    normalized_text = normalize_contact_text(text)
    matched_topics = [
        topic
        for topic in data.topics
        if topic.active and topic_matches_text(topic, normalized_text)
    ]

    if not matched_topics and route not in HOSPITAL_CONTACT_ROUTES:
        return []
    if not matched_topics and route in {"hospital_service"}:
        matched_topics = [topic for topic in data.topics if topic.topic_code in {"general_contact"}]
    elif not matched_topics and route in {"hospital_program", "hospital_program_unknown", "trust_and_expectation"}:
        matched_topics = [topic for topic in data.topics if topic.topic_code in {"program_schedule"}]
    elif not matched_topics and route == "hospital_admin":
        matched_topics = [topic for topic in data.topics if topic.topic_code in {"general_contact"}]
    if any(topic.topic_code != "general_contact" for topic in matched_topics):
        matched_topics = [topic for topic in matched_topics if topic.topic_code != "general_contact"]

    today = date.today().isoformat()
    ranked: list[tuple[int, int, DepartmentTopic, DepartmentContact, HospitalDepartment]] = []
    for topic in matched_topics:
        contact = data.contacts.get(topic.contact_id)
        department = data.departments.get(topic.department_id)
        if contact is None or department is None:
            continue
        if not (department.active and is_contact_active(contact, today=today)):
            continue
        ranked.append((topic.routing_priority, contact.priority, topic, contact, department))

    output: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for _, _, topic, contact, department in sorted(ranked, key=lambda row: (-row[0], -row[1], row[2].topic_code)):
        key = (contact.contact_value, contact.label, department.name)
        if key in seen:
            continue
        seen.add(key)
        output.append(contact_payload(contact, department, topic))
        if len(output) >= 2:
            break
    return output


def load_contact_data(repository: Any | None) -> ContactData:
    if repository is None or not hasattr(repository, "list_department_contact_data"):
        return DEFAULT_CONTACT_DATA
    try:
        rows = repository.list_department_contact_data()
    except Exception:
        return DEFAULT_CONTACT_DATA
    if not rows:
        return DEFAULT_CONTACT_DATA
    return contact_data_from_rows(rows)


def contact_data_from_rows(rows: Iterable[Mapping[str, Any]]) -> ContactData:
    departments: dict[str, HospitalDepartment] = {}
    contacts: dict[str, DepartmentContact] = {}
    topics: list[DepartmentTopic] = []
    for row in rows:
        department_id = str(row.get("department_id") or "").strip()
        contact_id = str(row.get("contact_id") or "").strip()
        if not department_id or not contact_id:
            continue
        departments.setdefault(
            department_id,
            HospitalDepartment(
                id=department_id,
                name=str(row.get("department_name") or "").strip(),
                department_type=str(row.get("department_type") or "").strip(),
                description=str(row.get("department_description") or "").strip(),
                active=bool(row.get("department_active", True)),
            ),
        )
        contacts.setdefault(
            contact_id,
            DepartmentContact(
                id=contact_id,
                department_id=department_id,
                contact_type=str(row.get("contact_type") or "phone").strip(),
                contact_value=str(row.get("contact_value") or "").strip(),
                label=str(row.get("contact_label") or "").strip(),
                available_hours=nullable_string(row.get("available_hours")),
                priority=int(row.get("contact_priority") or 0),
                valid_from=nullable_string(row.get("valid_from")),
                valid_until=nullable_string(row.get("valid_until")),
                source_url=nullable_string(row.get("source_url")),
                active=bool(row.get("contact_active", True)),
            ),
        )
        topics.append(
            DepartmentTopic(
                department_id=department_id,
                contact_id=contact_id,
                topic_type=str(row.get("topic_type") or "").strip(),
                topic_code=str(row.get("topic_code") or "").strip(),
                aliases=tuple(alias_values(row.get("aliases"))),
                routing_priority=int(row.get("routing_priority") or 0),
                active=bool(row.get("topic_active", True)),
            )
        )
    if not departments or not contacts or not topics:
        return DEFAULT_CONTACT_DATA
    return ContactData(departments=departments, contacts=contacts, topics=tuple(topics))


def contact_routing_text(
    question: str,
    *,
    standalone_question: str | None,
    pack: Any | None,
    metadata: Mapping[str, Any] | None,
) -> str:
    parts = [question, standalone_question or ""]
    if pack is not None:
        parts.append(str(getattr(pack, "route", "") or ""))
        parts.extend(str(item) for item in getattr(pack, "matched_terms", []) or [])
        parts.extend(str(item) for item in getattr(pack, "answered_facets", []) or [])
        parts.extend(str(item) for item in getattr(pack, "missing_facets", []) or [])
        for match in getattr(pack, "concept_matches", []) or []:
            if isinstance(match, Mapping):
                parts.append(str(match.get("concept_id") or ""))
                parts.append(str(match.get("matched_text") or ""))
    conversation_plan = ((metadata or {}).get("supabaseV2") or {}).get("conversationPlan") if metadata else None
    if isinstance(conversation_plan, Mapping):
        parts.append(str(conversation_plan.get("standaloneQuestion") or ""))
        for facet in conversation_plan.get("facets") or []:
            if isinstance(facet, Mapping):
                parts.append(str(facet.get("facetId") or ""))
                parts.extend(str(item) for item in facet.get("operationTopics") or [])
    return " ".join(part for part in parts if part)


def topic_matches_text(topic: DepartmentTopic, normalized_text: str) -> bool:
    if topic.topic_code and normalize_contact_text(topic.topic_code) in normalized_text:
        return True
    return any(normalize_contact_text(alias) in normalized_text for alias in topic.aliases)


def is_contact_active(contact: DepartmentContact, *, today: str) -> bool:
    if not contact.active:
        return False
    if contact.valid_from and contact.valid_from > today:
        return False
    if contact.valid_until and contact.valid_until < today:
        return False
    return bool(contact.contact_value)


def contact_payload(contact: DepartmentContact, department: HospitalDepartment, topic: DepartmentTopic) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "department": department.name,
        "purpose": contact.label,
        "phone": contact.contact_value if contact.contact_type in {"phone", "reservation"} else None,
        "availableHours": contact.available_hours,
        "contactType": contact.contact_type,
        "validFrom": contact.valid_from,
        "validUntil": contact.valid_until,
        "sourceUrl": contact.source_url,
        "topicCode": topic.topic_code,
    }
    return {key: value for key, value in payload.items() if value not in (None, "")}


def strip_contact_details_from_answer(answer: str, structured_content: Mapping[str, Any] | None) -> str:
    contacts = structured_content.get("contacts") if structured_content else None
    if not contacts:
        return answer

    departments = {
        str(contact.get("department") or "").strip()
        for contact in contacts
        if isinstance(contact, Mapping)
    }
    kept: list[str] = []
    for line in answer.splitlines():
        stripped = line.strip()
        if not stripped:
            kept.append(line)
            continue
        if PHONE_PATTERN.search(stripped):
            continue
        if CONTACT_HEADING_PATTERN.match(stripped) or CONTACT_LABEL_PATTERN.match(stripped):
            continue
        if stripped in departments:
            continue
        kept.append(line)

    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    if cleaned:
        return cleaned
    return "문의 목적에 맞는 연락처를 아래에 정리했습니다."


def normalize_contact_text(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def nullable_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def alias_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = [value]
    else:
        parsed = value
    if not isinstance(parsed, list):
        return []
    return [str(alias).strip() for alias in parsed if str(alias).strip()]
