create table if not exists hospital_departments (
  id text primary key,
  name text not null,
  department_type text not null
    check (department_type in ('clinical', 'admission', 'billing', 'administration')),
  description text not null default '',
  active boolean not null default true,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists department_contacts (
  id text primary key,
  department_id text not null references hospital_departments(id) on delete cascade,
  contact_type text not null
    check (contact_type in ('phone', 'reservation', 'fax', 'website')),
  contact_value text not null,
  label text not null,
  available_hours text,
  priority integer not null default 0,
  valid_from date,
  valid_until date,
  active boolean not null default true,
  source_url text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists idx_department_contacts_active_valid
  on department_contacts(active, valid_from, valid_until, priority desc);

create table if not exists department_topics (
  id text primary key,
  department_id text not null references hospital_departments(id) on delete cascade,
  contact_id text not null references department_contacts(id) on delete cascade,
  topic_type text not null
    check (topic_type in ('disease', 'treatment', 'administrative', 'operation')),
  topic_code text not null,
  aliases jsonb not null default '[]',
  routing_priority integer not null default 0,
  active boolean not null default true,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique(department_id, contact_id, topic_code)
);

create index if not exists idx_department_topics_active_priority
  on department_topics(active, routing_priority desc);

insert into hospital_departments (id, name, department_type, description, active)
values
  ('neurology_center', '뇌신경센터', 'clinical', '파킨슨 진료 문의 안내', true),
  ('admission_desk', '원무팀 입·퇴원 창구', 'admission', '입원 문의와 입·퇴원 수속 안내', true),
  ('representative_desk', '병원 대표 상담', 'administration', '세부 부서 연결이 필요한 일반 문의', true)
on conflict (id) do update set
  name = excluded.name,
  department_type = excluded.department_type,
  description = excluded.description,
  active = excluded.active,
  updated_at = now();

insert into department_contacts (
  id, department_id, contact_type, contact_value, label,
  available_hours, priority, valid_from, valid_until, active, source_url
)
values
  (
    'parkinson_clinic_phone', 'neurology_center', 'phone', '042-470-9000',
    '파킨슨 진료 문의', null, 100, date '2026-07-23', null, true,
    'https://www.djuds.or.kr/staff'
  ),
  (
    'admission_phone', 'admission_desk', 'phone', '042-470-9102',
    '입원 문의', null, 100, date '2026-07-23', null, true,
    'https://www.djuds.or.kr/content/hd'
  ),
  (
    'billing_representative_phone', 'representative_desk', 'phone', '042-470-9000',
    '비용·보험 문의', null, 80, date '2026-07-23', null, true,
    'https://www.djuds.or.kr/staff'
  ),
  (
    'document_representative_phone', 'representative_desk', 'phone', '042-470-9000',
    '서류 발급 문의', null, 70, date '2026-07-23', null, true,
    'https://www.djuds.or.kr/staff'
  ),
  (
    'program_representative_phone', 'representative_desk', 'phone', '042-470-9000',
    '프로그램 일정 확인', null, 70, date '2026-07-23', null, true,
    'https://www.djuds.or.kr/staff'
  ),
  (
    'general_representative_phone', 'representative_desk', 'phone', '042-470-9000',
    '대표 상담', null, 10, date '2026-07-23', null, true,
    'https://www.djuds.or.kr/staff'
  )
on conflict (id) do update set
  department_id = excluded.department_id,
  contact_type = excluded.contact_type,
  contact_value = excluded.contact_value,
  label = excluded.label,
  available_hours = excluded.available_hours,
  priority = excluded.priority,
  valid_from = excluded.valid_from,
  valid_until = excluded.valid_until,
  active = excluded.active,
  source_url = excluded.source_url,
  updated_at = now();

insert into department_topics (
  id, department_id, contact_id, topic_type, topic_code, aliases, routing_priority, active
)
values
  (
    'topic_parkinson', 'neurology_center', 'parkinson_clinic_phone',
    'disease', 'parkinson',
    '["파킨슨", "파킨슨병", "떨림", "보행장애", "뇌신경센터"]'::jsonb,
    110, true
  ),
  (
    'topic_admission', 'admission_desk', 'admission_phone',
    'administrative', 'admission',
    '["입원", "입퇴원", "병실", "병동", "준비물", "수속", "퇴원", "보호자", "간병"]'::jsonb,
    100, true
  ),
  (
    'topic_billing', 'representative_desk', 'billing_representative_phone',
    'administrative', 'billing',
    '["비용", "가격", "입원비", "병원비", "비급여", "보험", "실손", "실비", "결제", "환급", "정산"]'::jsonb,
    95, true
  ),
  (
    'topic_document_issue', 'representative_desk', 'document_representative_phone',
    'administrative', 'document_issue',
    '["진단서", "소견서", "의무기록", "제증명", "서류", "기록"]'::jsonb,
    90, true
  ),
  (
    'topic_program_schedule', 'representative_desk', 'program_representative_phone',
    'operation', 'program_schedule',
    '["프로그램", "일정", "스케줄", "운동치료", "미술치료", "심리치료", "영양교육", "식이 교육"]'::jsonb,
    85, true
  ),
  (
    'topic_general_contact', 'representative_desk', 'general_representative_phone',
    'administrative', 'general_contact',
    '["전화", "연락처", "문의", "예약", "상담", "내원"]'::jsonb,
    20, true
  )
on conflict (id) do update set
  department_id = excluded.department_id,
  contact_id = excluded.contact_id,
  topic_type = excluded.topic_type,
  topic_code = excluded.topic_code,
  aliases = excluded.aliases,
  routing_priority = excluded.routing_priority,
  active = excluded.active,
  updated_at = now();
