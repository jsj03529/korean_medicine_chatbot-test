create extension if not exists pgcrypto;

create table if not exists chat_sessions (
  id uuid primary key default gen_random_uuid(),
  started_at timestamptz not null default now(),
  last_active_at timestamptz not null default now(),
  created_at timestamptz not null default now()
);

create table if not exists chat_messages (
  id uuid primary key default gen_random_uuid(),
  session_id uuid not null references chat_sessions(id) on delete cascade,
  role text not null check (role in ('user', 'assistant')),
  content text not null,
  route text,
  answerable boolean,
  metadata jsonb not null default '{}',
  created_at timestamptz not null default now()
);

create index if not exists idx_chat_messages_session_created
  on chat_messages(session_id, created_at);

create table if not exists unanswered_questions (
  id uuid primary key default gen_random_uuid(),
  session_id uuid references chat_sessions(id) on delete set null,
  question text not null,
  category text not null default 'other' check (category in ('hospital', 'kanpo', 'parkinson', 'other')),
  status text not null default 'new' check (status in ('new', 'draft', 'approved', 'on_hold', 'rejected')),
  patient_context text not null default '',
  backend_reason text not null,
  expert_answer text,
  route text,
  blocked_reasons jsonb not null default '[]',
  evidence_pack jsonb not null default '{}',
  created_at timestamptz not null default now(),
  updated_at timestamptz
);

create index if not exists idx_unanswered_questions_status_created
  on unanswered_questions(status, created_at desc);

create index if not exists idx_unanswered_questions_category_created
  on unanswered_questions(category, created_at desc);

create table if not exists review_events (
  id uuid primary key default gen_random_uuid(),
  question_id uuid not null references unanswered_questions(id) on delete cascade,
  from_status text,
  to_status text not null check (to_status in ('new', 'draft', 'approved', 'on_hold', 'rejected')),
  actor_id uuid,
  note text,
  created_at timestamptz not null default now()
);

create table if not exists admin_users (
  user_id uuid primary key,
  email text,
  active boolean not null default true,
  created_at timestamptz not null default now(),
  updated_at timestamptz
);

create table if not exists approved_answers (
  id uuid primary key default gen_random_uuid(),
  question_id uuid not null references unanswered_questions(id) on delete cascade,
  generalized_question text not null,
  generalized_answer text not null,
  promoted_knowledge_item_id bigint,
  approved_by uuid,
  approved_at timestamptz not null default now(),
  unique(question_id)
);
