create schema if not exists extensions;
create extension if not exists vector with schema extensions;
create extension if not exists pg_trgm with schema extensions;

create table if not exists retrieval_builds (
  id uuid primary key,
  build_key text not null unique,
  status text not null default 'building'
    check (status in ('building', 'shadow', 'active', 'retired', 'failed')),
  embedding_model text not null
    check (embedding_model = 'text-embedding-3-small'),
  embedding_dimensions integer not null
    check (embedding_dimensions = 1536),
  source_manifest jsonb not null default '{}',
  statistics jsonb not null default '{}',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  activated_at timestamptz
);

create unique index if not exists uq_retrieval_builds_one_active
  on retrieval_builds ((true))
  where status = 'active';

create table if not exists source_documents (
  id uuid primary key,
  source_kind text not null
    check (source_kind in ('sqlite_paper', 'hospital_operation', 'curated_answer')),
  external_key text not null,
  source_version text not null default 'v1',
  title text not null,
  source_url text,
  content_hash text not null,
  metadata jsonb not null default '{}',
  active boolean not null default true,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (source_kind, external_key, source_version)
);

create table if not exists retrieval_units (
  id uuid primary key,
  build_id uuid not null references retrieval_builds(id) on delete cascade,
  document_id uuid not null references source_documents(id) on delete cascade,
  parent_unit_id uuid references retrieval_units(id) on delete cascade,
  external_key text not null,
  unit_type text not null
    check (unit_type in ('curated_answer', 'operation_fact', 'research_claim')),
  claim_type text
    check (claim_type is null or claim_type in ('summary', 'mechanism', 'clinical_effect')),
  operation_topic text,
  question_pattern text,
  retrieval_text text not null,
  answer_text text not null,
  answer_mode text not null default 'not_applicable'
    check (answer_mode in ('direct', 'supportive', 'cautious', 'not_applicable')),
  sequence integer not null default 0,
  patient_answer_allowed boolean not null default false,
  active boolean not null default false,
  effective_from timestamptz,
  effective_to timestamptz,
  verified_at timestamptz,
  content_hash text not null,
  metadata jsonb not null default '{}',
  fts tsvector generated always as (
    to_tsvector('simple', coalesce(question_pattern, '') || ' ' || retrieval_text)
  ) stored,
  embedding extensions.vector(1536),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (build_id, external_key),
  check (not active or patient_answer_allowed),
  check (unit_type <> 'research_claim' or claim_type is not null),
  check (unit_type <> 'operation_fact' or operation_topic is not null)
);

create index if not exists idx_retrieval_units_build_type_active
  on retrieval_units(build_id, unit_type, active, patient_answer_allowed);

create index if not exists idx_retrieval_units_fts
  on retrieval_units using gin(fts);

create index if not exists idx_retrieval_units_trgm
  on retrieval_units using gin(retrieval_text extensions.gin_trgm_ops);

create index if not exists idx_retrieval_units_embedding_hnsw
  on retrieval_units using hnsw(embedding extensions.vector_cosine_ops)
  where embedding is not null and active and patient_answer_allowed;

create table if not exists retrieval_unit_concepts (
  unit_id uuid not null references retrieval_units(id) on delete cascade,
  concept_id text not null,
  role text not null
    check (role in ('condition', 'intervention', 'outcome', 'symptom', 'population', 'setting', 'topic')),
  primary key (unit_id, concept_id, role)
);

create index if not exists idx_retrieval_unit_concepts_lookup
  on retrieval_unit_concepts(concept_id, role, unit_id);

create table if not exists retrieval_shadow_runs (
  id uuid primary key default gen_random_uuid(),
  build_id uuid not null references retrieval_builds(id) on delete cascade,
  chat_message_id uuid references chat_messages(id) on delete set null,
  question_hash text not null,
  question_text text,
  standalone_question text,
  query_plan jsonb not null default '{}',
  candidate_summary jsonb not null default '[]',
  selected_evidence jsonb not null default '[]',
  baseline_pack jsonb not null default '{}',
  comparison jsonb not null default '{}',
  status text not null default 'completed'
    check (status in ('completed', 'error')),
  latency_ms integer,
  error_code text,
  error_message text,
  created_at timestamptz not null default now()
);

create index if not exists idx_retrieval_shadow_runs_build_created
  on retrieval_shadow_runs(build_id, created_at desc);

create or replace function activate_retrieval_build(target_build_id uuid)
returns void
language plpgsql
security invoker
set search_path = public, pg_temp
as $$
declare
  target_status text;
begin
  perform pg_advisory_xact_lock(hashtext('activate_retrieval_build'));

  select status
  into target_status
  from retrieval_builds
  where id = target_build_id
  for update;

  if target_status is null then
    raise exception 'retrieval build not found: %', target_build_id;
  end if;
  if target_status <> 'shadow' then
    raise exception 'only a shadow retrieval build can be activated; current status=%', target_status;
  end if;
  if not exists (
    select 1 from retrieval_units
    where build_id = target_build_id and active and patient_answer_allowed
  ) then
    raise exception 'retrieval build has no active patient-answer units: %', target_build_id;
  end if;
  if exists (
    select 1 from retrieval_units
    where build_id = target_build_id
      and active and patient_answer_allowed and embedding is null
  ) then
    raise exception 'retrieval build contains active units without embeddings: %', target_build_id;
  end if;

  update retrieval_builds
  set status = 'retired', updated_at = now()
  where status = 'active' and id <> target_build_id;

  update retrieval_builds
  set status = 'active', activated_at = now(), updated_at = now()
  where id = target_build_id;
end;
$$;

revoke execute on function activate_retrieval_build(uuid) from public;

alter table retrieval_builds enable row level security;
alter table source_documents enable row level security;
alter table retrieval_units enable row level security;
alter table retrieval_unit_concepts enable row level security;
alter table retrieval_shadow_runs enable row level security;
