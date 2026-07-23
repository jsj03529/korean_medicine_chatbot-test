alter table source_documents drop constraint if exists source_documents_source_kind_check;
alter table source_documents add constraint source_documents_source_kind_check
  check (source_kind in ('sqlite_paper', 'hospital_operation', 'patient_guidance', 'curated_answer'));

alter table retrieval_units drop constraint if exists retrieval_units_unit_type_check;
alter table retrieval_units add constraint retrieval_units_unit_type_check
  check (unit_type in ('curated_answer', 'operation_fact', 'patient_guidance', 'research_claim'));

alter table approved_answers
  add column if not exists alternative_questions jsonb not null default '[]';

create table if not exists retrieval_unit_facets (
  unit_id uuid not null references retrieval_units(id) on delete cascade,
  facet_id text not null,
  primary key (unit_id, facet_id)
);

create index if not exists idx_retrieval_unit_facets_lookup
  on retrieval_unit_facets(facet_id, unit_id);

create table if not exists curated_answer_units (
  id uuid primary key default gen_random_uuid(),
  approved_answer_id uuid not null unique references approved_answers(id) on delete cascade,
  question_pattern text not null,
  alternative_questions jsonb not null default '[]',
  retrieval_text text not null,
  answer_text text not null,
  metadata jsonb not null default '{}',
  active boolean not null default true,
  fts tsvector generated always as (
    to_tsvector('simple', question_pattern || ' ' || retrieval_text)
  ) stored,
  embedding extensions.vector(1536) not null,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists idx_curated_answer_units_active
  on curated_answer_units(active, updated_at desc);

create index if not exists idx_curated_answer_units_fts
  on curated_answer_units using gin(fts);

create index if not exists idx_curated_answer_units_trgm
  on curated_answer_units using gin(retrieval_text extensions.gin_trgm_ops);

create index if not exists idx_curated_answer_units_embedding_hnsw
  on curated_answer_units using hnsw(embedding extensions.vector_cosine_ops)
  where active;

create table if not exists curated_answer_unit_concepts (
  unit_id uuid not null references curated_answer_units(id) on delete cascade,
  concept_id text not null,
  role text not null
    check (role in ('condition', 'intervention', 'outcome', 'symptom', 'population', 'setting', 'topic')),
  primary key (unit_id, concept_id, role)
);

create index if not exists idx_curated_answer_unit_concepts_lookup
  on curated_answer_unit_concepts(concept_id, role, unit_id);

alter table retrieval_unit_facets enable row level security;
alter table curated_answer_units enable row level security;
alter table curated_answer_unit_concepts enable row level security;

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

  select status into target_status
  from retrieval_builds
  where id = target_build_id
  for update;

  if target_status is null then
    raise exception 'retrieval build not found: %', target_build_id;
  end if;
  if target_status not in ('shadow', 'retired') then
    raise exception 'only a shadow or retired retrieval build can be activated; current status=%', target_status;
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
