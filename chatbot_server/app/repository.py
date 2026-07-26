from __future__ import annotations

import json
from collections.abc import Iterable
from contextlib import AbstractContextManager
from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.hybrid_repository import SupabaseHybridRepository
from admission_chatbot.hybrid_retrieval import vector_literal


class SupabaseRepository:
    def __init__(self, database_url: str):
        if not database_url:
            raise ValueError("DATABASE_URL is required")
        self.pool = ConnectionPool(
            conninfo=database_url,
            min_size=0,
            max_size=3,
            open=False,
            kwargs={"row_factory": dict_row, "prepare_threshold": None},
        )
        self.hybrid = SupabaseHybridRepository(self._connection)

    def open(self) -> None:
        self.pool.open(wait=False)

    def close(self) -> None:
        self.pool.close()

    def _connection(self) -> AbstractContextManager:
        if self.pool.closed:
            self.pool.open(wait=False)
        return self.pool.connection()

    def healthcheck(self) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("select 1")
                return cur.fetchone() is not None

    def create_session(self, session_id: str | None = None) -> dict[str, Any]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                if session_id:
                    cur.execute(
                        """
                        insert into chat_sessions (id)
                        values (%s::uuid)
                        on conflict (id) do update set last_active_at = now()
                        returning id::text, started_at::text
                        """,
                        (session_id,),
                    )
                else:
                    cur.execute(
                        """
                        insert into chat_sessions default values
                        returning id::text, started_at::text
                        """
                    )
                row = cur.fetchone()
            conn.commit()
            return row

    def ensure_session(self, session_id: str) -> dict[str, Any]:
        return self.create_session(session_id)

    def insert_message(
        self,
        *,
        session_id: str,
        role: str,
        content: str,
        route: str | None = None,
        answerable: bool | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    insert into chat_messages (session_id, role, content, route, answerable, metadata)
                    values (%s::uuid, %s, %s, %s, %s, %s::jsonb)
                    returning id::text, session_id::text, role, content, created_at::text
                    """,
                    (session_id, role, content, route, answerable, json.dumps(metadata or {}, ensure_ascii=False)),
                )
                row = cur.fetchone()
            conn.commit()
            return row

    def list_recent_messages(self, session_id: str, limit: int = 6) -> list[dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select id::text, session_id::text, role, content, route, answerable,
                           metadata, created_at::text
                    from chat_messages
                    where session_id = %s::uuid
                    order by created_at desc
                    limit %s
                    """,
                    (session_id, limit),
                )
                rows = list(cur.fetchall())
        return list(reversed(rows))

    def list_department_contact_data(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select
                      d.id as department_id,
                      d.name as department_name,
                      d.department_type,
                      d.description as department_description,
                      d.active as department_active,
                      c.id as contact_id,
                      c.contact_type,
                      c.contact_value,
                      c.label as contact_label,
                      c.available_hours,
                      c.priority as contact_priority,
                      c.valid_from::text,
                      c.valid_until::text,
                      c.active as contact_active,
                      c.source_url,
                      t.topic_type,
                      t.topic_code,
                      t.aliases,
                      t.routing_priority,
                      t.active as topic_active
                    from department_topics t
                    join hospital_departments d on d.id = t.department_id
                    join department_contacts c on c.id = t.contact_id
                    where d.active
                      and c.active
                      and t.active
                      and (c.valid_from is null or c.valid_from <= current_date)
                      and (c.valid_until is null or c.valid_until >= current_date)
                    order by t.routing_priority desc, c.priority desc
                    """
                )
                return list(cur.fetchall())

    def create_unanswered_question(
        self,
        *,
        session_id: str | None,
        question: str,
        category: str,
        patient_context: str,
        backend_reason: str,
        route: str,
        blocked_reasons: list[str],
        evidence_pack: dict[str, Any],
    ) -> dict[str, Any]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    insert into unanswered_questions (
                        session_id, question, category, status, patient_context, backend_reason,
                        route, blocked_reasons, evidence_pack
                    )
                    values (%s::uuid, %s, %s, 'new', %s, %s, %s, %s::jsonb, %s::jsonb)
                    returning id::text
                    """,
                    (
                        session_id,
                        question,
                        category,
                        patient_context,
                        backend_reason,
                        route,
                        json.dumps(blocked_reasons, ensure_ascii=False),
                        json.dumps(evidence_pack, ensure_ascii=False),
                    ),
                )
                row = cur.fetchone()
            conn.commit()
            return row

    def list_unanswered_questions(
        self,
        *,
        category: str | None = None,
        status: str | None = None,
        q: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if category:
            clauses.append("category = %s")
            params.append(category)
        if status:
            clauses.append("status = %s")
            params.append(status)
        if q:
            clauses.append("(question ilike %s or session_id::text ilike %s)")
            pattern = f"%{q}%"
            params.extend([pattern, pattern])
        where = f"where {' and '.join(clauses)}" if clauses else ""
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    select id::text, session_id::text, question, category, status,
                           created_at::text, patient_context, backend_reason,
                           expert_answer, updated_at::text
                    from unanswered_questions
                    {where}
                    order by created_at desc
                    limit 200
                    """,
                    params,
                )
                return list(cur.fetchall())

    def save_expert_answer(self, question_id: str, expert_answer: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    update unanswered_questions
                    set expert_answer = %s,
                        status = case when btrim(%s) <> '' then 'draft' else status end,
                        updated_at = now()
                    where id = %s::uuid
                    returning id::text, session_id::text, question, category, status,
                              created_at::text, patient_context, backend_reason,
                              expert_answer, updated_at::text
                    """,
                    (expert_answer, expert_answer, question_id),
                )
                row = cur.fetchone()
            conn.commit()
            return row

    def update_review_status(self, question_id: str, status: str, actor_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select status, question, expert_answer
                    from unanswered_questions
                    where id = %s::uuid
                    for update
                    """,
                    (question_id,),
                )
                before = cur.fetchone()
                if before is None:
                    conn.rollback()
                    return None

                cur.execute(
                    """
                    update unanswered_questions
                    set status = %s, updated_at = now()
                    where id = %s::uuid
                    returning id::text, session_id::text, question, category, status,
                              created_at::text, patient_context, backend_reason,
                              expert_answer, updated_at::text
                    """,
                    (status, question_id),
                )
                row = cur.fetchone()
                cur.execute(
                    """
                    insert into review_events (question_id, from_status, to_status, actor_id)
                    values (%s::uuid, %s, %s, %s::uuid)
                    """,
                    (question_id, before["status"], status, actor_id),
                )
                if status == "approved" and row.get("expert_answer"):
                    cur.execute(
                        """
                        insert into approved_answers (
                            question_id, generalized_question, generalized_answer, approved_by
                        )
                        values (%s::uuid, %s, %s, %s::uuid)
                        on conflict (question_id) do update
                        set generalized_question = excluded.generalized_question,
                            generalized_answer = excluded.generalized_answer,
                            approved_by = excluded.approved_by,
                            approved_at = now()
                        """,
                        (question_id, row["question"], row["expert_answer"], actor_id),
                    )
                cur.execute(
                    """
                    update curated_answer_units cau
                    set active = %s, updated_at = now()
                    from approved_answers aa
                    where aa.id = cau.approved_answer_id and aa.question_id = %s::uuid
                    """,
                    (status == "approved", question_id),
                )
            conn.commit()
            return row

    def publish_curated_answer(
        self,
        *,
        question_id: str,
        generalized_question: str,
        answer: str,
        alternative_questions: list[str],
        actor_id: str,
        embedding: list[float],
        concept_links: list[tuple[str, str]],
    ) -> dict[str, Any] | None:
        alternatives_json = json.dumps(alternative_questions, ensure_ascii=False)
        retrieval_text = "\n".join([generalized_question, *alternative_questions, answer])
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select status from unanswered_questions
                    where id = %s::uuid
                    for update
                    """,
                    (question_id,),
                )
                before = cur.fetchone()
                if before is None:
                    conn.rollback()
                    return None
                cur.execute(
                    """
                    insert into approved_answers (
                        question_id, generalized_question, generalized_answer,
                        alternative_questions, approved_by
                    ) values (%s::uuid, %s, %s, %s::jsonb, %s::uuid)
                    on conflict (question_id) do update set
                        generalized_question = excluded.generalized_question,
                        generalized_answer = excluded.generalized_answer,
                        alternative_questions = excluded.alternative_questions,
                        approved_by = excluded.approved_by,
                        approved_at = now()
                    returning id::text
                    """,
                    (question_id, generalized_question, answer, alternatives_json, actor_id),
                )
                approved_answer_id = cur.fetchone()["id"]
                cur.execute(
                    """
                    insert into curated_answer_units (
                        approved_answer_id, question_pattern, alternative_questions,
                        retrieval_text, answer_text, metadata, active, embedding
                    ) values (
                        %s::uuid, %s, %s::jsonb, %s, %s, %s::jsonb, true, %s::extensions.vector
                    )
                    on conflict (approved_answer_id) do update set
                        question_pattern = excluded.question_pattern,
                        alternative_questions = excluded.alternative_questions,
                        retrieval_text = excluded.retrieval_text,
                        answer_text = excluded.answer_text,
                        metadata = excluded.metadata,
                        active = true,
                        embedding = excluded.embedding,
                        updated_at = now()
                    returning id::text
                    """,
                    (
                        approved_answer_id,
                        generalized_question,
                        alternatives_json,
                        retrieval_text,
                        answer,
                        json.dumps({"question_id": question_id, "published_by": actor_id}, ensure_ascii=False),
                        vector_literal(embedding),
                    ),
                )
                unit_id = cur.fetchone()["id"]
                cur.execute("delete from curated_answer_unit_concepts where unit_id = %s::uuid", (unit_id,))
                for concept_id, role in concept_links:
                    cur.execute(
                        """
                        insert into curated_answer_unit_concepts (unit_id, concept_id, role)
                        values (%s::uuid, %s, %s)
                        on conflict do nothing
                        """,
                        (unit_id, concept_id, role),
                    )
                cur.execute(
                    """
                    update unanswered_questions
                    set expert_answer = %s, status = 'approved', updated_at = now()
                    where id = %s::uuid
                    returning id::text, session_id::text, question, category, status,
                              created_at::text, patient_context, backend_reason,
                              expert_answer, updated_at::text
                    """,
                    (answer, question_id),
                )
                row = cur.fetchone()
                cur.execute(
                    """
                    insert into review_events (question_id, from_status, to_status, actor_id, note)
                    values (%s::uuid, %s, 'approved', %s::uuid, 'published_to_curated_overlay')
                    """,
                    (question_id, before["status"], actor_id),
                )
            conn.commit()
            return row

    def find_active_admin(self, user_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select user_id::text, email
                    from admin_users
                    where user_id = %s::uuid and active = true
                    """,
                    (user_id,),
                )
                return cur.fetchone()


class InMemoryRepository:
    """Small test/dev repository used only when a test overrides app state."""

    def __init__(self) -> None:
        self.sessions: dict[str, dict[str, Any]] = {}
        self.messages: list[dict[str, Any]] = []
        self.questions: dict[str, dict[str, Any]] = {}
        self.active_admin_ids: set[str] = set()
        self.curated_answers: dict[str, dict[str, Any]] = {}
        self.hybrid = None

    def create_session(self, session_id: str | None = None) -> dict[str, Any]:
        import uuid
        from datetime import UTC, datetime

        next_id = session_id or str(uuid.uuid4())
        row = {
            "id": next_id,
            "started_at": datetime.now(UTC).isoformat(),
        }
        self.sessions[next_id] = row
        return row

    def ensure_session(self, session_id: str) -> dict[str, Any]:
        return self.sessions.get(session_id) or self.create_session(session_id)

    def insert_message(self, **kwargs: Any) -> dict[str, Any]:
        import uuid
        from datetime import UTC, datetime

        row = {
            "id": str(uuid.uuid4()),
            "session_id": kwargs["session_id"],
            "role": kwargs["role"],
            "content": kwargs["content"],
            "created_at": datetime.now(UTC).isoformat(),
        }
        self.messages.append({**row, **kwargs})
        return row

    def list_recent_messages(self, session_id: str, limit: int = 6) -> list[dict[str, Any]]:
        rows = [message for message in self.messages if message["session_id"] == session_id]
        return rows[-limit:]

    def create_unanswered_question(self, **kwargs: Any) -> dict[str, Any]:
        import uuid
        from datetime import UTC, datetime

        question_id = str(uuid.uuid4())
        row = {
            "id": question_id,
            "session_id": kwargs.get("session_id"),
            "question": kwargs["question"],
            "category": kwargs["category"],
            "status": "new",
            "created_at": datetime.now(UTC).isoformat(),
            "patient_context": kwargs.get("patient_context") or "",
            "backend_reason": kwargs["backend_reason"],
            "expert_answer": None,
            "updated_at": None,
        }
        self.questions[question_id] = row
        return {"id": question_id}

    def list_unanswered_questions(self, **filters: Any) -> list[dict[str, Any]]:
        rows: Iterable[dict[str, Any]] = self.questions.values()
        category = filters.get("category")
        status = filters.get("status")
        q = (filters.get("q") or "").lower()
        if category:
            rows = [row for row in rows if row["category"] == category]
        if status:
            rows = [row for row in rows if row["status"] == status]
        if q:
            rows = [row for row in rows if q in row["question"].lower() or q in (row["session_id"] or "").lower()]
        return list(rows)

    def save_expert_answer(self, question_id: str, expert_answer: str) -> dict[str, Any] | None:
        from datetime import UTC, datetime

        row = self.questions.get(question_id)
        if row is None:
            return None
        row["expert_answer"] = expert_answer
        if expert_answer.strip():
            row["status"] = "draft"
        row["updated_at"] = datetime.now(UTC).isoformat()
        return row

    def update_review_status(self, question_id: str, status: str, actor_id: str) -> dict[str, Any] | None:
        from datetime import UTC, datetime

        row = self.questions.get(question_id)
        if row is None:
            return None
        row["status"] = status
        row["updated_at"] = datetime.now(UTC).isoformat()
        if question_id in self.curated_answers:
            self.curated_answers[question_id]["active"] = status == "approved"
        return row

    def publish_curated_answer(self, **kwargs: Any) -> dict[str, Any] | None:
        from datetime import UTC, datetime

        question_id = kwargs["question_id"]
        row = self.questions.get(question_id)
        if row is None:
            return None
        row["expert_answer"] = kwargs["answer"]
        row["status"] = "approved"
        row["updated_at"] = datetime.now(UTC).isoformat()
        self.curated_answers[question_id] = {**kwargs, "active": True}
        return row

    def find_active_admin(self, user_id: str) -> dict[str, Any] | None:
        if user_id not in self.active_admin_ids:
            return None
        return {"user_id": user_id, "email": None}
