from __future__ import annotations

import hashlib
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import requests
import yaml

from admission_chatbot.models import ExtractedPage, HospitalSource
from admission_chatbot.hospital_parsers import (
    extract_same_domain_links,
    extract_staff_detail_links,
    parse_admin_sections,
    parse_faqs,
    parse_fee_items,
    parse_service_lines,
    parse_staff_profile,
    parse_staff_schedules,
)
from admission_chatbot.storage import initialize_schema
from admission_chatbot.text import chunk_text, html_to_text


def load_hospital_sources(path: Path) -> tuple[list[str], list[HospitalSource]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    hospital = payload.get("hospital", {})
    allowed_domains = [str(domain) for domain in hospital.get("allowed_domains", [])]
    sources = [HospitalSource(**item) for item in hospital.get("sources", [])]
    return allowed_domains, sources


class HospitalPublicSiteIngestor:
    def __init__(
        self,
        conn,
        allowed_domains: list[str],
        user_agent: str,
        sleep_seconds: float,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.conn = conn
        self.allowed_domains = set(allowed_domains)
        self.sleep_seconds = max(0.0, sleep_seconds)
        self.timeout_seconds = timeout_seconds
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent})

    def ingest_sources(self, sources: list[HospitalSource]) -> dict[str, int]:
        initialize_schema(self.conn)
        self.cleanup_removed_sources(sources)
        summary = {"fetched": 0, "stored_documents": 0, "stored_chunks": 0, "failed": 0}
        for source in sources:
            self.conn.execute(f"SAVEPOINT source_{source.id}")
            try:
                html = self.fetch_html(source)
                page = self.extract_page(source, html)
                document_id = self.store_page(page)
                chunks = chunk_text(page.raw_text)
                self.replace_chunks(document_id, page, chunks)
                self.replace_structured_rows(page, html)
                self.log(source, "success", 200, None)
                self.conn.execute(f"RELEASE SAVEPOINT source_{source.id}")
                summary["fetched"] += 1
                summary["stored_documents"] += 1
                summary["stored_chunks"] += len(chunks)
            except Exception as exc:
                self.conn.execute(f"ROLLBACK TO SAVEPOINT source_{source.id}")
                self.conn.execute(f"RELEASE SAVEPOINT source_{source.id}")
                self.log(source, "failed", None, str(exc))
                summary["failed"] += 1
        self.conn.commit()
        return summary

    def cleanup_removed_sources(self, sources: list[HospitalSource]) -> None:
        current_ids = {source.id for source in sources}
        public_content_types = {
            "faq",
            "admission_discharge",
            "hospital_staff",
            "hospital_hours",
            "hospital_service",
            "nonpay",
        }
        placeholders = ", ".join("?" for _ in current_ids)
        rows = self.conn.execute(
            f"""
            SELECT id, source_url
            FROM source_documents
            WHERE content_type IN ({", ".join("?" for _ in public_content_types)})
              AND source_id NOT IN ({placeholders})
            """,
            tuple(public_content_types) + tuple(current_ids),
        ).fetchall()
        for row in rows:
            document_id = int(row["id"])
            source_url = str(row["source_url"])
            self.conn.execute("DELETE FROM document_chunks WHERE document_id = ?", (document_id,))
            self.conn.execute("DELETE FROM source_documents WHERE id = ?", (document_id,))
            self.conn.execute("DELETE FROM hospital_admin_sections WHERE source_url = ?", (source_url,))
            self.conn.execute("DELETE FROM hospital_staff_schedules WHERE source_url = ?", (source_url,))
            self.conn.execute("DELETE FROM hospital_service_lines WHERE source_url = ?", (source_url,))
            self.conn.execute("DELETE FROM hospital_fee_items WHERE source_url = ?", (source_url,))
            self.conn.execute("DELETE FROM hospital_faqs WHERE source_url = ?", (source_url,))

    def fetch_html(self, source: HospitalSource) -> str:
        self.assert_allowed(source.url)
        if self.sleep_seconds:
            time.sleep(self.sleep_seconds)
        response = self.session.get(source.url, timeout=self.timeout_seconds)
        response.raise_for_status()
        return response.text

    def extract_page(self, source: HospitalSource, html: str) -> ExtractedPage:
        title, text = html_to_text(html)
        if not text:
            raise ValueError(f"No extractable text found at {source.url}")
        retrieved_at = datetime.now(UTC).isoformat()
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return ExtractedPage(
            source_id=source.id,
            source_url=source.url,
            content_type=source.content_type,
            title=title,
            raw_text=text,
            content_hash=digest,
            retrieved_at=retrieved_at,
            patient_answer_allowed=source.patient_answer_allowed,
            center_name=source.center_name,
        )

    def assert_allowed(self, url: str) -> None:
        host = urlparse(url).netloc.lower()
        if host not in self.allowed_domains:
            raise ValueError(f"URL host is not allowed: {host}")

    def store_page(self, page: ExtractedPage) -> int:
        now = datetime.now(UTC).isoformat()
        self.conn.execute("DELETE FROM source_documents WHERE source_id = ?", (page.source_id,))
        self.conn.execute(
            """
            INSERT INTO source_documents (
                source_id, source_url, content_type, title, raw_text, content_hash,
                retrieved_at, patient_answer_allowed, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                page.source_id,
                page.source_url,
                page.content_type,
                page.title,
                page.raw_text,
                page.content_hash,
                page.retrieved_at,
                1 if page.patient_answer_allowed else 0,
                now,
            ),
        )
        row = self.conn.execute(
            "SELECT id FROM source_documents WHERE source_id = ? AND content_hash = ?",
            (page.source_id, page.content_hash),
        ).fetchone()
        if row is None:
            raise RuntimeError("Failed to store source document.")
        return int(row["id"])

    def replace_chunks(self, document_id: int, page: ExtractedPage, chunks) -> None:
        now = datetime.now(UTC).isoformat()
        self.conn.execute("DELETE FROM document_chunks WHERE document_id = ?", (document_id,))
        for chunk in chunks:
            self.conn.execute(
                """
                INSERT INTO document_chunks (
                    document_id, chunk_index, text, char_start, char_end,
                    source_url, content_type, patient_answer_allowed, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    chunk.chunk_index,
                    chunk.text,
                    chunk.char_start,
                    chunk.char_end,
                    page.source_url,
                    page.content_type,
                    1 if page.patient_answer_allowed else 0,
                    now,
                ),
            )

    def replace_structured_rows(self, page: ExtractedPage, html: str) -> None:
        if page.content_type == "faq":
            self.replace_faqs(page, html)
        elif page.content_type in {"admission_discharge"}:
            self.replace_admin_sections(page, html)
        elif page.content_type in {"hospital_staff", "hospital_hours"}:
            self.replace_staff_schedules(page, html)
            if page.content_type == "hospital_staff":
                self.replace_staff_profiles(page, html)
            self.replace_admin_sections(page, html)
        elif page.content_type == "hospital_service":
            self.replace_service_lines(page, html)
            self.replace_admin_sections(page, html)
        elif page.content_type == "nonpay":
            self.replace_fee_items(page, html)
            self.replace_admin_sections(page, html)

    def replace_faqs(self, page: ExtractedPage, html: str) -> None:
        faqs = parse_faqs(html, page.source_url, page.retrieved_at)
        for url in self.discover_faq_pages(html, page.source_url):
            if url == page.source_url:
                continue
            try:
                if self.sleep_seconds:
                    time.sleep(self.sleep_seconds)
                response = self.session.get(url, timeout=self.timeout_seconds)
                response.raise_for_status()
                retrieved_at = datetime.now(UTC).isoformat()
                faqs.extend(parse_faqs(response.text, url, retrieved_at))
            except Exception:
                # Keep the first FAQ page usable even if a pagination page is temporarily unavailable.
                continue
        now = datetime.now(UTC).isoformat()
        self.conn.execute("DELETE FROM hospital_faqs")
        seen_questions: set[str] = set()
        for faq in faqs:
            if faq.question in seen_questions:
                continue
            seen_questions.add(faq.question)
            self.conn.execute(
                """
                INSERT INTO hospital_faqs (
                    category, question, answer, source_url, retrieved_at, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (faq.category, faq.question, faq.answer, faq.source_url, faq.retrieved_at, now),
            )

    def discover_faq_pages(self, html: str, source_url: str) -> list[str]:
        urls = extract_same_domain_links(html, source_url, self.allowed_domains)
        faq_urls = []
        for url in urls:
            parsed = urlparse(url)
            if parsed.path.rstrip("/") == "/faq" and ("page=" in parsed.query or not parsed.query):
                faq_urls.append(url)
        return faq_urls

    def replace_admin_sections(self, page: ExtractedPage, html: str) -> None:
        sections = parse_admin_sections(html, page.content_type, page.source_url, page.retrieved_at)
        now = datetime.now(UTC).isoformat()
        self.conn.execute(
            "DELETE FROM hospital_admin_sections WHERE source_url = ? AND content_type = ?",
            (page.source_url, page.content_type),
        )
        seen_section_titles: set[str] = set()
        for section in sections:
            if section.section_title in seen_section_titles:
                continue
            seen_section_titles.add(section.section_title)
            self.conn.execute(
                """
                INSERT INTO hospital_admin_sections (
                    section_title, body, content_type, source_url, retrieved_at, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    section.section_title,
                    section.body,
                    section.content_type,
                    section.source_url,
                    section.retrieved_at,
                    now,
                ),
            )

    def replace_staff_schedules(self, page: ExtractedPage, html: str) -> None:
        schedules = parse_staff_schedules(html, page.source_url, page.retrieved_at)
        now = datetime.now(UTC).isoformat()
        if is_base_staff_page(page.source_url):
            self.conn.execute("DELETE FROM hospital_staff_schedules WHERE source_url LIKE ?", ("%/staff%",))
        else:
            self.conn.execute("DELETE FROM hospital_staff_schedules WHERE source_url = ?", (page.source_url,))
        for schedule in schedules:
            self.conn.execute(
                """
                INSERT INTO hospital_staff_schedules (
                    doctor_name, center, department, room, phone, schedule_text, notice_text,
                    source_url, retrieved_at, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    schedule.doctor_name,
                    schedule.center,
                    schedule.department,
                    schedule.room,
                    schedule.phone,
                    schedule.schedule_text,
                    schedule.notice_text,
                    schedule.source_url,
                    schedule.retrieved_at,
                    now,
                ),
            )

    def replace_service_lines(self, page: ExtractedPage, html: str) -> None:
        service_lines = parse_service_lines(html, page.source_url, page.retrieved_at, center_name=page.center_name)
        now = datetime.now(UTC).isoformat()
        self.conn.execute("DELETE FROM hospital_service_lines WHERE source_url = ?", (page.source_url,))
        for service in service_lines:
            self.conn.execute(
                """
                INSERT INTO hospital_service_lines (
                    center, clinic_name, condition_terms, body, treatment_summary,
                    source_url, retrieved_at, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    service.center,
                    service.clinic_name,
                    ", ".join(service.condition_terms),
                    service.body,
                    service.treatment_summary,
                    service.source_url,
                    service.retrieved_at,
                    now,
                ),
            )

    def replace_staff_profiles(self, page: ExtractedPage, html: str) -> None:
        detail_urls = extract_staff_detail_links(html, page.source_url, self.allowed_domains)
        profiles = []
        for url in detail_urls:
            try:
                if self.sleep_seconds:
                    time.sleep(self.sleep_seconds)
                response = self.session.get(url, timeout=self.timeout_seconds)
                response.raise_for_status()
                retrieved_at = datetime.now(UTC).isoformat()
                profile = parse_staff_profile(response.text, url, retrieved_at)
                if profile is not None:
                    profiles.append(profile)
            except Exception:
                continue
        now = datetime.now(UTC).isoformat()
        if is_base_staff_page(page.source_url):
            self.conn.execute("DELETE FROM hospital_staff_profiles WHERE source_url LIKE ?", ("%/staff/%",))
        else:
            for url in detail_urls:
                self.conn.execute("DELETE FROM hospital_staff_profiles WHERE source_url = ?", (url,))
        for profile in profiles:
            self.conn.execute(
                """
                INSERT INTO hospital_staff_profiles (
                    doctor_name, center, department, room, phone, specialty_terms, profile_text,
                    source_url, retrieved_at, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile.doctor_name,
                    profile.center,
                    profile.department,
                    profile.room,
                    profile.phone,
                    ", ".join(profile.specialty_terms),
                    profile.profile_text,
                    profile.source_url,
                    profile.retrieved_at,
                    now,
                ),
            )

    def replace_fee_items(self, page: ExtractedPage, html: str) -> None:
        fee_items = parse_fee_items(html, page.source_url, page.retrieved_at)
        now = datetime.now(UTC).isoformat()
        self.conn.execute("DELETE FROM hospital_fee_items WHERE source_url = ?", (page.source_url,))
        for item in fee_items:
            self.conn.execute(
                """
                INSERT INTO hospital_fee_items (
                    category, subcategory, code, item_name, price_text, min_price, max_price,
                    note, source_url, retrieved_at, needs_review, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.category,
                    item.subcategory,
                    item.code,
                    item.item_name,
                    item.price_text,
                    item.min_price,
                    item.max_price,
                    item.note,
                    item.source_url,
                    item.retrieved_at,
                    1 if item.needs_review else 0,
                    now,
                ),
            )

    def log(self, source: HospitalSource, status: str, status_code: int | None, error: str | None) -> None:
        self.conn.execute(
            """
            INSERT INTO ingestion_logs (source_id, source_url, status, status_code, error, retrieved_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (source.id, source.url, status, status_code, error, datetime.now(UTC).isoformat()),
        )


def is_base_staff_page(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.path.rstrip("/") == "/staff" and not parsed.query
