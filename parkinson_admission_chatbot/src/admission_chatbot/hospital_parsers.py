from __future__ import annotations

import re
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from admission_chatbot.models import (
    HospitalAdminSection,
    HospitalFaq,
    HospitalFeeItem,
    HospitalStaffSchedule,
)
from admission_chatbot.text import normalize_whitespace, select_content_root


def extract_same_domain_links(html: str, page_url: str, allowed_domains: set[str]) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links: list[str] = []
    seen: set[str] = set()
    for anchor in soup.select("a[href]"):
        href = anchor.get("href")
        if not href:
            continue
        url = urljoin(page_url, href)
        host = urlparse(url).netloc.lower()
        if host not in allowed_domains:
            continue
        if url in seen:
            continue
        seen.add(url)
        links.append(url)
    return links


def parse_faqs(html: str, source_url: str, retrieved_at: str) -> list[HospitalFaq]:
    soup = BeautifulSoup(html, "html.parser")
    root = select_content_root(soup)
    faqs: list[HospitalFaq] = []
    triggers = root.select("[data-toggle='collapse'][data-target]")
    for trigger in triggers:
        target = trigger.get("data-target", "")
        if not target.startswith("#"):
            continue
        collapse = root.select_one(target)
        if collapse is None:
            continue
        spans = trigger.select("h3 span")
        category = normalize_whitespace(spans[0].get_text(" ", strip=True)) if spans else None
        question_source = spans[-1] if spans else trigger
        question = normalize_whitespace(question_source.get_text(" ", strip=True))
        answer = normalize_whitespace(collapse.get_text(" ", strip=True))
        if question and answer:
            faqs.append(
                HospitalFaq(
                    category=category,
                    question=question,
                    answer=answer,
                    source_url=source_url,
                    retrieved_at=retrieved_at,
                )
            )
    return faqs


def parse_admin_sections(
    html: str,
    content_type: str,
    source_url: str,
    retrieved_at: str,
) -> list[HospitalAdminSection]:
    soup = BeautifulSoup(html, "html.parser")
    root = select_content_root(soup)
    headings = root.find_all(["h2", "h3", "h4"])
    sections: list[HospitalAdminSection] = []
    for heading in headings:
        title = normalize_whitespace(heading.get_text(" ", strip=True))
        if not title or title in {"게시물 검색"}:
            continue
        body_parts: list[str] = []
        for sibling in heading.find_next_siblings():
            if sibling.name in {"h2", "h3", "h4"}:
                break
            text = normalize_whitespace(sibling.get_text(" ", strip=True))
            if text:
                body_parts.append(text)
        body = "\n".join(body_parts).strip()
        if body:
            sections.append(
                HospitalAdminSection(
                    section_title=title,
                    body=body,
                    content_type=content_type,
                    source_url=source_url,
                    retrieved_at=retrieved_at,
                )
            )
    if not sections:
        title = infer_page_title(soup) or content_type
        body = normalize_whitespace(root.get_text(" ", strip=True))
        if body:
            sections.append(
                HospitalAdminSection(
                    section_title=title,
                    body=body,
                    content_type=content_type,
                    source_url=source_url,
                    retrieved_at=retrieved_at,
                )
            )
    return sections


def parse_staff_schedules(html: str, source_url: str, retrieved_at: str) -> list[HospitalStaffSchedule]:
    soup = BeautifulSoup(html, "html.parser")
    root = select_content_root(soup)
    unique_cards = root.select("div.mb-4.p-3.bg-white")
    if not unique_cards:
        unique_cards = []
        for link in root.select("a[href*='/staff/']"):
            card = link
            for _ in range(4):
                if card.parent is None:
                    break
                card = card.parent
                text = card.get_text(" ", strip=True)
                if "진료시간" in text and "교수" in text:
                    unique_cards.append(card)
                    break

    schedules: list[HospitalStaffSchedule] = []
    seen_doctors: set[str] = set()
    for card in unique_cards:
        text = normalize_whitespace(card.get_text(" ", strip=True))
        doctor = first_match(r"([가-힣]{2,4})\s*교수", text)
        if not doctor:
            continue
        doctor_name = f"{doctor} 교수"
        if doctor_name in seen_doctors:
            continue
        seen_doctors.add(doctor_name)
        center = first_match(r"([가-힣·/]+센터)", text)
        department = first_match(r"([가-힣]+과)\s*전문의", text)
        room = first_match(r"([가-힣]+과\s*\(\d+진료실\))", text)
        phone = first_match(r"(\d{2,3}-\d{3,4}-\d{4})", text)
        notice = None
        if "휴진" in text:
            notice = text[text.find("휴진") :].strip()
        schedule_text = extract_schedule_text(text)
        schedules.append(
            HospitalStaffSchedule(
                doctor_name=doctor_name,
                center=center,
                department=department,
                room=room,
                phone=phone,
                schedule_text=schedule_text,
                notice_text=notice,
                source_url=source_url,
                retrieved_at=retrieved_at,
            )
        )
    return schedules


def parse_fee_items(html: str, source_url: str, retrieved_at: str) -> list[HospitalFeeItem]:
    soup = BeautifulSoup(html, "html.parser")
    root = select_content_root(soup)
    items: list[HospitalFeeItem] = []
    current_category = infer_active_category(root)
    for table in root.select("table"):
        rows = [
            [normalize_whitespace(cell.get_text(" ", strip=True)) for cell in row.select("th,td")]
            for row in table.select("tr")
        ]
        for cells in rows:
            if len(cells) < 8 or cells[0] in {"중분류", "코드"}:
                continue
            category = cells[0] or current_category
            subcategory = cells[1] or None
            code = cells[2] or None
            item_name = cells[3] or cells[2] or ""
            if not item_name:
                continue
            prices = [parse_price(value) for value in cells[5:8]]
            numeric_prices = [value for value in prices if value is not None]
            note_parts = [value for value in cells[8:] if value]
            items.append(
                HospitalFeeItem(
                    category=category,
                    subcategory=subcategory,
                    code=code,
                    item_name=item_name,
                    price_text=" / ".join(value for value in cells[5:8] if value),
                    min_price=min(numeric_prices) if numeric_prices else None,
                    max_price=max(numeric_prices) if numeric_prices else None,
                    note=" / ".join(note_parts) or None,
                    source_url=source_url,
                    retrieved_at=retrieved_at,
                    needs_review=not numeric_prices,
                )
            )
    return items


def parse_price(value: str | None) -> int | None:
    if not value:
        return None
    cleaned = re.sub(r"[^0-9]", "", value)
    return int(cleaned) if cleaned else None


def first_match(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text)
    return match.group(1).strip() if match else None


def extract_schedule_text(text: str) -> str | None:
    marker = "진료시간 안내"
    if marker in text:
        value = text[text.find(marker) :].strip()
        if "진료변경/휴진 안내" in value:
            value = value[: value.find("진료변경/휴진 안내")].strip()
        return value
    marker = "진료시간"
    if marker in text:
        value = text[text.find(marker) :].strip()
        if "진료변경/휴진 안내" in value:
            value = value[: value.find("진료변경/휴진 안내")].strip()
        return value
    return None


def infer_page_title(soup: BeautifulSoup) -> str | None:
    if soup.title:
        return normalize_whitespace(soup.title.get_text(" ", strip=True)).split("|")[0].strip()
    return None


def infer_active_category(root) -> str | None:
    active = root.select_one("#bo_cate_on")
    if active:
        return normalize_whitespace(active.get_text(" ", strip=True))
    return None
