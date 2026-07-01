from __future__ import annotations

import pytest

from admission_chatbot.hospital_parsers import (
    extract_same_domain_links,
    parse_admin_sections,
    parse_faqs,
    parse_fee_items,
    parse_price,
)


def test_extract_same_domain_links_allows_only_allowed_hosts() -> None:
    links = extract_same_domain_links(
        """
        <a href="/faq?page=2">2</a>
        <a href="https://evil.example/a">bad</a>
        <a href="https://www.djuds.or.kr/content/hd">ok</a>
        """,
        "https://www.djuds.or.kr/faq",
        {"www.djuds.or.kr"},
    )

    assert "https://www.djuds.or.kr/faq?page=2" in links
    assert "https://www.djuds.or.kr/content/hd" in links
    assert all("evil.example" not in link for link in links)


def test_parse_faqs_from_collapse_blocks() -> None:
    faqs = parse_faqs(
        """
        <div id="skip-content"><div class="content">
          <div data-toggle="collapse" data-target="#a1">
            <h3><span>병원이용</span><span>당일 입원 가능한가요?</span></h3>
          </div>
          <div class="collapse" id="a1"><div>외래 진료 후 입원 처방을 받으면 당일 입원이 가능합니다.</div></div>
        </div></div>
        """,
        "https://www.djuds.or.kr/faq",
        "2026-06-28T00:00:00+00:00",
    )

    assert len(faqs) == 1
    assert faqs[0].category == "병원이용"
    assert faqs[0].question == "당일 입원 가능한가요?"
    assert "당일 입원이 가능" in faqs[0].answer


def test_parse_admin_sections_splits_heading_and_body() -> None:
    sections = parse_admin_sections(
        """
        <div id="skip-content"><div class="content">
          <h2>입원절차</h2><p>담당 진료교수로부터 입원 결정이 필요합니다.</p>
          <h2>퇴원절차</h2><p>퇴원예고제를 실시하고 있습니다.</p>
        </div></div>
        """,
        "admission_discharge",
        "https://www.djuds.or.kr/content/hd",
        "2026-06-28T00:00:00+00:00",
    )

    assert [section.section_title for section in sections] == ["입원절차", "퇴원절차"]
    assert "입원 결정" in sections[0].body


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("20,000", 20000), ("-", None), ("", None), ("100,000원", 100000)],
)
def test_parse_price(raw: str, expected: int | None) -> None:
    assert parse_price(raw) == expected


def test_parse_fee_items_marks_unparsed_price_for_review() -> None:
    items = parse_fee_items(
        """
        <div id="skip-content"><div class="content">
        <table>
          <tr><th>중분류</th><th>소분류</th><th>진료비용항목</th><th>항목별 가격정보(단위:원)</th></tr>
          <tr><th>코드</th><th>명칭</th><th>구분</th><th>비용</th><th>최저비용</th><th>최고비용</th></tr>
          <tr><td>검사료</td><td>경피온열검사</td><td>IRIS-XP-B</td><td>체열진단검사</td><td></td><td>20,000</td><td>-</td><td>-</td><td>부분</td><td>19.12.28</td></tr>
          <tr><td>기타</td><td>상담</td><td></td><td>검토필요항목</td><td></td><td>-</td><td>-</td><td>-</td><td>문의</td></tr>
        </table>
        </div></div>
        """,
        "https://www.djuds.or.kr/nonpay",
        "2026-06-28T00:00:00+00:00",
    )

    assert len(items) == 2
    assert items[0].item_name == "체열진단검사"
    assert items[0].min_price == 20000
    assert items[0].needs_review is False
    assert items[1].needs_review is True
