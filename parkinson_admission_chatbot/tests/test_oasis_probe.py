from __future__ import annotations

from admission_chatbot.concept_dictionary import load_medical_concepts
from admission_chatbot.oasis_probe import (
    add_schema_fit,
    build_login_payload,
    parse_detail_metadata,
    parse_search_results,
)


def test_build_login_payload_extracts_hidden_fields_and_credentials() -> None:
    html = """
    <html><body>
      <form action="/login/process.do" method="post">
        <input type="hidden" name="csrf" value="token-1" />
        <input type="text" name="userId" />
        <input type="password" name="userPw" />
      </form>
    </body></html>
    """

    payload, action_url = build_login_payload(
        html,
        "https://oasis.kiom.re.kr/login/login.do",
        username="user",
        password="pass",
        username_field_candidates=["userId"],
        password_field_candidates=["userPw"],
    )

    assert action_url == "https://oasis.kiom.re.kr/login/process.do"
    assert payload == {"csrf": "token-1", "userId": "user", "userPw": "pass"}


def test_parse_search_results_extracts_same_domain_detail_links() -> None:
    html = """
    <html><body>
      <a href="/oasis/paper/detail.do?idx=123">파킨슨병 침 치료 연구</a>
      <a href="/notice/list.do">공지사항</a>
      <a href="javascript:detailView('paper', '456')">한약 임상 연구</a>
      <a href="https://example.com/paper/detail.do?idx=999">외부 상세</a>
    </body></html>
    """

    results = parse_search_results(
        html,
        base_url="https://oasis.kiom.re.kr/search/searchList.do?query=파킨슨",
        detail_link_patterns=["detail", "view"],
    )

    assert [result.oasis_id for result in results] == ["123", "456"]
    assert results[0].title == "파킨슨병 침 치료 연구"
    assert results[0].detail_url == "https://oasis.kiom.re.kr/oasis/paper/detail.do?idx=123"
    assert results[1].detail_url == "https://oasis.kiom.re.kr/oasis/paper/pdetailView.jsp?idx=456&srch_menu_nix=JI3a9m1H"


def test_parse_detail_metadata_extracts_article_fields() -> None:
    html = """
    <html><body>
      <table>
        <tr><th>제목</th><td>파킨슨병에 대한 침 치료 임상 연구</td></tr>
        <tr><th>저자</th><td>홍길동; 김철수</td></tr>
        <tr><th>학술지</th><td>대한한의학회지</td></tr>
        <tr><th>발행년도</th><td>2024</td></tr>
        <tr><th>초록</th><td>본 연구는 파킨슨병 환자에서 침 치료를 평가하였다.</td></tr>
        <tr><th>키워드</th><td>파킨슨; 침; 임상</td></tr>
        <tr><th>DOI</th><td>10.1234/km.2024.1</td></tr>
      </table>
      <a href="/download/file.pdf">PDF</a>
    </body></html>
    """

    record = parse_detail_metadata(html, detail_url="https://oasis.kiom.re.kr/paper/detail.do?idx=123")

    assert record.oasis_id == "123"
    assert record.title == "파킨슨병에 대한 침 치료 임상 연구"
    assert record.authors == ["홍길동", "김철수"]
    assert record.journal == "대한한의학회지"
    assert record.publication_year == 2024
    assert record.abstract == "본 연구는 파킨슨병 환자에서 침 치료를 평가하였다."
    assert record.keywords == ["파킨슨", "침", "임상"]
    assert record.doi == "10.1234/km.2024.1"
    assert record.pdf_url_present is True
    assert record.parse_warnings == []


def test_parse_detail_metadata_tolerates_missing_fields() -> None:
    html = "<html><body><h1>제목만 있는 논문</h1></body></html>"

    record = parse_detail_metadata(html, detail_url="https://oasis.kiom.re.kr/paper/detail.do?idx=999")

    assert record.title == "제목만 있는 논문"
    assert "missing_abstract" in record.parse_warnings
    assert "missing_journal" in record.parse_warnings
    assert "missing_publication_year" in record.parse_warnings


def test_oasis_schema_fit_defaults_to_review_required_without_ebm_metadata() -> None:
    record = parse_detail_metadata(
        """
        <table>
          <tr><th>제목</th><td>Parkinson disease acupuncture study</td></tr>
          <tr><th>초록</th><td>This article discusses acupuncture for Parkinson disease.</td></tr>
        </table>
        """,
        detail_url="https://oasis.kiom.re.kr/paper/detail.do?idx=123",
    )

    row = add_schema_fit(record, load_medical_concepts())

    assert row["proposed_evidence_card"]["study_type"] == "unknown"
    assert row["proposed_evidence_card"]["use_category"] == "review_required"
    assert row["proposed_evidence_card"]["quality_flags"] == ["source_has_no_ebm_metadata"]
    assert {"parkinson_disease", "acupuncture"} <= {match["concept_id"] for match in row["concept_matches"]}
