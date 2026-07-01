from __future__ import annotations

from admission_chatbot.text import chunk_text, html_to_text


def test_html_to_text_removes_scripts_and_extracts_content() -> None:
    title, text = html_to_text(
        """
        <html><head><title>병원 안내</title><script>bad()</script></head>
        <body><h1>입원안내</h1><p>외래 진료 후 입원 처방이 필요합니다.</p></body></html>
        """
    )

    assert title == "병원 안내"
    assert "입원안내" in text
    assert "외래 진료 후 입원 처방" in text
    assert "bad" not in text


def test_html_to_text_prefers_skip_content() -> None:
    _, text = html_to_text(
        """
        <html><body>
        <nav>메뉴 진료안내 비급여</nav>
        <div id="skip-content"><div class="content"><h2>본문 제목</h2><p>환자 안내 본문입니다.</p></div></div>
        <footer>주소와 저작권</footer>
        </body></html>
        """
    )

    assert "본문 제목" in text
    assert "환자 안내 본문" in text
    assert "메뉴" not in text
    assert "저작권" not in text


def test_chunk_text_keeps_boundaries() -> None:
    text = "a" * 1000 + "\n" + "b" * 1000

    chunks = chunk_text(text, max_chars=1200, overlap=50)

    assert len(chunks) == 2
    assert chunks[0].chunk_index == 0
    assert chunks[1].char_start < chunks[0].char_end
