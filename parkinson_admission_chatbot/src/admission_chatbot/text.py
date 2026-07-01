from __future__ import annotations

import re

from bs4 import BeautifulSoup

from admission_chatbot.models import TextChunk


def html_to_text(html: str) -> tuple[str | None, str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    for tag in soup.select("nav, header, footer, .footer, #navbarNavDropdown, .nav-lnb, .visual"):
        tag.decompose()

    title = None
    if soup.title and soup.title.get_text(strip=True):
        title = normalize_whitespace(soup.title.get_text(" ", strip=True))

    root = select_content_root(soup)
    parts: list[str] = []
    for tag in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "th", "td", "caption"]):
        text = normalize_whitespace(tag.get_text(" ", strip=True))
        if text and len(text) > 1:
            parts.append(text)

    deduped: list[str] = []
    seen: set[str] = set()
    for part in parts:
        if part in seen:
            continue
        seen.add(part)
        deduped.append(part)

    return title, "\n".join(deduped)


def select_content_root(soup: BeautifulSoup):
    for selector in ("#skip-content .content", "#skip-content", ".content-wrap", ".sub-content"):
        node = soup.select_one(selector)
        if node is not None and len(node.get_text(" ", strip=True)) > 50:
            return node
    return soup.body or soup


def normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 120) -> list[TextChunk]:
    if not text:
        return []
    chunks: list[TextChunk] = []
    start = 0
    index = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = text.rfind("\n", start, end)
            if boundary > start + 200:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(TextChunk(chunk_index=index, text=chunk, char_start=start, char_end=end))
            index += 1
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks
