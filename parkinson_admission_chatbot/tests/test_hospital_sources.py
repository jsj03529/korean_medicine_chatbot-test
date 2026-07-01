from __future__ import annotations

from pathlib import Path

from admission_chatbot.hospital_ingest import load_hospital_sources


def test_load_hospital_sources() -> None:
    allowed_domains, sources = load_hospital_sources(Path("configs/hospital_sources.yaml"))

    assert "www.djuds.or.kr" in allowed_domains
    assert {source.id for source in sources} >= {"hours", "faq", "nonpay"}
    assert all(source.patient_answer_allowed for source in sources)
