from __future__ import annotations

from pathlib import Path

from kmed_collector.pipeline.search_pipeline import build_pubmed_query, load_topics


def test_load_topics_and_build_pubmed_query() -> None:
    topics = load_topics(Path("configs/topics.yaml"))
    query = build_pubmed_query(topics["acupuncture"])

    assert '"Acupuncture Therapy"[Mesh]' in query
    assert "acupuncture[tiab]" in query
    assert '"acupuncture therapy"[tiab]' in query
    assert '"journal article"[pt]' in query
