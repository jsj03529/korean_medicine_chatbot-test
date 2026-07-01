from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from kmed_collector.clients.pubmed_client import PubMedClient
from kmed_collector.config import load_settings
from kmed_collector.logger import configure_logging
from kmed_collector.pipeline.search_pipeline import SearchPipeline, load_topics
from kmed_collector.storage.database import connect
from kmed_collector.storage.repository import PaperRepository


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search PubMed and save paper metadata.")
    parser.add_argument("--topic", required=True, help="Topic name from configs/topics.yaml or 'all'.")
    parser.add_argument("--mindate", default=None, help="Publication start year/date for PubMed pdat.")
    parser.add_argument("--maxdate", default=None, help="Publication end year/date for PubMed pdat.")
    parser.add_argument("--retmax", type=int, default=100, help="Maximum PMIDs per topic.")
    parser.add_argument("--oa-only", action="store_true", help="Add PubMed PMC open access filter.")
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    settings = load_settings(PROJECT_ROOT)
    settings.require_ncbi_email()

    topics = load_topics(PROJECT_ROOT / "configs" / "topics.yaml")
    selected_topics = list(topics.values()) if args.topic == "all" else [topics[args.topic]]

    conn = connect(settings.database_url, PROJECT_ROOT)
    repository = PaperRepository(conn)
    repository.initialize_schema()

    client = PubMedClient(
        email=settings.ncbi_email,
        tool_name=settings.ncbi_tool_name,
        api_key=settings.ncbi_api_key,
        sleep_seconds=settings.request_sleep_seconds,
        max_retries=settings.max_retries,
    )
    pipeline = SearchPipeline(client=client, repository=repository)

    for topic in selected_topics:
        result = pipeline.run_topic(
            topic=topic,
            retmax=args.retmax,
            mindate=args.mindate,
            maxdate=args.maxdate,
            oa_only=args.oa_only,
        )
        print(
            f"topic={result.topic} pmids={result.pmid_count} saved={result.saved_count}",
            flush=True,
        )
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
