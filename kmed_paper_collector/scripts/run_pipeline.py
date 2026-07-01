from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from kmed_collector.clients.pubmed_client import PubMedClient
from kmed_collector.clients.europepmc_client import EuropePmcClient
from kmed_collector.clients.unpaywall_client import UnpaywallClient
from kmed_collector.config import load_settings
from kmed_collector.logger import configure_logging
from kmed_collector.pipeline.oa_resolver_pipeline import OaResolverPipeline
from kmed_collector.pipeline.scie_filter_pipeline import CsvJournalIndexChecker, ScieFilterPipeline
from kmed_collector.pipeline.search_pipeline import SearchPipeline, load_topics
from kmed_collector.storage.database import connect
from kmed_collector.storage.repository import PaperRepository


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Phase 1 metadata collection pipeline.")
    parser.add_argument("--topic", default="all", help="Topic name from configs/topics.yaml or 'all'.")
    parser.add_argument("--mindate", default=None)
    parser.add_argument("--maxdate", default=None)
    parser.add_argument("--retmax", type=int, default=100)
    parser.add_argument("--oa-only", action="store_true")
    parser.add_argument("--filter-scie", action="store_true", help="Run Phase 3 SCIE whitelist filtering after search.")
    parser.add_argument(
        "--scie-csv",
        default="configs/scie_journals_sample.csv",
        help="CSV with journal_title,issn,eissn,index columns.",
    )
    parser.add_argument("--resolve-oa", action="store_true", help="Run Phase 2 OA location resolution after search.")
    parser.add_argument("--skip-unpaywall", action="store_true", help="Use Europe PMC only for OA resolution.")
    parser.add_argument("--only-scie", action="store_true", help="Accepted for future compatibility; ignored in Phase 1.")
    parser.add_argument(
        "--download-fulltext",
        action="store_true",
        help="Accepted for future compatibility; ignored in Phase 1.",
    )
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    if args.only_scie and not args.resolve_oa:
        print("Phase note: --only-scie has no effect unless --resolve-oa is used.")
    if args.download_fulltext:
        print("Phase 1 note: --download-fulltext is ignored because full-text download is not implemented yet.")

    settings = load_settings(PROJECT_ROOT)
    settings.require_ncbi_email()

    topics = load_topics(PROJECT_ROOT / "configs" / "topics.yaml")
    if args.topic == "all":
        selected_topics = list(topics.values())
    else:
        selected_topics = [topics[args.topic]]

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

    total_saved = 0
    for topic in selected_topics:
        result = pipeline.run_topic(
            topic=topic,
            retmax=args.retmax,
            mindate=args.mindate,
            maxdate=args.maxdate,
            oa_only=args.oa_only,
        )
        total_saved += result.saved_count
        print(f"topic={result.topic} pmids={result.pmid_count} saved={result.saved_count}")

    if args.filter_scie:
        scie_csv = Path(args.scie_csv)
        if not scie_csv.is_absolute():
            scie_csv = PROJECT_ROOT / scie_csv
        checker = CsvJournalIndexChecker.from_csv(scie_csv)
        scie_result = ScieFilterPipeline(repository=repository, checker=checker).run()
        print(
            "phase3_scie_complete "
            f"checked={scie_result.checked_count} "
            f"matched={scie_result.matched_count} "
            f"not_matched={scie_result.not_matched_count} "
            f"missing_issn={scie_result.missing_issn_count} "
            f"ambiguous={scie_result.ambiguous_count}"
        )

    if args.resolve_oa:
        europe_pmc_client = EuropePmcClient(
            sleep_seconds=settings.request_sleep_seconds,
            max_retries=settings.max_retries,
        )
        unpaywall_client = None
        if not args.skip_unpaywall and settings.unpaywall_email:
            unpaywall_client = UnpaywallClient(
                email=settings.unpaywall_email,
                sleep_seconds=settings.request_sleep_seconds,
                max_retries=settings.max_retries,
            )
        elif not args.skip_unpaywall:
            print("UNPAYWALL_EMAIL is not set; skipping Unpaywall and using Europe PMC only.")
        oa_result = OaResolverPipeline(
            repository=repository,
            europe_pmc_client=europe_pmc_client,
            unpaywall_client=unpaywall_client,
        ).run(only_scie=args.only_scie)
        print(
            "phase2_oa_complete "
            f"checked={oa_result.checked_count} "
            f"open_access={oa_result.open_access_count} "
            f"europe_pmc_locations={oa_result.europe_pmc_count} "
            f"unpaywall_locations={oa_result.unpaywall_count}"
        )

    print(f"pipeline_complete saved={total_saved}")
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
