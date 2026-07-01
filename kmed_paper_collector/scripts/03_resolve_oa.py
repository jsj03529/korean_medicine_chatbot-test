from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from kmed_collector.clients.europepmc_client import EuropePmcClient
from kmed_collector.clients.unpaywall_client import UnpaywallClient
from kmed_collector.config import load_settings
from kmed_collector.logger import configure_logging
from kmed_collector.pipeline.oa_resolver_pipeline import OaResolverPipeline
from kmed_collector.storage.database import connect
from kmed_collector.storage.repository import PaperRepository


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resolve Open Access locations for saved papers.")
    parser.add_argument("--only-scie", action="store_true", help="Resolve only papers marked as SCIE.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum papers to resolve.")
    parser.add_argument(
        "--skip-unpaywall",
        action="store_true",
        help="Use Europe PMC only, even if UNPAYWALL_EMAIL is configured.",
    )
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    settings = load_settings(PROJECT_ROOT)

    conn = connect(settings.database_url, PROJECT_ROOT)
    repository = PaperRepository(conn)
    repository.initialize_schema()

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

    pipeline = OaResolverPipeline(
        repository=repository,
        europe_pmc_client=europe_pmc_client,
        unpaywall_client=unpaywall_client,
    )
    result = pipeline.run(only_scie=args.only_scie, limit=args.limit)
    print(
        "oa_resolution_complete "
        f"checked={result.checked_count} "
        f"open_access={result.open_access_count} "
        f"europe_pmc_locations={result.europe_pmc_count} "
        f"unpaywall_locations={result.unpaywall_count}"
    )
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
