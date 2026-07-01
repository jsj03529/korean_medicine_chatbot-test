from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from kmed_collector.config import load_settings
from kmed_collector.logger import configure_logging
from kmed_collector.pipeline.scie_filter_pipeline import (
    CsvJournalIndexChecker,
    ScieFilterPipeline,
)
from kmed_collector.storage.database import connect
from kmed_collector.storage.repository import PaperRepository


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter saved papers by local SCI/SCIE journal whitelist.")
    parser.add_argument(
        "--scie-csv",
        default="configs/scie_journals_sample.csv",
        help="CSV with journal_title,issn,eissn,index columns.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Maximum papers to check.")
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    settings = load_settings(PROJECT_ROOT)
    scie_csv = Path(args.scie_csv)
    if not scie_csv.is_absolute():
        scie_csv = PROJECT_ROOT / scie_csv

    conn = connect(settings.database_url, PROJECT_ROOT)
    repository = PaperRepository(conn)
    repository.initialize_schema()
    checker = CsvJournalIndexChecker.from_csv(scie_csv)
    result = ScieFilterPipeline(repository=repository, checker=checker).run(limit=args.limit)
    print(
        "scie_filter_complete "
        f"checked={result.checked_count} "
        f"matched={result.matched_count} "
        f"not_matched={result.not_matched_count} "
        f"missing_issn={result.missing_issn_count} "
        f"ambiguous={result.ambiguous_count}"
    )
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
