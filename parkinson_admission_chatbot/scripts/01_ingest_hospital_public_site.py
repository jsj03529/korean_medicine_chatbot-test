from __future__ import annotations

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from admission_chatbot.config import load_settings
from admission_chatbot.hospital_ingest import HospitalPublicSiteIngestor, load_hospital_sources
from admission_chatbot.storage import connect


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest configured public hospital website pages.")
    parser.add_argument(
        "--sources",
        default="configs/hospital_sources.yaml",
        help="Hospital source YAML path.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = load_settings(PROJECT_ROOT)
    source_path = Path(args.sources)
    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path
    allowed_domains, sources = load_hospital_sources(source_path)
    conn = connect(settings.database_url, PROJECT_ROOT)
    summary = HospitalPublicSiteIngestor(
        conn=conn,
        allowed_domains=allowed_domains,
        user_agent=settings.user_agent,
        sleep_seconds=settings.request_sleep_seconds,
    ).ingest_sources(sources)
    conn.close()
    print(
        "hospital_public_ingest_complete "
        f"fetched={summary['fetched']} "
        f"documents={summary['stored_documents']} "
        f"chunks={summary['stored_chunks']} "
        f"failed={summary['failed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
