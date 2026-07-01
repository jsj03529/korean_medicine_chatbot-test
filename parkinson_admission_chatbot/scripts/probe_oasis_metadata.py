from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from admission_chatbot.concept_dictionary import load_medical_concepts
from admission_chatbot.config import load_settings
from admission_chatbot.oasis_probe import (
    OasisBlockedError,
    OasisCredentialError,
    OasisProbeClient,
    OasisProbeConfig,
    add_schema_fit,
    load_oasis_probe_config,
    sleep_between_requests,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe OASIS article metadata without DB ingestion.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "oasis_probe.yaml")
    parser.add_argument("--query", action="append", default=[], help="Search query. Can be provided multiple times.")
    parser.add_argument("--limit", type=int, default=None, help="Total result limit override.")
    parser.add_argument("--output", type=Path, default=None, help="JSONL output path override.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    settings = load_settings(PROJECT_ROOT)
    config = load_oasis_probe_config(args.config)
    if config.login_required and (not settings.oasis_username or not settings.oasis_password):
        raise SystemExit("OASIS_USERNAME and OASIS_PASSWORD are required. Add them to .env before running OASIS probe.")

    if settings.oasis_base_url:
        config = OasisProbeConfig(**{**config.__dict__, "base_url": settings.oasis_base_url})
    queries = args.query or config.searches
    total_limit = args.limit if args.limit is not None else config.total_limit
    output_path = args.output or PROJECT_ROOT / config.output_path
    concepts = load_medical_concepts(PROJECT_ROOT / "configs" / "medical_concepts.yaml")
    client = OasisProbeClient(
        config=config,
        username=settings.oasis_username,
        password=settings.oasis_password,
        user_agent=settings.user_agent,
    )

    diagnostics: dict[str, object] = {"queries": queries, "output_path": str(output_path)}
    rows: list[dict] = []
    try:
        if config.login_required:
            diagnostics["login"] = client.login()
        else:
            diagnostics["login"] = "skipped_not_required_for_metadata_probe"
        seen_urls: set[str] = set()
        for query in queries:
            if len(rows) >= total_limit:
                break
            results = client.search(query, limit=config.per_query_limit)
            diagnostics.setdefault("search_counts", {})  # type: ignore[union-attr]
            diagnostics["search_counts"][query] = len(results)  # type: ignore[index]
            for result in results:
                if len(rows) >= total_limit:
                    break
                if result.detail_url in seen_urls:
                    continue
                seen_urls.add(result.detail_url)
                record = client.fetch_metadata(result)
                rows.append(add_schema_fit(record, concepts))
                sleep_between_requests(config.sleep_seconds)
            sleep_between_requests(config.sleep_seconds)
    except (OasisCredentialError, OasisBlockedError) as exc:
        diagnostics["error"] = str(exc)
        print(json.dumps(diagnostics, ensure_ascii=False, indent=2))
        return 2
    except Exception as exc:
        diagnostics["error"] = str(exc)
        diagnostics["error_type"] = exc.__class__.__name__
        print(json.dumps(diagnostics, ensure_ascii=False, indent=2))
        return 1

    write_jsonl(output_path, rows)
    diagnostics["stored_rows"] = len(rows)
    print(json.dumps(diagnostics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
