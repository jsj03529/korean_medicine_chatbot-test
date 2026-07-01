from __future__ import annotations

from kmed_collector.clients.europepmc_client import (
    build_europe_pmc_identifier_query,
    parse_europe_pmc_result,
)
from kmed_collector.clients.unpaywall_client import parse_unpaywall_response
from kmed_collector.storage.models import PaperForOaResolution


def test_europe_pmc_query_prefers_doi_then_pmid_then_pmcid() -> None:
    assert (
        build_europe_pmc_identifier_query(
            PaperForOaResolution(id=1, doi="10.1/abc", pmid="123", pmcid="PMC1", title="A")
        )
        == 'DOI:"10.1/abc"'
    )
    assert (
        build_europe_pmc_identifier_query(
            PaperForOaResolution(id=1, doi=None, pmid="123", pmcid="PMC1", title="A")
        )
        == "EXT_ID:123 AND SRC:MED"
    )
    assert (
        build_europe_pmc_identifier_query(
            PaperForOaResolution(id=1, doi=None, pmid=None, pmcid="PMC1", title="A")
        )
        == "PMCID:PMC1"
    )


def test_parse_europe_pmc_result_extracts_xml_and_pdf_urls() -> None:
    location = parse_europe_pmc_result(
        {
            "isOpenAccess": "Y",
            "license": "cc-by",
            "fullTextUrlList": {
                "fullTextUrl": [
                    {
                        "availabilityCode": "OA",
                        "documentStyle": "html",
                        "url": "https://example.org/article",
                    },
                    {
                        "availabilityCode": "OA",
                        "documentStyle": "xml",
                        "url": "https://example.org/article.xml",
                    },
                    {
                        "availabilityCode": "OA",
                        "documentStyle": "pdf",
                        "url": "https://example.org/article.pdf",
                    },
                ]
            },
        }
    )

    assert location.is_open_access is True
    assert location.license == "cc-by"
    assert location.landing_url == "https://example.org/article"
    assert location.xml_url == "https://example.org/article.xml"
    assert location.pdf_url == "https://example.org/article.pdf"


def test_parse_unpaywall_response_extracts_best_location() -> None:
    location = parse_unpaywall_response(
        {
            "is_oa": True,
            "oa_status": "gold",
            "best_oa_location": {
                "license": "cc-by",
                "url_for_landing_page": "https://example.org/landing",
                "url_for_pdf": "https://example.org/paper.pdf",
            },
        }
    )

    assert location.is_open_access is True
    assert location.oa_status == "gold"
    assert location.license == "cc-by"
    assert location.landing_url == "https://example.org/landing"
    assert location.pdf_url == "https://example.org/paper.pdf"
    assert location.xml_url is None
