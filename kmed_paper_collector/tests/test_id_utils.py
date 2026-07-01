from __future__ import annotations

import pytest

from kmed_collector.utils.id_utils import canonical_key, normalize_doi, normalize_pmcid, normalize_pmid


def test_normalize_identifiers() -> None:
    assert normalize_doi("https://doi.org/10.1234/ABC.") == "10.1234/abc"
    assert normalize_doi("doi: 10.5555/Test") == "10.5555/test"
    assert normalize_pmid("PMID: 123456") == "123456"
    assert normalize_pmcid("123456") == "PMC123456"


def test_canonical_key_priority() -> None:
    assert canonical_key("10.1/ABC", "123", "PMC1") == ("doi", "10.1/abc")
    assert canonical_key(None, "123", "PMC1") == ("pmid", "123")
    assert canonical_key(None, None, "PMC1") == ("pmcid", "PMC1")


def test_canonical_key_requires_identifier() -> None:
    with pytest.raises(ValueError):
        canonical_key(None, None, None)
