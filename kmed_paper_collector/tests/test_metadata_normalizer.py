from __future__ import annotations

from kmed_collector.parsing.metadata_normalizer import parse_pubmed_articles


PUBMED_XML = """\
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>12345</PMID>
      <Article>
        <Journal>
          <ISSN IssnType="Print">0964-5284</ISSN>
          <ISSN IssnType="Electronic">1759-9873</ISSN>
          <JournalIssue>
            <PubDate><Year>2024</Year></PubDate>
          </JournalIssue>
          <Title>Acupuncture in Medicine</Title>
        </Journal>
        <ArticleTitle>Acupuncture trial &amp; outcomes</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">Background text.</AbstractText>
          <AbstractText Label="METHODS">Methods text.</AbstractText>
        </Abstract>
        <AuthorList>
          <Author><ForeName>Jane</ForeName><LastName>Kim</LastName></Author>
          <Author><CollectiveName>Study Group</CollectiveName></Author>
        </AuthorList>
        <PublicationTypeList>
          <PublicationType>Journal Article</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="doi">10.1000/Example.DOI</ArticleId>
        <ArticleId IdType="pmc">PMC123456</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
</PubmedArticleSet>
"""


def test_parse_pubmed_articles_handles_core_fields() -> None:
    records = parse_pubmed_articles(PUBMED_XML, topics=["acupuncture"])

    assert len(records) == 1
    record = records[0]
    assert record.doi == "10.1000/example.doi"
    assert record.pmid == "12345"
    assert record.pmcid == "PMC123456"
    assert record.title == "Acupuncture trial & outcomes"
    assert record.abstract == "BACKGROUND: Background text.\nMETHODS: Methods text."
    assert record.journal_title == "Acupuncture in Medicine"
    assert record.issn == "0964-5284"
    assert record.eissn == "1759-9873"
    assert record.publication_year == 2024
    assert record.article_type == "Journal Article"
    assert record.authors == ["Jane Kim", "Study Group"]
    assert record.topics == ["acupuncture"]


def test_parse_pubmed_articles_skips_records_without_identifiers() -> None:
    xml = """<PubmedArticleSet><PubmedArticle><MedlineCitation><Article><ArticleTitle>No IDs</ArticleTitle></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""

    assert parse_pubmed_articles(xml) == []
