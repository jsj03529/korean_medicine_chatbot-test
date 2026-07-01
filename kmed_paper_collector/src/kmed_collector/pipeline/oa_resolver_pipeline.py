from __future__ import annotations

import logging
from dataclasses import dataclass

from kmed_collector.clients.europepmc_client import EuropePmcClient
from kmed_collector.clients.unpaywall_client import UnpaywallClient
from kmed_collector.storage.repository import PaperRepository

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OaResolverResult:
    checked_count: int
    open_access_count: int
    europe_pmc_count: int
    unpaywall_count: int


class OaResolverPipeline:
    def __init__(
        self,
        repository: PaperRepository,
        europe_pmc_client: EuropePmcClient,
        unpaywall_client: UnpaywallClient | None = None,
    ) -> None:
        self.repository = repository
        self.europe_pmc_client = europe_pmc_client
        self.unpaywall_client = unpaywall_client

    def run(self, only_scie: bool = False, limit: int | None = None) -> OaResolverResult:
        papers = self.repository.list_papers_for_oa_resolution(only_scie=only_scie, limit=limit)
        checked_count = 0
        open_access_count = 0
        europe_pmc_count = 0
        unpaywall_count = 0

        for paper in papers:
            checked_count += 1
            logger.info("Resolving OA locations paper_id=%s", paper.id)

            europe_locations = self.europe_pmc_client.resolve_oa(paper)
            if europe_locations:
                europe_pmc_count += len(europe_locations)
                self.repository.replace_oa_locations(paper.id, "europe_pmc", europe_locations)

            if self.unpaywall_client is not None and paper.doi:
                unpaywall_locations = self.unpaywall_client.resolve_oa(paper.doi)
                if unpaywall_locations:
                    unpaywall_count += len(unpaywall_locations)
                    self.repository.replace_oa_locations(paper.id, "unpaywall", unpaywall_locations)

            self.repository.update_paper_oa_summary(paper.id)
            row = self.repository.conn.execute(
                "SELECT is_open_access FROM papers WHERE id = ?",
                (paper.id,),
            ).fetchone()
            if row and row["is_open_access"]:
                open_access_count += 1

        self.repository.save_api_logs(self.europe_pmc_client.api_logs)
        self.europe_pmc_client.api_logs.clear()
        if self.unpaywall_client is not None:
            self.repository.save_api_logs(self.unpaywall_client.api_logs)
            self.unpaywall_client.api_logs.clear()

        return OaResolverResult(
            checked_count=checked_count,
            open_access_count=open_access_count,
            europe_pmc_count=europe_pmc_count,
            unpaywall_count=unpaywall_count,
        )
