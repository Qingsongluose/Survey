"""One idempotent arXiv-to-ResearchTree update transaction."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Sequence

from src.online.models import CanonicalPaper, utc_now_iso


@dataclass
class CandidateDecision:
    work_id: str
    relevance_score: float
    accepted: bool


class SemanticCandidateFilter:
    """Filter fetched papers before vector/tree mutation."""

    def __init__(self, db, minimum_score: float = 0.45):
        self.db = db
        self.minimum_score = float(minimum_score)

    def filter(
        self, topic: str, papers: Sequence[CanonicalPaper]
    ) -> List[CandidateDecision]:
        if not papers:
            return []
        texts = [paper.document_text for paper in papers]
        ranked = self.db.rank_texts_by_query(topic, texts, num=len(texts))
        score_by_index = {
            int(index): float(score)
            for index, score in ranked
            if 0 <= int(index) < len(texts)
        }
        return [
            CandidateDecision(
                work_id=paper.work_id,
                relevance_score=score_by_index.get(index, -1.0),
                accepted=score_by_index.get(index, -1.0) >= self.minimum_score,
            )
            for index, paper in enumerate(papers)
        ]


class OnlineUpdatePipeline:
    """Coordinate discovery, state, delta embeddings, and tree insertion."""

    def __init__(
        self,
        source,
        state_store,
        delta_index,
        candidate_filter: SemanticCandidateFilter,
        tree_updater,
        online_database=None,
    ):
        self.source = source
        self.state_store = state_store
        self.delta_index = delta_index
        self.candidate_filter = candidate_filter
        self.tree_updater = tree_updater
        self.online_database = online_database

    @staticmethod
    def query_key(query: str) -> str:
        return hashlib.sha256(str(query).encode("utf-8")).hexdigest()[:20]

    def _since(
        self,
        query: str,
        explicit_since: Optional[datetime],
        initial_lookback_days: int,
        overlap_hours: int,
        now: datetime,
    ) -> datetime:
        if explicit_since is not None:
            if explicit_since.tzinfo is None:
                explicit_since = explicit_since.replace(tzinfo=timezone.utc)
            return explicit_since.astimezone(timezone.utc)
        state = self.state_store.get_sync_state("arxiv", self.query_key(query))
        if state:
            parsed = CanonicalPaper.parse_timestamp(str(state.get("watermark", "")))
            if parsed:
                return parsed - timedelta(hours=max(0, int(overlap_hours)))
        return now - timedelta(days=max(1, int(initial_lookback_days)))

    def run(
        self,
        tree,
        topic: str,
        query: str,
        explicit_since: Optional[datetime] = None,
        initial_lookback_days: int = 7,
        overlap_hours: int = 48,
        page_size: int = 100,
        max_pages: int = 5,
        dry_run: bool = False,
        commit_watermark: bool = True,
        now: Optional[datetime] = None,
    ) -> Dict[str, object]:
        run_started = now or datetime.now(timezone.utc)
        if run_started.tzinfo is None:
            run_started = run_started.replace(tzinfo=timezone.utc)
        since = self._since(
            query,
            explicit_since,
            initial_lookback_days,
            overlap_hours,
            run_started,
        )
        papers = self.source.discover(
            query=query,
            since=since,
            until=run_started,
            page_size=page_size,
            max_pages=max_pages,
        )
        decisions = self.candidate_filter.filter(topic, papers)
        accepted_ids = {
            decision.work_id for decision in decisions if decision.accepted
        }
        accepted_papers = [
            paper for paper in papers if paper.work_id in accepted_ids
        ]
        rejected_ids = [
            decision.work_id for decision in decisions if not decision.accepted
        ]
        summary: Dict[str, object] = {
            "started_at": run_started.isoformat(),
            "source": "arxiv",
            "topic": topic,
            "query": query,
            "query_key": self.query_key(query),
            "since": since.isoformat(),
            "discovered_count": len(papers),
            "accepted_count": len(accepted_papers),
            "accepted_paper_ids": [paper.work_id for paper in accepted_papers],
            "rejected_count": len(rejected_ids),
            "candidate_decisions": [
                {
                    "work_id": decision.work_id,
                    "relevance_score": decision.relevance_score,
                    "accepted": decision.accepted,
                }
                for decision in decisions
            ],
            "dry_run": bool(dry_run),
        }
        if dry_run:
            summary.update(
                {
                    "paper_upsert": {},
                    "delta_upsert": {},
                    "tree_routes": [],
                    "finished_at": utc_now_iso(),
                }
            )
            return summary

        had_committed_watermark = (
            self.state_store.get_sync_state(
                "arxiv", self.query_key(query)
            )
            is not None
        )
        paper_upsert = self.state_store.upsert_papers(papers)
        changed_paper_ids = (
            list(
                dict.fromkeys(
                    paper_upsert.inserted + paper_upsert.updated
                )
            )
            if had_committed_watermark
            else [paper.work_id for paper in accepted_papers]
        )
        self.state_store.set_status(accepted_ids, "accepted")
        self.state_store.set_status(rejected_ids, "rejected")
        delta_papers = [
            paper
            for paper in accepted_papers
            if not (
                self.online_database is not None
                and self.online_database.base_contains_exact_version(paper)
            )
        ]
        delta_upsert = self.delta_index.upsert(delta_papers)
        existing_tree_ids = (
            tree.evidence_paper_ids()
            if hasattr(tree, "evidence_paper_ids")
            else []
        )
        tree_paper_ids = [
            (
                self.online_database.preferred_paper_id(
                    paper, existing_tree_ids=existing_tree_ids
                )
                if self.online_database is not None
                else paper.work_id
            )
            for paper in accepted_papers
        ]
        tree_routes = self.tree_updater.update(
            tree, tree_paper_ids
        )
        self.state_store.set_status(
            [paper.work_id for paper in accepted_papers],
            "integrated",
        )
        if commit_watermark:
            self.state_store.set_sync_state(
                "arxiv",
                self.query_key(query),
                run_started.isoformat(),
                metadata={
                    "query": query,
                    "last_discovered_count": len(papers),
                    "last_accepted_count": len(accepted_papers),
                },
            )
        summary.update(
            {
                "paper_upsert": paper_upsert.to_dict(),
                "changed_paper_ids": changed_paper_ids,
                "delta_upsert": delta_upsert,
                "tree_paper_ids": tree_paper_ids,
                "tree_routes": tree_routes,
                "watermark_to_commit": (
                    run_started.isoformat() if not commit_watermark else None
                ),
                "finished_at": utc_now_iso(),
            }
        )
        return summary
