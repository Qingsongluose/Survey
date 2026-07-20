"""Connect online ResearchTree events to local ArticleStructureTree updates."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from src.article_structure_router import ArticleStructureRouter
from src.article_structure_tree import ArticleStructureTree


class OnlineArticleTreeUpdater:
    """Route new papers and regenerate only affected article leaves."""

    def __init__(
        self,
        db,
        subsection_match_threshold: float = 0.42,
        section_match_threshold: float = 0.35,
        match_margin: float = 0.02,
    ):
        self.db = db
        self.subsection_match_threshold = float(subsection_match_threshold)
        self.section_match_threshold = float(section_match_threshold)
        self.match_margin = max(0.0, float(match_margin))

    @staticmethod
    def _all_evidence_ids(tree: ArticleStructureTree) -> List[str]:
        return list(
            dict.fromkeys(
                evidence_id
                for node_id in tree.subsection_ids()
                for evidence_id in tree.nodes[node_id].evidence_ids
            )
        )

    def route(
        self,
        tree: ArticleStructureTree,
        paper_ids: Sequence[str],
    ) -> Tuple[List[Dict[str, object]], List[str]]:
        paper_ids = list(dict.fromkeys(str(paper_id) for paper_id in paper_ids))
        if not paper_ids:
            return [], []
        tree.begin_revision(
            reason="online_article_routing",
            targets=paper_ids,
        )
        router = ArticleStructureRouter(
            self.db,
            subsection_match_threshold=self.subsection_match_threshold,
            section_match_threshold=self.section_match_threshold,
            match_margin=self.match_margin,
        )
        existing_locations: Dict[str, List[str]] = {}
        for node_id in tree.subsection_ids():
            for evidence_id in tree.nodes[node_id].evidence_ids:
                existing_locations.setdefault(str(evidence_id), []).append(node_id)
        primary_locations = tree.primary_evidence_locations()

        routes: List[Dict[str, object]] = []
        for paper_id in paper_ids:
            primary_owner = primary_locations.get(str(paper_id))
            locations = (
                [primary_owner]
                if primary_owner
                else existing_locations.get(str(paper_id), [])
            )
            if not locations:
                routes.append(router.route_paper(tree, paper_id))
                continue
            if not primary_owner:
                # Trees created before the primary/supporting split are
                # migrated lazily. Keep all supporting evidence, but choose
                # one deterministic owner for online invalidation.
                primary_owner = locations[0]
                tree.claim_primary_evidence(primary_owner, [paper_id])
                locations = [primary_owner]
            info_rows = self.db.get_paper_info_from_ids([paper_id])
            title = (
                str(info_rows[0].get("title", ""))
                if info_rows and isinstance(info_rows[0], dict)
                else ""
            )
            for node_id in locations:
                # A version update should refresh the subsection that already
                # owns this evidence, rather than semantically moving it to a
                # different subsection and leaving stale prose behind.
                tree.attach_evidence(node_id, [paper_id])
                tree.mark_dirty([node_id])
                routes.append(
                    {
                        "paper_id": str(paper_id),
                        "paper_title": title,
                        "action": "existing_evidence_refresh",
                        "owner_mode": "primary",
                        "node_id": node_id,
                        "parent_id": tree.nodes[node_id].parent_id,
                        "best_subsection_score": 1.0,
                        "second_subsection_score": -1.0,
                        "best_section_score": 1.0,
                        "subsection_match_threshold": self.subsection_match_threshold,
                        "section_match_threshold": self.section_match_threshold,
                        "match_margin": self.match_margin,
                        "subsection_candidates": [],
                        "section_candidates": [],
                    }
                )
        target_ids = list(
            dict.fromkeys(str(route["node_id"]) for route in routes)
        )
        if tree.update_log:
            tree.update_log[-1]["targets"] = target_ids
        tree.generation_metadata["last_online_article_routes"] = routes
        return routes, target_ids

    def regenerate(
        self,
        tree: ArticleStructureTree,
        writer,
        topic: str,
        paper_ids: Sequence[str],
        research_pool_ids: Sequence[str],
        rag_num: int = 12,
        subsection_len: int = 700,
        saving_path: str = "./new_output",
        illustrator_agent=None,
        max_supporting_evidence_per_subsection: int = 3,
        max_supporting_evidence_owners: int = 4,
        evidence_strategy: str = "phase_aware",
    ) -> Dict[str, object]:
        routes, target_ids = self.route(tree, paper_ids)
        if not target_ids:
            return {
                "routes": routes,
                "target_node_ids": [],
                "writer_result": None,
                "evidence_ids": {},
            }

        forced_evidence: Dict[str, List[str]] = {}
        for route in routes:
            forced_evidence.setdefault(str(route["node_id"]), []).append(
                str(route["paper_id"])
            )
        forced_evidence = {
            node_id: list(dict.fromkeys(ids))
            for node_id, ids in forced_evidence.items()
        }
        result = writer.write(
            topic=topic,
            outline=tree.to_outline(),
            rag_num=int(rag_num),
            subsection_len=int(subsection_len),
            refining=True,
            reflection=True,
            saving_path=saving_path,
            illustrator_agent=illustrator_agent,
            max_supporting_evidence_per_subsection=(
                max_supporting_evidence_per_subsection
            ),
            max_supporting_evidence_owners=max_supporting_evidence_owners,
            evidence_strategy=evidence_strategy,
            pre_retrieved_ids=list(dict.fromkeys(research_pool_ids)),
            article_tree=tree,
            target_article_node_ids=target_ids,
            forced_article_evidence_ids=forced_evidence,
        )
        tree.generation_metadata["last_online_article_generation"] = {
            "target_node_ids": target_ids,
            "forced_evidence": forced_evidence,
            "rag_num": int(rag_num),
            "subsection_len": int(subsection_len),
        }
        return {
            "routes": routes,
            "target_node_ids": target_ids,
            "writer_result": result,
            "evidence_ids": forced_evidence,
        }

    def evidence_ids(self, tree: ArticleStructureTree) -> List[str]:
        return self._all_evidence_ids(tree)
