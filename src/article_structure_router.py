"""Semantic routing of newly arrived papers into an article structure tree."""

from __future__ import annotations

import re
from typing import Dict, List, Sequence

from src.article_structure_tree import ArticleStructureTree


class ArticleStructureRouter:
    """Route papers to existing subsections or create a local new branch.

    Similarity is computed by the database's document/query embedding model.
    The decision is deterministic once the embedding model and thresholds are
    fixed, and every route records its candidate scores for auditability.
    """

    def __init__(
        self,
        db,
        subsection_match_threshold: float = 0.42,
        section_match_threshold: float = 0.35,
        match_margin: float = 0.02,
        profile_content_chars: int = 1200,
    ):
        self.db = db
        self.subsection_match_threshold = float(subsection_match_threshold)
        self.section_match_threshold = float(section_match_threshold)
        self.match_margin = max(0.0, float(match_margin))
        self.profile_content_chars = max(0, int(profile_content_chars))

    @staticmethod
    def _paper_text(info: Dict[str, object]) -> str:
        return "\n".join(
            [
                str(info.get("title", "")),
                str(info.get("abs", info.get("abstract", ""))),
            ]
        ).strip()

    def _subsection_profile(self, tree: ArticleStructureTree, node_id: str) -> str:
        node = tree.nodes[node_id]
        content = (node.content or "")[: self.profile_content_chars]
        return "\n".join([node.title, node.description, content]).strip()

    def _section_profile(self, tree: ArticleStructureTree, section_id: str) -> str:
        section = tree.nodes[section_id]
        child_text = [
            f"{tree.nodes[node_id].title}. {tree.nodes[node_id].description}"
            for node_id in tree.subsection_ids(section_id)
        ]
        return "\n".join(
            [section.title, section.description, *child_text]
        ).strip()

    @staticmethod
    def _ranked_candidates(
        db, query: str, ids: Sequence[str], profiles: Sequence[str]
    ) -> List[Dict[str, object]]:
        if not ids or not profiles:
            return []
        ranked = db.rank_texts_by_query(query, list(profiles), num=len(profiles))
        return [
            {
                "node_id": ids[index],
                "score": float(score),
            }
            for index, score in ranked
            if 0 <= int(index) < len(ids)
        ]

    def _new_subsection_title(self, paper_title: str) -> str:
        clean = re.sub(r"\s+", " ", str(paper_title or "New Evidence")).strip()
        words = clean.split()
        short = " ".join(words[:10]).rstrip(".,:;")
        return f"Emerging direction: {short or 'New Evidence'}"

    def route_paper(self, tree: ArticleStructureTree, paper_id: str) -> Dict[str, object]:
        infos = self.db.get_paper_info_from_ids([str(paper_id)])
        if not infos:
            raise ValueError(f"Paper not found in database: {paper_id}")
        info = infos[0]
        query = self._paper_text(info)
        subsection_ids = tree.subsection_ids()
        section_ids = tree.section_ids()
        subsection_profiles = [
            self._subsection_profile(tree, node_id) for node_id in subsection_ids
        ]
        section_profiles = [
            self._section_profile(tree, node_id) for node_id in section_ids
        ]
        subsection_candidates = self._ranked_candidates(
            self.db, query, subsection_ids, subsection_profiles
        )
        section_candidates = self._ranked_candidates(
            self.db, query, section_ids, section_profiles
        )
        best_subsection = subsection_candidates[0] if subsection_candidates else None
        second_score = (
            float(subsection_candidates[1]["score"])
            if len(subsection_candidates) > 1
            else -1.0
        )
        best_score = (
            float(best_subsection["score"]) if best_subsection is not None else -1.0
        )
        confident_match = (
            best_subsection is not None
            and best_score >= self.subsection_match_threshold
            and (
                len(subsection_candidates) == 1
                or best_score - second_score >= self.match_margin
            )
        )

        if confident_match:
            node_id = str(best_subsection["node_id"])
            tree.attach_evidence(node_id, [str(paper_id)])
            tree.claim_primary_evidence(node_id, [str(paper_id)])
            tree.mark_dirty([node_id])
            action = "matched_subsection"
            parent_id = tree.nodes[node_id].parent_id
        else:
            best_section = section_candidates[0] if section_candidates else None
            section_score = (
                float(best_section["score"]) if best_section is not None else -1.0
            )
            if best_section is not None and section_score >= self.section_match_threshold:
                parent_id = str(best_section["node_id"])
                action = "created_subsection"
            else:
                parent_id = tree.add_section(
                    title="Emerging research directions",
                    description=(
                        "New papers that do not yet match an established article section."
                    ),
                )
                action = "created_section_and_subsection"
            node_id = tree.add_subsection(
                parent_id,
                self._new_subsection_title(str(info.get("title", paper_id))),
                description=(
                    f"Analyze the contribution, limitation, and relation of "
                    f"{info.get('title', paper_id)}."
                ),
            )
            tree.attach_evidence(node_id, [str(paper_id)], replace=True)
            tree.claim_primary_evidence(node_id, [str(paper_id)])
            tree.mark_dirty([node_id])

        route = {
            "paper_id": str(paper_id),
            "paper_title": str(info.get("title", "")),
            "action": action,
            "node_id": node_id,
            "parent_id": parent_id,
            "best_subsection_score": best_score,
            "second_subsection_score": second_score,
            "best_section_score": (
                float(section_candidates[0]["score"])
                if section_candidates
                else -1.0
            ),
            "subsection_match_threshold": self.subsection_match_threshold,
            "section_match_threshold": self.section_match_threshold,
            "match_margin": self.match_margin,
            "subsection_candidates": subsection_candidates[:5],
            "section_candidates": section_candidates[:5],
        }
        return route

    def route_papers(
        self, tree: ArticleStructureTree, paper_ids: Sequence[str]
    ) -> List[Dict[str, object]]:
        return [self.route_paper(tree, str(paper_id)) for paper_id in paper_ids]
