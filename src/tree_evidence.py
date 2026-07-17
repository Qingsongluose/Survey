"""Route each writing query to a small number of complete research-tree paths."""

from typing import List, Sequence, Tuple

from src.research_tree import ResearchTree


class TreeEvidenceRouter:
    """Select coherent root-to-leaf evidence instead of an unordered paper bag."""

    def __init__(
        self,
        tree: ResearchTree,
        db,
        path_count: int = 2,
        max_papers: int = 12,
        cross_link_papers: int = 2,
    ):
        self.tree = tree
        self.db = db
        self.path_count = max(1, path_count)
        self.max_papers = max(1, max_papers)
        self.cross_link_papers = max(0, cross_link_papers)
        self.paths = tree.root_to_leaf_paths()
        self.path_documents = [self._path_document(path) for path in self.paths]

    def _path_document(self, path: Sequence[str]) -> str:
        parts: List[str] = []
        for index, paper_id in enumerate(path):
            node = self.tree.nodes[paper_id]
            parts.extend([node.title, node.abstract[:500]])
            if index + 1 < len(path):
                edge = self.tree.edge(paper_id, path[index + 1])
                if edge:
                    parts.extend([edge.limitation, edge.rationale])
        return "\n".join(part for part in parts if part)

    def _rank_paths(self, query: str) -> List[Tuple[int, float]]:
        if not self.path_documents:
            return []
        if hasattr(self.db, "rank_texts_by_query"):
            return self.db.rank_texts_by_query(query, self.path_documents, num=len(self.path_documents))
        return [(index, float(len(self.paths[index]))) for index in range(len(self.paths))]

    def select(self, query: str, num: int) -> List[str]:
        num = min(num, self.max_papers)
        if num <= 0:
            return []
        selected: List[str] = []
        for path_index, _ in self._rank_paths(query)[: self.path_count]:
            for paper_id in self.paths[path_index]:
                if paper_id not in selected:
                    selected.append(paper_id)
                if len(selected) >= num:
                    return selected

        # Add only direct auxiliary neighbors of the selected primary paths.
        # Cross-links never trigger recursive graph expansion.
        auxiliary_added = 0
        ranked_links = sorted(self.tree.cross_links, key=lambda link: -link.relation_score)
        for link in ranked_links:
            related_id = None
            if link.target_id in selected and link.source_id not in selected:
                related_id = link.source_id
            elif link.source_id in selected and link.target_id not in selected:
                related_id = link.target_id
            if related_id:
                selected.append(related_id)
                auxiliary_added += 1
            if len(selected) >= num:
                return selected
            if auxiliary_added >= self.cross_link_papers:
                break

        pool = self.tree.paper_ids()
        if hasattr(self.db, "rank_ids_by_query"):
            ranked_pool = self.db.rank_ids_by_query(query, pool, num=len(pool))
        else:
            ranked_pool = pool
        for paper_id in ranked_pool:
            if paper_id not in selected:
                selected.append(paper_id)
            if len(selected) >= num:
                break
        return selected
