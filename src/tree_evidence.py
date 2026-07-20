"""Route each writing query to a small number of complete research-tree paths."""

import logging
from typing import List, Sequence, Tuple

import numpy as np

from src.research_tree import ResearchTree


logger = logging.getLogger("MESS")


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
        self.paper_pool = tree.paper_ids()
        self.paper_documents = [
            f"{tree.nodes[paper_id].title}\n{tree.nodes[paper_id].abstract[:500]}"
            for paper_id in self.paper_pool
        ]
        self._document_vectors = None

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

    def _select_from_rankings(
        self,
        ranked_path_indices: Sequence[int],
        ranked_pool: Sequence[str],
        num: int,
    ) -> List[str]:
        num = min(num, self.max_papers)
        if num <= 0:
            return []
        selected: List[str] = []
        for path_index in ranked_path_indices[: self.path_count]:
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

        for paper_id in ranked_pool:
            if paper_id not in selected:
                selected.append(paper_id)
            if len(selected) >= num:
                break
        return selected

    def select(self, query: str, num: int) -> List[str]:
        ranked_paths = [
            path_index for path_index, _ in self._rank_paths(query)
        ]
        if hasattr(self.db, "rank_ids_by_query"):
            ranked_pool = self.db.rank_ids_by_query(
                query, self.paper_pool, num=len(self.paper_pool)
            )
        else:
            ranked_pool = self.paper_pool
        return self._select_from_rankings(ranked_paths, ranked_pool, num)

    def select_many(
        self, queries: Sequence[str], num: int
    ) -> List[List[str]]:
        """Route many writing queries with one document and one query batch."""
        query_list = list(queries)
        if not query_list:
            return []
        embedding_model = getattr(self.db, "embedding_model", None)
        if embedding_model is None:
            return [self.select(query, num) for query in query_list]

        documents = self.path_documents + self.paper_documents
        if not documents:
            return [[] for _ in query_list]
        logger.info(
            "[Tree Evidence] Batch-encoding %d research documents "
            "and %d writing queries",
            len(documents),
            len(query_list),
        )
        if self._document_vectors is None:
            self._document_vectors = np.asarray(
                embedding_model.encode(
                    [
                        "search_document: " + document
                        for document in documents
                    ],
                    show_progress_bar=False,
                ),
                dtype="float32",
            )
        query_vectors = np.asarray(
            embedding_model.encode(
                ["search_query: " + query for query in query_list],
                show_progress_bar=False,
            ),
            dtype="float32",
        )
        document_norms = np.linalg.norm(self._document_vectors, axis=1)
        query_norms = np.linalg.norm(query_vectors, axis=1)
        denominator = np.maximum(
            query_norms[:, None] * document_norms[None, :], 1e-12
        )
        score_matrix = (
            np.matmul(query_vectors, self._document_vectors.T) / denominator
        )
        path_count = len(self.path_documents)
        results: List[List[str]] = []
        for scores in score_matrix:
            path_order = np.argsort(
                -scores[:path_count], kind="stable"
            ).tolist()
            paper_order = np.argsort(
                -scores[path_count:], kind="stable"
            ).tolist()
            ranked_pool = [
                self.paper_pool[int(index)] for index in paper_order
            ]
            results.append(
                self._select_from_rankings(path_order, ranked_pool, num)
            )
        return results
