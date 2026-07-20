import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.agents.tree_researcher import DepthFirstTreeResearcher
from src.research_tree import CrossLink, PaperNode, ResearchTree, TreeEdge
from src.tree_evidence import TreeEvidenceRouter


class FakeDatabase:
    def __init__(self):
        self.papers = {
            "root": {"id": "root", "title": "Foundation Method", "abs": "A foundation method with a bottleneck.", "date": "2020-01-01"},
            "old": {"id": "old", "title": "Older Similar Work", "abs": "Topically similar but earlier.", "date": "2019-01-01"},
            "a": {"id": "a", "title": "Solution A", "abs": "A direct solution using mechanism A.", "date": "2021-01-01"},
            "b": {"id": "b", "title": "Solution B", "abs": "A direct solution using mechanism B.", "date": "2021-06-01"},
            "c": {"id": "c", "title": "Deep Solution A2", "abs": "A deeper response to A.", "date": "2022-01-01"},
            "d": {"id": "d", "title": "Deep Solution B2", "abs": "A deeper response to B.", "date": "2022-06-01"},
        }
        self.query_results = {
            "solve-root": [("old", 0.99), ("a", 0.90), ("b", 0.80)],
            "solve-a": [("c", 0.90)],
            "solve-b": [("d", 0.90)],
            "solve-c": [],
            "solve-d": [],
        }

    def get_paper_info_from_ids(self, ids):
        return [self.papers[paper_id] for paper_id in ids if paper_id in self.papers]

    def get_title_from_ids(self, ids):
        return [self.papers[paper_id]["title"] for paper_id in ids]

    def get_date_from_ids(self, ids):
        return [self.papers[paper_id]["date"] for paper_id in ids]

    def get_ids_with_scores_from_queries(self, queries, num, shuffle=False):
        return [self.query_results.get(query, [])[:num] for query in queries]

    def rank_texts_by_query(self, query, texts, num=None):
        # Make the path containing B most relevant for a B query.
        scores = [(index, 1.0 if "Solution B" in text and "B" in query else 0.1) for index, text in enumerate(texts)]
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:num]

    def rank_ids_by_query(self, query, candidate_ids, num=None):
        result = list(candidate_ids)
        return result if num is None else result[:num]


class CountingEmbeddingModel:
    def __init__(self):
        self.calls = []

    def encode(self, texts, show_progress_bar=False):
        del show_progress_bar
        batch = list(texts)
        self.calls.append(batch)
        vectors = []
        for text in batch:
            lowered = text.lower()
            vectors.append(
                [
                    float(
                        "a trajectory" in lowered
                        or "solution a" in lowered
                    ),
                    float(
                        "b trajectory" in lowered
                        or "solution b" in lowered
                    ),
                    0.01,
                ]
            )
        return np.asarray(vectors, dtype="float32")


class BatchRouterDatabase(FakeDatabase):
    def __init__(self):
        super().__init__()
        self.embedding_model = CountingEmbeddingModel()


class FakeModel:
    def chat(self, prompt, temperature=0):
        if "Identify ONE" in prompt:
            title = prompt.split("Title: ", 1)[1].split("\n", 1)[0]
            query = {
                "Foundation Method": "solve-root",
                "Solution A": "solve-a",
                "Solution B": "solve-b",
                "Deep Solution A2": "solve-c",
                "Deep Solution B2": "solve-d",
            }[title]
            return json.dumps({"limitation": f"limitation of {title}", "evidence": "toy evidence", "queries": [query]})
        if "Select at most" in prompt:
            candidates = json.loads(prompt.split("Candidate later papers:\n", 1)[1].split("\n\nSelect at most", 1)[0])
            return json.dumps(
                {
                    "solutions": [
                        {"paper_id": item["paper_id"], "score": 0.9, "rationale": f"responds with {item['title']}"}
                        for item in candidates
                    ]
                }
            )
        raise AssertionError("Unexpected prompt")


class RejectingModel(FakeModel):
    def chat(self, prompt, temperature=0):
        if "Select at most" in prompt:
            return json.dumps({"solutions": []})
        return super().chat(prompt, temperature)


class RootMetricDatabase(FakeDatabase):
    def __init__(self):
        super().__init__()
        self.papers = {}
        for index in range(10):
            paper_id = f"recent-{index}"
            self.papers[paper_id] = {
                "id": paper_id,
                "title": f"Recent Narrow Method {index}",
                "abs": "A recent but shallow candidate.",
                "date": "2024-01-01",
            }
        self.papers["foundation"] = {
            "id": "foundation",
            "title": "Foundational Vision Method",
            "abs": "A central early method with many later developments.",
            "date": "2020-01-01",
        }
        self.papers["alternative"] = {
            "id": "alternative",
            "title": "Alternative Early Architecture",
            "abs": "A distinct early architecture with later developments.",
            "date": "2021-01-01",
        }
        self.papers["survey"] = {
            "id": "survey",
            "title": "A Survey of Vision Methods",
            "abs": "A review rather than a method paper.",
            "date": "2019-01-01",
        }

    def get_root_candidate_signals(self, topic, candidate_ids, similarity_threshold=0.45):
        signals = {}
        for paper_id in candidate_ids:
            if paper_id == "foundation":
                relevance, future = 0.90, 1.0
            elif paper_id == "alternative":
                relevance, future = 0.85, 0.8
            elif paper_id == "survey":
                relevance, future = 0.95, 1.0
            else:
                relevance, future = 1.0, 0.0
            signals[paper_id] = {
                "topic_relevance_raw": relevance,
                "topic_relevance": relevance,
                "future_support_raw": future,
                "future_support": future,
                "similarities": {
                    other_id: (1.0 if other_id == paper_id else 0.1)
                    for other_id in candidate_ids
                },
            }
        return signals


class ResearchTreeTest(unittest.TestCase):
    def test_tree_round_trip_and_invariants(self):
        tree = ResearchTree("topic", max_depth=2, branch_width=2, node_budget=3)
        tree.add_root(PaperNode("r", "Root"))
        tree.add_child(
            "r",
            PaperNode("c", "Child"),
            TreeEdge("r", "c", limitation="specific limitation", verified=True),
        )
        tree.add_supporting_node(PaperNode("s", "Supporting Paper"))
        tree.add_cross_link(CrossLink("s", "c", relation_type="comparison", relation_score=0.8))
        self.assertEqual([], tree.validate())
        restored = ResearchTree.from_dict(tree.to_dict())
        self.assertEqual(["r", "c"], restored.paper_ids())
        self.assertEqual([["r", "c"]], restored.root_to_leaf_paths())
        self.assertEqual(1, len(restored.cross_links))
        self.assertEqual(["r", "c", "s"], restored.evidence_paper_ids())
        with self.assertRaises(ValueError):
            tree.add_child("r", PaperNode("c", "Duplicate"), TreeEdge("r", "c", "x"))

    def test_depth_first_retrieval_temporal_filter_and_budget(self):
        researcher = DepthFirstTreeResearcher(FakeModel(), FakeDatabase())
        tree = researcher.build(
            "toy topic",
            seed_ids=["root"],
            root_num=1,
            max_depth=2,
            branch_width=2,
            node_budget=5,
            candidate_multiplier=2,
        )
        self.assertEqual(["root", "a", "c", "b", "d"], tree.expansion_trace)
        self.assertNotIn("old", tree.nodes)
        self.assertEqual(5, len(tree.nodes))
        self.assertEqual(2, tree.stats()["max_observed_depth"])
        self.assertEqual([], tree.validate())
        self.assertTrue(all(edge.verified for edge in tree.edges))

    def test_path_router_keeps_a_complete_trajectory(self):
        researcher = DepthFirstTreeResearcher(FakeModel(), FakeDatabase())
        tree = researcher.build(
            "toy topic",
            seed_ids=["root"],
            root_num=1,
            max_depth=2,
            branch_width=2,
            node_budget=5,
        )
        router = TreeEvidenceRouter(tree, researcher.db, path_count=1)
        self.assertEqual(["root", "b", "d"], router.select("B trajectory", 3))

    def test_path_router_adds_only_direct_cross_link_evidence(self):
        researcher = DepthFirstTreeResearcher(FakeModel(), FakeDatabase())
        tree = researcher.build(
            "toy topic",
            seed_ids=["root"],
            root_num=1,
            max_depth=2,
            branch_width=2,
            node_budget=5,
        )
        tree.add_cross_link(
            CrossLink(
                source_id="b",
                target_id="c",
                relation_type="secondary_influence",
                relation_score=0.8,
            )
        )
        router = TreeEvidenceRouter(
            tree, researcher.db, path_count=1, max_papers=4, cross_link_papers=1
        )
        self.assertEqual(["root", "a", "c", "b"], router.select("A trajectory", 4))

    def test_path_router_batches_documents_and_queries_once(self):
        db = BatchRouterDatabase()
        researcher = DepthFirstTreeResearcher(FakeModel(), db)
        tree = researcher.build(
            "toy topic",
            seed_ids=["root"],
            root_num=1,
            max_depth=2,
            branch_width=2,
            node_budget=5,
        )
        router = TreeEvidenceRouter(tree, db, path_count=1)

        routed = router.select_many(["A trajectory", "B trajectory"], 3)

        self.assertEqual(
            routed,
            [["root", "a", "c"], ["root", "b", "d"]],
        )
        self.assertEqual(len(db.embedding_model.calls), 2)
        self.assertTrue(
            all(
                text.startswith("search_document: ")
                for text in db.embedding_model.calls[0]
            )
        )
        self.assertTrue(
            all(
                text.startswith("search_query: ")
                for text in db.embedding_model.calls[1]
            )
        )

    def test_valid_rejection_does_not_create_a_fallback_edge(self):
        researcher = DepthFirstTreeResearcher(RejectingModel(), FakeDatabase())
        tree = researcher.build(
            "toy topic",
            seed_ids=["root"],
            root_num=1,
            max_depth=2,
            branch_width=2,
            node_budget=5,
        )
        self.assertEqual(["root"], tree.paper_ids())
        self.assertEqual("no_solution", tree.nodes["root"].expansion_status)

    def test_hybrid_root_selector_uses_full_pool_and_temporal_headroom(self):
        db = RootMetricDatabase()
        seed_ids = [f"recent-{index}" for index in range(10)] + [
            "foundation",
            "alternative",
            "survey",
        ]
        tree = DepthFirstTreeResearcher(FakeModel(), db).build(
            "vision methods",
            seed_ids=seed_ids,
            root_num=2,
            max_depth=0,
            branch_width=1,
            node_budget=2,
        )
        self.assertEqual(["foundation", "alternative"], tree.root_ids)
        metadata = tree.nodes["foundation"].root_selection
        self.assertEqual("time_constrained_evolutionary_mmr", metadata["strategy"])
        self.assertEqual(10, metadata["anchor_rank"])
        self.assertTrue(metadata["temporally_eligible"])
        self.assertNotIn("survey", tree.root_ids)

    def test_artifacts_are_human_and_machine_readable(self):
        tree = ResearchTree("topic", max_depth=1, branch_width=1, node_budget=2)
        tree.add_root(PaperNode("r", "Root"))
        tree.add_child("r", PaperNode("c", "Child"), TreeEdge("r", "c", "bottleneck"))
        with tempfile.TemporaryDirectory() as directory:
            paths = tree.write_artifacts(directory, "demo")
            payload = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
            self.assertEqual("topic", payload["topic"])
            self.assertIn("cross_links", payload)
            self.assertIn("Research tree", Path(paths["markdown"]).read_text(encoding="utf-8"))
            self.assertIn("flowchart TD", Path(paths["mermaid"]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
