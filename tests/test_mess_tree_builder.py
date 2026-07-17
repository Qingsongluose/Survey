import json
import unittest

from src.agents.tree_builder import EvolutionaryTreeBuilder


class BuilderDatabase:
    def __init__(self):
        rows = [
            ("r", "Root Method", "2020-01-01"),
            ("a", "First Improvement", "2021-01-01"),
            ("b", "Second Improvement", "2022-01-01"),
            ("old", "Older Work", "2019-01-01"),
            ("s", "Supporting Method", "2020-06-01"),
        ]
        self.papers = {
            paper_id: {"id": paper_id, "title": title, "abs": f"Abstract for {title}"}
            for paper_id, title, _ in rows
        }
        self.dates = {paper_id: date for paper_id, _, date in rows}

    def get_paper_info_from_ids(self, ids):
        return [self.papers[paper_id] for paper_id in ids if paper_id in self.papers]

    def get_date_from_ids(self, ids):
        return [self.dates.get(paper_id, "") for paper_id in ids]


class BuilderModel:
    def __init__(self, malformed=False):
        self.malformed = malformed

    def chat(self, prompt, temperature=0):
        if self.malformed:
            return "not json"
        return json.dumps(
            {
                "branches": [
                    {
                        "branch_name": "Main trajectory",
                        "nodes": [
                            {"paper_id": "r", "parent_id": None, "rationale": "root"},
                            {
                                "paper_id": "a",
                                "parent_id": "r",
                                "limitation": "root limitation",
                                "rationale": "first response",
                                "relation_score": 0.9,
                            },
                            {
                                "paper_id": "b",
                                "parent_id": "a",
                                "limitation": "a limitation",
                                "rationale": "second response",
                                "relation_score": 0.8,
                            },
                            {
                                "paper_id": "old",
                                "parent_id": "b",
                                "limitation": "time-reversed relation",
                                "rationale": "must be detached",
                            },
                        ],
                    },
                    {
                        "branch_name": "Duplicate branch",
                        "nodes": [
                            {"paper_id": "a", "parent_id": None},
                            {"paper_id": "invented", "parent_id": None},
                        ],
                    },
                ]
            }
        )


class CrossLinkBuilderModel:
    def chat(self, prompt, temperature=0):
        return json.dumps(
            {
                "branches": [
                    {
                        "branch_name": "Main trajectory",
                        "nodes": [
                            {"paper_id": "r", "parent_id": None},
                            {"paper_id": "a", "parent_id": "r", "relation_score": 0.9},
                            {"paper_id": "b", "parent_id": "a", "relation_score": 0.8},
                            {"paper_id": "old", "parent_id": None},
                        ],
                    }
                ],
                "cross_links": [
                    {
                        "source_id": "r",
                        "target_id": "b",
                        "relation_type": "merge_from",
                        "rationale": "b also builds directly on r",
                        "relation_score": 0.9,
                    },
                    {
                        "source_id": "old",
                        "target_id": "a",
                        "relation_type": "shared_mechanism",
                        "rationale": "a reuses an older mechanism",
                        "relation_score": 0.7,
                    },
                    {
                        "source_id": "b",
                        "target_id": "a",
                        "relation_type": "secondary_influence",
                        "relation_score": 0.95,
                    },
                    {
                        "source_id": "r",
                        "target_id": "a",
                        "relation_type": "secondary_influence",
                        "relation_score": 0.95,
                    },
                    {
                        "source_id": "old",
                        "target_id": "b",
                        "relation_type": "secondary_influence",
                        "relation_score": 0.2,
                    },
                    {
                        "source_id": "s",
                        "target_id": "b",
                        "relation_type": "secondary_influence",
                        "rationale": "an unselected paper contributes a secondary mechanism",
                        "relation_score": 0.8,
                    },
                ],
            }
        )


class MESSTreeBuilderTest(unittest.TestCase):
    def test_llm_branch_list_becomes_strict_temporal_tree(self):
        tree = EvolutionaryTreeBuilder(BuilderModel(), BuilderDatabase()).build(
            "topic", ["r", "a", "b", "old"], branch_num=2, max_depth=2, node_budget=4
        )
        self.assertEqual(["r", "old"], tree.root_ids)
        self.assertEqual([["r", "a", "b"], ["old"]], tree.root_to_leaf_paths())
        self.assertEqual([], tree.validate())
        self.assertEqual("mess_phase3_tree_builder", tree.construction_metadata["strategy"])
        self.assertEqual("llm", tree.construction_metadata["parse_status"])
        self.assertTrue(all(not edge.verified for edge in tree.edges))
        self.assertEqual(0.0, tree.stats()["causal_edge_support_ratio"])

    def test_malformed_json_uses_original_causal_edges(self):
        edges = [
            {"source": "r", "target": "a", "reason": "retrieval query"},
            {"source": "a", "target": "b", "reason": "next query"},
        ]
        tree = EvolutionaryTreeBuilder(BuilderModel(malformed=True), BuilderDatabase()).build(
            "topic", ["old", "r", "a", "b"], causal_edges=edges, max_depth=2, node_budget=3
        )
        self.assertEqual([["r", "a", "b"]], tree.root_to_leaf_paths())
        self.assertEqual("causal_edge_fallback", tree.construction_metadata["parse_status"])
        self.assertEqual(1.0, tree.stats()["causal_edge_support_ratio"])

    def test_primary_tree_keeps_sparse_secondary_relations(self):
        causal_edges = [
            {"source": "r", "target": "b", "reason": "retrieved as a direct response"}
        ]
        tree = EvolutionaryTreeBuilder(CrossLinkBuilderModel(), BuilderDatabase()).build(
            "topic",
            ["r", "a", "b", "old", "s"],
            causal_edges=causal_edges,
            max_depth=2,
            node_budget=4,
            max_cross_links_per_node=2,
            min_cross_link_score=0.65,
        )
        self.assertEqual([["r", "a", "b"], ["old"]], tree.root_to_leaf_paths())
        self.assertEqual(
            [("r", "b", True), ("s", "b", False), ("old", "a", False)],
            [(link.source_id, link.target_id, link.from_causal_edge) for link in tree.cross_links],
        )
        self.assertEqual(3, tree.stats()["cross_link_count"])
        self.assertEqual(0.333, tree.stats()["causal_cross_link_ratio"])
        self.assertEqual(["s"], list(tree.supporting_nodes))
        self.assertEqual(5, tree.stats()["total_evidence_paper_count"])
        self.assertEqual(
            1.0, tree.construction_metadata["supplied_causal_relation_coverage"]
        )
        self.assertEqual([], tree.validate())


if __name__ == "__main__":
    unittest.main()
