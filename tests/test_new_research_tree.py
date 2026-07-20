import json
import unittest

from src.new_research_tree import (
    EXP4Policy,
    EXP4TreeResearcher,
    NewResearchTree,
)


class _FakeDatabase:
    def __init__(self):
        self.papers = {
            "root": {
                "id": "root",
                "title": "Foundation Method",
                "abs": "A foundation with a technical bottleneck.",
                "date": "2020-01-01",
            },
            "a": {
                "id": "a",
                "title": "Mechanism A",
                "abs": "A direct response using mechanism A.",
                "date": "2021-01-01",
            },
            "b": {
                "id": "b",
                "title": "Mechanism B",
                "abs": "A direct response using mechanism B.",
                "date": "2021-06-01",
            },
            "c": {
                "id": "c",
                "title": "Mechanism C",
                "abs": "A later improvement of mechanism A.",
                "date": "2022-01-01",
            },
            "d": {
                "id": "d",
                "title": "Mechanism D",
                "abs": "A later improvement of mechanism B.",
                "date": "2022-06-01",
            },
        }
        self.results = {
            "solve-root": [("a", 0.9), ("b", 0.8)],
            "solve-a": [("c", 0.9)],
            "solve-b": [("d", 0.9)],
        }

    def get_paper_info_from_ids(self, ids):
        return [self.papers[paper_id] for paper_id in ids if paper_id in self.papers]

    def get_title_from_ids(self, ids):
        return [self.papers[paper_id]["title"] for paper_id in ids]

    def get_date_from_ids(self, ids):
        return [self.papers[paper_id]["date"] for paper_id in ids]

    def get_ids_with_scores_from_queries(self, queries, num, shuffle=False):
        return [self.results.get(query, [])[:num] for query in queries]

    def rank_texts_by_query(self, query, texts, num=None):
        scores = [(index, 0.5 + 0.01 * index) for index in range(len(texts))]
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:num]


class _FakeModel:
    def chat(self, prompt, temperature=0):
        if "Identify ONE" in prompt:
            title = prompt.split("Title: ", 1)[1].split("\n", 1)[0]
            query = {
                "Foundation Method": "solve-root",
                "Mechanism A": "solve-a",
                "Mechanism B": "solve-b",
            }.get(title, "solve-none")
            return json.dumps(
                {
                    "limitation": f"limitation of {title}",
                    "evidence": "toy evidence",
                    "queries": [query],
                }
            )
        if "Select at most" in prompt:
            candidates = json.loads(
                prompt.split("Candidate later papers:\n", 1)[1].split(
                    "\n\nSelect at most", 1
                )[0]
            )
            return json.dumps(
                {
                    "solutions": [
                        {
                            "paper_id": item["paper_id"],
                            "score": 0.9,
                            "rationale": "direct mechanistic response",
                        }
                        for item in candidates
                    ]
                }
            )
        raise AssertionError("Unexpected prompt")


class EXP4ResearchTreeTest(unittest.TestCase):
    def test_exp4_probability_and_importance_weight_update(self):
        policy = EXP4Policy(
            ["expert_a", "expert_b"],
            gamma=0.2,
            eta=0.1,
            seed=1,
        )
        decision = policy.select(
            ["a", "b"],
            {
                "expert_a": {"a": 0.9, "b": 0.1},
                "expert_b": {"a": 0.1, "b": 0.9},
            },
        )
        self.assertAlmostEqual(sum(decision.probabilities.values()), 1.0)
        self.assertTrue(
            all(probability >= 0.1 for probability in decision.probabilities.values())
        )
        self.assertEqual("a", decision.selected_action)

        updated = policy.update(decision, reward=1.0)
        self.assertGreater(updated["expert_a"], updated["expert_b"])

    def test_exp4_build_keeps_original_tree_invariants_and_audit(self):
        researcher = EXP4TreeResearcher(
            _FakeModel(),
            _FakeDatabase(),
            gamma=0.2,
            seed=3,
        )
        tree = researcher.build(
            "toy topic",
            seed_ids=["root"],
            root_num=1,
            max_depth=2,
            branch_width=2,
            node_budget=4,
            candidate_multiplier=1,
        )

        self.assertIsInstance(tree, NewResearchTree)
        self.assertEqual([], tree.validate())
        self.assertEqual(4, len(tree.nodes))
        self.assertGreaterEqual(len(tree.exp4_rounds), 2)
        self.assertEqual(
            {
                "relation_quality",
                "topic_relevance",
                "evolution_potential",
                "branch_coverage",
            },
            set(tree.exp4_final_weights),
        )
        self.assertAlmostEqual(sum(tree.exp4_final_weights.values()), 1.0)
        self.assertFalse(
            tree.construction_metadata["reward_uses_external_survey_judge"]
        )

        restored = NewResearchTree.from_dict(tree.to_dict())
        self.assertEqual(tree.paper_ids(), restored.paper_ids())
        self.assertEqual(len(tree.exp4_rounds), len(restored.exp4_rounds))
        self.assertEqual([], restored.validate())


if __name__ == "__main__":
    unittest.main()
