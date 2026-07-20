import tempfile
import unittest
from pathlib import Path

from src.agents.illustrator import IllustratorAgent
from src.agents.writer import subsectionWriter
from src.article_structure_tree import ArticleStructureTree
from src.article_structure_router import ArticleStructureRouter
from src.model import APIModel


class _FakeDatabase:
    def __init__(self):
        self.rank_calls = 0

    def rank_ids_by_query(self, query, candidate_pool, num=None):
        self.rank_calls += 1
        return list(candidate_pool)[:num]

    def get_ids_from_query(self, query, num=None):
        self.rank_calls += 1
        return ["p1"][:num]

    def get_paper_info_from_ids(self, ids):
        papers = {
            "p1": {"id": "p1", "title": "Sparse Attention Method", "abs": "Evidence one."},
            "p2": {"id": "p2", "title": "Paper Two", "abs": "Evidence two."},
        }
        return [papers[paper_id] for paper_id in ids if paper_id in papers]

    def get_titles_from_citations(self, citations):
        return ["Unknown" for _ in citations]

    def rank_texts_by_query(self, query, texts, num=None):
        query_lower = query.lower()
        keyword = "attention" if "attention" in query_lower else "quantum"
        scores = [
            0.86 if keyword in text.lower() else 0.12
            for text in texts
        ]
        order = sorted(range(len(scores)), key=lambda index: -scores[index])
        limit = len(order) if num is None else min(num, len(order))
        return [(index, scores[index]) for index in order[:limit]]


class _FakeAPI:
    def batch_chat(self, prompts, temperature=0):
        return [f"generated content {index}" for index, _ in enumerate(prompts)]

    def chat(self, prompt, temperature=0):
        return """
[STRUCTURAL_CODE]
```mermaid
flowchart TD
  A[Input] --> B[Attention]
```
[/STRUCTURAL_CODE]
[EXPECTED_WORDS]
Input, Attention
[/EXPECTED_WORDS]
[IMAGE_PROMPT]
A clean academic diagram of an attention mechanism.
[/IMAGE_PROMPT]
[CAPTION]
Figure: Attention mechanism overview.
[/CAPTION]
"""


class _FakeIllustrator(IllustratorAgent):
    def __init__(self):
        super().__init__(
            APIModel("fake", "fake-key", "https://fake.example/v1/chat/completions"),
            image_api_key="image-key",
            image_model="fake-image",
            image_api_url="https://fake.example/v1/images/generations",
            image_provider="openai_images",
            inspector_model="",
        )
        self.api_model = _FakeAPI()
        self.calls = 0

    def call_image_api(self, prompt, save_path):
        self.calls += 1
        Path(save_path).write_bytes(b"fake-image")
        return True


class _FakeBatchSelector:
    def __init__(self):
        self.calls = []

    def select_many(self, queries, num):
        query_list = list(queries)
        self.calls.append((query_list, num))
        return [["p1"] for _ in query_list]

    def select(self, query, num):
        raise AssertionError("Writer should use select_many for batched routing")


class ArticleStructureTreeTest(unittest.TestCase):
    def _tree(self):
        parsed = {
            "title": "Stable Survey",
            "sections": ["Foundations", "Future Work"],
            "section_descriptions": ["Origins", "Open problems"],
            "subsections": [["Attention Method", "Second Method"], ["Open Gap"]],
            "subsection_descriptions": [
                ["Explain the first method", "Explain the second method"],
                ["Explain the open gap"],
            ],
        }
        return ArticleStructureTree.from_parsed_outline(
            topic="Test Topic", outline="# Stable Survey", parsed_outline=parsed
        )

    def test_round_trip_keeps_stable_ids_and_artifacts(self):
        tree = self._tree()
        tree.attach_evidence("sub_0001", ["p1", "p1", "p2"], replace=True)
        tree.attach_evidence("sub_0002", ["p1"], replace=True)
        tree.update_content("sub_0001", "Initial content")
        restored = ArticleStructureTree.from_dict(tree.to_dict())

        self.assertEqual(restored.section_ids(), ["sec_0001", "sec_0002"])
        self.assertEqual(
            restored.subsection_node_ids_matrix(),
            [["sub_0001", "sub_0002"], ["sub_0003"]],
        )
        self.assertEqual(restored.nodes["sub_0001"].evidence_ids, ["p1", "p2"])
        self.assertEqual(restored.primary_evidence_locations()["p1"], "sub_0001")
        self.assertEqual(restored.primary_evidence_locations()["p2"], "sub_0001")
        self.assertEqual(restored.stats()["unique_primary_evidence_count"], 2)
        self.assertEqual(restored.nodes["sub_0001"].revision, 1)
        self.assertEqual(restored.validate(), [])

        with tempfile.TemporaryDirectory() as directory:
            artifacts = restored.write_artifacts(directory, "article_tree")
            self.assertTrue(Path(artifacts["json"]).exists())
            self.assertIn("sub_0001", Path(artifacts["markdown"]).read_text("utf-8"))
            self.assertIn("sec_0001 --> sub_0001", Path(artifacts["mermaid"]).read_text("utf-8"))

    def test_section_target_expands_only_to_its_leaf_nodes(self):
        tree = self._tree()
        tree.begin_revision("online update", ["sec_0001"])
        leaves = tree.mark_dirty(["sec_0001"])
        self.assertEqual(leaves, {"sub_0001", "sub_0002"})
        self.assertEqual(tree.dirty_leaf_ids(), ["sub_0001", "sub_0002"])

        new_id = tree.add_subsection("sec_0002", "A New Direction", "New evidence")
        self.assertEqual(new_id, "sub_0004")
        self.assertEqual(tree.validate(), [])

    def test_writer_reuses_content_and_updates_only_selected_leaf(self):
        tree = self._tree()
        for node_id in tree.subsection_ids():
            tree.update_content(node_id, f"preserved {node_id}")
            tree.attach_evidence(node_id, ["p2"], replace=True)
        tree.begin_revision("partial online update", ["sub_0001"])
        tree.mark_dirty(["sub_0001"])

        writer = subsectionWriter.__new__(subsectionWriter)
        writer.db = _FakeDatabase()
        writer.api_model = _FakeAPI()
        writer.model = "fake"
        writer.api_key = ""
        writer.api_url = ""

        result = writer.write(
            topic="Test Topic",
            outline=tree.to_outline(),
            rag_num=1,
            subsection_len=50,
            refining=True,
            reflection=True,
            pre_retrieved_ids=["p1"],
            article_tree=tree,
            target_article_node_ids=["sub_0001"],
        )

        self.assertIn("generated content 0", tree.nodes["sub_0001"].content)
        self.assertEqual(tree.nodes["sub_0002"].content, "preserved sub_0002")
        self.assertEqual(tree.nodes["sub_0003"].content, "preserved sub_0003")
        self.assertEqual(writer.db.rank_calls, 1)
        self.assertIn("preserved sub_0002", result[4])

    def test_writer_batches_all_tree_evidence_queries(self):
        tree = self._tree()
        selector = _FakeBatchSelector()
    def test_writer_builds_unique_primary_evidence_owners(self):
        tree = self._tree()
        writer = subsectionWriter.__new__(subsectionWriter)
        writer.db = _FakeDatabase()
        writer.api_model = _FakeAPI()
        writer.model = "fake"
        writer.api_key = ""
        writer.api_url = ""

        writer.write(
            topic="Test Topic",
            outline=tree.to_outline(),
            rag_num=1,
            subsection_len=50,
            refining=False,
            reflection=True,
            evidence_selector=selector,
            article_tree=tree,
        )

        self.assertEqual(len(selector.calls), 1)
        queries, num = selector.calls[0]
        self.assertEqual(len(queries), 3)
        self.assertEqual(num, 1)
        self.assertEqual(writer.db.rank_calls, 0)
        self.assertTrue(
            all(node.evidence_ids == ["p1"] for node in (
                tree.nodes[node_id] for node_id in tree.subsection_ids()
            ))
        )

            rag_num=2,
            subsection_len=50,
            refining=True,
            reflection=True,
            pre_retrieved_ids=["p1", "p2"],
            article_tree=tree,
        )

        owners = tree.primary_evidence_locations()
        self.assertEqual(set(owners), {"p1", "p2"})
        self.assertEqual(len(owners), len(set(owners)))
        self.assertEqual(
            sum(len(node.primary_evidence_ids) for node in tree.nodes.values()),
            2,
        )

    def test_compaction_keeps_context_for_every_evidence_subsection(self):
        tree = self._tree()
        for node_id in tree.subsection_ids():
            tree.attach_evidence(node_id, ["shared"], replace=True)
        tree.rebuild_primary_evidence_ownership()

        result = tree.compact_evidence_assignments(
            max_supporting_evidence_per_subsection=1,
            max_supporting_evidence_owners=1,
        )

        self.assertEqual(result["evidence_assignment_count"], 3)
        self.assertEqual(
            [len(tree.nodes[node_id].evidence_ids) for node_id in tree.subsection_ids()],
            [1, 1, 1],
        )
        self.assertEqual(
            tree.primary_evidence_locations()["shared"],
            "sub_0001",
        )

    def test_targeted_figure_generation_is_persistent_and_local(self):
        tree = self._tree()
        tree.update_content("sub_0001", "Attention content")
        tree.update_content("sub_0002", "Second content")
        illustrator = _FakeIllustrator()

        with tempfile.TemporaryDirectory() as directory:
            matrix = tree.content_matrix()
            illustrator.enrich_targeted_subsections_with_diagrams(
                topic=tree.topic,
                parsed_outline=tree.to_parsed_outline(),
                section_contents=matrix,
                article_tree=tree,
                target_node_ids=["sub_0001"],
                saving_path=directory,
            )
            tree.update_content("sub_0001", matrix[0][0])
            tree.update_content("sub_0002", matrix[0][1])
            self.assertIn("MESS_FIGURE_START", tree.nodes["sub_0001"].content)
            self.assertEqual(tree.nodes["sub_0002"].figure_artifacts, [])
            self.assertEqual(
                tree.nodes["sub_0001"].figure_artifacts[0]["status"], "clean"
            )

            # Re-loading the persisted content reuses the same raster asset.
            restored = ArticleStructureTree.from_dict(tree.to_dict())
            matrix = restored.content_matrix()
            illustrator.enrich_targeted_subsections_with_diagrams(
                topic=restored.topic,
                parsed_outline=restored.to_parsed_outline(),
                section_contents=matrix,
                article_tree=restored,
                target_node_ids=["sub_0001"],
                saving_path=directory,
            )
            self.assertEqual(illustrator.calls, 1)
            self.assertIn("Academic figure", matrix[0][0])

    def test_semantic_router_matches_existing_subsection(self):
        tree = self._tree()
        router = ArticleStructureRouter(
            _FakeDatabase(),
            subsection_match_threshold=0.42,
            section_match_threshold=0.35,
            match_margin=0.02,
        )
        route = router.route_paper(tree, "p1")

        self.assertEqual(route["action"], "matched_subsection")
        self.assertEqual(route["node_id"], "sub_0001")
        self.assertIn("p1", tree.nodes["sub_0001"].evidence_ids)
        self.assertIn("p1", tree.nodes["sub_0001"].primary_evidence_ids)
        self.assertEqual(tree.dirty_leaf_ids(), ["sub_0001"])

    def test_semantic_router_creates_subsection_when_no_match(self):
        class QuantumDatabase(_FakeDatabase):
            def get_paper_info_from_ids(self, ids):
                return [{"id": ids[0], "title": "Quantum Photonics", "abs": "Quantum."}]

        tree = self._tree()
        router = ArticleStructureRouter(
            QuantumDatabase(),
            subsection_match_threshold=0.42,
            section_match_threshold=0.35,
            match_margin=0.02,
        )
        route = router.route_paper(tree, "p-new")

        self.assertEqual(route["action"], "created_section_and_subsection")
        self.assertEqual(len(tree.section_ids()), 3)
        self.assertEqual(len(tree.subsection_ids()), 4)
        self.assertIn("p-new", tree.nodes[route["node_id"]].evidence_ids)
        self.assertIn("p-new", tree.nodes[route["node_id"]].primary_evidence_ids)
        self.assertEqual(tree.validate(), [])


if __name__ == "__main__":
    unittest.main()
