import tempfile
import unittest
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path

from src.online.arxiv_source import ArxivSource
from src.online.article_tree_updater import OnlineArticleTreeUpdater
from src.online.incremental_index import (
    DeltaFaissIndex,
    IncrementalDatabase,
    merge_ranked_results,
)
from src.online.models import CanonicalPaper
from src.online.pipeline import OnlineUpdatePipeline, SemanticCandidateFilter
from src.online.research_tree_updater import (
    OnlineResearchTreeUpdater,
    RelationDecision,
)
from src.online.state_store import PaperStateStore
from src.article_structure_tree import ArticleStructureTree
from src.research_tree import PaperNode, ResearchTree


ARXIV_FEED = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2103.14030v2</id>
    <updated>2021-04-01T00:00:00Z</updated>
    <published>2021-03-25T00:00:00Z</published>
    <title>
      Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    </title>
    <summary>Shifted windows provide hierarchical visual representations.</summary>
    <author><name>Author One</name></author>
    <category term="cs.CV"/>
    <arxiv:primary_category term="cs.CV"/>
    <arxiv:doi>10.0000/example</arxiv:doi>
    <link href="https://arxiv.org/abs/2103.14030v2"
          rel="alternate" type="text/html"/>
    <link title="pdf" href="https://arxiv.org/pdf/2103.14030v2"
          rel="related" type="application/pdf"/>
  </entry>
</feed>
"""


def make_paper(version=1, abstract="New attention mechanism."):
    return CanonicalPaper(
        work_id="arxiv:9999.00001",
        source="arxiv",
        source_id=f"9999.00001v{version}",
        title="Online Vision Transformer",
        abstract=abstract,
        authors=["A. Author"],
        published_at="2025-01-01T00:00:00Z",
        updated_at=f"2025-01-0{version}T00:00:00Z",
        categories=["cs.CV"],
        primary_category="cs.CV",
        arxiv_id="9999.00001",
        arxiv_version_id=f"9999.00001v{version}",
        arxiv_version=version,
    )


class FakeDatabase:
    def __init__(self, paper):
        self.paper = paper

    def rank_texts_by_query(self, query, texts, num=None):
        order = list(range(len(texts)))
        limit = len(order) if num is None else min(num, len(order))
        return [(index, 0.90 - 0.05 * index) for index in order[:limit]]

    def get_paper_info_from_ids(self, ids):
        if self.paper.work_id not in ids:
            return []
        return [self.paper.as_mess_record()]

    def get_date_from_ids(self, ids):
        return [
            self.paper.effective_date if paper_id == self.paper.work_id else ""
            for paper_id in ids
        ]


class AcceptingJudge:
    def judge(self, topic, parent, child_info):
        return RelationDecision(
            accepted=True,
            score=0.88,
            limitation="Global attention is computationally expensive.",
            rationale="The child replaces global attention with a sparse mechanism.",
        )


class FakeSource:
    def __init__(self, paper):
        self.paper = paper

    def discover(self, **kwargs):
        return [self.paper]


class FakeDeltaIndex:
    def __init__(self):
        self.hashes = {}

    def upsert(self, papers):
        upserted = []
        skipped = []
        for paper in papers:
            if self.hashes.get(paper.work_id) == paper.content_hash:
                skipped.append(paper.work_id)
            else:
                self.hashes[paper.work_id] = paper.content_hash
                upserted.append(paper.work_id)
        return {
            "upserted_ids": upserted,
            "skipped_ids": skipped,
            "upserted_count": len(upserted),
            "skipped_count": len(skipped),
        }


class FakeEncoder:
    def encode(self, texts, show_progress_bar=False):
        vectors = []
        for text in texts:
            text = str(text).lower()
            vectors.append(
                [
                    1.0 if "attention" in text else 0.0,
                    1.0 if "window" in text else 0.0,
                    1.0 if "cnn" in text else 0.0,
                ]
            )
        return vectors


class FakeArticleWriter:
    def __init__(self):
        self.calls = []

    def write(self, **kwargs):
        self.calls.append(kwargs)
        article_tree = kwargs["article_tree"]
        for node_id in kwargs["target_article_node_ids"]:
            article_tree.update_content(node_id, f"regenerated {node_id}")
        return ("", "", {}, "", "# Survey\n\nupdated", {"1": "Online Vision Transformer"})


def make_article_tree():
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
        topic="Vision Transformers",
        outline="# Stable Survey",
        parsed_outline=parsed,
    )


def make_tree():
    tree = ResearchTree(
        topic="Vision Transformers",
        max_depth=3,
        branch_width=2,
        node_budget=8,
    )
    tree.add_root(
        PaperNode(
            paper_id="root",
            title="Vision Transformer Foundation",
            abstract="Global self-attention for image recognition.",
            date="2020-01-01",
            expansion_status="constructed_root",
        )
    )
    return tree


class OnlineUpdateTest(unittest.TestCase):
    def test_arxiv_parser_uses_versionless_work_id(self):
        papers = ArxivSource.parse_feed(ARXIV_FEED)
        self.assertEqual(len(papers), 1)
        paper = papers[0]
        self.assertEqual(paper.work_id, "arxiv:2103.14030")
        self.assertEqual(paper.source_id, "2103.14030v2")
        self.assertEqual(paper.arxiv_version, 2)
        self.assertEqual(paper.primary_category, "cs.CV")
        self.assertEqual(paper.doi, "10.0000/example")

    def test_sqlite_upsert_is_idempotent_and_updates_versions(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PaperStateStore(str(Path(directory) / "online.sqlite3"))
            v1 = make_paper(version=1)
            first = store.upsert_papers([v1])
            second = store.upsert_papers([v1])
            v2 = make_paper(version=2, abstract="Updated mechanism.")
            third = store.upsert_papers([v2])

            self.assertEqual(first.inserted, [v1.work_id])
            self.assertEqual(second.unchanged, [v1.work_id])
            self.assertEqual(third.updated, [v1.work_id])
            restored = store.get_paper(v1.work_id)
            self.assertEqual(restored.arxiv_version, 2)
            self.assertEqual(restored.abstract, "Updated mechanism.")
            self.assertEqual(
                store.resolve_alias("9999.00001v1"),
                v1.work_id,
            )
            self.assertEqual(
                store.resolve_alias("arxiv:9999.00001"),
                v1.work_id,
            )

    def test_incremental_database_preserves_citation_resolution_interface(self):
        paper = make_paper()

        class CitationDatabase(FakeDatabase):
            def __init__(self, paper):
                super().__init__(paper)
                self.embedding_model = FakeEncoder()

            def get_titles_from_citations(self, citations):
                return [self.paper.work_id for _ in citations]

        with tempfile.TemporaryDirectory() as directory:
            store = PaperStateStore(str(Path(directory) / "online.sqlite3"))
            store.upsert_papers([paper])
            online_db = IncrementalDatabase(
                CitationDatabase(paper),
                store,
                delta_index=None,
            )
            self.assertEqual(
                online_db.get_titles_from_citations(["Online Vision Transformer"]),
                [paper.work_id],
            )

    def test_rrf_merges_base_and_delta_without_duplicate_ids(self):
        merged = merge_ranked_results(
            [("base-a", 0.99), ("shared", 0.90)],
            [("delta-a", 0.80), ("shared", 0.70)],
            limit=3,
        )
        self.assertEqual(merged[0][0], "shared")
        self.assertEqual({paper_id for paper_id, _ in merged}, {
            "shared",
            "base-a",
            "delta-a",
        })

    @unittest.skipUnless(find_spec("faiss"), "faiss-cpu is not installed")
    def test_delta_faiss_upsert_search_and_persistence(self):
        papers = [
            CanonicalPaper(
                work_id="arxiv:1",
                source="arxiv",
                source_id="1v1",
                title="Attention paper",
                abstract="attention",
            ),
            CanonicalPaper(
                work_id="arxiv:2",
                source="arxiv",
                source_id="2v1",
                title="Window paper",
                abstract="window",
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            index = DeltaFaissIndex(
                str(Path(directory) / "delta.faiss"),
                str(Path(directory) / "delta.json"),
                FakeEncoder(),
            )
            first = index.upsert(papers)
            second = index.upsert(papers)
            results = index.search("window", 2)

            self.assertEqual(first["upserted_count"], 2)
            self.assertEqual(second["skipped_count"], 2)
            self.assertEqual(results[0][0], "arxiv:2")
            self.assertTrue(Path(directory, "delta.faiss").exists())
            self.assertTrue(Path(directory, "delta.json").exists())

    def test_verified_relation_adds_primary_child(self):
        paper = make_paper()
        tree = make_tree()
        updater = OnlineResearchTreeUpdater(
            FakeDatabase(paper),
            relation_judge=AcceptingJudge(),
            parent_similarity_threshold=0.5,
        )
        route = updater.update_paper(tree, paper.work_id)

        self.assertEqual(route["action"], "added_primary_child")
        self.assertEqual(tree.nodes[paper.work_id].parent_id, "root")
        self.assertTrue(tree.edge("root", paper.work_id).verified)
        self.assertEqual(tree.validate(), [])

    def test_no_relation_judge_defaults_to_supporting_evidence(self):
        paper = make_paper()
        tree = make_tree()
        updater = OnlineResearchTreeUpdater(
            FakeDatabase(paper),
            parent_similarity_threshold=0.5,
        )
        route = updater.update_paper(tree, paper.work_id)

        self.assertEqual(route["action"], "added_supporting")
        self.assertIn(paper.work_id, tree.supporting_nodes)
        self.assertNotIn(paper.work_id, tree.nodes)
        self.assertEqual(tree.validate(), [])

    def test_pipeline_is_idempotent_across_repeated_runs(self):
        paper = make_paper()
        tree = make_tree()
        fake_db = FakeDatabase(paper)
        delta = FakeDeltaIndex()
        with tempfile.TemporaryDirectory() as directory:
            store = PaperStateStore(str(Path(directory) / "online.sqlite3"))
            pipeline = OnlineUpdatePipeline(
                source=FakeSource(paper),
                state_store=store,
                delta_index=delta,
                candidate_filter=SemanticCandidateFilter(fake_db, minimum_score=0.5),
                tree_updater=OnlineResearchTreeUpdater(
                    fake_db,
                    relation_judge=AcceptingJudge(),
                    parent_similarity_threshold=0.5,
                ),
            )
            now = datetime(2025, 1, 10, tzinfo=timezone.utc)
            first = pipeline.run(
                tree,
                topic="Vision Transformers",
                query='all:"vision transformer"',
                now=now,
            )
            second = pipeline.run(
                tree,
                topic="Vision Transformers",
                query='all:"vision transformer"',
                now=now,
            )

            self.assertEqual(first["paper_upsert"]["inserted_count"], 1)
            self.assertEqual(first["delta_upsert"]["upserted_count"], 1)
            self.assertEqual(first["tree_routes"][0]["action"], "added_primary_child")
            self.assertEqual(first["changed_paper_ids"], [paper.work_id])
            self.assertEqual(second["paper_upsert"]["unchanged_count"], 1)
            self.assertEqual(second["delta_upsert"]["skipped_count"], 1)
            self.assertEqual(second["tree_routes"][0]["action"], "already_present")
            self.assertEqual(second["changed_paper_ids"], [])
            self.assertEqual(len(tree.nodes), 2)

    def test_article_update_routes_and_regenerates_only_affected_subsection(self):
        paper = make_paper()
        article_tree = make_article_tree()
        for node_id in article_tree.subsection_ids():
            article_tree.update_content(node_id, f"preserved {node_id}")

        updater = OnlineArticleTreeUpdater(
            FakeDatabase(paper),
            subsection_match_threshold=0.42,
            section_match_threshold=0.35,
            match_margin=0.02,
        )
        writer = FakeArticleWriter()
        result = updater.regenerate(
            tree=article_tree,
            writer=writer,
            topic="Vision Transformers",
            paper_ids=[paper.work_id],
            research_pool_ids=[paper.work_id],
            rag_num=2,
            subsection_len=100,
        )

        self.assertEqual(result["target_node_ids"], ["sub_0001"])
        self.assertEqual(result["routes"][0]["action"], "matched_subsection")
        self.assertEqual(
            article_tree.nodes["sub_0001"].content,
            "regenerated sub_0001",
        )
        self.assertEqual(
            article_tree.nodes["sub_0002"].content,
            "preserved sub_0002",
        )
        self.assertEqual(
            article_tree.nodes["sub_0003"].content,
            "preserved sub_0003",
        )
        self.assertEqual(
            writer.calls[0]["forced_article_evidence_ids"],
            {"sub_0001": [paper.work_id]},
        )
        self.assertEqual(article_tree.validate(), [])

    def test_article_version_refresh_stays_with_existing_evidence_owner(self):
        paper = make_paper()
        article_tree = make_article_tree()
        article_tree.attach_evidence("sub_0002", [paper.work_id], replace=True)
        for node_id in article_tree.subsection_ids():
            article_tree.update_content(node_id, f"preserved {node_id}")

        updater = OnlineArticleTreeUpdater(FakeDatabase(paper))
        routes, targets = updater.route(article_tree, [paper.work_id])

        self.assertEqual(routes[0]["action"], "existing_evidence_refresh")
        self.assertEqual(targets, ["sub_0002"])
        self.assertEqual(article_tree.dirty_leaf_ids(), ["sub_0002"])

    def test_duplicate_supporting_evidence_refreshes_only_primary_owner(self):
        paper = make_paper()
        article_tree = make_article_tree()
        article_tree.attach_evidence("sub_0001", [paper.work_id], replace=True)
        article_tree.attach_evidence("sub_0002", [paper.work_id], replace=True)
        for node_id in article_tree.subsection_ids():
            article_tree.update_content(node_id, f"preserved {node_id}")

        updater = OnlineArticleTreeUpdater(FakeDatabase(paper))
        routes, targets = updater.route(article_tree, [paper.work_id])

        self.assertEqual(targets, ["sub_0001"])
        self.assertEqual(routes[0]["owner_mode"], "primary")
        self.assertEqual(
            article_tree.primary_evidence_locations()[paper.work_id], "sub_0001"
        )
        self.assertEqual(article_tree.dirty_leaf_ids(), ["sub_0001"])


if __name__ == "__main__":
    unittest.main()
