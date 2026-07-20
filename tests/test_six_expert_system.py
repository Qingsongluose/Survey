import json
import tempfile
import unittest

from src.article_structure_tree import ArticleStructureTree
from src.new_research_tree import NewResearchTree
from src.research_tree import CrossLink, PaperNode, ResearchTree, TreeEdge
from src.retree1 import ReTree1
from src.six_expert.article_editor import ConservativeArticleEditor
from src.six_expert.contracts import (
    AcceptanceCriteria,
    CrossTreeRequest,
    EvidencePacket,
    WritingProposal,
)
from src.six_expert.evidence import build_evidence_packet
from src.six_expert.exp4 import ResearchEXP4
from src.six_expert.fact_store import FactStore
from src.six_expert.global_experts import (
    CriticalSynthesisExpert,
    EvidenceAlignmentExpert,
)
from src.six_expert.research_controller import SixExpertResearchController
from src.six_expert.research_experts import (
    EvolutionStructureExpert,
    InformationGainDriftExpert,
)
from src.six_expert.workflow import SixExpertWorkflow, SixExpertWorkflowConfig
from src.six_expert.writing_arbiter import ConservativeWritingArbiter
from src.six_expert.writing_experts import (
    ObjectiveNarrativeGuard,
    TaxonomyComparisonGuard,
)


class _FakeDB:
    @staticmethod
    def _tokens(text):
        import re

        return set(re.findall(r"[a-z0-9]+", str(text).lower()))

    def rank_texts_by_query(self, query, texts, num=None):
        query_tokens = self._tokens(query)
        scored = []
        for index, text in enumerate(texts):
            tokens = self._tokens(text)
            union = query_tokens | tokens
            jaccard = (
                len(query_tokens & tokens) / len(union) if union else 0.0
            )
            scored.append((index, 2.0 * jaccard - 1.0))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[: len(scored) if num is None else num]


class _FakeModel:
    def __init__(self, response=""):
        self.response = response

    def chat(self, prompt, temperature=0):
        return self.response


class _BatchModel(_FakeModel):
    def __init__(self, responses):
        super().__init__("")
        self.responses = responses

    def batch_chat(self, prompts, temperature=0):
        return list(self.responses)


def _research_tree():
    tree = ResearchTree(
        topic="robust image classification",
        max_depth=3,
        branch_width=2,
        node_budget=12,
        max_cross_links_per_node=2,
    )
    root_a = PaperNode(
        paper_id="root_a",
        title="Robust image classification foundations",
        abstract=(
            "Methods on CIFAR-10 report accuracy and latency. A remaining "
            "distribution shift limitation is unresolved."
        ),
        date="2018",
        limitation="distribution shift remains difficult",
        root_selection={"topic_relevance": 0.9},
    )
    root_b = PaperNode(
        paper_id="root_b",
        title="Language modeling unrelated branch",
        abstract="Token generation on WikiText with perplexity.",
        date="2019",
        root_selection={"topic_relevance": 0.2},
    )
    tree.add_root(root_a)
    tree.add_root(root_b)
    for paper_id, title, abstract, relation, retrieval in (
        (
            "a1",
            "Invariant robust classifier",
            (
                "A transformer classifier evaluates CIFAR-10 accuracy and "
                "latency; however robustness remains limited."
            ),
            0.92,
            0.85,
        ),
        (
            "a2",
            "Adaptive robust classifier",
            (
                "An adapter classifier evaluates CIFAR-10 accuracy and "
                "latency; a remaining memory trade-off persists."
            ),
            0.88,
            0.82,
        ),
    ):
        child = PaperNode(
            paper_id=paper_id,
            title=title,
            abstract=abstract,
            date="2021",
            relation_score=relation,
            retrieval_score=retrieval,
        )
        tree.add_child(
            "root_a",
            child,
            TreeEdge(
                parent_id="root_a",
                child_id=paper_id,
                limitation="distribution shift remains difficult",
                rationale=f"{title} introduces a concrete robust solution.",
                relation_score=relation,
                retrieval_score=retrieval,
                verified=True,
                temporal_status="valid",
            ),
        )
    tree.add_cross_link(
        CrossLink(
            source_id="a1",
            target_id="root_b",
            relation_type="bridge",
            rationale="Cross-domain regularization influence.",
            relation_score=0.8,
            verified=True,
        )
    )
    return tree


def _article_tree():
    tree = ArticleStructureTree(
        topic="robust image classification",
        title="Robust Classification Survey",
    )
    intro = tree.add_section("Introduction", "Scope and objective.")
    methods = tree.add_section("Methods", "Taxonomy of methods.")
    sub_1 = tree.add_subsection(
        intro, "Scope", "State the survey objective and research questions."
    )
    sub_2 = tree.add_subsection(
        methods, "Robust methods", "Compare invariant and adaptive methods."
    )
    tree.update_content(sub_1, "This survey defines a clear scope.")
    tree.update_content(sub_2, "Methods are currently listed.")
    return tree, sub_1, sub_2


def _request(target, expert_id="G1"):
    return CrossTreeRequest(
        request_id=f"{expert_id.lower()}_request",
        expert_id=expert_id,
        diagnosed_writing_gap="Missing grounded benchmark comparison.",
        target_writing_node_id=target,
        preferred_research_node_ids=["root_a"],
        research_query="CIFAR-10 accuracy latency robust classifier",
        requested_evidence_type="comparison evidence",
        preferred_research_expert="R2" if expert_id == "G1" else "R1",
        preferred_writing_expert="W2" if expert_id == "G1" else "W1",
        expected_writing_action=(
            "ADD_COMPARISON_TABLE"
            if expert_id == "G1"
            else "ADD_RESIDUAL_LIMITATION"
        ),
        acceptance_criteria=AcceptanceCriteria(
            min_paper_count=3,
            required_fields=[
                "paper_ids",
                "limitations",
                "solutions",
                "datasets",
                "metrics",
                "provenance",
            ],
            min_confidence=0.60,
            min_comparable_methods=3,
            min_shared_datasets=1,
            min_shared_metrics=2,
        ),
        confidence=0.9,
        severity=0.8,
        estimated_cost=0.2,
        target_metrics=["In-depth Comparison"],
    )


class SixExpertSystemTest(unittest.TestCase):
    def test_frozen_ret1_alias_and_ret2_are_independent(self):
        self.assertIs(ReTree1, NewResearchTree)
        self.assertNotIn(
            NewResearchTree, SixExpertResearchController.__mro__
        )

    def test_r1_r2_return_normalized_complete_frontier_scores(self):
        tree = _research_tree()
        store = FactStore(tree, db=_FakeDB())
        frontier = ["root_b", "a1", "a2"]
        r1 = EvolutionStructureExpert().score_frontier(tree, frontier, store)
        r2 = InformationGainDriftExpert().score_frontier(tree, frontier, store)
        for advice in (r1, r2):
            self.assertEqual(set(advice.frontier_scores), set(frontier))
            self.assertAlmostEqual(sum(advice.frontier_scores.values()), 1.0)

    def test_r1_exposes_pagerank_bridge_and_four_components(self):
        tree = _research_tree()
        advice = EvolutionStructureExpert().score_frontier(
            tree, ["a1", "a2"], FactStore(tree, db=_FakeDB())
        )
        components = advice.diagnostics.score_components["a1"]
        for key in (
            "relation_quality",
            "evolution_potential",
            "global_graph_value",
            "pagerank",
            "bridge",
            "path_coherence",
        ):
            self.assertIn(key, components)
        self.assertGreater(components["bridge"], 0.0)

    def test_r2_penalizes_duplicate_information_and_drift(self):
        tree = _research_tree()
        duplicate = PaperNode(
            paper_id="duplicate",
            title=tree.nodes["a1"].title,
            abstract=tree.nodes["a1"].abstract,
            date="2022",
        )
        tree.add_child(
            "root_b",
            duplicate,
            TreeEdge(
                parent_id="root_b",
                child_id="duplicate",
                limitation="unrelated",
                rationale="duplicate",
                relation_score=0.5,
                retrieval_score=0.5,
            ),
        )
        advice = InformationGainDriftExpert().score_frontier(
            tree,
            ["a1", "duplicate", "root_b"],
            FactStore(tree, db=_FakeDB()),
        )
        a1 = advice.diagnostics.score_components["a1"]
        duplicate_diag = advice.diagnostics.score_components["duplicate"]
        drift = advice.diagnostics.score_components["root_b"]
        self.assertGreaterEqual(duplicate_diag["redundancy"], a1["redundancy"])
        self.assertGreater(drift["drift_risk"], a1["drift_risk"])

    def test_research_exp4_registry_is_only_r1_r2(self):
        policy = ResearchEXP4()
        self.assertEqual(policy.EXPERT_IDS, ("R1", "R2"))
        with self.assertRaises(ValueError):
            ResearchEXP4(priors={"R1": 0.4, "R2": 0.4, "G1": 0.2})

    def test_global_experts_are_not_local_registries(self):
        self.assertEqual(SixExpertWorkflow.LOCAL_WRITING_EXPERT_IDS, ("W1", "W2"))
        self.assertEqual(SixExpertWorkflow.GLOBAL_EXPERT_IDS, ("G1", "G2"))
        self.assertEqual(
            SixExpertResearchController.RESEARCH_EXPERT_IDS, ("R1", "R2")
        )

    def test_w1_filters_nonconservative_actions(self):
        tree, sub_1, _ = _article_tree()
        response = json.dumps(
            {
                "proposals": [
                    {
                        "action_type": "DELETE_SECTION",
                        "target_node_ids": [sub_1],
                    },
                    {
                        "proposal_id": "safe",
                        "action_type": "REWRITE_OBJECTIVE",
                        "target_node_ids": [sub_1],
                        "confidence": 0.9,
                        "expected_metric_gain": 0.8,
                        "structural_risk": 0.1,
                        "rationale": "Make the scope explicit.",
                    },
                ]
            }
        )
        proposals = ObjectiveNarrativeGuard(_FakeModel()).parse_response(
            response, tree
        )
        self.assertEqual([item.action_type for item in proposals], ["REWRITE_OBJECTIVE"])

    def test_w2_merge_is_not_executed_by_non_deleting_editor(self):
        tree, _, sub_2 = _article_tree()
        proposal = WritingProposal(
            proposal_id="merge",
            expert_id="W2",
            action_type="MERGE_SUBSECTIONS",
            target_node_ids=[sub_2],
            confidence=1.0,
            expected_metric_gain=1.0,
            structural_risk=0.0,
            rationale="Merge categories.",
        )
        record = ConservativeArticleEditor().apply(proposal, tree)
        self.assertFalse(record["applied"])
        self.assertIn("rejects_merge_split", record["reason"])

    def test_g1_and_g2_enforce_preferred_pairings(self):
        tree = _research_tree()
        article, sub_1, sub_2 = _article_tree()
        base = {
            "request_id": "request",
            "diagnosed_writing_gap": "gap",
            "target_writing_node_id": sub_2,
            "preferred_research_node_ids": ["a1"],
            "research_query": "robust evidence",
            "requested_evidence_type": "evidence",
            "acceptance_criteria": {
                "min_paper_count": 2,
                "required_fields": ["paper_ids"],
                "min_confidence": 0.5,
            },
            "confidence": 0.9,
            "severity": 0.8,
            "estimated_cost": 0.2,
        }
        g1_payload = dict(base, expected_writing_action="ADD_COMPARISON_TABLE")
        g2_payload = dict(
            base,
            request_id="request2",
            target_writing_node_id=sub_1,
            expected_writing_action="ADD_RESIDUAL_LIMITATION",
        )
        g1 = EvidenceAlignmentExpert(_FakeModel()).parse_response(
            json.dumps({"request": g1_payload}), tree, article
        )
        g2 = CriticalSynthesisExpert(_FakeModel()).parse_response(
            json.dumps({"request": g2_payload}), tree, article
        )
        self.assertEqual(
            (g1.preferred_research_expert, g1.preferred_writing_expert),
            ("R2", "W2"),
        )
        self.assertEqual(
            (g2.preferred_research_expert, g2.preferred_writing_expert),
            ("R1", "W1"),
        )

    def test_request_conditioning_is_soft_not_forced(self):
        tree = _research_tree()
        store = FactStore(tree, db=_FakeDB())
        advice = EvolutionStructureExpert().score_frontier(
            tree, ["root_b", "a1", "a2"], store
        )
        article, _, target = _article_tree()
        conditioned, demand = SixExpertResearchController.condition_with_request(
            advice, _request(target), tree, store
        )
        self.assertAlmostEqual(sum(conditioned.frontier_scores.values()), 1.0)
        self.assertNotEqual(conditioned.frontier_scores, advice.frontier_scores)
        self.assertLess(max(conditioned.frontier_scores.values()), 1.0)
        self.assertEqual(set(demand), {"root_b", "a1", "a2"})

    def test_evidence_packet_acceptance(self):
        tree = _research_tree()
        article, _, target = _article_tree()
        request = _request(target)
        packet = build_evidence_packet(
            request,
            tree,
            "root_a",
            ["a1", "a2"],
            FactStore(tree, article, _FakeDB()),
        )
        self.assertTrue(packet.criteria_satisfied, packet.missing_requirements)
        self.assertEqual(len(packet.paper_ids), 3)
        self.assertIn("root_a", packet.provenance["source_parent_id"])

    def test_insufficient_packet_causes_no_writing_mutation(self):
        tree, _, target = _article_tree()
        before = tree.to_dict()
        proposal = WritingProposal(
            proposal_id="global",
            expert_id="W2",
            action_type="ADD_COMPARISON_TABLE",
            target_node_ids=[target],
            confidence=0.9,
            expected_metric_gain=0.9,
            structural_risk=0.1,
            rationale="Add table.",
            required_evidence_packet_ids=["packet"],
        )
        packet = EvidencePacket(
            packet_id="packet",
            source_request_id="request",
            source_research_node_id="a1",
            target_writing_node_id=target,
            paper_ids=[],
            limitations=[],
            solutions=[],
            datasets=[],
            metrics=[],
            comparable_methods=[],
            supported_claims=[],
            residual_gaps=[],
            provenance={},
            confidence=0.0,
            criteria_satisfied=False,
            missing_requirements=["paper_count"],
        )
        record = ConservativeArticleEditor().apply(
            proposal, tree, evidence_packet=packet
        )
        self.assertFalse(record["applied"])
        self.assertEqual(tree.to_dict(), before)

    def test_only_affected_leaf_is_dirty_and_content_is_preserved(self):
        tree, sub_1, sub_2 = _article_tree()
        contents = {
            sub_1: tree.nodes[sub_1].content,
            sub_2: tree.nodes[sub_2].content,
        }
        proposal = WritingProposal(
            proposal_id="comparison",
            expert_id="W2",
            action_type="ADD_COMPARISON",
            target_node_ids=[sub_2],
            confidence=0.95,
            expected_metric_gain=0.9,
            structural_risk=0.05,
            rationale="Compare assumptions and trade-offs.",
        )
        record = ConservativeArticleEditor().apply(proposal, tree)
        self.assertTrue(record["applied"])
        self.assertEqual(record["dirty_leaf_ids"], [sub_2])
        self.assertEqual(tree.nodes[sub_1].content, contents[sub_1])
        self.assertEqual(tree.nodes[sub_2].content, contents[sub_2])

    def test_score_normalization_makes_thresholds_reachable(self):
        proposal = WritingProposal(
            proposal_id="low",
            expert_id="W1",
            action_type="REWRITE_OBJECTIVE",
            target_node_ids=["sub_0001"],
            confidence=1.0,
            expected_metric_gain=1.0,
            structural_risk=0.0,
        )
        evaluation = ConservativeWritingArbiter().evaluate(
            proposal, [proposal]
        )
        self.assertAlmostEqual(evaluation.raw_score, 0.85)
        self.assertAlmostEqual(evaluation.normalized_score, 1.0)
        self.assertTrue(evaluation.eligible)

    def test_default_workflow_allows_at_most_one_refinement(self):
        SixExpertWorkflowConfig().validate()
        with self.assertRaises(ValueError):
            SixExpertWorkflowConfig(max_refinement_rounds=2).validate()

    def test_workflow_attempts_only_one_refinement_round(self):
        article, _, target = _article_tree()
        g1_payload = _request(target).to_dict()
        g1_payload.pop("expert_id", None)
        g1_payload.pop("preferred_research_expert", None)
        g1_payload.pop("preferred_writing_expert", None)
        responses = [
            json.dumps({"proposals": []}),
            json.dumps({"proposals": []}),
            json.dumps({"request": g1_payload}),
            json.dumps({"request": None}),
        ]
        model = _BatchModel(responses)

        class _Controller:
            def __init__(self):
                self.db = _FakeDB()
                self.calls = 0

            def build(self, **kwargs):
                tree = _research_tree()
                tree.construction_metadata["six_expert"] = {
                    "refinement_budget": 2,
                    "rounds": [],
                }
                return tree

            def expand_one(self, tree, request, **kwargs):
                self.calls += 1
                return [], {
                    "reward": 0.0,
                    "selected_parent_id": "root_a",
                    "children_added": [],
                }

        controller = _Controller()
        with tempfile.TemporaryDirectory() as directory:
            workflow = SixExpertWorkflow(
                controller,
                ObjectiveNarrativeGuard(model),
                TaxonomyComparisonGuard(model),
                EvidenceAlignmentExpert(model),
                CriticalSynthesisExpert(model),
                output_dir=directory,
            )

            def initial_writer(research_tree):
                return article, "This survey needs a comparison.", {}

            def regenerate(*args):
                self.fail("Insufficient evidence must not trigger regeneration")

            result = workflow.run(
                "robust image classification",
                SixExpertWorkflowConfig(max_refinement_rounds=1),
                initial_writer,
                regenerate,
            )
        self.assertEqual(controller.calls, 1)
        self.assertEqual(result["refinement_rounds_used"], 1)

    def test_contracts_and_traces_are_json_serializable(self):
        tree = _research_tree()
        advice = EvolutionStructureExpert().score_frontier(
            tree, ["a1", "a2"], FactStore(tree, db=_FakeDB())
        )
        json.dumps(advice.to_dict())
        json.dumps(_request("sub_0001").to_dict())
        json.dumps(tree.to_dict())


if __name__ == "__main__":
    unittest.main()
