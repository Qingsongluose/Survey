"""One-round 2R+2W+2G workflow for main1."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from src.article_structure_tree import ArticleStructureTree
from src.research_tree import ResearchTree
from src.six_expert.article_editor import ConservativeArticleEditor
from src.six_expert.contracts import CrossTreeRequest, EvidencePacket, WritingProposal
from src.six_expert.evidence import (
    build_evidence_packet,
    request_to_writing_proposal,
)
from src.six_expert.fact_store import FactStore
from src.six_expert.global_experts import (
    CriticalSynthesisExpert,
    EvidenceAlignmentExpert,
)
from src.six_expert.research_controller import SixExpertResearchController
from src.six_expert.writing_arbiter import (
    ConservativeWritingArbiter,
    GlobalRequestArbiter,
    proposals_conflict,
)
from src.six_expert.writing_experts import (
    ObjectiveNarrativeGuard,
    TaxonomyComparisonGuard,
)


InitialWriter = Callable[
    [ResearchTree], Tuple[ArticleStructureTree, str, Dict[str, object]]
]
SelectiveRegenerator = Callable[
    [ResearchTree, ArticleStructureTree, Sequence[str]],
    Tuple[ArticleStructureTree, str, Dict[str, object]],
]


@dataclass
class SixExpertWorkflowConfig:
    node_budget: int = 24
    refinement_budget: Optional[int] = None
    max_depth: int = 4
    root_num: int = 3
    branch_width: int = 2
    initial_num: int = 30
    candidate_multiplier: int = 3
    min_relation_score: float = 0.45
    allow_unverified_fallback: bool = False
    root_min_followup_years: int = 2
    root_similarity_threshold: float = 0.45
    root_min_topic_relevance: float = 0.25
    root_diversity_weight: float = 0.20
    epsilon: float = 0.10
    demand_lambda: float = 0.25
    max_refinement_rounds: int = 1

    def validate(self) -> None:
        if self.max_refinement_rounds not in {0, 1}:
            raise ValueError("main1 supports at most one refinement round")
        if self.node_budget <= 0:
            raise ValueError("node_budget must be positive")
        if self.branch_width <= 0:
            raise ValueError("branch_width must be positive")


class SixExpertWorkflow:
    """Orchestrate one initial pass and at most one evidence-backed refinement."""

    LOCAL_WRITING_EXPERT_IDS = ("W1", "W2")
    GLOBAL_EXPERT_IDS = ("G1", "G2")

    def __init__(
        self,
        research_controller: SixExpertResearchController,
        w1: ObjectiveNarrativeGuard,
        w2: TaxonomyComparisonGuard,
        g1: EvidenceAlignmentExpert,
        g2: CriticalSynthesisExpert,
        output_dir: str,
        writing_arbiter: Optional[ConservativeWritingArbiter] = None,
        global_arbiter: Optional[GlobalRequestArbiter] = None,
        editor: Optional[ConservativeArticleEditor] = None,
    ):
        self.research_controller = research_controller
        self.w1 = w1
        self.w2 = w2
        self.g1 = g1
        self.g2 = g2
        if (w1.expert_id, w2.expert_id) != self.LOCAL_WRITING_EXPERT_IDS:
            raise ValueError("wrtree1 local experts must be W1 and W2")
        if (g1.expert_id, g2.expert_id) != self.GLOBAL_EXPERT_IDS:
            raise ValueError("Cross-tree experts must be standalone G1 and G2")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.writing_arbiter = writing_arbiter or ConservativeWritingArbiter()
        self.global_arbiter = global_arbiter or GlobalRequestArbiter()
        self.editor = editor or ConservativeArticleEditor()

    @staticmethod
    def _safe_topic(topic: str) -> str:
        import re

        return re.sub(r"[^a-zA-Z0-9\u4e00-\u9fa5]", "_", topic)

    @staticmethod
    def _metric_gaps(
        article_tree: ArticleStructureTree, store: FactStore
    ) -> Dict[str, float]:
        subsection_ids = article_tree.subsection_ids()
        article_text = " ".join(
            f"{article_tree.nodes[node_id].title} "
            f"{article_tree.nodes[node_id].description} "
            f"{article_tree.nodes[node_id].content}"
            for node_id in subsection_ids
        )
        lower = article_text.lower()
        objective_present = any(
            phrase in lower
            for phrase in (
                "this survey",
                "we survey",
                "scope",
                "research question",
                "objective",
            )
        )
        comparison_present = any(
            phrase in lower
            for phrase in ("comparison", "trade-off", "tradeoff", "taxonomy")
        )
        dataset_metric_tags = FactStore.extract_tags(article_text)
        relevance = (
            sum(
                store.similarity(
                    article_tree.topic,
                    f"{article_tree.nodes[node_id].title} "
                    f"{article_tree.nodes[node_id].description}",
                )
                for node_id in subsection_ids
            )
            / len(subsection_ids)
            if subsection_ids
            else 0.0
        )
        return {
            "Objective Clarity": 0.25 if objective_present else 0.90,
            "writing-side SDR": 1.0 - relevance,
            "Classification-Evolution Coherence": (
                0.35 if comparison_present else 0.80
            ),
            "In-depth Comparison": 0.30 if comparison_present else 0.85,
            "Dataset & Metric Coverage": (
                0.25
                if dataset_metric_tags["datasets"] and dataset_metric_tags["metrics"]
                else 0.80
            ),
            "Critical Analysis": (
                0.35
                if any(
                    phrase in lower
                    for phrase in ("limitation", "however", "failure", "challenge")
                )
                else 0.80
            ),
            "Research Gaps": 0.35 if "research gap" in lower else 0.80,
            "Future Work": 0.35 if "future work" in lower else 0.80,
            "LID": 0.50,
            "SDR": 1.0 - relevance,
        }

    def _diagnose(
        self,
        research_tree: ResearchTree,
        article_tree: ArticleStructureTree,
        draft: str,
        store: FactStore,
    ) -> Tuple[
        List[WritingProposal],
        List[WritingProposal],
        Optional[CrossTreeRequest],
        Optional[CrossTreeRequest],
        Dict[str, object],
    ]:
        prompts = [
            self.w1.build_prompt(article_tree, draft, store),
            self.w2.build_prompt(article_tree, draft, store),
            self.g1.build_prompt(research_tree, article_tree, draft, store),
            self.g2.build_prompt(research_tree, article_tree, draft, store),
        ]
        models = [self.w1.model, self.w2.model, self.g1.model, self.g2.model]
        responses: List[object]
        used_batch = (
            all(model is models[0] for model in models)
            and hasattr(models[0], "batch_chat")
        )
        if used_batch:
            try:
                responses = list(models[0].batch_chat(prompts, temperature=0))
            except Exception:
                responses = ["", "", "", ""]
        else:
            responses = []
            for model, prompt in zip(models, prompts):
                try:
                    responses.append(model.chat(prompt, temperature=0))
                except Exception:
                    responses.append("")
        while len(responses) < 4:
            responses.append("")
        w1_proposals = self.w1.parse_response(responses[0], article_tree)
        w2_proposals = self.w2.parse_response(responses[1], article_tree)
        g1_request = self.g1.parse_response(
            responses[2], research_tree, article_tree
        )
        g2_request = self.g2.parse_response(
            responses[3], research_tree, article_tree
        )
        diagnostics = {
            "batched": used_batch,
            "parse_errors": {
                "W1": self.w1.last_parse_error,
                "W2": self.w2.last_parse_error,
                "G1": self.g1.last_parse_error,
                "G2": self.g2.last_parse_error,
            },
        }
        return w1_proposals, w2_proposals, g1_request, g2_request, diagnostics

    def _write_json(self, path: Path, payload: object) -> str:
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return str(path)

    def run(
        self,
        topic: str,
        config: SixExpertWorkflowConfig,
        initial_writer: InitialWriter,
        selective_regenerator: SelectiveRegenerator,
        seed_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, object]:
        config.validate()
        research_tree = self.research_controller.build(
            topic=topic,
            initial_num=config.initial_num,
            root_num=config.root_num,
            max_depth=config.max_depth,
            branch_width=config.branch_width,
            node_budget=config.node_budget,
            refinement_budget=config.refinement_budget,
            candidate_multiplier=config.candidate_multiplier,
            min_relation_score=config.min_relation_score,
            allow_unverified_fallback=config.allow_unverified_fallback,
            root_min_followup_years=config.root_min_followup_years,
            root_similarity_threshold=config.root_similarity_threshold,
            root_min_topic_relevance=config.root_min_topic_relevance,
            root_diversity_weight=config.root_diversity_weight,
            seed_ids=seed_ids,
        )
        article_tree, draft, initial_metadata = initial_writer(research_tree)
        fact_store = FactStore(research_tree, article_tree, self.research_controller.db)

        (
            w1_proposals,
            w2_proposals,
            g1_request,
            g2_request,
            diagnosis_diagnostics,
        ) = self._diagnose(research_tree, article_tree, draft, fact_store)
        all_local = [*w1_proposals, *w2_proposals]
        metric_gaps = self._metric_gaps(article_tree, fact_store)
        local_proposal, local_evaluations = self.writing_arbiter.select(
            all_local,
            metric_gaps=metric_gaps,
        )
        global_request, global_evaluations = self.global_arbiter.select(
            [g1_request, g2_request]
        )

        packet: Optional[EvidencePacket] = None
        refinement_diagnostics: Dict[str, object] = {}
        if global_request is not None and config.max_refinement_rounds == 1:
            children, refinement_diagnostics = self.research_controller.expand_one(
                research_tree,
                global_request,
                remaining_budget=config.refinement_budget,
                candidate_multiplier=config.candidate_multiplier,
                min_relation_score=config.min_relation_score,
                allow_unverified_fallback=config.allow_unverified_fallback,
                epsilon=config.epsilon,
                demand_lambda=config.demand_lambda,
            )
            source_id = str(
                refinement_diagnostics.get("selected_parent_id", "")
            )
            if source_id and source_id in research_tree.nodes:
                refreshed_store = FactStore(
                    research_tree, article_tree, self.research_controller.db
                )
                packet = build_evidence_packet(
                    global_request,
                    research_tree,
                    source_node_id=source_id,
                    child_ids=children,
                    store=refreshed_store,
                )

        packets = {packet.packet_id: packet} if packet is not None else {}
        global_proposal = (
            request_to_writing_proposal(global_request, packet)
            if global_request is not None
            and packet is not None
            and packet.criteria_satisfied
            else None
        )
        global_action_evaluations = []
        selected_global_action = None
        if global_proposal is not None:
            selected_global_action, global_action_evaluations = (
                self.writing_arbiter.select(
                    [global_proposal],
                    metric_gaps=metric_gaps,
                    packets=packets,
                    global_support_experts=[global_request.expert_id],
                )
            )
        if proposals_conflict(local_proposal, selected_global_action):
            local_proposal = None

        actions: List[Dict[str, object]] = []
        if local_proposal is not None:
            actions.append(self.editor.apply(local_proposal, article_tree))
        if selected_global_action is not None and packet is not None:
            actions.append(
                self.editor.apply(
                    selected_global_action,
                    article_tree,
                    evidence_packet=packet,
                )
            )
        if global_request is not None and (
            packet is None or not packet.criteria_satisfied
        ):
            actions.append(
                {
                    "request_id": global_request.request_id,
                    "applied": False,
                    "reason": "unfulfilled_cross_tree_request",
                    "missing_requirements": (
                        packet.missing_requirements if packet else ["no_packet"]
                    ),
                }
            )

        dirty_leaf_ids = article_tree.dirty_leaf_ids()
        final_metadata = dict(initial_metadata)
        if dirty_leaf_ids:
            article_tree, draft, regeneration_metadata = selective_regenerator(
                research_tree, article_tree, dirty_leaf_ids
            )
            final_metadata["selective_regeneration"] = regeneration_metadata

        stem = self._safe_topic(topic)
        research_trace = research_tree.construction_metadata.get(
            "six_expert", {}
        )
        artifacts = {
            "research_trace": self._write_json(
                self.output_dir / f"{stem}_six_expert_research_trace.json",
                research_trace,
            ),
            "writing_proposals": self._write_json(
                self.output_dir / f"{stem}_six_expert_writing_proposals.json",
                {
                    "W1": [item.to_dict() for item in w1_proposals],
                    "W2": [item.to_dict() for item in w2_proposals],
                    "selected": (
                        local_proposal.to_dict() if local_proposal else None
                    ),
                    "evaluations": [
                        item.to_dict() for item in local_evaluations
                    ],
                },
            ),
            "global_requests": self._write_json(
                self.output_dir / f"{stem}_six_expert_global_requests.json",
                {
                    "G1": g1_request.to_dict() if g1_request else None,
                    "G2": g2_request.to_dict() if g2_request else None,
                    "selected": (
                        global_request.to_dict() if global_request else None
                    ),
                    "evaluations": global_evaluations,
                },
            ),
            "evidence_packets": self._write_json(
                self.output_dir / f"{stem}_six_expert_evidence_packets.json",
                [packet.to_dict()] if packet else [],
            ),
            "actions": self._write_json(
                self.output_dir / f"{stem}_six_expert_actions.json",
                {
                    "actions": actions,
                    "dirty_leaf_ids": dirty_leaf_ids,
                    "global_action_evaluations": [
                        item.to_dict() for item in global_action_evaluations
                    ],
                    "refinement_diagnostics": refinement_diagnostics,
                },
            ),
        }
        summary = {
            "schema_version": "1.0",
            "variant": "main1_ret2_wrt1_six_expert",
            "naming": {
                "tree0": "legacy DepthFirst ResearchTree",
                "retree1": "frozen NewResearchTree/EXP4TreeResearcher",
                "retree2": "R1/R2 SixExpertResearchController",
                "wrtree0": "legacy ArticleStructureTree workflow",
                "wrtree1": "W1/W2 plus standalone G1/G2",
                "main0": "main.py",
                "main1": "main1.py",
            },
            "research_node_count": len(research_tree.nodes),
            "refinement_rounds_used": int(
                bool(refinement_diagnostics)
            ),
            "local_writing_edits_applied": sum(
                bool(action.get("applied"))
                for action in actions
                if "proposal" in action
                and action["proposal"].get("required_evidence_packet_ids") == []
            ),
            "global_writing_edits_applied": sum(
                bool(action.get("applied"))
                for action in actions
                if action.get("evidence_packet_id")
            ),
            "dirty_leaf_ids": dirty_leaf_ids,
            "diagnosis": diagnosis_diagnostics,
            "final_metadata": final_metadata,
            "artifacts": artifacts,
        }
        artifacts["summary"] = self._write_json(
            self.output_dir / f"{stem}_six_expert_summary.json", summary
        )
        summary["artifacts"] = artifacts
        summary["research_tree"] = research_tree
        summary["article_tree"] = article_tree
        summary["draft"] = draft
        return summary
