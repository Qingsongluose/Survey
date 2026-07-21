"""Independent retree2 controller: R1/R2 global-frontier EXP4."""

from __future__ import annotations

import math
import re
from dataclasses import asdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.agents.researcher import EvolutionaryResearcher
from src.agents.tree_researcher import DepthFirstTreeResearcher
from src.research_tree import PaperNode, ResearchTree, TreeEdge
from src.six_expert.contracts import CrossTreeRequest, ResearchAdvice
from src.six_expert.exp4 import EXP4Selection, ResearchEXP4
from src.six_expert.fact_store import FactStore
from src.six_expert.research_experts import (
    EvolutionStructureExpert,
    InformationGainDriftExpert,
)


def _bounded(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    if not math.isfinite(number):
        number = default
    return max(0.0, min(1.0, number))


def _normalize(scores: Mapping[str, float]) -> Dict[str, float]:
    positive = {key: max(0.0, float(value)) for key, value in scores.items()}
    total = sum(positive.values())
    if not positive:
        return {}
    if total <= 0.0:
        return {key: 1.0 / len(positive) for key in positive}
    return {key: value / total for key, value in positive.items()}


class SixExpertResearchController(DepthFirstTreeResearcher):
    """Build a normal ResearchTree using only R1/R2 controller state."""

    RESEARCH_EXPERT_IDS = ("R1", "R2")

    def __init__(
        self,
        model,
        db,
        seed_researcher: Optional[EvolutionaryResearcher] = None,
        gamma: float = 0.20,
        eta: Optional[float] = None,
        seed: int = 0,
        r1: Optional[EvolutionStructureExpert] = None,
        r2: Optional[InformationGainDriftExpert] = None,
    ):
        super().__init__(model=model, db=db, seed_researcher=seed_researcher)
        self.gamma = float(gamma)
        self.eta = None if eta is None else float(eta)
        self.seed = int(seed)
        self.r1 = r1 or EvolutionStructureExpert()
        self.r2 = r2 or InformationGainDriftExpert()
        if (self.r1.expert_id, self.r2.expert_id) != self.RESEARCH_EXPERT_IDS:
            raise ValueError("retree2 requires R1 and R2 in that order")
        self.policy: Optional[ResearchEXP4] = None
        self.rounds: List[Dict[str, object]] = []

    @staticmethod
    def frontier(tree: ResearchTree) -> List[str]:
        return [
            node_id
            for node_id, node in tree.nodes.items()
            if node.expansion_status == "pending" and node.depth < tree.max_depth
        ]

    @staticmethod
    def _semantic_idea_text(node: PaperNode, rationale: str = "") -> str:
        return "\n".join(
            value
            for value in [node.title, node.abstract, node.limitation, rationale]
            if value
        )

    def advice(
        self, tree: ResearchTree, frontier: Optional[Sequence[str]] = None
    ) -> Tuple[ResearchAdvice, ResearchAdvice, FactStore]:
        available = list(frontier if frontier is not None else self.frontier(tree))
        store = FactStore(tree, db=self.db)
        return (
            self.r1.score_frontier(tree, available, store),
            self.r2.score_frontier(tree, available, store),
            store,
        )

    @staticmethod
    def condition_with_request(
        advice: ResearchAdvice,
        request: CrossTreeRequest,
        tree: ResearchTree,
        store: FactStore,
        epsilon: float = 0.10,
        demand_lambda: float = 0.25,
    ) -> Tuple[ResearchAdvice, Dict[str, float]]:
        if epsilon <= 0.0 or demand_lambda < 0.0:
            raise ValueError("Demand conditioning requires epsilon>0 and lambda>=0")
        actions = list(advice.frontier_scores)
        demand_values = store.similarities(
            request.research_query,
            [
                store.paper_texts.get(
                    action,
                    FactStore.paper_text_from_node(tree.nodes[action]),
                )
                for action in actions
            ],
        )
        demand = dict(zip(actions, demand_values))
        adjusted_raw = {
            action: advice.frontier_scores[action]
            * (epsilon + demand[action]) ** demand_lambda
            for action in actions
        }
        adjusted = _normalize(adjusted_raw)
        top = max(adjusted, key=adjusted.get) if adjusted else ""
        metadata = dict(advice.diagnostics.metadata)
        metadata["demand_conditioning"] = {
            "request_id": request.request_id,
            "epsilon": epsilon,
            "lambda": demand_lambda,
            "demand_match": demand,
            "original_scores": dict(advice.frontier_scores),
            "adjusted_scores": adjusted,
            "forced_selection": False,
        }
        conditioned = ResearchAdvice(
            expert_id=advice.expert_id,
            frontier_scores=adjusted,
            top_node_id=top,
            confidence=adjusted.get(top, 0.0),
            recommended_focus=advice.recommended_focus,
            target_metrics=list(advice.target_metrics),
            diagnostics=type(advice.diagnostics)(
                expert_id=advice.diagnostics.expert_id,
                score_components=dict(advice.diagnostics.score_components),
                notes=list(advice.diagnostics.notes),
                metadata=metadata,
            ),
        )
        return conditioned, demand

    def _expand_once(
        self,
        tree: ResearchTree,
        paper_id: str,
        remaining_budget: int,
        candidate_multiplier: int,
        min_relation_score: float,
        allow_unverified_fallback: bool,
    ) -> Tuple[List[str], Dict[str, object]]:
        node = tree.nodes[paper_id]
        tree.expansion_trace.append(paper_id)
        if node.depth >= tree.max_depth:
            node.expansion_status = "depth_limit"
            return [], {"reward": 0.0, "reason": "depth_limit"}
        capacity = min(
            max(0, int(remaining_budget)),
            max(0, tree.node_budget - len(tree.nodes)),
        )
        if capacity <= 0:
            return [], {"reward": 0.0, "reason": "reserved_budget_exhausted"}

        limitation = self._extract_limitation(tree.topic, node)
        if not limitation:
            node.expansion_status = "no_limitation"
            return [], {"reward": 0.0, "reason": "no_limitation"}
        node.limitation = str(limitation["limitation"])
        node.limitation_evidence = str(limitation["evidence"])
        node.queries = list(limitation["queries"])

        per_query = max(
            tree.branch_width,
            tree.branch_width * max(1, int(candidate_multiplier)),
        )
        candidates = self._retrieve_candidates(
            node.queries,
            seen_ids=tree.paper_ids(),
            parent_id=paper_id,
            per_query=per_query,
        )[:per_query]
        selection_limit = min(tree.branch_width, capacity)
        selected = self._judge_solutions(
            topic=tree.topic,
            parent=node,
            limitation=node.limitation,
            candidates=candidates,
            branch_width=selection_limit,
            min_relation_score=min_relation_score,
            allow_unverified_fallback=allow_unverified_fallback,
        )

        previous_texts = [
            self._semantic_idea_text(existing)
            for existing in tree.nodes.values()
        ]
        semantic_store = FactStore(tree, db=self.db)
        child_ids: List[str] = []
        relation_scores: List[float] = []
        retrieval_scores: List[float] = []
        novelty_scores: List[float] = []
        for item in selected:
            if len(child_ids) >= selection_limit or len(tree.nodes) >= tree.node_budget:
                break
            child = self._paper_node(
                str(item["paper_id"]),
                retrieval_score=float(item["retrieval_score"]),
                relation_score=float(item["relation_score"]),
            )
            if child is None or child.paper_id in tree.nodes:
                continue
            edge = TreeEdge(
                parent_id=paper_id,
                child_id=child.paper_id,
                limitation=node.limitation,
                queries=node.queries,
                rationale=str(item["rationale"]),
                retrieval_score=float(item["retrieval_score"]),
                relation_score=float(item["relation_score"]),
                verified=bool(item["verified"]),
                temporal_status=str(item["temporal_status"]),
            )
            child_text = self._semantic_idea_text(child, edge.rationale)
            maximum_similarity = semantic_store.max_similarity(
                child_text, previous_texts
            )
            novelty = 1.0 - maximum_similarity
            tree.add_child(paper_id, child, edge)
            if child.depth >= tree.max_depth:
                child.expansion_status = "depth_limit"
            child_ids.append(child.paper_id)
            relation_scores.append(_bounded(child.relation_score))
            retrieval_scores.append(_bounded(child.retrieval_score))
            novelty_scores.append(_bounded(novelty))
            previous_texts.append(child_text)

        node.expansion_status = "expanded" if child_ids else "no_solution"
        solution_yield = len(child_ids) / max(1, selection_limit)
        mean_relation = (
            sum(relation_scores) / len(relation_scores) if relation_scores else 0.0
        )
        mean_retrieval = (
            sum(retrieval_scores) / len(retrieval_scores)
            if retrieval_scores
            else 0.0
        )
        mean_novelty = (
            sum(novelty_scores) / len(novelty_scores) if novelty_scores else 0.0
        )
        base_reward = (
            0.35 * mean_relation
            + 0.30 * solution_yield
            + 0.15 * mean_retrieval
            + 0.20 * mean_novelty
        )
        return child_ids, {
            "reward": _bounded(base_reward),
            "base_reward": _bounded(base_reward),
            "request_bonus": 0.0,
            "mean_relation_quality": mean_relation,
            "solution_yield": solution_yield,
            "mean_retrieval_quality": mean_retrieval,
            "semantic_idea_novelty": mean_novelty,
            "selected_parent_id": paper_id,
            "children_added": list(child_ids),
        }

    def _record_round(
        self,
        phase: str,
        selection: EXP4Selection,
        r1: ResearchAdvice,
        r2: ResearchAdvice,
        diagnostics: Mapping[str, object],
        weights_after: Mapping[str, float],
        demand_match: Optional[Mapping[str, float]] = None,
    ) -> None:
        self.rounds.append(
            {
                "round": len(self.rounds) + 1,
                "phase": phase,
                "frontier": list(selection.actions),
                "selected_node_id": selection.selected_action,
                "probabilities": dict(selection.probabilities),
                "expert_weights_before": dict(selection.expert_weights),
                "expert_advice": {
                    key: dict(value)
                    for key, value in selection.expert_advice.items()
                },
                "r1": r1.to_dict(),
                "r2": r2.to_dict(),
                "demand_match": dict(demand_match or {}),
                "reward_components": dict(diagnostics),
                "expert_weights_after": dict(weights_after),
            }
        )

    def _select_and_expand(
        self,
        tree: ResearchTree,
        remaining_budget: int,
        candidate_multiplier: int,
        min_relation_score: float,
        allow_unverified_fallback: bool,
        phase: str,
        request: Optional[CrossTreeRequest] = None,
        request_bonus_cap: float = 0.10,
        epsilon: float = 0.10,
        demand_lambda: float = 0.25,
    ) -> Tuple[List[str], Dict[str, object]]:
        available = self.frontier(tree)
        if not available:
            return [], {"reward": 0.0, "reason": "empty_frontier"}
        r1, r2, store = self.advice(tree, available)
        demand_match: Dict[str, float] = {}
        if request is not None:
            r1, demand_match = self.condition_with_request(
                r1, request, tree, store, epsilon, demand_lambda
            )
            r2, _ = self.condition_with_request(
                r2, request, tree, store, epsilon, demand_lambda
            )
        if self.policy is None:
            raise RuntimeError("Research policy is not initialized")
        selection = self.policy.select(
            available,
            {"R1": r1.frontier_scores, "R2": r2.frontier_scores},
        )
        children, diagnostics = self._expand_once(
            tree,
            selection.selected_action,
            remaining_budget=remaining_budget,
            candidate_multiplier=candidate_multiplier,
            min_relation_score=min_relation_score,
            allow_unverified_fallback=allow_unverified_fallback,
        )
        if request is not None and children:
            match = demand_match.get(selection.selected_action, 0.0)
            request_bonus = min(max(0.0, request_bonus_cap), 0.10) * match
            diagnostics["request_bonus"] = request_bonus
            diagnostics["reward"] = _bounded(
                float(diagnostics["base_reward"]) + request_bonus
            )
        weights_after = self.policy.update(
            selection, float(diagnostics.get("reward", 0.0))
        )
        self._record_round(
            phase,
            selection,
            r1,
            r2,
            diagnostics,
            weights_after,
            demand_match,
        )
        return children, diagnostics

    def build(
        self,
        topic: str,
        initial_num: int = 20,
        root_num: int = 3,
        max_depth: int = 4,
        branch_width: int = 2,
        node_budget: int = 24,
        refinement_budget: Optional[int] = None,
        candidate_multiplier: int = 3,
        min_relation_score: float = 0.45,
        allow_unverified_fallback: bool = False,
        root_min_followup_years: int = 2,
        root_similarity_threshold: float = 0.45,
        root_min_topic_relevance: float = 0.25,
        root_diversity_weight: float = 0.20,
        seed_ids: Optional[Sequence[str]] = None,
        temporal_stratified: bool = False,
        temporal_candidate_multiplier: int = 20,
        temporal_per_stratum: int = 4,
    ) -> ResearchTree:
        total_budget = max(1, int(node_budget))
        branch_width = max(1, int(branch_width))
        requested_reserve = (
            max(1, branch_width)
            if refinement_budget is None
            else max(0, int(refinement_budget))
        )
        root_num = max(1, min(int(root_num), total_budget))
        reserve = min(requested_reserve, max(0, total_budget - root_num))
        initial_limit = total_budget - reserve

        if seed_ids is not None:
            anchor_ids = list(seed_ids)
        else:
            anchor_ids = self.seed_researcher.phase1_anti_drift_expansion(
                topic,
                initial_num,
                temporal_stratified=temporal_stratified,
                temporal_candidate_multiplier=temporal_candidate_multiplier,
                temporal_per_stratum=temporal_per_stratum,
            )
        root_selections = self._select_hybrid_roots(
            topic=topic,
            anchor_ids=anchor_ids,
            root_num=min(root_num, initial_limit),
            min_followup_years=root_min_followup_years,
            similarity_threshold=root_similarity_threshold,
            min_topic_relevance=root_min_topic_relevance,
            diversity_weight=root_diversity_weight,
        )
        tree = ResearchTree(
            topic=topic,
            max_depth=max(0, int(max_depth)),
            branch_width=branch_width,
            node_budget=total_budget,
        )
        tree.anchor_ids = list(dict.fromkeys(anchor_ids))
        for root_id, root_metadata in root_selections:
            node = self._paper_node(root_id)
            if node is None:
                continue
            node.root_selection = root_metadata
            if tree.max_depth <= 0:
                node.expansion_status = "depth_limit"
            tree.add_root(node)

        self.policy = ResearchEXP4(
            gamma=self.gamma,
            eta=self.eta,
            seed=self.seed,
            priors={"R1": 0.55, "R2": 0.45},
        )
        self.rounds = []
        while self.frontier(tree) and len(tree.nodes) < initial_limit:
            capacity = initial_limit - len(tree.nodes)
            self._select_and_expand(
                tree,
                remaining_budget=capacity,
                candidate_multiplier=max(1, int(candidate_multiplier)),
                min_relation_score=min_relation_score,
                allow_unverified_fallback=allow_unverified_fallback,
                phase="initial_research",
            )

        tree.construction_metadata["six_expert"] = {
            "architecture": "2R+2W+2G",
            "research_controller": "global_frontier_exp4",
            "research_expert_ids": list(self.RESEARCH_EXPERT_IDS),
            "research_priors": {"R1": 0.55, "R2": 0.45},
            "initial_budget": initial_limit,
            "refinement_budget": reserve,
            "refinement_round_limit": 1,
            "reward_formula": {
                "mean_relation_quality": 0.35,
                "solution_yield": 0.30,
                "mean_retrieval_quality": 0.15,
                "semantic_idea_novelty": 0.20,
                "request_bonus_cap": 0.10,
            },
            "rounds": self.rounds,
            "final_research_weights": self.policy.weights(),
        }
        errors = tree.validate()
        if errors:
            raise RuntimeError(f"Invalid retree2: {errors}")
        return tree

    def expand_one(
        self,
        tree: ResearchTree,
        request: CrossTreeRequest,
        remaining_budget: Optional[int] = None,
        candidate_multiplier: int = 3,
        min_relation_score: float = 0.45,
        allow_unverified_fallback: bool = False,
        epsilon: float = 0.10,
        demand_lambda: float = 0.25,
    ) -> Tuple[List[str], Dict[str, object]]:
        metadata = tree.construction_metadata.get("six_expert", {})
        allowed = int(metadata.get("refinement_budget", tree.branch_width))
        capacity = min(
            allowed,
            max(0, tree.node_budget - len(tree.nodes)),
            allowed if remaining_budget is None else max(0, int(remaining_budget)),
        )
        if capacity <= 0:
            return [], {"reward": 0.0, "reason": "no_refinement_budget"}
        children, diagnostics = self._select_and_expand(
            tree,
            remaining_budget=capacity,
            candidate_multiplier=max(1, int(candidate_multiplier)),
            min_relation_score=min_relation_score,
            allow_unverified_fallback=allow_unverified_fallback,
            phase="g_directed_refinement",
            request=request,
            epsilon=epsilon,
            demand_lambda=demand_lambda,
        )
        metadata["rounds"] = self.rounds
        metadata["final_research_weights"] = (
            self.policy.weights() if self.policy is not None else {}
        )
        metadata["refinement_rounds_used"] = 1
        tree.construction_metadata["six_expert"] = metadata
        errors = tree.validate()
        if errors:
            raise RuntimeError(f"Invalid retree2 after refinement: {errors}")
        return children, diagnostics
