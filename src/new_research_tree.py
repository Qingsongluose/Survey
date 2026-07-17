"""EXP4-guided research tree with the same structure as :mod:`research_tree`.

The baseline depth-first researcher commits to a fixed traversal order.  This
module changes only that control decision: all currently expandable paper
nodes form a frontier, four fixed experts advise which node to expand next,
and EXP4 learns from the evidence returned by the real retrieval environment.
The paper nodes, primary parent edges, depth rules, and node budget are
unchanged.
"""

from __future__ import annotations

import logging
import math
import random
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.agents.researcher import EvolutionaryResearcher
from src.agents.tree_researcher import DepthFirstTreeResearcher
from src.research_tree import PaperNode, ResearchTree, TreeEdge

logger = logging.getLogger("MESS")


@dataclass
class EXP4Decision:
    """One auditable EXP4 action before its bandit reward is observed."""

    actions: List[str]
    selected_action: str
    probabilities: Dict[str, float]
    expert_weights: Dict[str, float]
    expert_advice: Dict[str, Dict[str, float]]


class EXP4Policy:
    """Finite-action EXP4 with changing contextual frontier actions.

    On round ``t``, expert ``i`` returns a distribution ``xi_i,t`` over the
    currently available actions.  With normalized expert weights ``q_i,t``,

        p_t(a) = (1-gamma) * sum_i q_i,t * xi_i,t(a) + gamma / K_t.

    After sampling ``a_t`` and observing reward ``r_t`` in ``[0, 1]``, the
    importance-weighted expert reward is

        y_hat_i,t = xi_i,t(a_t) * r_t / p_t(a_t).

    We update log weights by ``eta_t * y_hat_i,t``.  The default
    ``eta_t = gamma / K_t`` is the standard EXP4 coupling; log-space updates
    avoid numerical overflow.
    """

    def __init__(
        self,
        expert_names: Sequence[str],
        gamma: float = 0.20,
        eta: Optional[float] = None,
        seed: int = 0,
        priors: Optional[Mapping[str, float]] = None,
    ):
        names = [str(name) for name in expert_names]
        if not names or len(set(names)) != len(names):
            raise ValueError("EXP4 requires distinct expert names")
        if not 0.0 < float(gamma) <= 1.0:
            raise ValueError("EXP4 gamma must be in (0, 1]")
        if eta is not None and float(eta) <= 0.0:
            raise ValueError("EXP4 eta must be positive when supplied")
        self.expert_names = names
        self.gamma = float(gamma)
        self.eta = None if eta is None else float(eta)
        self.random = random.Random(int(seed))

        raw_priors = {
            name: max(0.0, float((priors or {}).get(name, 1.0)))
            for name in self.expert_names
        }
        prior_total = sum(raw_priors.values())
        if prior_total <= 0.0:
            raw_priors = {name: 1.0 for name in self.expert_names}
            prior_total = float(len(self.expert_names))
        self.log_weights = {
            name: math.log(max(raw_priors[name] / prior_total, 1e-300))
            for name in self.expert_names
        }

    @staticmethod
    def _distribution(
        actions: Sequence[str], raw_scores: Mapping[str, float]
    ) -> Dict[str, float]:
        scores: Dict[str, float] = {}
        for action in actions:
            try:
                value = float(raw_scores.get(action, 0.0))
            except (TypeError, ValueError):
                value = 0.0
            scores[action] = value if math.isfinite(value) and value > 0.0 else 0.0
        total = sum(scores.values())
        if total <= 0.0:
            uniform = 1.0 / len(actions)
            return {action: uniform for action in actions}
        return {action: scores[action] / total for action in actions}

    def weights(self) -> Dict[str, float]:
        maximum = max(self.log_weights.values())
        exponentials = {
            name: math.exp(self.log_weights[name] - maximum)
            for name in self.expert_names
        }
        total = sum(exponentials.values())
        return {name: exponentials[name] / total for name in self.expert_names}

    def select(
        self,
        actions: Sequence[str],
        expert_scores: Mapping[str, Mapping[str, float]],
    ) -> EXP4Decision:
        available = list(dict.fromkeys(str(action) for action in actions))
        if not available:
            raise ValueError("EXP4 cannot select from an empty frontier")
        advice = {
            name: self._distribution(available, expert_scores.get(name, {}))
            for name in self.expert_names
        }
        weights = self.weights()
        action_count = len(available)
        probabilities = {}
        for action in available:
            advised = sum(
                weights[name] * advice[name][action] for name in self.expert_names
            )
            probabilities[action] = (
                (1.0 - self.gamma) * advised + self.gamma / action_count
            )
        # Protect against accumulated floating-point error before sampling.
        probability_total = sum(probabilities.values())
        probabilities = {
            action: value / probability_total
            for action, value in probabilities.items()
        }

        threshold = self.random.random()
        cumulative = 0.0
        selected = available[-1]
        for action in available:
            cumulative += probabilities[action]
            if threshold <= cumulative:
                selected = action
                break
        return EXP4Decision(
            actions=available,
            selected_action=selected,
            probabilities=probabilities,
            expert_weights=weights,
            expert_advice=advice,
        )

    def update(self, decision: EXP4Decision, reward: float) -> Dict[str, float]:
        bounded_reward = max(0.0, min(1.0, float(reward)))
        selected_probability = decision.probabilities[decision.selected_action]
        if selected_probability <= 0.0:
            raise ValueError("EXP4 selected action must have positive probability")
        learning_rate = (
            self.eta
            if self.eta is not None
            else self.gamma / max(1, len(decision.actions))
        )
        importance_reward = bounded_reward / selected_probability
        for name in self.expert_names:
            estimated_expert_reward = (
                decision.expert_advice[name][decision.selected_action]
                * importance_reward
            )
            self.log_weights[name] += learning_rate * estimated_expert_reward
        # A common shift leaves normalized weights unchanged.
        maximum = max(self.log_weights.values())
        self.log_weights = {
            name: value - maximum for name, value in self.log_weights.items()
        }
        return self.weights()


class NewResearchTree(ResearchTree):
    """ResearchTree plus EXP4 controller state and round-level audit logs."""

    schema_version = "1.2-exp4"

    def __init__(
        self,
        topic: str,
        max_depth: int,
        branch_width: int,
        node_budget: int,
        max_cross_links_per_node: int = 2,
        exp4_gamma: float = 0.20,
        exp4_eta: Optional[float] = None,
        exp4_seed: int = 0,
    ):
        super().__init__(
            topic=topic,
            max_depth=max_depth,
            branch_width=branch_width,
            node_budget=node_budget,
            max_cross_links_per_node=max_cross_links_per_node,
        )
        self.exp4_gamma = float(exp4_gamma)
        self.exp4_eta = None if exp4_eta is None else float(exp4_eta)
        self.exp4_seed = int(exp4_seed)
        self.exp4_rounds: List[Dict[str, object]] = []
        self.exp4_final_weights: Dict[str, float] = {}

    def stats(self) -> Dict[str, object]:
        stats = super().stats()
        stats.update(
            {
                "exp4_round_count": len(self.exp4_rounds),
                "exp4_mean_reward": (
                    round(
                        sum(float(item.get("reward", 0.0)) for item in self.exp4_rounds)
                        / len(self.exp4_rounds),
                        6,
                    )
                    if self.exp4_rounds
                    else 0.0
                ),
            }
        )
        return stats

    def to_dict(self) -> Dict[str, object]:
        payload = super().to_dict()
        payload["optimizer"] = {
            "name": "EXP4",
            "gamma": self.exp4_gamma,
            "eta": self.exp4_eta,
            "seed": self.exp4_seed,
            "rounds": self.exp4_rounds,
            "final_expert_weights": self.exp4_final_weights,
        }
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "NewResearchTree":
        tree = super().from_dict(payload)
        optimizer = dict(payload.get("optimizer", {}))
        tree.exp4_gamma = float(optimizer.get("gamma", 0.20))
        eta = optimizer.get("eta")
        tree.exp4_eta = None if eta is None else float(eta)
        tree.exp4_seed = int(optimizer.get("seed", 0))
        tree.exp4_rounds = list(optimizer.get("rounds", []))
        tree.exp4_final_weights = dict(
            optimizer.get("final_expert_weights", {})
        )
        return tree


class EXP4TreeResearcher(DepthFirstTreeResearcher):
    """Use EXP4 to choose the next node from a global expansion frontier."""

    EXPERT_NAMES: Tuple[str, ...] = (
        "relation_quality",
        "topic_relevance",
        "evolution_potential",
        "branch_coverage",
    )
    EXPERT_PRIORS: Dict[str, float] = {
        "relation_quality": 0.35,
        "topic_relevance": 0.30,
        "evolution_potential": 0.25,
        # Coverage is deliberately a weak tie-breaker rather than a demand for
        # equally deep branches.
        "branch_coverage": 0.10,
    }

    def __init__(
        self,
        model,
        db,
        seed_researcher: Optional[EvolutionaryResearcher] = None,
        gamma: float = 0.20,
        eta: Optional[float] = None,
        seed: int = 0,
    ):
        super().__init__(model=model, db=db, seed_researcher=seed_researcher)
        self.gamma = float(gamma)
        self.eta = None if eta is None else float(eta)
        self.seed = int(seed)

    @staticmethod
    def _bounded(value: object, default: float = 0.0) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = default
        if not math.isfinite(number):
            number = default
        return max(0.0, min(1.0, number))

    @staticmethod
    def _rescale(values: Mapping[str, float], flat_value: float = 0.5) -> Dict[str, float]:
        if not values:
            return {}
        low = min(values.values())
        high = max(values.values())
        if high - low < 1e-12:
            return {key: flat_value for key in values}
        return {key: (value - low) / (high - low) for key, value in values.items()}

    def _topic_scores(
        self, topic: str, tree: NewResearchTree, frontier: Sequence[str]
    ) -> Dict[str, float]:
        profiles = [
            f"{tree.nodes[node_id].title}\n{tree.nodes[node_id].abstract}"
            for node_id in frontier
        ]
        if hasattr(self.db, "rank_texts_by_query") and profiles:
            ranked = self.db.rank_texts_by_query(topic, profiles, num=len(profiles))
            raw = {
                frontier[int(index)]: float(score)
                for index, score in ranked
                if 0 <= int(index) < len(frontier)
            }
            for node_id in frontier:
                raw.setdefault(node_id, 0.0)
            return self._rescale(raw)

        topic_tokens = set(re.findall(r"[a-z0-9]+", topic.lower()))
        raw = {}
        for node_id in frontier:
            node_tokens = set(
                re.findall(
                    r"[a-z0-9]+",
                    f"{tree.nodes[node_id].title} {tree.nodes[node_id].abstract}".lower(),
                )
            )
            union = topic_tokens | node_tokens
            raw[node_id] = len(topic_tokens & node_tokens) / len(union) if union else 0.0
        return self._rescale(raw)

    def _relation_quality(self, tree: NewResearchTree, node_id: str) -> float:
        node = tree.nodes[node_id]
        if node.parent_id is None:
            metadata = node.root_selection
            return self._bounded(
                metadata.get(
                    "final_score",
                    metadata.get("base_score", metadata.get("topic_relevance", 0.5)),
                ),
                default=0.5,
            )
        edge = tree.edge(str(node.parent_id), node_id)
        verified_bonus = 0.10 if edge and edge.verified else 0.0
        return self._bounded(
            0.55 * node.relation_score
            + 0.35 * node.retrieval_score
            + verified_bonus
        )

    def _expert_scores(
        self,
        tree: NewResearchTree,
        frontier: Sequence[str],
        root_expansion_counts: Mapping[str, int],
    ) -> Dict[str, Dict[str, float]]:
        topic_scores = self._topic_scores(tree.topic, tree, frontier)
        years = {
            node_id: self._year(tree.nodes[node_id].date) for node_id in frontier
        }
        known_years = [year for year in years.values() if year > 0]
        latest_year = max(known_years, default=0)
        earliest_year = min(known_years, default=latest_year)
        year_span = max(1, latest_year - earliest_year)

        scores = {name: {} for name in self.EXPERT_NAMES}
        for node_id in frontier:
            node = tree.nodes[node_id]
            quality = self._relation_quality(tree, node_id)
            remaining_depth = (
                max(0, tree.max_depth - node.depth) / max(1, tree.max_depth)
            )
            year = years[node_id]
            temporal_headroom = (
                max(0.0, min(1.0, (latest_year - year) / year_span))
                if year and latest_year
                else 0.5
            )
            potential = 0.65 * remaining_depth + 0.35 * temporal_headroom
            root_id = node.root_id or node.paper_id
            inverse_coverage = 1.0 / (
                1.0 + max(0, int(root_expansion_counts.get(root_id, 0)))
            )
            # A weak branch never receives a high coverage score merely because
            # it is under-explored.
            coverage = inverse_coverage * (0.25 + 0.75 * quality)

            scores["relation_quality"][node_id] = max(1e-6, quality)
            scores["topic_relevance"][node_id] = max(
                1e-6, topic_scores.get(node_id, 0.5)
            )
            scores["evolution_potential"][node_id] = max(1e-6, potential)
            scores["branch_coverage"][node_id] = max(1e-6, coverage)
        return scores

    @staticmethod
    def _title_novelty(child: PaperNode, previous_nodes: Iterable[PaperNode]) -> float:
        child_tokens = set(re.findall(r"[a-z0-9]+", child.title.lower()))
        overlaps = []
        for node in previous_nodes:
            other_tokens = set(re.findall(r"[a-z0-9]+", node.title.lower()))
            union = child_tokens | other_tokens
            overlaps.append(
                len(child_tokens & other_tokens) / len(union) if union else 0.0
            )
        return max(0.0, 1.0 - max(overlaps, default=0.0))

    def _expand_once(
        self,
        tree: NewResearchTree,
        paper_id: str,
        candidate_multiplier: int,
        min_relation_score: float,
        allow_unverified_fallback: bool,
    ) -> Tuple[List[str], Dict[str, float]]:
        node = tree.nodes[paper_id]
        tree.expansion_trace.append(paper_id)
        remaining_budget = tree.node_budget - len(tree.nodes)
        if node.depth >= tree.max_depth:
            node.expansion_status = "depth_limit"
            return [], {"reward": 0.0}
        if remaining_budget <= 0:
            node.expansion_status = "budget_limit"
            return [], {"reward": 0.0}

        limitation = self._extract_limitation(tree.topic, node)
        if not limitation:
            node.expansion_status = "no_limitation"
            return [], {"reward": 0.0}
        node.limitation = str(limitation["limitation"])
        node.limitation_evidence = str(limitation["evidence"])
        node.queries = list(limitation["queries"])

        per_query = max(
            tree.branch_width, tree.branch_width * max(1, candidate_multiplier)
        )
        candidates = self._retrieve_candidates(
            node.queries,
            seen_ids=tree.paper_ids(),
            parent_id=paper_id,
            per_query=per_query,
        )[:per_query]
        selection_limit = min(tree.branch_width, remaining_budget)
        selected = self._judge_solutions(
            topic=tree.topic,
            parent=node,
            limitation=node.limitation,
            candidates=candidates,
            branch_width=selection_limit,
            min_relation_score=min_relation_score,
            allow_unverified_fallback=allow_unverified_fallback,
        )

        previous_nodes = list(tree.nodes.values())
        child_ids: List[str] = []
        relation_scores: List[float] = []
        retrieval_scores: List[float] = []
        novelty_scores: List[float] = []
        for item in selected:
            if len(tree.nodes) >= tree.node_budget:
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
            tree.add_child(paper_id, child, edge)
            if child.depth >= tree.max_depth:
                child.expansion_status = "depth_limit"
            child_ids.append(child.paper_id)
            relation_scores.append(self._bounded(child.relation_score))
            retrieval_scores.append(self._bounded(child.retrieval_score))
            novelty_scores.append(self._title_novelty(child, previous_nodes))
            previous_nodes.append(child)

        node.expansion_status = "expanded" if child_ids else "no_solution"
        yield_score = len(child_ids) / max(1, selection_limit)
        mean_relation = (
            sum(relation_scores) / len(relation_scores) if relation_scores else 0.0
        )
        mean_retrieval = (
            sum(retrieval_scores) / len(retrieval_scores) if retrieval_scores else 0.0
        )
        mean_novelty = (
            sum(novelty_scores) / len(novelty_scores) if novelty_scores else 0.0
        )
        reward = (
            0.35 * mean_relation
            + 0.30 * yield_score
            + 0.20 * mean_novelty
            + 0.15 * mean_retrieval
        )
        return child_ids, {
            "reward": self._bounded(reward),
            "solution_yield": round(yield_score, 6),
            "mean_relation_score": round(mean_relation, 6),
            "mean_retrieval_score": round(mean_retrieval, 6),
            "mean_title_novelty": round(mean_novelty, 6),
        }

    def build(
        self,
        topic: str,
        initial_num: int = 20,
        root_num: int = 3,
        max_depth: int = 4,
        branch_width: int = 2,
        node_budget: int = 24,
        candidate_multiplier: int = 3,
        min_relation_score: float = 0.45,
        allow_unverified_fallback: bool = False,
        root_min_followup_years: int = 2,
        root_similarity_threshold: float = 0.45,
        root_min_topic_relevance: float = 0.25,
        root_diversity_weight: float = 0.20,
        ablation_mode: str = "none",
        seed_ids: Optional[Sequence[str]] = None,
        temporal_stratified: bool = False,
        temporal_candidate_multiplier: int = 20,
        temporal_per_stratum: int = 4,
    ) -> NewResearchTree:
        if seed_ids is not None:
            anchor_ids = list(seed_ids)
        elif ablation_mode == "no_researcher":
            anchor_ids = self.db.get_ids_from_query(topic, num=initial_num)
        else:
            anchor_ids = self.seed_researcher.phase1_anti_drift_expansion(
                topic,
                initial_num,
                temporal_stratified=temporal_stratified,
                temporal_candidate_multiplier=temporal_candidate_multiplier,
                temporal_per_stratum=temporal_per_stratum,
            )
        if ablation_mode == "no_iteration":
            max_depth = 1
        if ablation_mode == "no_recursive":
            max_depth = 0

        root_num = max(1, min(root_num, node_budget))
        root_selections = self._select_hybrid_roots(
            topic=topic,
            anchor_ids=anchor_ids,
            root_num=root_num,
            min_followup_years=root_min_followup_years,
            similarity_threshold=root_similarity_threshold,
            min_topic_relevance=root_min_topic_relevance,
            diversity_weight=root_diversity_weight,
        )
        tree = NewResearchTree(
            topic=topic,
            max_depth=max(0, max_depth),
            branch_width=max(1, branch_width),
            node_budget=max(1, node_budget),
            exp4_gamma=self.gamma,
            exp4_eta=self.eta,
            exp4_seed=self.seed,
        )
        tree.anchor_ids = list(dict.fromkeys(anchor_ids))
        for root_id, root_metadata in root_selections:
            node = self._paper_node(root_id)
            if node:
                node.root_selection = root_metadata
                if tree.max_depth <= 0:
                    node.expansion_status = "depth_limit"
                tree.add_root(node)
        if not tree.root_ids:
            return tree

        policy = EXP4Policy(
            expert_names=self.EXPERT_NAMES,
            gamma=self.gamma,
            eta=self.eta,
            seed=self.seed,
            priors=self.EXPERT_PRIORS,
        )
        frontier = [
            root_id
            for root_id in tree.root_ids
            if tree.nodes[root_id].depth < tree.max_depth
        ]
        root_expansion_counts = {root_id: 0 for root_id in tree.root_ids}
        while frontier and len(tree.nodes) < tree.node_budget:
            available = [
                node_id
                for node_id in frontier
                if tree.nodes[node_id].expansion_status == "pending"
                and tree.nodes[node_id].depth < tree.max_depth
            ]
            if not available:
                break
            expert_scores = self._expert_scores(
                tree, available, root_expansion_counts
            )
            decision = policy.select(available, expert_scores)
            selected_id = decision.selected_action
            frontier.remove(selected_id)
            child_ids, reward_components = self._expand_once(
                tree=tree,
                paper_id=selected_id,
                candidate_multiplier=max(1, candidate_multiplier),
                min_relation_score=min_relation_score,
                allow_unverified_fallback=allow_unverified_fallback,
            )
            expandable_children = [
                child_id
                for child_id in child_ids
                if tree.nodes[child_id].depth < tree.max_depth
            ]
            frontier.extend(expandable_children)
            selected_root = tree.nodes[selected_id].root_id or selected_id
            root_expansion_counts[selected_root] = (
                root_expansion_counts.get(selected_root, 0) + 1
            )
            updated_weights = policy.update(
                decision, float(reward_components["reward"])
            )
            tree.exp4_rounds.append(
                {
                    "round": len(tree.exp4_rounds) + 1,
                    "frontier": list(decision.actions),
                    "selected_node_id": selected_id,
                    "probabilities": {
                        key: round(value, 8)
                        for key, value in decision.probabilities.items()
                    },
                    "expert_weights_before": {
                        key: round(value, 8)
                        for key, value in decision.expert_weights.items()
                    },
                    "expert_advice": {
                        name: {
                            key: round(value, 8)
                            for key, value in distribution.items()
                        }
                        for name, distribution in decision.expert_advice.items()
                    },
                    "reward": round(float(reward_components["reward"]), 8),
                    "reward_components": reward_components,
                    "children_added": child_ids,
                    "expert_weights_after": {
                        key: round(value, 8)
                        for key, value in updated_weights.items()
                    },
                }
            )

        for node in tree.nodes.values():
            if node.expansion_status != "pending":
                continue
            node.expansion_status = (
                "depth_limit"
                if node.depth >= tree.max_depth
                else "budget_limit"
            )
        tree.exp4_final_weights = policy.weights()
        tree.construction_metadata.update(
            {
                "strategy": "global_frontier_exp4",
                "experts": list(self.EXPERT_NAMES),
                "expert_priors": dict(self.EXPERT_PRIORS),
                "reward_definition": {
                    "mean_relation_score": 0.35,
                    "solution_yield": 0.30,
                    "mean_title_novelty": 0.20,
                    "mean_retrieval_score": 0.15,
                },
                "reward_uses_external_survey_judge": False,
                "exp4_gamma": self.gamma,
                "exp4_eta": self.eta,
                "exp4_seed": self.seed,
            }
        )
        errors = tree.validate()
        if errors:
            raise RuntimeError(f"Invalid EXP4 research tree: {errors}")
        logger.info("[New Tree Retrieval/EXP4] Completed: %s", tree.stats())
        return tree
