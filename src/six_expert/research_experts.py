"""Algorithmic R1/R2 research-tree experts."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from src.research_tree import ResearchTree
from src.six_expert.contracts import ExpertDiagnostics, ResearchAdvice
from src.six_expert.fact_store import FactStore


def _bounded(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    if not math.isfinite(number):
        number = default
    return max(0.0, min(1.0, number))


def _normalize_distribution(scores: Mapping[str, float]) -> Dict[str, float]:
    positive = {key: max(0.0, float(value)) for key, value in scores.items()}
    total = sum(positive.values())
    if not positive:
        return {}
    if total <= 0.0:
        return {key: 1.0 / len(positive) for key in positive}
    return {key: value / total for key, value in positive.items()}


def _year(value: str) -> int:
    match = re.search(r"\b(19|20)\d{2}\b", str(value))
    return int(match.group(0)) if match else 0


@dataclass(frozen=True)
class R1Coefficients:
    relation_quality: float = 0.40
    evolution_potential: float = 0.25
    global_graph_value: float = 0.20
    path_coherence: float = 0.15

    def validate(self) -> None:
        if abs(sum(self.__dict__.values()) - 1.0) > 1e-9:
            raise ValueError("R1 coefficients must sum to one")


class EvolutionStructureExpert:
    expert_id = "R1"
    target_metrics = [
        "Classification-Evolution Coherence",
        "Critical Analysis",
    ]

    def __init__(self, coefficients: R1Coefficients = R1Coefficients()):
        coefficients.validate()
        self.coefficients = coefficients

    @staticmethod
    def _edge_quality(edge) -> float:
        temporal = 1.0 if edge.temporal_status in {"valid", "later"} else 0.5
        consistency = 1.0 if edge.limitation and edge.rationale else 0.25
        return _bounded(
            0.40 * float(edge.relation_score)
            + 0.25 * float(edge.retrieval_score)
            + 0.15 * float(bool(edge.verified))
            + 0.10 * temporal
            + 0.10 * consistency
        )

    def _relation_quality(self, tree: ResearchTree, node_id: str) -> float:
        node = tree.nodes[node_id]
        if node.parent_id is None:
            metadata = node.root_selection
            return _bounded(
                metadata.get(
                    "final_score",
                    metadata.get("topic_relevance", metadata.get("base_score", 0.5)),
                ),
                0.5,
            )
        edge = tree.edge(str(node.parent_id), node_id)
        return self._edge_quality(edge) if edge is not None else 0.0

    @staticmethod
    def _weighted_graph(tree: ResearchTree) -> Dict[str, Dict[str, float]]:
        graph = {node_id: {} for node_id in tree.nodes}

        def connect(left: str, right: str, weight: float) -> None:
            if left not in graph or right not in graph:
                return
            bounded = max(1e-6, float(weight))
            graph[left][right] = max(graph[left].get(right, 0.0), bounded)
            graph[right][left] = max(graph[right].get(left, 0.0), bounded)

        for edge in tree.edges:
            connect(
                edge.parent_id,
                edge.child_id,
                0.60 * _bounded(edge.relation_score)
                + 0.25 * _bounded(edge.retrieval_score)
                + 0.15 * float(bool(edge.verified)),
            )
        for link in tree.cross_links:
            connect(
                link.source_id,
                link.target_id,
                0.75 * _bounded(link.relation_score)
                + 0.25 * float(bool(link.verified)),
            )
        return graph

    def _pagerank_and_bridge(
        self, tree: ResearchTree, store: FactStore
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        graph = self._weighted_graph(tree)
        if not graph:
            return {}, {}
        node_ids = list(graph)
        topic_values = {
            node_id: max(
                1e-6,
                store.similarity(tree.topic, store.paper_texts.get(node_id, "")),
            )
            for node_id in node_ids
        }
        personalization = _normalize_distribution(topic_values)
        rank = dict(personalization)
        damping = 0.85
        for _ in range(40):
            updated = {
                node_id: (1.0 - damping) * personalization[node_id]
                for node_id in node_ids
            }
            dangling = sum(rank[node_id] for node_id in node_ids if not graph[node_id])
            for node_id in node_ids:
                updated[node_id] += damping * dangling * personalization[node_id]
            for source_id in node_ids:
                total_weight = sum(graph[source_id].values())
                if total_weight <= 0.0:
                    continue
                for target_id, weight in graph[source_id].items():
                    updated[target_id] += (
                        damping * rank[source_id] * weight / total_weight
                    )
            delta = sum(abs(updated[key] - rank[key]) for key in node_ids)
            rank = updated
            if delta < 1e-10:
                break
        maximum = max(rank.values(), default=1.0)
        pagerank = {key: value / maximum for key, value in rank.items()}

        bridge_raw = {}
        for node_id in node_ids:
            roots = {
                tree.nodes[neighbor].root_id or neighbor
                for neighbor in graph[node_id]
                if neighbor in tree.nodes
            }
            own_root = tree.nodes[node_id].root_id or node_id
            external_weight = sum(
                weight
                for neighbor, weight in graph[node_id].items()
                if (tree.nodes[neighbor].root_id or neighbor) != own_root
            )
            bridge_raw[node_id] = min(
                1.0, 0.5 * max(0, len(roots) - 1) + 0.5 * external_weight
            )
        return pagerank, bridge_raw

    def _path_coherence(self, tree: ResearchTree, node_id: str) -> float:
        edges = []
        current = tree.nodes[node_id]
        while current.parent_id is not None:
            edge = tree.edge(str(current.parent_id), current.paper_id)
            if edge is not None:
                edges.append(edge)
            current = tree.nodes[str(current.parent_id)]
        if not edges:
            return 0.5
        mean_quality = sum(self._edge_quality(edge) for edge in edges) / len(edges)
        staged = sum(
            bool(edge.limitation.strip()) and bool(edge.rationale.strip())
            for edge in edges
        ) / len(edges)
        residual = float(bool(tree.nodes[node_id].limitation.strip()))
        return _bounded(0.65 * mean_quality + 0.25 * staged + 0.10 * residual)

    def score_frontier(
        self,
        tree: ResearchTree,
        frontier: Sequence[str],
        context: FactStore,
    ) -> ResearchAdvice:
        available = list(frontier)
        pagerank, bridge = self._pagerank_and_bridge(tree, context)
        known_years = [_year(node.date) for node in tree.nodes.values()]
        latest_year = max((value for value in known_years if value), default=0)
        earliest_year = min((value for value in known_years if value), default=latest_year)
        span = max(1, latest_year - earliest_year)
        components: Dict[str, Dict[str, float]] = {}
        raw_scores = {}
        for node_id in available:
            node = tree.nodes[node_id]
            relation = self._relation_quality(tree, node_id)
            remaining_depth = max(0, tree.max_depth - node.depth) / max(
                1, tree.max_depth
            )
            node_year = _year(node.date)
            temporal_headroom = (
                _bounded((latest_year - node_year) / span)
                if latest_year and node_year
                else 0.5
            )
            limitation_words = len(re.findall(r"[a-z0-9]+", node.limitation.lower()))
            limitation_specificity = min(1.0, limitation_words / 24.0)
            followup_signal = float(
                bool(
                    re.search(
                        r"\b(limit|challenge|failure|bottleneck|future|remain)\b",
                        f"{node.abstract} {node.limitation}",
                        flags=re.IGNORECASE,
                    )
                )
            )
            potential = _bounded(
                0.40 * remaining_depth
                + 0.25 * temporal_headroom
                + 0.20 * limitation_specificity
                + 0.15 * followup_signal
            )
            graph_value = _bounded(
                0.75 * pagerank.get(node_id, 0.0)
                + 0.25 * bridge.get(node_id, 0.0)
            )
            coherence = self._path_coherence(tree, node_id)
            raw = (
                self.coefficients.relation_quality * relation
                + self.coefficients.evolution_potential * potential
                + self.coefficients.global_graph_value * graph_value
                + self.coefficients.path_coherence * coherence
            )
            raw_scores[node_id] = max(1e-9, raw)
            components[node_id] = {
                "relation_quality": relation,
                "evolution_potential": potential,
                "global_graph_value": graph_value,
                "pagerank": pagerank.get(node_id, 0.0),
                "bridge": bridge.get(node_id, 0.0),
                "path_coherence": coherence,
                "raw_score": raw,
            }
        scores = _normalize_distribution(raw_scores)
        top = max(scores, key=scores.get) if scores else ""
        return ResearchAdvice(
            expert_id=self.expert_id,
            frontier_scores=scores,
            top_node_id=top,
            confidence=scores.get(top, 0.0),
            recommended_focus=(
                "Expand the frontier node with the strongest coherent "
                "limitation-solution evolution potential."
            ),
            target_metrics=list(self.target_metrics),
            diagnostics=ExpertDiagnostics(
                expert_id=self.expert_id,
                score_components=components,
                metadata={"coefficients": dict(self.coefficients.__dict__)},
            ),
        )


class InformationGainDriftExpert:
    expert_id = "R2"
    target_metrics = ["LID", "SDR", "Dataset & Metric Coverage"]

    def _attribute_novelty(
        self, node_id: str, tree: ResearchTree, store: FactStore
    ) -> float:
        own = store.paper_tags.get(node_id, {})
        other_values = {
            key: set().union(
                *[
                    set(store.paper_tags.get(other_id, {}).get(key, set()))
                    for other_id in tree.nodes
                    if other_id != node_id
                ]
            )
            for key in ("datasets", "metrics", "methods", "constraints")
        }
        own_values = set().union(
            *[set(own.get(key, set())) for key in other_values]
        )
        if not own_values:
            return 0.25
        novel = set().union(
            *[
                set(own.get(key, set())) - other_values[key]
                for key in other_values
            ]
        )
        return len(novel) / len(own_values)

    def score_frontier(
        self,
        tree: ResearchTree,
        frontier: Sequence[str],
        context: FactStore,
    ) -> ResearchAdvice:
        available = list(frontier)
        components: Dict[str, Dict[str, float]] = {}
        raw_scores = {}
        for node_id in available:
            text = context.paper_texts.get(node_id, "")
            relevance = context.similarity(tree.topic, text)
            other_texts = [
                other_text
                for other_id, other_text in context.paper_texts.items()
                if other_id != node_id
            ]
            redundancy = context.max_similarity(text, other_texts)
            information_gain = 1.0 - redundancy
            attribute_novelty = self._attribute_novelty(node_id, tree, context)
            lexical = context.lexical_similarity(tree.topic, text)
            lexical_mismatch = max(0.0, lexical - relevance)
            domain_mismatch = max(0.0, 0.45 - relevance) / 0.45
            drift_risk = _bounded(
                0.65 * (1.0 - relevance)
                + 0.20 * domain_mismatch
                + 0.15 * lexical_mismatch
            )
            raw = _bounded(
                0.40 * relevance
                + 0.35 * information_gain
                + 0.15 * attribute_novelty
                - 0.10 * drift_risk
            )
            raw_scores[node_id] = max(1e-9, raw)
            components[node_id] = {
                "topic_relevance": relevance,
                "semantic_information_gain": information_gain,
                "attribute_novelty": attribute_novelty,
                "redundancy": redundancy,
                "drift_risk": drift_risk,
                "raw_score": raw,
            }
        scores = _normalize_distribution(raw_scores)
        top = max(scores, key=scores.get) if scores else ""
        return ResearchAdvice(
            expert_id=self.expert_id,
            frontier_scores=scores,
            top_node_id=top,
            confidence=scores.get(top, 0.0),
            recommended_focus=(
                "Expand a topic-relevant node that adds semantically distinct "
                "ideas, datasets, metrics, or constraints."
            ),
            target_metrics=list(self.target_metrics),
            diagnostics=ExpertDiagnostics(
                expert_id=self.expert_id,
                score_components=components,
                metadata={
                    "formula": {
                        "topic_relevance": 0.40,
                        "semantic_information_gain": 0.35,
                        "attribute_novelty": 0.15,
                        "drift_risk": -0.10,
                    }
                },
            ),
        )
