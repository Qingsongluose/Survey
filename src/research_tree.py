"""Persistent intermediate representation for depth-oriented literature retrieval.

The original MESS release passes a flat paper pool and a list of causal edges to
an LLM graph builder.  This module keeps the retrieval decisions themselves as a
strict tree/forest so that every paper has one primary parent and every primary
edge has an auditable limitation-to-solution explanation.  A separate, sparse
cross-link layer preserves important secondary influences without changing
tree depth, ownership, or traversal.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass
class PaperNode:
    """One paper in the research tree."""

    paper_id: str
    title: str
    abstract: str = ""
    date: str = ""
    depth: int = 0
    parent_id: Optional[str] = None
    root_id: str = ""
    retrieval_score: float = 0.0
    relation_score: float = 0.0
    expansion_status: str = "pending"
    limitation: str = ""
    limitation_evidence: str = ""
    queries: List[str] = field(default_factory=list)
    root_selection: Dict[str, object] = field(default_factory=dict)


@dataclass
class TreeEdge:
    """A directed claim that a child paper responds to its parent's limitation."""

    parent_id: str
    child_id: str
    limitation: str
    queries: List[str] = field(default_factory=list)
    rationale: str = ""
    retrieval_score: float = 0.0
    relation_score: float = 0.0
    verified: bool = False
    temporal_status: str = "unknown"
    from_causal_edge: bool = False


@dataclass
class CrossLink:
    """A secondary relation that does not participate in tree traversal."""

    source_id: str
    target_id: str
    relation_type: str = "secondary_influence"
    rationale: str = ""
    relation_score: float = 0.0
    verified: bool = False
    temporal_status: str = "unknown"
    from_causal_edge: bool = False


class ResearchTree:
    """A strict paper forest plus a sparse, non-traversal relation layer."""

    schema_version = "1.1"

    def __init__(
        self,
        topic: str,
        max_depth: int,
        branch_width: int,
        node_budget: int,
        max_cross_links_per_node: int = 2,
    ):
        self.topic = topic
        self.max_depth = max_depth
        self.branch_width = branch_width
        self.node_budget = node_budget
        self.nodes: Dict[str, PaperNode] = {}
        self.supporting_nodes: Dict[str, PaperNode] = {}
        self.edges: List[TreeEdge] = []
        self.cross_links: List[CrossLink] = []
        self.max_cross_links_per_node = max(0, max_cross_links_per_node)
        self.root_ids: List[str] = []
        self.anchor_ids: List[str] = []
        self.expansion_trace: List[str] = []
        self.construction_metadata: Dict[str, object] = {}

    def add_root(self, node: PaperNode) -> None:
        if node.paper_id in self.nodes:
            raise ValueError(f"Duplicate paper node: {node.paper_id}")
        node.depth = 0
        node.parent_id = None
        node.root_id = node.paper_id
        self.nodes[node.paper_id] = node
        self.root_ids.append(node.paper_id)

    def add_child(self, parent_id: str, node: PaperNode, edge: TreeEdge) -> None:
        if parent_id not in self.nodes:
            raise ValueError(f"Unknown parent node: {parent_id}")
        if node.paper_id in self.nodes:
            raise ValueError(f"A tree node cannot have two parents: {node.paper_id}")
        if edge.parent_id != parent_id or edge.child_id != node.paper_id:
            raise ValueError("Tree edge endpoints do not match the supplied nodes")
        parent = self.nodes[parent_id]
        node.parent_id = parent_id
        node.depth = parent.depth + 1
        node.root_id = parent.root_id
        self.nodes[node.paper_id] = node
        self.edges.append(edge)

    def add_supporting_node(self, node: PaperNode) -> None:
        """Register evidence outside the primary tree without assigning depth/ownership."""
        if node.paper_id in self.nodes or node.paper_id in self.supporting_nodes:
            raise ValueError(f"Duplicate paper node: {node.paper_id}")
        node.depth = -1
        node.parent_id = None
        node.root_id = ""
        node.expansion_status = "supporting_evidence"
        self.supporting_nodes[node.paper_id] = node

    def get_node(self, paper_id: str) -> Optional[PaperNode]:
        return self.nodes.get(paper_id) or self.supporting_nodes.get(paper_id)

    def children_ids(self, paper_id: str) -> List[str]:
        return [edge.child_id for edge in self.edges if edge.parent_id == paper_id]

    def edge(self, parent_id: str, child_id: str) -> Optional[TreeEdge]:
        for item in self.edges:
            if item.parent_id == parent_id and item.child_id == child_id:
                return item
        return None

    def add_cross_link(self, link: CrossLink) -> None:
        """Add a secondary edge without changing either endpoint's tree position."""
        all_ids = set(self.nodes) | set(self.supporting_nodes)
        if link.source_id not in all_ids or link.target_id not in all_ids:
            raise ValueError("Cross-link endpoints must already exist in the evidence structure")
        if link.source_id not in self.nodes and link.target_id not in self.nodes:
            raise ValueError("At least one cross-link endpoint must belong to the primary tree")
        if link.source_id == link.target_id:
            raise ValueError("A paper cannot have a cross-link to itself")
        if self.edge(link.source_id, link.target_id):
            raise ValueError("A cross-link cannot duplicate a primary tree edge")
        if any(
            item.source_id == link.source_id and item.target_id == link.target_id
            for item in self.cross_links
        ):
            raise ValueError("Duplicate cross-link")
        incoming_count = sum(1 for item in self.cross_links if item.target_id == link.target_id)
        if incoming_count >= self.max_cross_links_per_node:
            raise ValueError(f"Cross-link limit exceeded for node: {link.target_id}")
        self.cross_links.append(link)

    def cross_links_for(self, paper_id: str) -> List[CrossLink]:
        """Return adjacent secondary relations, strongest first."""
        return sorted(
            [
                link
                for link in self.cross_links
                if link.source_id == paper_id or link.target_id == paper_id
            ],
            key=lambda link: (-link.relation_score, link.source_id, link.target_id),
        )

    def paper_ids(self) -> List[str]:
        """Return nodes in deterministic insertion order."""
        return list(self.nodes.keys())

    def evidence_paper_ids(self) -> List[str]:
        """Return primary-tree papers followed by sparse supporting evidence."""
        return list(self.nodes.keys()) + list(self.supporting_nodes.keys())

    def leaf_ids(self) -> List[str]:
        parents = {edge.parent_id for edge in self.edges}
        return [paper_id for paper_id in self.nodes if paper_id not in parents]

    def root_to_leaf_paths(self) -> List[List[str]]:
        paths: List[List[str]] = []

        def walk(paper_id: str, prefix: List[str]) -> None:
            current = prefix + [paper_id]
            children = self.children_ids(paper_id)
            if not children:
                paths.append(current)
                return
            for child_id in children:
                walk(child_id, current)

        for root_id in self.root_ids:
            walk(root_id, [])
        return paths

    def validate(self) -> List[str]:
        """Return invariant violations; an empty list means a valid tree."""
        errors: List[str] = []
        parent_counts: Dict[str, int] = {}
        for edge in self.edges:
            if edge.parent_id not in self.nodes:
                errors.append(f"missing parent: {edge.parent_id}")
            if edge.child_id not in self.nodes:
                errors.append(f"missing child: {edge.child_id}")
                continue
            parent_counts[edge.child_id] = parent_counts.get(edge.child_id, 0) + 1
            child = self.nodes[edge.child_id]
            parent = self.nodes.get(edge.parent_id)
            if parent and child.depth != parent.depth + 1:
                errors.append(f"invalid depth: {edge.child_id}")
            if child.depth > self.max_depth:
                errors.append(f"maximum depth exceeded: {edge.child_id}")
        for paper_id, count in parent_counts.items():
            if count != 1:
                errors.append(f"node has {count} parents: {paper_id}")
        for root_id in self.root_ids:
            root = self.nodes.get(root_id)
            if not root or root.parent_id is not None or root.depth != 0:
                errors.append(f"invalid root: {root_id}")
        if len(self.nodes) > self.node_budget:
            errors.append("node budget exceeded")
        overlap = set(self.nodes) & set(self.supporting_nodes)
        if overlap:
            errors.append(f"supporting nodes duplicate tree nodes: {sorted(overlap)}")
        all_node_ids = set(self.nodes) | set(self.supporting_nodes)
        cross_link_pairs = set()
        incoming_cross_links: Dict[str, int] = {}
        for link in self.cross_links:
            pair = (link.source_id, link.target_id)
            if link.source_id not in all_node_ids:
                errors.append(f"missing cross-link source: {link.source_id}")
            if link.target_id not in all_node_ids:
                errors.append(f"missing cross-link target: {link.target_id}")
            if link.source_id not in self.nodes and link.target_id not in self.nodes:
                errors.append(
                    f"cross-link has no primary-tree endpoint: {link.source_id}->{link.target_id}"
                )
            if link.source_id == link.target_id:
                errors.append(f"self cross-link: {link.source_id}")
            if self.edge(link.source_id, link.target_id):
                errors.append(f"cross-link duplicates tree edge: {link.source_id}->{link.target_id}")
            if pair in cross_link_pairs:
                errors.append(f"duplicate cross-link: {link.source_id}->{link.target_id}")
            cross_link_pairs.add(pair)
            incoming_cross_links[link.target_id] = incoming_cross_links.get(link.target_id, 0) + 1
        for paper_id, count in incoming_cross_links.items():
            if count > self.max_cross_links_per_node:
                errors.append(f"node has {count} cross-links: {paper_id}")
        return errors

    def stats(self) -> Dict[str, object]:
        depth_histogram: Dict[str, int] = {}
        for node in self.nodes.values():
            key = str(node.depth)
            depth_histogram[key] = depth_histogram.get(key, 0) + 1
        paths = self.root_to_leaf_paths()
        verified_edges = sum(1 for edge in self.edges if edge.verified)
        causal_edges = sum(1 for edge in self.edges if edge.from_causal_edge)
        verified_cross_links = sum(1 for link in self.cross_links if link.verified)
        causal_cross_links = sum(1 for link in self.cross_links if link.from_causal_edge)
        relation_count = len(self.edges) + len(self.cross_links)
        return {
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "root_count": len(self.root_ids),
            "leaf_count": len(self.leaf_ids()),
            "max_observed_depth": max((node.depth for node in self.nodes.values()), default=0),
            "depth_histogram": depth_histogram,
            "path_count": len(paths),
            "mean_path_length": (
                round(sum(len(path) for path in paths) / len(paths), 3) if paths else 0.0
            ),
            "verified_edge_ratio": (
                round(verified_edges / len(self.edges), 3) if self.edges else 0.0
            ),
            "causal_edge_support_ratio": (
                round(causal_edges / len(self.edges), 3) if self.edges else 0.0
            ),
            "cross_link_count": len(self.cross_links),
            "supporting_node_count": len(self.supporting_nodes),
            "total_evidence_paper_count": len(self.nodes) + len(self.supporting_nodes),
            "verified_cross_link_ratio": (
                round(verified_cross_links / len(self.cross_links), 3)
                if self.cross_links
                else 0.0
            ),
            "causal_cross_link_ratio": (
                round(causal_cross_links / len(self.cross_links), 3)
                if self.cross_links
                else 0.0
            ),
            "relation_count": relation_count,
            "causal_relation_support_ratio": (
                round((causal_edges + causal_cross_links) / relation_count, 3)
                if relation_count
                else 0.0
            ),
        }

    def to_dict(self) -> Dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "topic": self.topic,
            "config": {
                "max_depth": self.max_depth,
                "branch_width": self.branch_width,
                "node_budget": self.node_budget,
                "max_cross_links_per_node": self.max_cross_links_per_node,
            },
            "root_ids": self.root_ids,
            "anchor_ids": self.anchor_ids,
            "nodes": [asdict(node) for node in self.nodes.values()],
            "supporting_nodes": [asdict(node) for node in self.supporting_nodes.values()],
            "edges": [asdict(edge) for edge in self.edges],
            "cross_links": [asdict(link) for link in self.cross_links],
            "expansion_trace": self.expansion_trace,
            "construction_metadata": self.construction_metadata,
            "stats": self.stats(),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "ResearchTree":
        config = payload.get("config", {})
        tree = cls(
            topic=str(payload.get("topic", "")),
            max_depth=int(config.get("max_depth", 0)),
            branch_width=int(config.get("branch_width", 0)),
            node_budget=int(config.get("node_budget", 0)),
            max_cross_links_per_node=int(config.get("max_cross_links_per_node", 2)),
        )
        node_items = payload.get("nodes", [])
        tree.nodes = {item["paper_id"]: PaperNode(**item) for item in node_items}
        supporting_items = payload.get("supporting_nodes", [])
        tree.supporting_nodes = {
            item["paper_id"]: PaperNode(**item) for item in supporting_items
        }
        tree.root_ids = list(payload.get("root_ids", []))
        tree.anchor_ids = list(payload.get("anchor_ids", []))
        tree.edges = [TreeEdge(**item) for item in payload.get("edges", [])]
        tree.cross_links = [CrossLink(**item) for item in payload.get("cross_links", [])]
        tree.expansion_trace = list(payload.get("expansion_trace", []))
        tree.construction_metadata = dict(payload.get("construction_metadata", {}))
        return tree

    def path_as_text(self, path: Iterable[str]) -> str:
        path_ids = list(path)
        lines: List[str] = []
        for index, paper_id in enumerate(path_ids):
            node = self.nodes[paper_id]
            lines.append(f"{index + 1}. {node.title} ({node.date or 'date unknown'})")
            if index + 1 >= len(path_ids):
                continue
            child_id = path_ids[index + 1]
            edge = self.edge(paper_id, child_id)
            if edge:
                lines.append(f"   Limitation: {edge.limitation}")
                if edge.rationale:
                    lines.append(f"   Response: {edge.rationale}")
        return "\n".join(lines)

    def to_outline_instruction(self, max_paths: int = 12) -> str:
        paths = sorted(self.root_to_leaf_paths(), key=len, reverse=True)[:max_paths]
        lines = [
            "Use the following limitation-to-solution trajectories as the structural backbone.",
            "Prioritize mechanisms, assumptions, failures, and how later papers respond; do not write a flat taxonomy.",
        ]
        for index, path in enumerate(paths, start=1):
            lines.append(f"\nTrajectory {index} (depth {len(path) - 1}):")
            lines.append(self.path_as_text(path))
        if self.cross_links:
            lines.extend(
                [
                    "\nSparse auxiliary relations (use for synthesis or comparison; do not treat them as additional parents):"
                ]
            )
            for link in sorted(self.cross_links, key=lambda item: -item.relation_score)[:8]:
                source = self.get_node(link.source_id).title
                target = self.get_node(link.target_id).title
                lines.append(
                    f"- {source} --{link.relation_type}--> {target} "
                    f"(score {link.relation_score:.2f}): {link.rationale}"
                )
        return "\n".join(lines)

    def to_markdown(self) -> str:
        lines = [f"# Research tree: {self.topic}", "", f"Stats: `{json.dumps(self.stats(), ensure_ascii=False)}`", ""]

        def walk(paper_id: str, indent: int) -> None:
            node = self.nodes[paper_id]
            lines.append(f"{'  ' * indent}- **{node.title}** `{paper_id}` ({node.date or 'date unknown'})")
            for child_id in self.children_ids(paper_id):
                edge = self.edge(paper_id, child_id)
                if edge:
                    lines.append(f"{'  ' * (indent + 1)}- Limitation: {edge.limitation}")
                    lines.append(f"{'  ' * (indent + 1)}- Response: {edge.rationale or 'retrieval candidate'}")
                    source = "MESS causal edge" if edge.from_causal_edge else "Phase-3 inferred edge"
                    lines.append(f"{'  ' * (indent + 1)}- Edge source: {source}")
                walk(child_id, indent + 1)

        for root_id in self.root_ids:
            walk(root_id, 0)
        if self.cross_links:
            lines.extend(["", "## Sparse auxiliary relations", ""])
            for link in sorted(self.cross_links, key=lambda item: -item.relation_score):
                source = self.get_node(link.source_id).title
                target = self.get_node(link.target_id).title
                provenance = "MESS causal edge" if link.from_causal_edge else "Phase-3 inferred"
                lines.append(
                    f"- **{source}** --`{link.relation_type}`--> **{target}** "
                    f"(score={link.relation_score:.2f}, source={provenance}): "
                    f"{link.rationale or 'secondary relation'}"
                )
        return "\n".join(lines) + "\n"

    @staticmethod
    def _mermaid_text(value: str, limit: int = 80) -> str:
        value = re.sub(r"[\[\]{}()\"\n\r]", " ", value)
        return re.sub(r"\s+", " ", value).strip()[:limit]

    def to_mermaid(self) -> str:
        lines = ["flowchart TD", f'  topic["{self._mermaid_text(self.topic)}"]']
        aliases = {paper_id: f"n{index}" for index, paper_id in enumerate(self.nodes)}
        support_aliases = {
            paper_id: f"s{index}" for index, paper_id in enumerate(self.supporting_nodes)
        }
        aliases.update(support_aliases)
        for paper_id, node in self.nodes.items():
            lines.append(f'  {aliases[paper_id]}["{self._mermaid_text(node.title)}"]')
        for paper_id, node in self.supporting_nodes.items():
            lines.append(f'  {aliases[paper_id]}["{self._mermaid_text(node.title)} (support)"]')
            lines.append(f"  style {aliases[paper_id]} stroke-dasharray: 5 5")
        for root_id in self.root_ids:
            lines.append(f"  topic --> {aliases[root_id]}")
        for edge in self.edges:
            label = self._mermaid_text(edge.limitation, limit=50)
            lines.append(f'  {aliases[edge.parent_id]} -->|"{label}"| {aliases[edge.child_id]}')
        for link in self.cross_links:
            label = self._mermaid_text(
                f"{link.relation_type} {link.relation_score:.2f}", limit=50
            )
            lines.append(
                f'  {aliases[link.source_id]} -.->|"{label}"| {aliases[link.target_id]}'
            )
        return "\n".join(lines) + "\n"

    def write_artifacts(self, directory: str, stem: str) -> Dict[str, str]:
        output_dir = Path(directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = {
            "json": output_dir / f"{stem}_research_tree.json",
            "markdown": output_dir / f"{stem}_research_tree.md",
            "mermaid": output_dir / f"{stem}_research_tree.mmd",
        }
        paths["json"].write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        paths["markdown"].write_text(self.to_markdown(), encoding="utf-8")
        paths["mermaid"].write_text(self.to_mermaid(), encoding="utf-8")
        return {key: str(value) for key, value in paths.items()}
