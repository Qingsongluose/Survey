"""Persistent article-structure intermediate representation.

The retrieval tree explains how papers evolve.  This tree instead owns the
survey's generation structure: article -> sections -> subsections.  Stable node
IDs, evidence ownership, generated content, and dirty/revision state make it
possible to update an online survey without regenerating or renumbering the
whole outline.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set


@dataclass
class ArticleNode:
    """One structural unit of a generated survey."""

    node_id: str
    node_type: str
    title: str
    description: str = ""
    parent_id: Optional[str] = None
    order: int = 0
    evidence_ids: List[str] = field(default_factory=list)
    primary_evidence_ids: List[str] = field(default_factory=list)
    generation_evidence_ids: List[str] = field(default_factory=list)
    supporting_evidence_ids: List[str] = field(default_factory=list)
    content: str = ""
    content_hash: str = ""
    figure_artifacts: List[Dict[str, object]] = field(default_factory=list)
    status: str = "planned"
    revision: int = 0
    created_version: int = 1
    updated_version: int = 1


class ArticleStructureTree:
    """A stable, versioned tree for survey outline and generated content."""

    schema_version = "1.2"
    ROOT_ID = "article_root"
    NODE_TYPES = {"article", "section", "subsection"}

    def __init__(self, topic: str, title: str, version: int = 1):
        self.topic = topic
        self.version = max(1, int(version))
        self.root_id = self.ROOT_ID
        self.nodes: Dict[str, ArticleNode] = {
            self.root_id: ArticleNode(
                node_id=self.root_id,
                node_type="article",
                title=title or topic or "Literature Survey",
                status="planned",
                created_version=self.version,
                updated_version=self.version,
            )
        }
        self.source_outline = ""
        self.generation_metadata: Dict[str, object] = {}
        self.update_log: List[Dict[str, object]] = []

    @staticmethod
    def _hash_content(content: str) -> str:
        return hashlib.sha256((content or "").encode("utf-8")).hexdigest()

    @classmethod
    def from_parsed_outline(
        cls,
        topic: str,
        outline: str,
        parsed_outline: Dict[str, object],
    ) -> "ArticleStructureTree":
        tree = cls(topic=topic, title=str(parsed_outline.get("title", "") or topic))
        tree.source_outline = str(outline or "")
        section_titles = list(parsed_outline.get("sections", []))
        section_descriptions = list(parsed_outline.get("section_descriptions", []))
        subsection_groups = list(parsed_outline.get("subsections", []))
        subsection_description_groups = list(
            parsed_outline.get("subsection_descriptions", [])
        )
        subsection_counter = 0
        for section_index, section_title in enumerate(section_titles, start=1):
            section_id = f"sec_{section_index:04d}"
            tree.nodes[section_id] = ArticleNode(
                node_id=section_id,
                node_type="section",
                title=str(section_title),
                description=(
                    str(section_descriptions[section_index - 1])
                    if section_index - 1 < len(section_descriptions)
                    else ""
                ),
                parent_id=tree.root_id,
                order=section_index - 1,
            )
            subsections = (
                list(subsection_groups[section_index - 1])
                if section_index - 1 < len(subsection_groups)
                else []
            )
            descriptions = (
                list(subsection_description_groups[section_index - 1])
                if section_index - 1 < len(subsection_description_groups)
                else []
            )
            for subsection_index, subsection_title in enumerate(subsections):
                subsection_counter += 1
                subsection_id = f"sub_{subsection_counter:04d}"
                tree.nodes[subsection_id] = ArticleNode(
                    node_id=subsection_id,
                    node_type="subsection",
                    title=str(subsection_title),
                    description=(
                        str(descriptions[subsection_index])
                        if subsection_index < len(descriptions)
                        else ""
                    ),
                    parent_id=section_id,
                    order=subsection_index,
                )
        errors = tree.validate()
        if errors:
            raise ValueError(f"Invalid article structure tree: {errors}")
        return tree

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "ArticleStructureTree":
        node_items = list(payload.get("nodes", []))
        root_payload = next(
            (
                item
                for item in node_items
                if str(item.get("node_id", "")) == str(payload.get("root_id", cls.ROOT_ID))
            ),
            {},
        )
        tree = cls(
            topic=str(payload.get("topic", "")),
            title=str(root_payload.get("title", "") or payload.get("topic", "")),
            version=int(payload.get("version", 1)),
        )
        tree.root_id = str(payload.get("root_id", cls.ROOT_ID))
        tree.nodes = {
            str(item["node_id"]): ArticleNode(**item)
            for item in node_items
            if isinstance(item, dict) and item.get("node_id")
        }
        tree.source_outline = str(payload.get("source_outline", ""))
        tree.generation_metadata = dict(payload.get("generation_metadata", {}))
        tree.update_log = list(payload.get("update_log", []))
        migrated_owner_count = tree.rebuild_primary_evidence_ownership()
        if migrated_owner_count:
            tree.generation_metadata["primary_ownership_migrated"] = True
        tree.migrate_evidence_roles()
        errors = tree.validate()
        if errors:
            raise ValueError(f"Invalid article structure tree: {errors}")
        return tree

    def to_dict(self) -> Dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "topic": self.topic,
            "version": self.version,
            "root_id": self.root_id,
            "nodes": [asdict(node) for node in self.nodes.values()],
            "source_outline": self.source_outline,
            "generation_metadata": self.generation_metadata,
            "update_log": self.update_log,
            "stats": self.stats(),
        }

    def children_ids(self, node_id: str) -> List[str]:
        return [
            node.node_id
            for node in sorted(
                (item for item in self.nodes.values() if item.parent_id == node_id),
                key=lambda item: (item.order, item.node_id),
            )
        ]

    def section_ids(self) -> List[str]:
        return self.children_ids(self.root_id)

    def subsection_ids(self, section_id: Optional[str] = None) -> List[str]:
        if section_id is not None:
            return [
                node_id
                for node_id in self.children_ids(section_id)
                if self.nodes[node_id].node_type == "subsection"
            ]
        result: List[str] = []
        for current_section_id in self.section_ids():
            result.extend(self.subsection_ids(current_section_id))
        return result

    def subsection_node_ids_matrix(self) -> List[List[str]]:
        return [self.subsection_ids(section_id) for section_id in self.section_ids()]

    def content_matrix(self) -> List[List[str]]:
        return [
            [self.nodes[node_id].content for node_id in row]
            for row in self.subsection_node_ids_matrix()
        ]

    def evidence_matrix(self) -> List[List[List[str]]]:
        return [
            [list(self.nodes[node_id].evidence_ids) for node_id in row]
            for row in self.subsection_node_ids_matrix()
        ]

    def generation_evidence_matrix(self) -> List[List[List[str]]]:
        """Return the evidence view intended for subsection writing.

        Trees produced before schema 1.2 have no dedicated generation view;
        those nodes are transparently backed by the legacy ``evidence_ids``.
        """

        return [
            [
                list(
                    self.nodes[node_id].generation_evidence_ids
                    or self.nodes[node_id].evidence_ids
                )
                for node_id in row
            ]
            for row in self.subsection_node_ids_matrix()
        ]

    def to_parsed_outline(self) -> Dict[str, object]:
        sections: List[str] = []
        section_descriptions: List[str] = []
        subsections: List[List[str]] = []
        subsection_descriptions: List[List[str]] = []
        for section_id in self.section_ids():
            section = self.nodes[section_id]
            sections.append(section.title)
            section_descriptions.append(section.description)
            row_ids = self.subsection_ids(section_id)
            subsections.append([self.nodes[node_id].title for node_id in row_ids])
            subsection_descriptions.append(
                [self.nodes[node_id].description for node_id in row_ids]
            )
        return {
            "title": self.nodes[self.root_id].title,
            "sections": sections,
            "section_descriptions": section_descriptions,
            "subsections": subsections,
            "subsection_descriptions": subsection_descriptions,
        }

    def to_outline(self) -> str:
        parsed = self.to_parsed_outline()
        lines = [f"# {parsed['title']}", ""]
        for section_id in self.section_ids():
            section = self.nodes[section_id]
            lines.extend(
                [
                    f"## {section.title}",
                    f"Description: {section.description}",
                    "",
                ]
            )
            for subsection_id in self.subsection_ids(section_id):
                subsection = self.nodes[subsection_id]
                lines.extend(
                    [
                        f"### {subsection.title}",
                        f"Description: {subsection.description}",
                        "",
                    ]
                )
        return "\n".join(lines).rstrip() + "\n"

    def _next_id(self, prefix: str) -> str:
        used = []
        for node_id in self.nodes:
            match = re.fullmatch(rf"{re.escape(prefix)}_(\d+)", node_id)
            if match:
                used.append(int(match.group(1)))
        return f"{prefix}_{max(used, default=0) + 1:04d}"

    def begin_revision(self, reason: str, targets: Optional[Sequence[str]] = None) -> int:
        self.version += 1
        self.update_log.append(
            {
                "version": self.version,
                "reason": str(reason),
                "targets": list(targets or []),
            }
        )
        return self.version

    def add_section(self, title: str, description: str = "") -> str:
        node_id = self._next_id("sec")
        self.nodes[node_id] = ArticleNode(
            node_id=node_id,
            node_type="section",
            title=title,
            description=description,
            parent_id=self.root_id,
            order=len(self.section_ids()),
            status="dirty",
            created_version=self.version,
            updated_version=self.version,
        )
        self.nodes[self.root_id].status = "dirty"
        return node_id

    def add_subsection(self, section_id: str, title: str, description: str = "") -> str:
        if section_id not in self.nodes or self.nodes[section_id].node_type != "section":
            raise ValueError(f"Unknown section: {section_id}")
        node_id = self._next_id("sub")
        self.nodes[node_id] = ArticleNode(
            node_id=node_id,
            node_type="subsection",
            title=title,
            description=description,
            parent_id=section_id,
            order=len(self.subsection_ids(section_id)),
            status="dirty",
            created_version=self.version,
            updated_version=self.version,
        )
        self.nodes[section_id].status = "dirty"
        self.nodes[self.root_id].status = "dirty"
        return node_id

    def attach_evidence(
        self, node_id: str, paper_ids: Sequence[str], replace: bool = False
    ) -> None:
        node = self.nodes.get(node_id)
        if node is None or node.node_type != "subsection":
            raise ValueError(f"Evidence must be attached to a subsection: {node_id}")
        incoming = [str(paper_id) for paper_id in paper_ids if str(paper_id)]
        node.evidence_ids = list(
            dict.fromkeys(incoming if replace else node.evidence_ids + incoming)
        )
        node.updated_version = self.version

    def migrate_evidence_roles(self) -> None:
        """Populate explicit generation/supporting views for legacy trees."""

        for node_id in self.subsection_ids():
            node = self.nodes[node_id]
            union = list(
                dict.fromkeys(
                    [
                        *node.evidence_ids,
                        *node.generation_evidence_ids,
                        *node.supporting_evidence_ids,
                        *node.primary_evidence_ids,
                    ]
                )
            )
            if not node.generation_evidence_ids:
                node.generation_evidence_ids = list(node.evidence_ids)
            if not node.supporting_evidence_ids:
                node.supporting_evidence_ids = [
                    paper_id
                    for paper_id in union
                    if paper_id not in node.primary_evidence_ids
                ]
            node.evidence_ids = union

    def set_evidence_roles(
        self,
        node_id: str,
        generation_ids: Sequence[str],
        supporting_ids: Optional[Sequence[str]] = None,
        replace: bool = True,
    ) -> None:
        """Persist independent generation and supporting evidence views."""

        node = self.nodes.get(node_id)
        if node is None or node.node_type != "subsection":
            raise ValueError(f"Evidence must be attached to a subsection: {node_id}")
        generation = list(
            dict.fromkeys(str(paper_id) for paper_id in generation_ids if str(paper_id))
        )
        supporting = list(
            dict.fromkeys(
                str(paper_id)
                for paper_id in (supporting_ids or [])
                if str(paper_id)
            )
        )
        if not replace:
            generation = list(dict.fromkeys(node.generation_evidence_ids + generation))
            supporting = list(
                dict.fromkeys(node.supporting_evidence_ids + supporting)
            )
        node.generation_evidence_ids = generation
        node.supporting_evidence_ids = supporting
        node.evidence_ids = list(
            dict.fromkeys(
                [
                    *node.primary_evidence_ids,
                    *generation,
                    *supporting,
                ]
            )
        )
        node.updated_version = self.version

    def update_content(self, node_id: str, content: str) -> None:
        node = self.nodes.get(node_id)
        if node is None or node.node_type != "subsection":
            raise ValueError(f"Content must be attached to a subsection: {node_id}")
        content = str(content or "")
        content_hash = self._hash_content(content)
        if content_hash != node.content_hash:
            node.revision += 1
        node.content = content
        node.content_hash = content_hash
        node.status = "clean"
        node.updated_version = self.version

    def primary_evidence_locations(self) -> Dict[str, str]:
        locations: Dict[str, str] = {}
        for node_id in self.subsection_ids():
            node = self.nodes[node_id]
            for paper_id in node.primary_evidence_ids:
                locations.setdefault(str(paper_id), node_id)
        return locations

    def rebuild_primary_evidence_ownership(self) -> int:
        """Migrate legacy shared evidence lists to one deterministic owner.

        ``evidence_ids`` remains a many-to-many supporting-evidence view.
        ``primary_evidence_ids`` is the unique owner map used by online
        invalidation and citation-aware future upgrades.
        """

        owners: Dict[str, str] = {}
        for node_id in self.subsection_ids():
            node = self.nodes[node_id]
            cleaned_primary: List[str] = []
            for paper_id in node.primary_evidence_ids:
                paper_id = str(paper_id)
                if (
                    paper_id
                    and paper_id in node.evidence_ids
                    and paper_id not in owners
                ):
                    owners[paper_id] = node_id
                    cleaned_primary.append(paper_id)
            node.primary_evidence_ids = cleaned_primary

        assigned = 0
        for node_id in self.subsection_ids():
            node = self.nodes[node_id]
            for paper_id in node.evidence_ids:
                paper_id = str(paper_id)
                if paper_id and paper_id not in owners:
                    owners[paper_id] = node_id
                    node.primary_evidence_ids.append(paper_id)
                    assigned += 1
        return assigned

    def claim_primary_evidence(
        self, node_id: str, paper_ids: Sequence[str], replace: bool = False
    ) -> None:
        node = self.nodes.get(node_id)
        if node is None or node.node_type != "subsection":
            raise ValueError(
                f"Primary evidence must be attached to a subsection: {node_id}"
            )
        incoming = list(dict.fromkeys(str(paper_id) for paper_id in paper_ids if str(paper_id)))
        for current_id in self.subsection_ids():
            if current_id == node_id:
                continue
            current = self.nodes[current_id]
            current.primary_evidence_ids = [
                paper_id
                for paper_id in current.primary_evidence_ids
                if paper_id not in incoming
            ]
        if replace:
            node.primary_evidence_ids = incoming
        else:
            node.primary_evidence_ids = list(
                dict.fromkeys(node.primary_evidence_ids + incoming)
            )
        node.evidence_ids = list(dict.fromkeys(node.evidence_ids + incoming))
        node.updated_version = self.version

    def assign_primary_evidence(
        self, candidate_ids_by_node: Dict[str, Sequence[str]]
    ) -> Dict[str, str]:
        """Assign newly retrieved candidates to one owner by ranked position."""

        owners = self.primary_evidence_locations()
        ranked_candidates: Dict[str, List[tuple[int, str]]] = {}
        for node_id, paper_ids in candidate_ids_by_node.items():
            if node_id not in self.nodes:
                continue
            for rank, paper_id in enumerate(
                list(dict.fromkeys(str(item) for item in paper_ids if str(item)))
            ):
                ranked_candidates.setdefault(paper_id, []).append((rank, node_id))

        node_order = {
            node_id: index for index, node_id in enumerate(self.subsection_ids())
        }
        # First guarantee coverage: give each subsection one unclaimed paper
        # when the candidate pool contains enough distinct evidence.
        for node_id in self.subsection_ids():
            if node_id not in candidate_ids_by_node:
                continue
            for paper_id in dict.fromkeys(
                str(item)
                for item in candidate_ids_by_node[node_id]
                if str(item)
            ):
                if paper_id not in owners:
                    self.claim_primary_evidence(node_id, [paper_id])
                    owners[paper_id] = node_id
                    break

        for paper_id, candidates in ranked_candidates.items():
            if paper_id in owners:
                continue
            winner_rank, winner_id = min(
                candidates,
                key=lambda item: (item[0], node_order.get(item[1], 10**9)),
            )
            del winner_rank
            self.claim_primary_evidence(winner_id, [paper_id])
            owners[paper_id] = winner_id

        for node_id in candidate_ids_by_node:
            if node_id not in self.nodes:
                continue
            node = self.nodes[node_id]
            candidate_set = set(str(item) for item in candidate_ids_by_node[node_id])
            node.primary_evidence_ids = [
                paper_id
                for paper_id in node.primary_evidence_ids
                if paper_id in node.evidence_ids
                and (paper_id in candidate_set or owners.get(paper_id) == node_id)
            ]
        return owners

    def compact_evidence_assignments(
        self,
        max_supporting_evidence_per_subsection: int = 3,
        max_supporting_evidence_owners: int = 4,
    ) -> Dict[str, int]:
        """Bound supporting evidence while preserving every primary owner."""

        owners = self.primary_evidence_locations()
        support_counts: Dict[str, int] = {}
        assignment_count = 0
        for node_id in self.subsection_ids():
            node = self.nodes[node_id]
            primary_ids = [
                paper_id for paper_id in node.primary_evidence_ids
                if paper_id in node.evidence_ids
            ]
            supporting_ids: List[str] = []
            support_limit = max(0, int(max_supporting_evidence_per_subsection))
            owner_limit = max(1, int(max_supporting_evidence_owners))
            candidates = list(dict.fromkeys(node.evidence_ids))
            # Do not leave a subsection context-less merely because the same
            # candidate has already reached the global supporting-owner cap.
            # This first fallback is a soft cap; online invalidation still
            # follows the unique primary owner.
            if support_limit and not primary_ids and candidates:
                fallback = candidates[0]
                supporting_ids.append(fallback)
                support_counts[fallback] = support_counts.get(fallback, 0) + 1
            for paper_id in candidates:
                if paper_id in primary_ids or paper_id in supporting_ids:
                    continue
                if len(supporting_ids) >= support_limit:
                    break
                if support_counts.get(paper_id, 0) >= owner_limit:
                    continue
                supporting_ids.append(paper_id)
                support_counts[paper_id] = support_counts.get(paper_id, 0) + 1
            node.evidence_ids = list(dict.fromkeys(primary_ids + supporting_ids))
            assignment_count += len(node.evidence_ids)
        self.generation_metadata["evidence_assignment_policy"] = {
            "primary_owner_count": len(owners),
            "max_supporting_evidence_per_subsection": int(
                max_supporting_evidence_per_subsection
            ),
            "max_supporting_evidence_owners": int(max_supporting_evidence_owners),
        }
        return {
            "primary_owner_count": len(owners),
            "supporting_assignment_count": sum(support_counts.values()),
            "evidence_assignment_count": assignment_count,
        }

    def set_figure_artifacts(
        self, node_id: str, artifacts: Sequence[Dict[str, object]]
    ) -> None:
        node = self.nodes.get(node_id)
        if node is None or node.node_type != "subsection":
            raise ValueError(f"Figures must be attached to a subsection: {node_id}")
        node.figure_artifacts = [dict(artifact) for artifact in artifacts]
        node.updated_version = self.version

    def expand_update_targets(self, target_node_ids: Optional[Sequence[str]]) -> Set[str]:
        if not target_node_ids:
            return set(self.subsection_ids())
        leaves: Set[str] = set()
        for node_id in target_node_ids:
            node = self.nodes.get(str(node_id))
            if node is None:
                raise ValueError(f"Unknown article update node: {node_id}")
            if node.node_type == "subsection":
                leaves.add(node.node_id)
            elif node.node_type == "section":
                leaves.update(self.subsection_ids(node.node_id))
            else:
                leaves.update(self.subsection_ids())
        return leaves

    def mark_dirty(self, target_node_ids: Sequence[str]) -> Set[str]:
        leaf_ids = self.expand_update_targets(target_node_ids)
        for leaf_id in leaf_ids:
            self.nodes[leaf_id].status = "dirty"
            parent_id = self.nodes[leaf_id].parent_id
            if parent_id and parent_id in self.nodes:
                self.nodes[parent_id].status = "dirty"
        self.nodes[self.root_id].status = "dirty"
        return leaf_ids

    def dirty_leaf_ids(self) -> List[str]:
        return [
            node_id
            for node_id in self.subsection_ids()
            if self.nodes[node_id].status == "dirty"
        ]

    def validate(self) -> List[str]:
        errors: List[str] = []
        root = self.nodes.get(self.root_id)
        if root is None or root.node_type != "article" or root.parent_id is not None:
            errors.append("invalid article root")
            return errors
        sibling_orders: Dict[str, Set[int]] = {}
        for node_id, node in self.nodes.items():
            if node.node_type not in self.NODE_TYPES:
                errors.append(f"invalid node type: {node_id}")
            if node_id == self.root_id:
                continue
            parent = self.nodes.get(str(node.parent_id))
            if parent is None:
                errors.append(f"missing parent: {node_id}")
                continue
            if node.node_type == "section" and parent.node_type != "article":
                errors.append(f"section parent is not article: {node_id}")
            if node.node_type == "subsection" and parent.node_type != "section":
                errors.append(f"subsection parent is not section: {node_id}")
            orders = sibling_orders.setdefault(parent.node_id, set())
            if node.order in orders:
                errors.append(f"duplicate sibling order under {parent.node_id}: {node.order}")
            orders.add(node.order)
        return errors

    def stats(self) -> Dict[str, object]:
        subsections = [self.nodes[node_id] for node_id in self.subsection_ids()]
        return {
            "version": self.version,
            "section_count": len(self.section_ids()),
            "subsection_count": len(subsections),
            "dirty_subsection_count": sum(node.status == "dirty" for node in subsections),
            "content_subsection_count": sum(bool(node.content.strip()) for node in subsections),
            "evidence_subsection_count": sum(bool(node.evidence_ids) for node in subsections),
            "evidence_assignment_count": sum(len(node.evidence_ids) for node in subsections),
            "primary_evidence_assignment_count": sum(
                len(node.primary_evidence_ids) for node in subsections
            ),
            "unique_primary_evidence_count": len(self.primary_evidence_locations()),
            "generation_evidence_assignment_count": sum(
                len(node.generation_evidence_ids or node.evidence_ids)
                for node in subsections
            ),
            "supporting_evidence_assignment_count": sum(
                len(node.supporting_evidence_ids)
                for node in subsections
            ),
            "figure_count": sum(
                len(node.figure_artifacts) for node in subsections
            ),
            "ready_figure_count": sum(
                sum(
                    str(figure.get("status", "")) == "clean"
                    for figure in node.figure_artifacts
                )
                for node in subsections
            ),
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Article structure tree: {self.nodes[self.root_id].title}",
            "",
            f"Topic: {self.topic}",
            "",
            f"Stats: `{json.dumps(self.stats(), ensure_ascii=False)}`",
            "",
        ]
        for section_id in self.section_ids():
            section = self.nodes[section_id]
            lines.append(
                f"- **{section.title}** `{section_id}` "
                f"(status={section.status}, order={section.order})"
            )
            for subsection_id in self.subsection_ids(section_id):
                subsection = self.nodes[subsection_id]
                lines.append(
                    f"  - **{subsection.title}** `{subsection_id}` "
                    f"(status={subsection.status}, revision={subsection.revision}, "
                    f"evidence={len(subsection.evidence_ids)}, "
                    f"primary={len(subsection.primary_evidence_ids)}, "
                    f"figures={len(subsection.figure_artifacts)})"
                )
                if subsection.description:
                    lines.append(f"    - Purpose: {subsection.description}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _mermaid_text(value: str, limit: int = 90) -> str:
        value = re.sub(r"[\[\]{}()\"\n\r]", " ", str(value))
        return re.sub(r"\s+", " ", value).strip()[:limit]

    def to_mermaid(self) -> str:
        lines = [
            "flowchart TD",
            f'  {self.root_id}["{self._mermaid_text(self.nodes[self.root_id].title)}"]',
        ]
        for section_id in self.section_ids():
            section = self.nodes[section_id]
            lines.append(f'  {section_id}["{self._mermaid_text(section.title)}"]')
            lines.append(f"  {self.root_id} --> {section_id}")
            for subsection_id in self.subsection_ids(section_id):
                subsection = self.nodes[subsection_id]
                label = (
                    f"{subsection.title} | r{subsection.revision} | "
                    f"{len(subsection.evidence_ids)} papers"
                )
                lines.append(f'  {subsection_id}["{self._mermaid_text(label)}"]')
                lines.append(f"  {section_id} --> {subsection_id}")
        return "\n".join(lines) + "\n"

    def write_artifacts(self, directory: str, stem: str) -> Dict[str, str]:
        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)
        json_path = output / f"{stem}.json"
        markdown_path = output / f"{stem}.md"
        mermaid_path = output / f"{stem}.mmd"
        json_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        markdown_path.write_text(self.to_markdown(), encoding="utf-8")
        mermaid_path.write_text(self.to_mermaid(), encoding="utf-8")
        return {
            "json": str(json_path),
            "markdown": str(markdown_path),
            "mermaid": str(mermaid_path),
        }
