"""Conservative wrtree1 mutations that preserve unaffected prose."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set

from src.article_structure_tree import ArticleStructureTree
from src.six_expert.contracts import EvidencePacket, WritingProposal


CONTENT_GUIDANCE_ACTIONS = {
    "REWRITE_OBJECTIVE",
    "REWRITE_DESCRIPTION",
    "ADD_TRANSITION",
    "ADD_COMPARISON",
    "ADD_COMPARISON_TABLE",
    "ADD_RESIDUAL_LIMITATION",
    "REWRITE_FUTURE_WORK",
}


class ConservativeArticleEditor:
    """Apply only reversible, non-deleting structural guidance."""

    @staticmethod
    def _append_guidance(existing: str, proposal: WritingProposal) -> str:
        guidance = (
            f"[Six-expert {proposal.action_type} guidance] "
            f"{proposal.rationale.strip()}"
        ).strip()
        if guidance in existing:
            return existing
        return f"{existing.rstrip()}\n{guidance}".strip()

    @staticmethod
    def _reorder_after(
        tree: ArticleStructureTree, node_id: str, destination_id: str
    ) -> None:
        node = tree.nodes[node_id]
        destination = tree.nodes[destination_id]
        if node.parent_id != destination.parent_id:
            raise ValueError("Reorder targets must share a parent")
        siblings = tree.children_ids(str(node.parent_id))
        siblings.remove(node_id)
        destination_index = siblings.index(destination_id)
        siblings.insert(destination_index + 1, node_id)
        for order, sibling_id in enumerate(siblings):
            tree.nodes[sibling_id].order = order

    @staticmethod
    def _move_subsection(
        tree: ArticleStructureTree, node_id: str, section_id: str
    ) -> None:
        node = tree.nodes[node_id]
        destination = tree.nodes[section_id]
        if node.node_type != "subsection" or destination.node_type != "section":
            raise ValueError("MOVE_SUBSECTION requires subsection -> section")
        old_parent = str(node.parent_id)
        node.parent_id = section_id
        node.order = len(tree.subsection_ids(section_id)) - 1
        for order, sibling_id in enumerate(tree.subsection_ids(old_parent)):
            tree.nodes[sibling_id].order = order

    def apply(
        self,
        proposal: WritingProposal,
        tree: ArticleStructureTree,
        evidence_packet: Optional[EvidencePacket] = None,
        allow_high_risk: bool = False,
    ) -> Dict[str, object]:
        action = proposal.action_type
        before_content = {
            node_id: tree.nodes[node_id].content for node_id in tree.subsection_ids()
        }
        record: Dict[str, object] = {
            "proposal": proposal.to_dict(),
            "applied": False,
            "dirty_leaf_ids": [],
            "reason": "",
        }
        if action == "KEEP":
            record["reason"] = "keep_is_noop"
            return record
        if action in {"MERGE_SUBSECTIONS", "SPLIT_SUBSECTION"}:
            # First implementation never deletes or synthesizes structural
            # content automatically, even after arbiter support.
            record["reason"] = "high_risk_non_deleting_editor_rejects_merge_split"
            return record
        unknown = [node_id for node_id in proposal.target_node_ids if node_id not in tree.nodes]
        if unknown:
            record["reason"] = f"unknown_targets:{unknown}"
            return record
        if evidence_packet is not None and not evidence_packet.criteria_satisfied:
            record["reason"] = "insufficient_evidence_packet"
            return record

        targets: Set[str] = set()
        if action in CONTENT_GUIDANCE_ACTIONS:
            pass
        elif action in {"REORDER_SECTION", "REORDER_SUBSECTION"}:
            if not proposal.destination_node_id or len(proposal.target_node_ids) != 1:
                record["reason"] = "reorder_requires_one_target_and_destination"
                return record
            if proposal.destination_node_id not in tree.nodes:
                record["reason"] = "unknown_reorder_destination"
                return record
            target = tree.nodes[proposal.target_node_ids[0]]
            destination = tree.nodes[proposal.destination_node_id]
            if (
                target.node_type != destination.node_type
                or target.parent_id != destination.parent_id
            ):
                record["reason"] = "reorder_requires_same_type_siblings"
                return record
        elif action == "MOVE_SUBSECTION":
            if not proposal.destination_node_id or len(proposal.target_node_ids) != 1:
                record["reason"] = "move_requires_one_target_and_destination"
                return record
            if proposal.destination_node_id not in tree.nodes:
                record["reason"] = "unknown_move_destination"
                return record
            target = tree.nodes[proposal.target_node_ids[0]]
            destination = tree.nodes[proposal.destination_node_id]
            if (
                target.node_type != "subsection"
                or destination.node_type != "section"
            ):
                record["reason"] = "move_requires_subsection_to_section"
                return record
        else:
            record["reason"] = f"unsupported_action:{action}"
            return record

        tree.begin_revision(
            reason=f"six_expert:{proposal.expert_id}:{action}",
            targets=proposal.target_node_ids,
        )
        if action in CONTENT_GUIDANCE_ACTIONS:
            for node_id in proposal.target_node_ids:
                node = tree.nodes[node_id]
                if node.node_type == "subsection":
                    node.description = self._append_guidance(
                        node.description, proposal
                    )
                elif node.node_type == "section":
                    node.description = self._append_guidance(
                        node.description, proposal
                    )
                targets.update(tree.expand_update_targets([node_id]))
        elif action in {"REORDER_SECTION", "REORDER_SUBSECTION"}:
            self._reorder_after(
                tree,
                proposal.target_node_ids[0],
                proposal.destination_node_id,
            )
            targets.update(
                tree.expand_update_targets(
                    [proposal.target_node_ids[0], proposal.destination_node_id]
                )
            )
        elif action == "MOVE_SUBSECTION":
            self._move_subsection(
                tree,
                proposal.target_node_ids[0],
                proposal.destination_node_id,
            )
            targets.add(proposal.target_node_ids[0])

        if evidence_packet is not None:
            target_id = evidence_packet.target_writing_node_id
            if target_id in tree.nodes and tree.nodes[target_id].node_type == "subsection":
                tree.attach_evidence(
                    target_id, evidence_packet.paper_ids, replace=False
                )
                targets.add(target_id)
        dirty = sorted(tree.mark_dirty(sorted(targets))) if targets else []
        unchanged_ids = set(before_content) - set(dirty)
        if any(
            tree.nodes[node_id].content != before_content[node_id]
            for node_id in unchanged_ids
        ):
            raise RuntimeError("Conservative editor changed unaffected content")
        tree.source_outline = tree.to_outline()
        errors = tree.validate()
        if errors:
            raise RuntimeError(f"Invalid wrtree1 mutation: {errors}")
        record.update(
            {
                "applied": True,
                "dirty_leaf_ids": dirty,
                "reason": "applied",
                "evidence_packet_id": (
                    evidence_packet.packet_id if evidence_packet else None
                ),
            }
        )
        return record
