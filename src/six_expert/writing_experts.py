"""W1/W2 conservative writing-tree guards."""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence

from src.article_structure_tree import ArticleStructureTree
from src.six_expert.contracts import WritingProposal
from src.six_expert.fact_store import FactStore


def compact_article_summary(
    tree: ArticleStructureTree, max_content_chars: int = 700
) -> Dict[str, object]:
    sections = []
    for section_id in tree.section_ids():
        section = tree.nodes[section_id]
        subsections = []
        for node_id in tree.subsection_ids(section_id):
            node = tree.nodes[node_id]
            subsections.append(
                {
                    "node_id": node_id,
                    "title": node.title,
                    "description": node.description,
                    "evidence_count": len(node.evidence_ids),
                    "content_excerpt": node.content[:max_content_chars],
                }
            )
        sections.append(
            {
                "node_id": section_id,
                "title": section.title,
                "description": section.description,
                "subsections": subsections,
            }
        )
    return {
        "topic": tree.topic,
        "title": tree.nodes[tree.root_id].title,
        "sections": sections,
    }


def _strict_json_object(text: object) -> Optional[Dict[str, object]]:
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        return None
    try:
        payload = json.loads(stripped)
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _bounded(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(0.0, min(1.0, number))


class _WritingGuard:
    expert_id = ""
    allowed_actions: Sequence[str] = ()
    target_metrics: Sequence[str] = ()
    max_proposals = 2

    def __init__(self, model):
        self.model = model
        self.last_parse_error = ""

    def build_prompt(
        self,
        tree: ArticleStructureTree,
        draft: str,
        store: FactStore,
    ) -> str:
        raise NotImplementedError

    def parse_response(
        self, response: object, tree: ArticleStructureTree
    ) -> List[WritingProposal]:
        payload = _strict_json_object(response)
        if payload is None:
            self.last_parse_error = "response is not one strict JSON object"
            return []
        items = payload.get("proposals", [])
        if not isinstance(items, list):
            self.last_parse_error = "proposals is not a list"
            return []
        proposals: List[WritingProposal] = []
        for index, item in enumerate(items, start=1):
            if len(proposals) >= self.max_proposals:
                break
            if not isinstance(item, dict):
                continue
            action = str(item.get("action_type", "KEEP")).upper()
            if action not in self.allowed_actions:
                continue
            targets = [
                str(node_id)
                for node_id in item.get("target_node_ids", [])
                if str(node_id) in tree.nodes
            ]
            destination = item.get("destination_node_id")
            destination = (
                str(destination)
                if destination is not None and str(destination) in tree.nodes
                else None
            )
            if action != "KEEP" and not targets:
                continue
            proposals.append(
                WritingProposal(
                    proposal_id=str(
                        item.get("proposal_id")
                        or f"{self.expert_id.lower()}_{index:02d}"
                    ),
                    expert_id=self.expert_id,
                    action_type=action,
                    target_node_ids=list(dict.fromkeys(targets)),
                    destination_node_id=destination,
                    confidence=_bounded(item.get("confidence", 0.0)),
                    expected_metric_gain=_bounded(
                        item.get("expected_metric_gain", 0.0)
                    ),
                    structural_risk=_bounded(item.get("structural_risk", 0.0)),
                    rationale=str(item.get("rationale", "")).strip(),
                    required_evidence_packet_ids=[
                        str(packet_id)
                        for packet_id in item.get(
                            "required_evidence_packet_ids", []
                        )
                        if str(packet_id)
                    ],
                    target_metrics=[
                        str(metric)
                        for metric in item.get(
                            "target_metrics", list(self.target_metrics)
                        )
                        if str(metric)
                    ],
                )
            )
        self.last_parse_error = ""
        return proposals

    def propose(
        self,
        tree: ArticleStructureTree,
        draft: str,
        store: FactStore,
    ) -> List[WritingProposal]:
        prompt = self.build_prompt(tree, draft, store)
        try:
            response = self.model.chat(prompt, temperature=0)
        except Exception as exc:
            self.last_parse_error = f"model call failed: {exc}"
            return []
        return self.parse_response(response, tree)


class ObjectiveNarrativeGuard(_WritingGuard):
    expert_id = "W1"
    allowed_actions = (
        "REWRITE_OBJECTIVE",
        "REWRITE_DESCRIPTION",
        "ADD_TRANSITION",
        "REORDER_SECTION",
        "MOVE_SUBSECTION",
        "KEEP",
    )
    target_metrics = (
        "Objective Clarity",
        "writing-side SDR",
        "Classification-Evolution Coherence",
    )

    def build_prompt(
        self,
        tree: ArticleStructureTree,
        draft: str,
        store: FactStore,
    ) -> str:
        summary = compact_article_summary(tree)
        return (
            "You are W1 ObjectiveNarrativeGuard. Diagnose the article once, "
            "conservatively. Check scope, explicit research questions, whether "
            "major sections serve the objective, ordering, introduction/conclusion "
            "correspondence, off-topic sections, and missing transitions.\n"
            "Return exactly one JSON object and no markdown. Schema:\n"
            '{"proposals":[{"proposal_id":"w1_01","action_type":"'
            'REWRITE_OBJECTIVE|REWRITE_DESCRIPTION|ADD_TRANSITION|'
            'REORDER_SECTION|MOVE_SUBSECTION|KEEP","target_node_ids":["sub_0001"],'
            '"destination_node_id":null,"confidence":0.0,"expected_metric_gain":0.0,'
            '"structural_risk":0.0,"rationale":"specific edit instruction",'
            '"required_evidence_packet_ids":[],"target_metrics":[]}]}.\n'
            "Return at most two proposals. Never propose delete, merge, or split. "
            "MOVE_SUBSECTION is medium risk. Use only node IDs in the input.\n"
            f"ARTICLE_TREE={json.dumps(summary, ensure_ascii=False)}\n"
            f"DRAFT_EXCERPT={json.dumps(str(draft)[:12000], ensure_ascii=False)}"
        )


class TaxonomyComparisonGuard(_WritingGuard):
    expert_id = "W2"
    allowed_actions = (
        "ADD_COMPARISON",
        "ADD_COMPARISON_TABLE",
        "REWRITE_DESCRIPTION",
        "REORDER_SUBSECTION",
        "MOVE_SUBSECTION",
        "MERGE_SUBSECTIONS",
        "SPLIT_SUBSECTION",
        "KEEP",
    )
    target_metrics = (
        "Classification-Evolution Coherence",
        "In-depth Comparison",
    )

    def build_prompt(
        self,
        tree: ArticleStructureTree,
        draft: str,
        store: FactStore,
    ) -> str:
        summary = compact_article_summary(tree)
        return (
            "You are W2 TaxonomyComparisonGuard. Diagnose the article once. "
            "Check unclear/overlapping categories, distant similar methods, "
            "unrelated grouping, repetition, missing comparison dimensions, "
            "pros/cons/trade-offs, and shared datasets or metrics.\n"
            "Return exactly one JSON object and no markdown. Schema:\n"
            '{"proposals":[{"proposal_id":"w2_01","action_type":"'
            'ADD_COMPARISON|ADD_COMPARISON_TABLE|REWRITE_DESCRIPTION|'
            'REORDER_SUBSECTION|MOVE_SUBSECTION|MERGE_SUBSECTIONS|'
            'SPLIT_SUBSECTION|KEEP","target_node_ids":["sub_0001"],'
            '"destination_node_id":null,"confidence":0.0,"expected_metric_gain":0.0,'
            '"structural_risk":0.0,"rationale":"specific edit instruction",'
            '"required_evidence_packet_ids":[],"target_metrics":[]}]}.\n'
            "Return at most two proposals. Prefer low-risk comparison or "
            "description edits. Merge/split must be high confidence and must "
            "state what evidence prevents information loss; it will not execute "
            "without independent support. Never propose deletion. Use only input IDs.\n"
            f"ARTICLE_TREE={json.dumps(summary, ensure_ascii=False)}\n"
            f"DRAFT_EXCERPT={json.dumps(str(draft)[:12000], ensure_ascii=False)}"
        )
