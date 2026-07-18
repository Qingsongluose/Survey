"""Standalone G1/G2 cross-tree experts."""

from __future__ import annotations

import json
from typing import Dict, List, Optional

from src.article_structure_tree import ArticleStructureTree
from src.research_tree import ResearchTree
from src.six_expert.contracts import AcceptanceCriteria, CrossTreeRequest
from src.six_expert.fact_store import FactStore
from src.six_expert.writing_experts import compact_article_summary


def compact_research_summary(tree: ResearchTree) -> Dict[str, object]:
    return {
        "topic": tree.topic,
        "frontier": [
            {
                "paper_id": node_id,
                "title": node.title,
                "abstract_excerpt": node.abstract[:500],
                "limitation": node.limitation,
                "depth": node.depth,
                "root_id": node.root_id,
            }
            for node_id, node in tree.nodes.items()
            if node.expansion_status == "pending" and node.depth < tree.max_depth
        ],
        "nodes": [
            {
                "paper_id": node_id,
                "title": node.title,
                "limitation": node.limitation,
                "depth": node.depth,
                "root_id": node.root_id,
            }
            for node_id, node in tree.nodes.items()
        ],
        "edges": [
            {
                "parent_id": edge.parent_id,
                "child_id": edge.child_id,
                "limitation": edge.limitation,
                "rationale": edge.rationale,
                "relation_score": edge.relation_score,
                "verified": edge.verified,
            }
            for edge in tree.edges
        ],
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


class _GlobalExpert:
    expert_id = ""
    preferred_research_expert = ""
    preferred_writing_expert = ""
    allowed_actions = ()
    target_metrics = ()

    def __init__(self, model):
        self.model = model
        self.last_parse_error = ""

    def build_prompt(
        self,
        research_tree: ResearchTree,
        article_tree: ArticleStructureTree,
        draft: str,
        store: FactStore,
    ) -> str:
        raise NotImplementedError

    def parse_response(
        self,
        response: object,
        research_tree: ResearchTree,
        article_tree: ArticleStructureTree,
    ) -> Optional[CrossTreeRequest]:
        payload = _strict_json_object(response)
        if payload is None:
            self.last_parse_error = "response is not one strict JSON object"
            return None
        item = payload.get("request")
        if item is None:
            self.last_parse_error = ""
            return None
        if not isinstance(item, dict):
            self.last_parse_error = "request is not an object or null"
            return None
        target = str(item.get("target_writing_node_id", ""))
        if (
            target not in article_tree.nodes
            or article_tree.nodes[target].node_type != "subsection"
        ):
            self.last_parse_error = "target is not a valid subsection"
            return None
        action = str(item.get("expected_writing_action", "")).upper()
        if action not in self.allowed_actions:
            self.last_parse_error = "unexpected writing action"
            return None
        preferred_nodes = [
            str(node_id)
            for node_id in item.get("preferred_research_node_ids", [])
            if str(node_id) in research_tree.nodes
        ]
        query = str(item.get("research_query", "")).strip()
        if not query:
            self.last_parse_error = "research query is empty"
            return None
        request = CrossTreeRequest(
            request_id=str(
                item.get("request_id") or f"{self.expert_id.lower()}_request_01"
            ),
            expert_id=self.expert_id,
            diagnosed_writing_gap=str(
                item.get("diagnosed_writing_gap", "")
            ).strip(),
            target_writing_node_id=target,
            preferred_research_node_ids=list(dict.fromkeys(preferred_nodes)),
            research_query=query,
            requested_evidence_type=str(
                item.get("requested_evidence_type", "")
            ).strip(),
            preferred_research_expert=self.preferred_research_expert,
            preferred_writing_expert=self.preferred_writing_expert,
            expected_writing_action=action,
            acceptance_criteria=AcceptanceCriteria.from_dict(
                item.get("acceptance_criteria", {})
            ),
            confidence=_bounded(item.get("confidence", 0.0)),
            severity=_bounded(item.get("severity", 0.0)),
            estimated_cost=_bounded(item.get("estimated_cost", 0.0)),
            target_metrics=[
                str(metric)
                for metric in item.get("target_metrics", list(self.target_metrics))
                if str(metric)
            ],
        )
        self.last_parse_error = ""
        return request

    def propose(
        self,
        research_tree: ResearchTree,
        article_tree: ArticleStructureTree,
        draft: str,
        store: FactStore,
    ) -> Optional[CrossTreeRequest]:
        prompt = self.build_prompt(research_tree, article_tree, draft, store)
        try:
            response = self.model.chat(prompt, temperature=0)
        except Exception as exc:
            self.last_parse_error = f"model call failed: {exc}"
            return None
        return self.parse_response(response, research_tree, article_tree)


class EvidenceAlignmentExpert(_GlobalExpert):
    expert_id = "G1"
    preferred_research_expert = "R2"
    preferred_writing_expert = "W2"
    allowed_actions = ("ADD_COMPARISON", "ADD_COMPARISON_TABLE")
    target_metrics = (
        "Dataset & Metric Coverage",
        "In-depth Comparison",
        "Citation Precision",
        "Citation Recall",
        "Citation F1",
    )

    def build_prompt(
        self,
        research_tree: ResearchTree,
        article_tree: ArticleStructureTree,
        draft: str,
        store: FactStore,
    ) -> str:
        research = compact_research_summary(research_tree)
        article = compact_article_summary(article_tree, max_content_chars=500)
        return (
            "You are G1 EvidenceAlignmentExpert, a standalone cross-tree expert. "
            "Diagnose at most one concrete evidence/dataset/metric/comparison/"
            "citation gap and bind it to one feasible research expansion. Prefer "
            "the pairing G1 -> R2 -> EvidencePacket -> W2.\n"
            "Return exactly one JSON object and no markdown. Return "
            '{"request":null} if no sufficiently concrete gap exists. Otherwise:\n'
            '{"request":{"request_id":"g1_request_01","diagnosed_writing_gap":"",'
            '"target_writing_node_id":"sub_0001","preferred_research_node_ids":[],'
            '"research_query":"","requested_evidence_type":"",'
            '"expected_writing_action":"ADD_COMPARISON_TABLE",'
            '"acceptance_criteria":{"min_paper_count":3,'
            '"required_fields":["paper_ids","datasets","metrics","provenance"],'
            '"min_confidence":0.65,"min_comparable_methods":3,'
            '"min_shared_datasets":1,"min_shared_metrics":2},'
            '"confidence":0.0,"severity":0.0,"estimated_cost":0.0,'
            '"target_metrics":[]}}.\n'
            "Use only listed node IDs. The action must be ADD_COMPARISON or "
            "ADD_COMPARISON_TABLE. Keep criteria feasible within one parent "
            "expansion and grounded provenance.\n"
            f"RESEARCH_TREE={json.dumps(research, ensure_ascii=False)}\n"
            f"ARTICLE_TREE={json.dumps(article, ensure_ascii=False)}\n"
            f"DRAFT_EXCERPT={json.dumps(str(draft)[:10000], ensure_ascii=False)}"
        )


class CriticalSynthesisExpert(_GlobalExpert):
    expert_id = "G2"
    preferred_research_expert = "R1"
    preferred_writing_expert = "W1"
    allowed_actions = ("ADD_RESIDUAL_LIMITATION", "REWRITE_FUTURE_WORK")
    target_metrics = ("Critical Analysis", "Research Gaps", "Future Work")

    def build_prompt(
        self,
        research_tree: ResearchTree,
        article_tree: ArticleStructureTree,
        draft: str,
        store: FactStore,
    ) -> str:
        research = compact_research_summary(research_tree)
        article = compact_article_summary(article_tree, max_content_chars=500)
        return (
            "You are G2 CriticalSynthesisExpert, a standalone cross-tree expert. "
            "Find at most one descriptive-only or generic critical-analysis gap "
            "that can be grounded by following a partially resolved limitation. "
            "Prefer G2 -> R1 -> EvidencePacket -> W1.\n"
            "Return exactly one JSON object and no markdown. Return "
            '{"request":null} if no concrete gap exists. Otherwise:\n'
            '{"request":{"request_id":"g2_request_01","diagnosed_writing_gap":"",'
            '"target_writing_node_id":"sub_0001","preferred_research_node_ids":[],'
            '"research_query":"","requested_evidence_type":"residual limitation",'
            '"expected_writing_action":"ADD_RESIDUAL_LIMITATION",'
            '"acceptance_criteria":{"min_paper_count":2,'
            '"required_fields":["paper_ids","limitations","solutions",'
            '"residual_gaps","provenance"],"min_confidence":0.60},'
            '"confidence":0.0,"severity":0.0,"estimated_cost":0.0,'
            '"target_metrics":[]}}.\n'
            "Use only listed node IDs. Action must be ADD_RESIDUAL_LIMITATION "
            "or REWRITE_FUTURE_WORK. Require an original limitation, attempted "
            "solution, residual boundary, and actionable direction.\n"
            f"RESEARCH_TREE={json.dumps(research, ensure_ascii=False)}\n"
            f"ARTICLE_TREE={json.dumps(article, ensure_ascii=False)}\n"
            f"DRAFT_EXCERPT={json.dumps(str(draft)[:10000], ensure_ascii=False)}"
        )
