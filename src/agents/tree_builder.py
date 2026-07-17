"""Phase-3 tree construction over the original MESS retrieval pool."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

from src.research_tree import CrossLink, PaperNode, ResearchTree, TreeEdge

logger = logging.getLogger("MESS")


class EvolutionaryTreeBuilder:
    """Build a strict MESS-style tree backbone with sparse secondary links."""

    CROSS_LINK_TYPES = {
        "secondary_influence",
        "merge_from",
        "shared_mechanism",
        "comparison",
        "retrieval_causal",
    }

    def __init__(self, model, db):
        self.model = model
        self.db = db

    @staticmethod
    def _clean_json_response(text: str) -> str:
        if not text:
            return "{}"
        cleaned = text.strip()
        fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.I | re.S)
        if fenced:
            cleaned = fenced.group(1).strip()
        return cleaned

    @staticmethod
    def _parse_date(value: str) -> Optional[datetime]:
        if not value:
            return None
        try:
            return datetime.strptime(str(value)[:10], "%Y-%m-%d")
        except ValueError:
            return None

    def _temporal_status(self, parent_id: str, child_id: str, dates: Dict[str, str]) -> str:
        parent_date = self._parse_date(dates.get(parent_id, ""))
        child_date = self._parse_date(dates.get(child_id, ""))
        if not parent_date or not child_date:
            return "unknown"
        return "valid" if child_date > parent_date else "invalid"

    def _paper_node(self, paper_id: str, dates: Dict[str, str]) -> Optional[PaperNode]:
        infos = self.db.get_paper_info_from_ids([paper_id])
        if not infos:
            return None
        paper = infos[0]
        return PaperNode(
            paper_id=paper_id,
            title=paper.get("title", ""),
            abstract=paper.get("abs", ""),
            date=dates.get(paper_id, ""),
            expansion_status="constructed",
        )

    @staticmethod
    def _edge_lookup(causal_edges: Sequence[Dict[str, str]]) -> Dict[Tuple[str, str], Dict[str, str]]:
        return {
            (str(edge.get("source", "")), str(edge.get("target", ""))): edge
            for edge in causal_edges
            if edge.get("source") and edge.get("target")
        }

    def _fallback_payload(
        self,
        paper_ids: Sequence[str],
        causal_edges: Sequence[Dict[str, str]],
        dates: Dict[str, str],
        node_budget: int,
    ) -> Dict[str, object]:
        prioritized_ids: List[str] = []
        allowed = set(paper_ids)
        for edge in causal_edges:
            for key in ("source", "target"):
                paper_id = str(edge.get(key, ""))
                if paper_id in allowed and paper_id not in prioritized_ids:
                    prioritized_ids.append(paper_id)
        for paper_id in paper_ids:
            if paper_id not in prioritized_ids:
                prioritized_ids.append(paper_id)
        selected = sorted(
            prioritized_ids[:node_budget],
            key=lambda paper_id: (dates.get(paper_id, "9999-99-99"), paper_id),
        )
        selected_set = set(selected)
        parent_by_child: Dict[str, str] = {}
        reason_by_pair = self._edge_lookup(causal_edges)
        for edge in causal_edges:
            parent_id = str(edge.get("source", ""))
            child_id = str(edge.get("target", ""))
            if parent_id not in selected_set or child_id not in selected_set:
                continue
            if child_id in parent_by_child:
                continue
            if self._temporal_status(parent_id, child_id, dates) == "invalid":
                continue
            parent_by_child[child_id] = parent_id
        nodes = []
        for paper_id in selected:
            parent_id = parent_by_child.get(paper_id)
            causal = reason_by_pair.get((parent_id, paper_id), {}) if parent_id else {}
            nodes.append(
                {
                    "paper_id": paper_id,
                    "parent_id": parent_id,
                    "limitation": str(causal.get("reason", "")),
                    "rationale": "Recovered from the original MESS causal edge.",
                    "relation_score": 0.0,
                }
            )
        return {"branches": [{"branch_name": "MESS causal-edge fallback", "nodes": nodes}]}

    def _payload_to_tree(
        self,
        topic: str,
        payload: Dict[str, object],
        allowed_ids: Sequence[str],
        causal_edges: Sequence[Dict[str, str]],
        dates: Dict[str, str],
        max_depth: int,
        node_budget: int,
        max_cross_links_per_node: int,
        min_cross_link_score: float,
        parse_status: str,
        raw_response: str,
    ) -> ResearchTree:
        allowed = set(allowed_ids)
        records: List[Dict[str, object]] = []
        seen = set()
        branch_names: List[str] = []
        branches = payload.get("branches", []) if isinstance(payload, dict) else []
        if not isinstance(branches, list):
            branches = []
        for branch in branches:
            if not isinstance(branch, dict):
                continue
            branch_name = str(branch.get("branch_name", "Unnamed branch")).strip()
            branch_names.append(branch_name)
            nodes = branch.get("nodes", [])
            if not isinstance(nodes, list):
                continue
            for item in nodes:
                if not isinstance(item, dict) or len(records) >= node_budget:
                    continue
                paper_id = str(item.get("paper_id", "")).strip()
                if paper_id not in allowed or paper_id in seen:
                    continue
                parent_id = str(item.get("parent_id") or "").strip() or None
                if parent_id == paper_id or parent_id not in allowed:
                    parent_id = None
                records.append(
                    {
                        "paper_id": paper_id,
                        "parent_id": parent_id,
                        "branch_name": branch_name,
                        "limitation": str(item.get("limitation", "")).strip(),
                        "rationale": str(item.get("rationale", "")).strip(),
                        "relation_score": item.get("relation_score", 0.0),
                    }
                )
                seen.add(paper_id)

        selected_ids = {str(record["paper_id"]) for record in records}
        for record in records:
            parent_id = record["parent_id"]
            if parent_id not in selected_ids:
                record["parent_id"] = None
            elif self._temporal_status(str(parent_id), str(record["paper_id"]), dates) == "invalid":
                record["parent_id"] = None

        causal_lookup = self._edge_lookup(causal_edges)
        tree = ResearchTree(
            topic,
            max(1, max_depth),
            branch_width=max(1, len(branch_names)),
            node_budget=max(1, node_budget),
            max_cross_links_per_node=max(0, max_cross_links_per_node),
        )
        tree.anchor_ids = list(dict.fromkeys(allowed_ids))
        tree.construction_metadata = {
            "strategy": "mess_phase3_tree_builder",
            "parse_status": parse_status,
            "input_paper_count": len(allowed_ids),
            "selected_paper_count": len(records),
            "branch_names": branch_names,
            "raw_response": raw_response,
        }

        pending = list(records)
        while pending:
            progressed = False
            for record in list(pending):
                paper_id = str(record["paper_id"])
                parent_id = record["parent_id"]
                if parent_id and parent_id not in tree.nodes:
                    continue
                node = self._paper_node(paper_id, dates)
                if node is None:
                    pending.remove(record)
                    progressed = True
                    continue
                if not parent_id or tree.nodes[str(parent_id)].depth >= tree.max_depth:
                    node.expansion_status = "constructed_root"
                    node.root_selection = {
                        "strategy": "mess_phase3_tree_builder",
                        "branch_name": record["branch_name"],
                    }
                    tree.add_root(node)
                else:
                    causal = causal_lookup.get((str(parent_id), paper_id), {})
                    limitation = str(record["limitation"] or causal.get("reason", "Evolutionary relation"))
                    rationale = str(record["rationale"] or "Ordered by the MESS-style Phase-3 tree builder.")
                    try:
                        relation_score = float(record["relation_score"])
                    except (TypeError, ValueError):
                        relation_score = 0.0
                    edge = TreeEdge(
                        parent_id=str(parent_id),
                        child_id=paper_id,
                        limitation=limitation,
                        rationale=rationale,
                        relation_score=max(0.0, min(1.0, relation_score)),
                        verified=False,
                        temporal_status=self._temporal_status(str(parent_id), paper_id, dates),
                        from_causal_edge=(str(parent_id), paper_id) in causal_lookup,
                    )
                    tree.add_child(str(parent_id), node, edge)
                tree.expansion_trace.append(paper_id)
                pending.remove(record)
                progressed = True
            if not progressed:
                # Break a cycle or unresolved parent deterministically by making
                # the earliest remaining paper a new branch root.
                pending.sort(key=lambda item: (dates.get(str(item["paper_id"]), "9999-99-99"), str(item["paper_id"])))
                pending[0]["parent_id"] = None

        # Preserve unused MESS causal edges as non-traversal relations, then
        # add only high-confidence LLM-proposed secondary relations.  The
        # primary tree remains the sole source of depth and chapter ownership.
        primary_pairs = {(edge.parent_id, edge.child_id) for edge in tree.edges}
        cross_link_candidates: List[Dict[str, object]] = []
        raw_cross_links = payload.get("cross_links", []) if isinstance(payload, dict) else []
        if isinstance(raw_cross_links, list):
            for item in raw_cross_links:
                if not isinstance(item, dict):
                    continue
                source_id = str(item.get("source_id", "")).strip()
                target_id = str(item.get("target_id", "")).strip()
                pair = (source_id, target_id)
                if source_id not in allowed or target_id not in allowed:
                    continue
                if source_id not in tree.nodes and target_id not in tree.nodes:
                    continue
                if pair in primary_pairs or source_id == target_id:
                    continue
                if self._temporal_status(source_id, target_id, dates) == "invalid":
                    continue
                try:
                    relation_score = float(item.get("relation_score", 0.0))
                except (TypeError, ValueError):
                    relation_score = 0.0
                relation_score = max(0.0, min(1.0, relation_score))
                from_causal_edge = pair in causal_lookup
                if not from_causal_edge and relation_score < min_cross_link_score:
                    continue
                relation_type = str(item.get("relation_type", "secondary_influence")).strip()
                if relation_type not in self.CROSS_LINK_TYPES:
                    relation_type = "secondary_influence"
                cross_link_candidates.append(
                    {
                        "source_id": source_id,
                        "target_id": target_id,
                        "relation_type": relation_type,
                        "rationale": str(item.get("rationale", "")).strip(),
                        "relation_score": relation_score,
                        "from_causal_edge": from_causal_edge,
                    }
                )

        # A supplied causal edge is relation evidence even if Phase 3 selected
        # a different primary parent.  Keep it automatically when both papers
        # occur in the tree instead of asking the model to rediscover it.
        for (source_id, target_id), causal in causal_lookup.items():
            pair = (source_id, target_id)
            if source_id not in allowed or target_id not in allowed:
                continue
            if source_id not in tree.nodes and target_id not in tree.nodes:
                continue
            if pair in primary_pairs or source_id == target_id:
                continue
            if self._temporal_status(source_id, target_id, dates) == "invalid":
                continue
            cross_link_candidates.append(
                {
                    "source_id": source_id,
                    "target_id": target_id,
                    "relation_type": "retrieval_causal",
                    "rationale": str(causal.get("reason", "MESS limitation-driven retrieval relation")),
                    "relation_score": 0.75,
                    "from_causal_edge": True,
                }
            )

        # Prefer retrieved causal evidence, then stronger inferred relations.
        cross_link_candidates.sort(
            key=lambda item: (
                -int(bool(item["from_causal_edge"])),
                -float(item["relation_score"]),
                str(item["source_id"]),
                str(item["target_id"]),
            )
        )
        seen_cross_link_pairs = set()
        for item in cross_link_candidates:
            pair = (str(item["source_id"]), str(item["target_id"]))
            if pair in seen_cross_link_pairs:
                continue
            seen_cross_link_pairs.add(pair)
            added_supporting_ids = []
            for endpoint_id in pair:
                if endpoint_id in tree.nodes or endpoint_id in tree.supporting_nodes:
                    continue
                supporting_node = self._paper_node(endpoint_id, dates)
                if supporting_node is None:
                    continue
                tree.add_supporting_node(supporting_node)
                added_supporting_ids.append(endpoint_id)
            try:
                tree.add_cross_link(
                    CrossLink(
                        source_id=pair[0],
                        target_id=pair[1],
                        relation_type=str(item["relation_type"]),
                        rationale=str(item["rationale"]),
                        relation_score=float(item["relation_score"]),
                        verified=False,
                        temporal_status=self._temporal_status(pair[0], pair[1], dates),
                        from_causal_edge=bool(item["from_causal_edge"]),
                    )
                )
            except ValueError:
                # Duplicate edges and per-node limits are intentionally strict.
                for endpoint_id in added_supporting_ids:
                    tree.supporting_nodes.pop(endpoint_id, None)
                continue

        # Do not retain an auxiliary paper if all of its proposed links were
        # rejected by the score, temporal, duplicate, or sparsity constraints.
        used_supporting_ids = {
            endpoint_id
            for link in tree.cross_links
            for endpoint_id in (link.source_id, link.target_id)
            if endpoint_id in tree.supporting_nodes
        }
        tree.supporting_nodes = {
            paper_id: node
            for paper_id, node in tree.supporting_nodes.items()
            if paper_id in used_supporting_ids
        }

        errors = tree.validate()
        if errors:
            raise RuntimeError(f"Invalid MESS-style research tree: {errors}")
        exact_causal_edges = sum(1 for edge in tree.edges if edge.from_causal_edge)
        causal_cross_links = sum(1 for link in tree.cross_links if link.from_causal_edge)
        supplied_pairs = set(causal_lookup)
        preserved_causal_pairs = {
            (edge.parent_id, edge.child_id) for edge in tree.edges if edge.from_causal_edge
        } | {
            (link.source_id, link.target_id)
            for link in tree.cross_links
            if link.from_causal_edge
        }
        tree.construction_metadata.update(
            {
                "constructed_edge_count": len(tree.edges),
                "exact_causal_edge_count": exact_causal_edges,
                "cross_link_count": len(tree.cross_links),
                "supporting_paper_count": len(tree.supporting_nodes),
                "causal_cross_link_count": causal_cross_links,
                "causal_edge_support_ratio": (
                    round(exact_causal_edges / len(tree.edges), 6) if tree.edges else 0.0
                ),
                "supplied_causal_edge_coverage": (
                    round(exact_causal_edges / len(supplied_pairs), 6) if supplied_pairs else 0.0
                ),
                "supplied_causal_relation_coverage": (
                    round(len(preserved_causal_pairs) / len(supplied_pairs), 6)
                    if supplied_pairs
                    else 0.0
                ),
            }
        )
        return tree

    def build(
        self,
        topic: str,
        paper_ids: Sequence[str],
        causal_edges: Optional[Sequence[Dict[str, str]]] = None,
        branch_num: int = 3,
        max_depth: int = 4,
        node_budget: int = 24,
        max_cross_links_per_node: int = 2,
        min_cross_link_score: float = 0.75,
    ) -> ResearchTree:
        unique_ids = list(dict.fromkeys(paper_ids))
        infos = self.db.get_paper_info_from_ids(unique_ids)
        date_values = self.db.get_date_from_ids(unique_ids)
        dates = dict(zip(unique_ids, date_values))
        papers_data = [
            {
                "paper_id": paper.get("id", ""),
                "title": paper.get("title", ""),
                "date": dates.get(paper.get("id", ""), ""),
                "abstract": str(paper.get("abs", ""))[:600],
            }
            for paper in infos
            if paper and paper.get("id") in set(unique_ids)
        ]
        papers_data.sort(key=lambda item: (item["date"] or "9999-99-99", item["paper_id"]))
        causal_edges = list(causal_edges or [])
        prompt = f"""
You are performing Phase 3 of MESS for the survey topic "{topic}".

Papers:
{json.dumps(papers_data[:60], ensure_ascii=False)}

MESS causal edges from recursive retrieval:
{json.dumps(causal_edges, ensure_ascii=False)}

Construct an evolutionary PAPER TREE BACKBONE instead of the original MESS branch list.

Requirements:
1. Create about {max(1, branch_num)} distinct technical branches.
2. Select at most {max(1, node_budget)} papers. Use only exact paper_id values above.
3. Every selected paper has at most one parent. A branch root has parent_id=null.
4. A parent must be technically relevant and earlier than its child.
5. Prefer supplied causal edges; otherwise create a parent relation only when defensible.
6. Maximum root-to-leaf edge depth is {max(1, max_depth)}.
7. For each non-root, state the parent's limitation and how the child responds.
8. Do not force unrelated papers into the tree.
9. A paper may have one primary parent plus at most {max(0, max_cross_links_per_node)} secondary incoming cross-links.
10. Cross-links do not create extra tree parents. Return them separately only for strong secondary influence, method merging, shared mechanisms, or comparison. At least one endpoint must be a selected tree paper; the other endpoint may be any exact paper_id above and will be treated only as supporting evidence.
11. Do not duplicate a primary parent relation in cross_links. Give inferred cross-links a score below {max(0.0, min(1.0, min_cross_link_score)):.2f} when the evidence is weak.

Return only JSON:
{{
  "branches": [
    {{
      "branch_name": "technical trajectory",
      "nodes": [
        {{
          "paper_id": "exact id",
          "parent_id": null,
          "limitation": "",
          "rationale": "why this is a branch root",
          "relation_score": 1.0
        }},
        {{
          "paper_id": "exact child id",
          "parent_id": "exact parent id",
          "limitation": "specific parent limitation",
          "rationale": "specific response mechanism",
          "relation_score": 0.0
        }}
      ]
    }}
  ],
  "cross_links": [
    {{
      "source_id": "exact earlier paper id",
      "target_id": "exact later paper id",
      "relation_type": "secondary_influence|merge_from|shared_mechanism|comparison",
      "rationale": "specific secondary relation supported by the abstracts",
      "relation_score": 0.0
    }}
  ]
}}
"""
        raw_response = self.model.chat(prompt, temperature=0.2)
        parse_status = "llm"
        try:
            payload = json.loads(self._clean_json_response(raw_response))
            if not isinstance(payload, dict) or not isinstance(payload.get("branches"), list):
                raise ValueError("missing branches")
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("[Phase 3 Tree] Invalid JSON; using causal-edge fallback: %s", exc)
            payload = self._fallback_payload(unique_ids, causal_edges, dates, node_budget)
            parse_status = "causal_edge_fallback"

        tree = self._payload_to_tree(
            topic=topic,
            payload=payload,
            allowed_ids=unique_ids,
            causal_edges=causal_edges,
            dates=dates,
            max_depth=max_depth,
            node_budget=node_budget,
            max_cross_links_per_node=max_cross_links_per_node,
            min_cross_link_score=max(0.0, min(1.0, min_cross_link_score)),
            parse_status=parse_status,
            raw_response=raw_response,
        )
        logger.info("[Phase 3 Tree] Built MESS-style tree: %s", tree.stats())
        return tree
