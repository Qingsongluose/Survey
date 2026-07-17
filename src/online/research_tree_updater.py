"""Append-only online maintenance for a persisted ResearchTree."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence

from src.online.models import utc_now_iso
from src.research_tree import PaperNode, ResearchTree, TreeEdge


@dataclass
class RelationDecision:
    accepted: bool
    score: float
    limitation: str = ""
    rationale: str = ""
    relation_type: str = "limitation_solution"


class LLMRelationJudge:
    """Verify a proposed parent-child relation with an APIModel-like object."""

    def __init__(self, model):
        self.model = model

    @staticmethod
    def _payload(text: str) -> Optional[Dict[str, object]]:
        cleaned = str(text or "").strip()
        fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.I | re.S)
        if fenced:
            cleaned = fenced.group(1).strip()
        try:
            payload = json.loads(cleaned)
        except (TypeError, ValueError):
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start < 0 or end <= start:
                return None
            try:
                payload = json.loads(cleaned[start : end + 1])
            except (TypeError, ValueError):
                return None
        return payload if isinstance(payload, dict) else None

    def judge(
        self,
        topic: str,
        parent: PaperNode,
        child_info: Dict[str, object],
    ) -> RelationDecision:
        prompt = f"""
You are validating an incremental research-tree edge for the topic:
"{topic}"

Earlier candidate parent:
Title: {parent.title}
Date: {parent.date}
Abstract: {parent.abstract[:1600]}
Known limitation: {parent.limitation}

Newer candidate child:
Title: {child_info.get("title", "")}
Date: {child_info.get("date", "")}
Abstract: {str(child_info.get("abs", ""))[:1600]}

Decide whether the newer paper DIRECTLY responds to, extends, or resolves a
specific technical limitation of the earlier paper. Topical similarity alone
is not enough. Return only JSON:
{{
  "accepted": true,
  "score": 0.0,
  "limitation": "specific parent limitation that motivates the child",
  "rationale": "specific mechanism by which the child responds",
  "relation_type": "limitation_solution"
}}
"""
        payload = self._payload(self.model.chat(prompt, temperature=0.1))
        if not payload:
            return RelationDecision(False, 0.0, rationale="relation judge parse failure")
        try:
            score = float(payload.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        accepted_raw = payload.get("accepted", False)
        accepted = (
            accepted_raw
            if isinstance(accepted_raw, bool)
            else str(accepted_raw).strip().lower() in {"true", "yes", "1"}
        )
        return RelationDecision(
            accepted=bool(accepted),
            score=max(0.0, min(1.0, score)),
            limitation=str(payload.get("limitation", "")).strip(),
            rationale=str(payload.get("rationale", "")).strip(),
            relation_type=str(
                payload.get("relation_type", "limitation_solution")
            ).strip()
            or "limitation_solution",
        )


class OnlineResearchTreeUpdater:
    """Conservatively append new papers without reparenting existing nodes."""

    def __init__(
        self,
        db,
        relation_judge: Optional[LLMRelationJudge] = None,
        parent_similarity_threshold: float = 0.55,
        parent_match_margin: float = 0.02,
        min_relation_score: float = 0.55,
        parent_candidate_limit: int = 5,
        allow_unverified_primary: bool = False,
        allow_unknown_dates: bool = True,
    ):
        self.db = db
        self.relation_judge = relation_judge
        self.parent_similarity_threshold = float(parent_similarity_threshold)
        self.parent_match_margin = max(0.0, float(parent_match_margin))
        self.min_relation_score = float(min_relation_score)
        self.parent_candidate_limit = max(1, int(parent_candidate_limit))
        self.allow_unverified_primary = bool(allow_unverified_primary)
        self.allow_unknown_dates = bool(allow_unknown_dates)

    @staticmethod
    def _parse_date(value: object) -> Optional[datetime]:
        text = str(value or "").strip()
        if not text:
            return None
        try:
            return datetime.fromisoformat(text[:10])
        except ValueError:
            return None

    def _temporal_status(self, parent: PaperNode, child_date: str) -> str:
        parent_date = self._parse_date(parent.date)
        parsed_child = self._parse_date(child_date)
        if parent_date is None or parsed_child is None:
            return "unknown"
        return "valid" if parsed_child > parent_date else "invalid"

    @staticmethod
    def _parent_profile(node: PaperNode) -> str:
        return "\n".join(
            [
                node.title,
                node.abstract,
                node.limitation,
                " ".join(node.queries),
            ]
        ).strip()

    def _candidate_parents(
        self,
        tree: ResearchTree,
        child_info: Dict[str, object],
    ) -> List[Dict[str, object]]:
        ids: List[str] = []
        profiles: List[str] = []
        child_date = str(child_info.get("date", ""))
        for paper_id, node in tree.nodes.items():
            temporal_status = self._temporal_status(node, child_date)
            if temporal_status == "invalid":
                continue
            if temporal_status == "unknown" and not self.allow_unknown_dates:
                continue
            if node.depth >= tree.max_depth:
                continue
            if len(tree.children_ids(paper_id)) >= tree.branch_width:
                continue
            ids.append(paper_id)
            profiles.append(self._parent_profile(node))
        if not ids:
            return []
        query = f"{child_info.get('title', '')}\n{child_info.get('abs', '')}".strip()
        ranked = self.db.rank_texts_by_query(
            query, profiles, num=min(self.parent_candidate_limit, len(profiles))
        )
        return [
            {
                "paper_id": ids[int(index)],
                "similarity": float(score),
                "temporal_status": self._temporal_status(
                    tree.nodes[ids[int(index)]], child_date
                ),
            }
            for index, score in ranked
            if 0 <= int(index) < len(ids)
        ]

    @staticmethod
    def _paper_node(
        paper_id: str, info: Dict[str, object], status: str
    ) -> PaperNode:
        return PaperNode(
            paper_id=str(paper_id),
            title=str(info.get("title", "")),
            abstract=str(info.get("abs", info.get("abstract", ""))),
            date=str(
                info.get("date")
                or info.get("published_at")
                or info.get("updated_at")
                or ""
            ),
            expansion_status=status,
        )

    @staticmethod
    def _refresh_existing(node: PaperNode, info: Dict[str, object]) -> bool:
        before = (node.title, node.abstract, node.date)
        node.title = str(info.get("title", node.title))
        node.abstract = str(info.get("abs", info.get("abstract", node.abstract)))
        node.date = str(
            info.get("date")
            or info.get("published_at")
            or info.get("updated_at")
            or node.date
        )
        return before != (node.title, node.abstract, node.date)

    def _record_event(
        self,
        tree: ResearchTree,
        route: Dict[str, object],
    ) -> None:
        revision = int(tree.construction_metadata.get("online_revision", 0)) + 1
        tree.construction_metadata["online_revision"] = revision
        events = tree.construction_metadata.setdefault("online_updates", [])
        if not isinstance(events, list):
            events = []
            tree.construction_metadata["online_updates"] = events
        events.append({"revision": revision, "timestamp": utc_now_iso(), **route})

    def update_paper(
        self, tree: ResearchTree, paper_id: str
    ) -> Dict[str, object]:
        paper_id = str(paper_id)
        infos = self.db.get_paper_info_from_ids([paper_id])
        if not infos:
            raise ValueError(f"Online paper not found in incremental database: {paper_id}")
        info = dict(infos[0])
        info.setdefault("date", self.db.get_date_from_ids([paper_id])[0])

        existing = tree.get_node(paper_id)
        if existing is not None:
            changed = self._refresh_existing(existing, info)
            route = {
                "paper_id": paper_id,
                "action": "updated_existing" if changed else "already_present",
                "node_type": (
                    "primary" if paper_id in tree.nodes else "supporting"
                ),
            }
            self._record_event(tree, route)
            return route

        candidates = self._candidate_parents(tree, info)
        best_score = float(candidates[0]["similarity"]) if candidates else -1.0
        second_score = (
            float(candidates[1]["similarity"]) if len(candidates) > 1 else -1.0
        )
        margin_ok = (
            len(candidates) <= 1
            or best_score - second_score >= self.parent_match_margin
        )
        accepted_parent = None
        decision = None
        if best_score >= self.parent_similarity_threshold and margin_ok:
            if self.relation_judge is not None:
                for candidate in candidates:
                    parent = tree.nodes[str(candidate["paper_id"])]
                    current = self.relation_judge.judge(tree.topic, parent, info)
                    if current.accepted and current.score >= self.min_relation_score:
                        accepted_parent = candidate
                        decision = current
                        break
            elif self.allow_unverified_primary:
                accepted_parent = candidates[0]
                decision = RelationDecision(
                    accepted=True,
                    score=best_score,
                    limitation=(
                        "Provisional semantic relation; the causal limitation "
                        "has not been verified by a relation judge."
                    ),
                    rationale=(
                        "High embedding similarity to the parent profile; "
                        "requires later causal verification."
                    ),
                )

        primary_capacity = len(tree.nodes) < tree.node_budget
        if accepted_parent is not None and decision is not None and primary_capacity:
            parent_id = str(accepted_parent["paper_id"])
            node = self._paper_node(
                paper_id,
                info,
                "online_verified" if self.relation_judge is not None else "online_provisional",
            )
            edge = TreeEdge(
                parent_id=parent_id,
                child_id=paper_id,
                limitation=decision.limitation,
                rationale=decision.rationale,
                retrieval_score=float(accepted_parent["similarity"]),
                relation_score=float(decision.score),
                verified=self.relation_judge is not None,
                temporal_status=str(accepted_parent["temporal_status"]),
                from_causal_edge=False,
            )
            tree.add_child(parent_id, node, edge)
            tree.expansion_trace.append(paper_id)
            action = "added_primary_child"
        else:
            parent_id = (
                str(candidates[0]["paper_id"]) if candidates else None
            )
            node = self._paper_node(paper_id, info, "online_supporting")
            tree.add_supporting_node(node)
            action = (
                "added_supporting_budget"
                if accepted_parent is not None and not primary_capacity
                else "added_supporting"
            )

        if paper_id not in tree.anchor_ids:
            tree.anchor_ids.append(paper_id)
        route = {
            "paper_id": paper_id,
            "title": str(info.get("title", "")),
            "action": action,
            "parent_id": parent_id,
            "best_parent_score": best_score,
            "second_parent_score": second_score,
            "parent_match_margin": (
                best_score - second_score if len(candidates) > 1 else None
            ),
            "relation_verified": bool(
                action == "added_primary_child" and self.relation_judge is not None
            ),
            "candidate_parents": candidates,
        }
        self._record_event(tree, route)
        errors = tree.validate()
        if errors:
            raise RuntimeError(f"Invalid ResearchTree after online update: {errors}")
        return route

    def update(
        self, tree: ResearchTree, paper_ids: Sequence[str]
    ) -> List[Dict[str, object]]:
        return [self.update_paper(tree, str(paper_id)) for paper_id in paper_ids]
