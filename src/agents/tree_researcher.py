"""Depth-first limitation-to-solution retrieval for the tree MESS variant."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.agents.researcher import EvolutionaryResearcher
from src.research_tree import PaperNode, ResearchTree, TreeEdge

logger = logging.getLogger("MESS")


class DepthFirstTreeResearcher:
    """Build an auditable tree while expanding one branch deeply before siblings."""

    def __init__(self, model, db, seed_researcher: Optional[EvolutionaryResearcher] = None):
        self.model = model
        self.db = db
        self.seed_researcher = seed_researcher or EvolutionaryResearcher(model, db)

    @staticmethod
    def _json_payload(text: str):
        if not text:
            return None
        cleaned = text.strip()
        fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            cleaned = fenced.group(1).strip()
        try:
            return json.loads(cleaned)
        except (TypeError, ValueError):
            start_candidates = [index for index in (cleaned.find("{"), cleaned.find("[")) if index >= 0]
            if not start_candidates:
                return None
            start = min(start_candidates)
            end = max(cleaned.rfind("}"), cleaned.rfind("]"))
            if end <= start:
                return None
            try:
                return json.loads(cleaned[start : end + 1])
            except (TypeError, ValueError):
                return None

    def _extract_limitation(self, topic: str, node: PaperNode) -> Optional[Dict[str, object]]:
        prompt = f"""
You are tracing a technical research trajectory about "{topic}".

Paper ID: {node.paper_id}
Title: {node.title}
Abstract: {node.abstract[:1600]}

Identify ONE technically specific limitation that is central enough to motivate a
subsequent paper. Avoid generic statements such as scalability or robustness.
Generate two precise retrieval queries for later work that directly addresses it.

Return only JSON:
{{
  "limitation": "specific mechanism, assumption, or failure",
  "evidence": "short phrase explaining how the abstract supports the limitation",
  "queries": ["query one", "query two"]
}}
"""
        payload = self._json_payload(self.model.chat(prompt, temperature=0.2))
        if isinstance(payload, list):
            queries = [str(item).strip() for item in payload if str(item).strip()][:2]
            return {
                "limitation": f"Primary unresolved limitation of {node.title}",
                "evidence": "legacy list-only model response",
                "queries": queries,
            } if queries else None
        if not isinstance(payload, dict):
            return None
        limitation = str(payload.get("limitation", "")).strip()
        evidence = str(payload.get("evidence", "")).strip()
        queries = payload.get("queries", [])
        if isinstance(queries, str):
            queries = [queries]
        queries = [str(item).strip() for item in queries if str(item).strip()][:3]
        if not limitation or not queries:
            return None
        return {"limitation": limitation, "evidence": evidence, "queries": queries}

    @staticmethod
    def _parse_date(value: str) -> Optional[datetime]:
        if not value:
            return None
        try:
            return datetime.strptime(value[:10], "%Y-%m-%d")
        except ValueError:
            return None

    def _temporal_status(self, parent_id: str, child_id: str) -> str:
        parent_date, child_date = self.db.get_date_from_ids([parent_id, child_id])
        parent_dt = self._parse_date(parent_date)
        child_dt = self._parse_date(child_date)
        if not parent_dt or not child_dt:
            return "unknown"
        return "valid" if child_dt > parent_dt else "invalid"

    def _retrieve_candidates(
        self,
        queries: Sequence[str],
        seen_ids: Iterable[str],
        parent_id: str,
        per_query: int,
    ) -> List[Dict[str, object]]:
        seen = set(seen_ids)
        if hasattr(self.db, "get_ids_with_scores_from_queries"):
            nested = self.db.get_ids_with_scores_from_queries(list(queries), num=per_query)
        else:
            ids_nested = self.db.get_ids_from_queries(list(queries), num=per_query)
            nested = [[(paper_id, 0.0) for paper_id in items] for items in ids_nested]

        merged: Dict[str, Dict[str, object]] = {}
        for query_index, results in enumerate(nested):
            for rank, item in enumerate(results):
                paper_id, raw_score = item
                if paper_id == parent_id or paper_id in seen:
                    continue
                temporal_status = self._temporal_status(parent_id, paper_id)
                if temporal_status == "invalid":
                    continue
                reciprocal_rank = 1.0 / (rank + 1)
                record = merged.setdefault(
                    paper_id,
                    {
                        "paper_id": paper_id,
                        "retrieval_score": 0.0,
                        "raw_score": float(raw_score),
                        "query_hits": set(),
                        "temporal_status": temporal_status,
                    },
                )
                record["retrieval_score"] = max(float(record["retrieval_score"]), reciprocal_rank)
                record["query_hits"].add(query_index)

        candidates: List[Dict[str, object]] = []
        for record in merged.values():
            record["retrieval_score"] = float(record["retrieval_score"]) + 0.05 * (
                len(record["query_hits"]) - 1
            )
            record["query_hits"] = sorted(record["query_hits"])
            info = self.db.get_paper_info_from_ids([record["paper_id"]])
            if not info:
                continue
            paper = info[0]
            record.update(
                {
                    "title": paper.get("title", ""),
                    "abstract": paper.get("abs", ""),
                    "date": self.db.get_date_from_ids([record["paper_id"]])[0],
                }
            )
            candidates.append(record)
        return sorted(candidates, key=lambda item: (-float(item["retrieval_score"]), str(item["paper_id"])))

    def _judge_solutions(
        self,
        topic: str,
        parent: PaperNode,
        limitation: str,
        candidates: Sequence[Dict[str, object]],
        branch_width: int,
        min_relation_score: float,
        allow_unverified_fallback: bool,
    ) -> List[Dict[str, object]]:
        if not candidates:
            return []
        compact_candidates = [
            {
                "paper_id": item["paper_id"],
                "title": item["title"],
                "date": item["date"],
                "abstract": str(item["abstract"])[:800],
            }
            for item in candidates
        ]
        prompt = f"""
Topic: {topic}
Source paper: {parent.title}
Source limitation: {limitation}

Candidate later papers:
{json.dumps(compact_candidates, ensure_ascii=False)}

Select at most {branch_width} papers that DIRECTLY address the stated limitation.
Reject merely topically similar papers. Score directness from 0 to 1 and explain
the concrete mechanism by which each selected paper responds.

Return only JSON:
{{"solutions": [{{"paper_id": "exact id", "score": 0.0, "rationale": "mechanistic response"}}]}}
"""
        payload = self._json_payload(self.model.chat(prompt, temperature=0.1))
        candidate_by_id = {str(item["paper_id"]): item for item in candidates}
        selected: List[Dict[str, object]] = []
        if isinstance(payload, dict) and isinstance(payload.get("solutions"), list):
            for solution in payload["solutions"]:
                if not isinstance(solution, dict):
                    continue
                paper_id = str(solution.get("paper_id", ""))
                if paper_id not in candidate_by_id:
                    continue
                try:
                    relation_score = float(solution.get("score", 0.0))
                except (TypeError, ValueError):
                    relation_score = 0.0
                if relation_score < min_relation_score:
                    continue
                record = dict(candidate_by_id[paper_id])
                record.update(
                    {
                        "relation_score": min(1.0, max(0.0, relation_score)),
                        "rationale": str(solution.get("rationale", "")).strip(),
                        "verified": True,
                    }
                )
                selected.append(record)
                if len(selected) >= branch_width:
                    break
        if selected or isinstance(payload, dict):
            return selected

        if not allow_unverified_fallback:
            return []

        # Optional resilience mode for an API formatting failure.  These edges
        # are explicitly marked unverified and disabled by default.
        for item in candidates[:branch_width]:
            record = dict(item)
            record.update(
                {
                    "relation_score": 0.0,
                    "rationale": "Retrieved for the limitation; relation judge unavailable.",
                    "verified": False,
                }
            )
            selected.append(record)
        return selected

    @staticmethod
    def _title_tokens(title: str) -> set:
        return set(re.findall(r"[a-z0-9]+", title.lower()))

    @staticmethod
    def _year(value: str) -> int:
        try:
            return int(str(value)[:4])
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _normalize_scores(values: Dict[str, float], flat_value: float) -> Dict[str, float]:
        if not values:
            return {}
        low = min(values.values())
        high = max(values.values())
        if high - low < 1e-12:
            return {key: flat_value for key in values}
        return {key: (value - low) / (high - low) for key, value in values.items()}

    def _fallback_root_signals(
        self,
        candidates: Sequence[str],
        titles: Dict[str, str],
        years: Dict[str, int],
        similarity_threshold: float,
    ) -> Dict[str, Dict[str, object]]:
        """Title-token fallback for toy databases without embedding signals."""
        similarities: Dict[str, Dict[str, float]] = {}
        for paper_id in candidates:
            source_tokens = self._title_tokens(titles.get(paper_id, ""))
            similarities[paper_id] = {}
            for other_id in candidates:
                target_tokens = self._title_tokens(titles.get(other_id, ""))
                union = source_tokens | target_tokens
                similarities[paper_id][other_id] = (
                    len(source_tokens & target_tokens) / len(union) if union else 0.0
                )
        relevance_raw = {
            paper_id: 1.0 - rank / max(1, len(candidates) - 1)
            for rank, paper_id in enumerate(candidates)
        }
        future_raw = {
            paper_id: sum(
                similarity
                for other_id, similarity in similarities[paper_id].items()
                if years.get(other_id, 0) > years.get(paper_id, 0)
                and similarity >= similarity_threshold
            )
            for paper_id in candidates
        }
        relevance = self._normalize_scores(relevance_raw, flat_value=1.0)
        future = self._normalize_scores(future_raw, flat_value=0.0)
        return {
            paper_id: {
                "topic_relevance_raw": relevance_raw[paper_id],
                "topic_relevance": relevance[paper_id],
                "future_support_raw": future_raw[paper_id],
                "future_support": future[paper_id],
                "similarities": similarities[paper_id],
            }
            for paper_id in candidates
        }

    def _select_hybrid_roots(
        self,
        topic: str,
        anchor_ids: Sequence[str],
        root_num: int,
        min_followup_years: int,
        similarity_threshold: float,
        min_topic_relevance: float,
        diversity_weight: float,
    ) -> List[Tuple[str, Dict[str, object]]]:
        """Select roots using time eligibility, future support, and semantic MMR."""
        candidates = list(dict.fromkeys(anchor_ids))
        if not candidates:
            return []
        titles = dict(zip(candidates, self.db.get_title_from_ids(candidates)))
        dates = dict(zip(candidates, self.db.get_date_from_ids(candidates)))
        years = {paper_id: self._year(dates.get(paper_id, "")) for paper_id in candidates}
        if hasattr(self.db, "get_root_candidate_signals"):
            signals = self.db.get_root_candidate_signals(
                topic, candidates, similarity_threshold=similarity_threshold
            )
        else:
            signals = self._fallback_root_signals(
                candidates, titles, years, similarity_threshold
            )

        survey_pattern = re.compile(r"\b(survey|review|systematic review|meta-analysis)\b", re.I)

        def build_records(apply_relevance_floor: bool) -> List[Dict[str, object]]:
            records = []
            for rank, paper_id in enumerate(candidates):
                signal = signals.get(paper_id, {})
                relevance_raw = float(signal.get("topic_relevance_raw", 0.0))
                if survey_pattern.search(titles.get(paper_id, "")):
                    continue
                if apply_relevance_floor and relevance_raw < min_topic_relevance:
                    continue
                records.append(
                    {
                        "paper_id": paper_id,
                        "anchor_rank": rank,
                        "year": years.get(paper_id, 0),
                        "topic_relevance_raw": relevance_raw,
                        "topic_relevance": float(signal.get("topic_relevance", 0.0)),
                        "future_support_raw": float(signal.get("future_support_raw", 0.0)),
                        "future_support": float(signal.get("future_support", 0.0)),
                        "similarities": signal.get("similarities", {}),
                    }
                )
            return records

        records = build_records(apply_relevance_floor=True)
        if len(records) < root_num:
            records = build_records(apply_relevance_floor=False)
        if not records:
            return []

        known_years = [int(record["year"]) for record in records if int(record["year"]) > 0]
        latest_year = max(known_years, default=0)
        earliest_year = min(known_years, default=latest_year)
        cutoff_year = latest_year - max(0, min_followup_years) if latest_year else 0
        year_span = max(1, latest_year - earliest_year)
        for record in records:
            year = int(record["year"])
            headroom = (latest_year - year) / year_span if year and latest_year else 0.0
            record["temporal_headroom"] = max(0.0, min(1.0, headroom))
            record["temporally_eligible"] = bool(year and year <= cutoff_year)
            record["base_score"] = (
                0.45 * float(record["topic_relevance"])
                + 0.35 * float(record["future_support"])
                + 0.20 * float(record["temporal_headroom"])
            )

        eligible = [record for record in records if record["temporally_eligible"]]
        selection_pool = eligible if len(eligible) >= root_num else records
        selected: List[Tuple[str, Dict[str, object]]] = []
        selected_ids: List[str] = []
        while selection_pool and len(selected) < root_num:
            ranked = []
            for record in selection_pool:
                similarities = record.get("similarities", {})
                max_overlap = max(
                    (float(similarities.get(selected_id, 0.0)) for selected_id in selected_ids),
                    default=0.0,
                )
                diversity_penalty = diversity_weight * max(0.0, max_overlap)
                final_score = float(record["base_score"]) - diversity_penalty
                ranked.append(
                    (
                        final_score,
                        float(record["base_score"]),
                        -int(record["anchor_rank"]),
                        record,
                        max_overlap,
                        diversity_penalty,
                    )
                )
            _, _, _, best, max_overlap, diversity_penalty = max(
                ranked, key=lambda item: item[:3]
            )
            paper_id = str(best["paper_id"])
            metadata = {
                "strategy": "time_constrained_evolutionary_mmr",
                "anchor_rank": int(best["anchor_rank"]),
                "publication_year": int(best["year"]),
                "latest_candidate_year": latest_year,
                "temporal_cutoff_year": cutoff_year,
                "temporally_eligible": bool(best["temporally_eligible"]),
                "topic_relevance_raw": round(float(best["topic_relevance_raw"]), 6),
                "topic_relevance": round(float(best["topic_relevance"]), 6),
                "future_support_raw": round(float(best["future_support_raw"]), 6),
                "future_support": round(float(best["future_support"]), 6),
                "temporal_headroom": round(float(best["temporal_headroom"]), 6),
                "max_selected_similarity": round(float(max_overlap), 6),
                "diversity_penalty": round(float(diversity_penalty), 6),
                "base_score": round(float(best["base_score"]), 6),
                "final_score": round(float(best["base_score"]) - diversity_penalty, 6),
            }
            selected.append((paper_id, metadata))
            selected_ids.append(paper_id)
            selection_pool = [item for item in selection_pool if item["paper_id"] != paper_id]
        return selected

    def _paper_node(self, paper_id: str, retrieval_score: float = 0.0, relation_score: float = 0.0) -> Optional[PaperNode]:
        infos = self.db.get_paper_info_from_ids([paper_id])
        if not infos:
            return None
        paper = infos[0]
        return PaperNode(
            paper_id=paper_id,
            title=paper.get("title", ""),
            abstract=paper.get("abs", ""),
            date=self.db.get_date_from_ids([paper_id])[0],
            retrieval_score=retrieval_score,
            relation_score=relation_score,
        )

    def _expand_depth_first(
        self,
        tree: ResearchTree,
        paper_id: str,
        local_remaining: List[int],
        candidate_multiplier: int,
        min_relation_score: float,
        allow_unverified_fallback: bool,
    ) -> None:
        node = tree.nodes[paper_id]
        tree.expansion_trace.append(paper_id)
        if node.depth >= tree.max_depth:
            node.expansion_status = "depth_limit"
            return
        if local_remaining[0] <= 0 or len(tree.nodes) >= tree.node_budget:
            node.expansion_status = "budget_limit"
            return

        limitation = self._extract_limitation(tree.topic, node)
        if not limitation:
            node.expansion_status = "no_limitation"
            return
        node.limitation = str(limitation["limitation"])
        node.limitation_evidence = str(limitation["evidence"])
        node.queries = list(limitation["queries"])

        per_query = max(tree.branch_width, tree.branch_width * candidate_multiplier)
        candidates = self._retrieve_candidates(
            node.queries,
            seen_ids=tree.paper_ids(),
            parent_id=paper_id,
            per_query=per_query,
        )[:per_query]
        selected = self._judge_solutions(
            topic=tree.topic,
            parent=node,
            limitation=node.limitation,
            candidates=candidates,
            branch_width=min(tree.branch_width, local_remaining[0]),
            min_relation_score=min_relation_score,
            allow_unverified_fallback=allow_unverified_fallback,
        )
        child_ids: List[str] = []
        for item in selected:
            if local_remaining[0] <= 0 or len(tree.nodes) >= tree.node_budget:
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
            local_remaining[0] -= 1
            child_ids.append(child.paper_id)

        node.expansion_status = "expanded" if child_ids else "no_solution"
        # Recursive calls occur immediately for the best child.  A sibling is
        # expanded only after the entire first subtree has finished.
        for child_id in child_ids:
            self._expand_depth_first(
                tree,
                child_id,
                local_remaining,
                candidate_multiplier,
                min_relation_score,
                allow_unverified_fallback,
            )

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
    ) -> ResearchTree:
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
        tree = ResearchTree(topic, max_depth, max(1, branch_width), max(1, node_budget))
        tree.anchor_ids = list(dict.fromkeys(anchor_ids))
        for root_id, root_metadata in root_selections:
            node = self._paper_node(root_id)
            if node:
                node.root_selection = root_metadata
                tree.add_root(node)
        if not tree.root_ids:
            return tree

        remaining = tree.node_budget - len(tree.nodes)
        per_root = remaining // len(tree.root_ids)
        extras = remaining % len(tree.root_ids)
        for index, root_id in enumerate(tree.root_ids):
            allowance = per_root + (1 if index < extras else 0)
            self._expand_depth_first(
                tree,
                root_id,
                [allowance],
                max(1, candidate_multiplier),
                min_relation_score,
                allow_unverified_fallback,
            )

        errors = tree.validate()
        if errors:
            raise RuntimeError(f"Invalid research tree: {errors}")
        logger.info("[Tree Retrieval] Completed: %s", tree.stats())
        return tree
