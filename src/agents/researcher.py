from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

if TYPE_CHECKING:
    from src.database import database
    from src.model import APIModel

logger = logging.getLogger("MESS")


class EvolutionaryResearcher:
    """Phase 1 and Phase 2 retrieval for MESS."""

    def __init__(self, model: APIModel, db: database):
        self.model = model
        self.db = db
        self.last_temporal_metadata: Dict[str, object] = {"enabled": False}

    def _parse_list_from_text(self, text: str) -> List[str]:
        if not text:
            return []
        try:
            text = text.strip()
            if "```" in text:
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            parsed = json.loads(text)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            lines = text.split("\n")
            return [line.strip("- ").strip() for line in lines if line.strip()][:5]

    @staticmethod
    def _year(value: str) -> int:
        try:
            return int(str(value)[:4])
        except (TypeError, ValueError):
            return 0

    def _temporal_stratified_anchors(
        self,
        topic: str,
        candidate_num: int,
        per_stratum: int,
    ) -> List[str]:
        """Select deterministic foundation/development/recent anchors.

        The large FAISS pool supplies recall; semantic relevance, accumulated
        support from later papers, and a small diversity penalty choose a
        bounded set.  No paper title or publication year is hard-coded.
        """
        ranked = self.db.get_ids_with_scores_from_query(topic, num=max(1, candidate_num))
        candidate_ids = [paper_id for paper_id, _ in ranked]
        if not candidate_ids or per_stratum <= 0:
            self.last_temporal_metadata = {
                "enabled": True,
                "candidate_count": len(candidate_ids),
                "selected": [],
            }
            return []

        titles = dict(zip(candidate_ids, self.db.get_title_from_ids(candidate_ids)))
        dates = dict(zip(candidate_ids, self.db.get_date_from_ids(candidate_ids)))
        years = {paper_id: self._year(dates.get(paper_id, "")) for paper_id in candidate_ids}
        known_years = [year for year in years.values() if year]
        if not known_years:
            return []
        earliest_year = min(known_years)
        latest_year = max(known_years)
        year_span = max(1, latest_year - earliest_year)

        if hasattr(self.db, "get_root_candidate_signals"):
            signals = self.db.get_root_candidate_signals(
                topic, candidate_ids, similarity_threshold=0.45
            )
        else:
            signals = {
                paper_id: {
                    "topic_relevance": 1.0 - rank / max(1, len(candidate_ids) - 1),
                    "future_support": 0.0,
                    "similarities": {},
                }
                for rank, paper_id in enumerate(candidate_ids)
            }

        def stratum_for(year: int) -> str:
            if latest_year - earliest_year >= 4:
                if year <= latest_year - 4:
                    return "foundation"
                if year <= latest_year - 2:
                    return "development"
                return "recent"
            relative = (year - earliest_year) / year_span
            if relative <= 1 / 3:
                return "foundation"
            if relative <= 2 / 3:
                return "development"
            return "recent"

        survey_pattern = re.compile(
            r"\b(survey|review|systematic review|meta-analysis)\b", re.I
        )
        records_by_stratum: Dict[str, List[Dict[str, object]]] = {
            "foundation": [],
            "development": [],
            "recent": [],
        }
        score_by_id = dict(ranked)
        rank_by_id = {paper_id: rank + 1 for rank, paper_id in enumerate(candidate_ids)}
        for paper_id in candidate_ids:
            year = years.get(paper_id, 0)
            if not year or survey_pattern.search(titles.get(paper_id, "")):
                continue
            signal = signals.get(paper_id, {})
            relevance = float(signal.get("topic_relevance", 0.0))
            future_support = float(signal.get("future_support", 0.0))
            temporal_headroom = (latest_year - year) / year_span
            base_score = 0.50 * relevance + 0.40 * future_support + 0.10 * temporal_headroom
            records_by_stratum[stratum_for(year)].append(
                {
                    "paper_id": paper_id,
                    "title": titles.get(paper_id, ""),
                    "date": dates.get(paper_id, ""),
                    "year": year,
                    "faiss_rank": rank_by_id[paper_id],
                    "faiss_score": float(score_by_id.get(paper_id, 0.0)),
                    "topic_relevance": relevance,
                    "future_support": future_support,
                    "temporal_headroom": temporal_headroom,
                    "base_score": base_score,
                    "similarities": signal.get("similarities", {}),
                }
            )

        selected_ids: List[str] = []
        selected_records: List[Dict[str, object]] = []
        for stratum in ("foundation", "development", "recent"):
            pool = list(records_by_stratum[stratum])
            stratum_selected: List[str] = []
            while pool and len(stratum_selected) < per_stratum:
                def final_score(record: Dict[str, object]) -> Tuple[float, float, int]:
                    similarities = record.get("similarities", {})
                    overlap = max(
                        (
                            float(similarities.get(selected_id, 0.0))
                            for selected_id in stratum_selected
                        ),
                        default=0.0,
                    )
                    return (
                        float(record["base_score"]) - 0.10 * max(0.0, overlap),
                        float(record["base_score"]),
                        -int(record["faiss_rank"]),
                    )

                best = max(pool, key=final_score)
                best = dict(best)
                best["stratum"] = stratum
                best["selection_score"] = round(final_score(best)[0], 6)
                best.pop("similarities", None)
                for key in (
                    "faiss_score",
                    "topic_relevance",
                    "future_support",
                    "temporal_headroom",
                    "base_score",
                ):
                    best[key] = round(float(best[key]), 6)
                paper_id = str(best["paper_id"])
                selected_ids.append(paper_id)
                stratum_selected.append(paper_id)
                selected_records.append(best)
                pool = [record for record in pool if record["paper_id"] != paper_id]

        self.last_temporal_metadata = {
            "enabled": True,
            "candidate_count": len(candidate_ids),
            "candidate_year_range": [earliest_year, latest_year],
            "per_stratum": per_stratum,
            "selected_count": len(selected_ids),
            "selected": selected_records,
        }
        return selected_ids

    def phase1_anti_drift_expansion(
        self,
        topic: str,
        initial_num: int = 20,
        temporal_stratified: bool = False,
        temporal_candidate_multiplier: int = 20,
        temporal_per_stratum: int = 4,
    ) -> List[str]:
        logger.info("[Phase 1] Anti-drift semantic expansion for: %s", topic)
        initial_ids = self.db.get_ids_from_query(topic, num=initial_num)
        current_titles = self.db.get_title_from_ids(initial_ids)

        critic_prompt = f"""
        I am writing a comprehensive literature survey on the topic: "{topic}".
        I have performed an initial search and found papers with these titles:
        {json.dumps(current_titles[:50], ensure_ascii=False)}

        Task:
        1. Identify missing sub-fields, historical foundations, or recent key developments that are not covered.
        2. Generate 3 specific search queries to find these missing papers.

        Output Format:
        Return only a JSON list of strings. Example: ["query 1", "query 2"]
        """

        response = self.model.chat(critic_prompt, temperature=0.7)
        new_queries = self._parse_list_from_text(response)
        if not new_queries:
            new_queries = [f"{topic} survey", f"{topic} methodology"]

        nested_ids = self.db.get_ids_from_queries(new_queries, num=5)
        new_ids = [item for sublist in nested_ids for item in sublist]
        temporal_ids: List[str] = []
        if temporal_stratified:
            temporal_ids = self._temporal_stratified_anchors(
                topic=topic,
                candidate_num=max(initial_num, initial_num * max(1, temporal_candidate_multiplier)),
                per_stratum=max(0, temporal_per_stratum),
            )
        else:
            self.last_temporal_metadata = {"enabled": False}

        # Temporal anchors lead the list intentionally: original MESS Phase 2
        # expands only anchor_ids[:5], so appending foundations would not affect
        # the causal retrieval trajectory.
        anchor_ids = list(dict.fromkeys(temporal_ids + initial_ids + new_ids))
        logger.info("[Phase 1] Anchor pool size: %d", len(anchor_ids))
        return anchor_ids

    def augment_anchors_with_temporal_strata(
        self,
        topic: str,
        anchor_ids: Sequence[str],
        initial_num: int = 20,
        temporal_candidate_multiplier: int = 20,
        temporal_per_stratum: int = 4,
    ) -> List[str]:
        """Prepend deterministic temporal anchors to an already frozen Phase-1 pool."""
        temporal_ids = self._temporal_stratified_anchors(
            topic=topic,
            candidate_num=max(initial_num, initial_num * max(1, temporal_candidate_multiplier)),
            per_stratum=max(0, temporal_per_stratum),
        )
        return list(dict.fromkeys(temporal_ids + list(anchor_ids)))

    def phase2_limitation_driven_retrieval(
        self,
        topic: str,
        anchor_ids: List[str],
        max_depth: int = 2,
        branch_width: int = 3,
    ) -> Tuple[List[str], List[Dict[str, str]]]:
        logger.info("[Phase 2] Limitation-driven recursive retrieval, depth=%d", max_depth)
        all_ids: Set[str] = set(anchor_ids)
        current_layer_ids = anchor_ids[:5]
        causal_edges: List[Dict[str, str]] = []

        for depth in range(max_depth):
            logger.info("[Phase 2] Recursive iteration %d/%d", depth + 1, max_depth)
            next_layer_ids = []

            for source_id in current_layer_ids:
                paper_info = self.db.get_paper_info_from_ids([source_id])
                if not paper_info:
                    continue

                title = paper_info[0].get("title", "")
                abstract = paper_info[0].get("abs", "")[:1200]
                limitation_prompt = f"""
                You are building a causal evolutionary research graph for the topic "{topic}".
                Here is a cornerstone paper:
                Title: {title}
                Abstract: {abstract}

                Task:
                1. Identify the main limitation, flaw, or unresolved problem explicitly stated or implied in this paper.
                2. Generate 2 specific search queries to find subsequent papers that propose a solution to this limitation.

                Output Format:
                Return only a JSON list of strings containing the queries. Example: ["query 1", "query 2"]
                """

                response = self.model.chat(limitation_prompt, temperature=0.7)
                solution_queries = self._parse_list_from_text(response)
                if not solution_queries:
                    continue

                nested_ids = self.db.get_ids_from_queries(solution_queries, num=branch_width)
                candidate_ids = [item for sublist in nested_ids for item in sublist]

                for target_id in candidate_ids:
                    if target_id in all_ids:
                        continue
                    if not self._is_temporally_valid(source_id, target_id):
                        continue
                    all_ids.add(target_id)
                    next_layer_ids.append(target_id)
                    causal_edges.append(
                        {
                            "source": source_id,
                            "target": target_id,
                            "reason": "; ".join(solution_queries[:2]),
                        }
                    )

            current_layer_ids = next_layer_ids[:5]
            if not current_layer_ids:
                break

        logger.info("[Phase 2] Evolutionary pool size: %d", len(all_ids))
        return list(all_ids), causal_edges

    def _parse_date(self, value: str) -> Optional[datetime]:
        if not value:
            return None
        try:
            return datetime.strptime(value[:10], "%Y-%m-%d")
        except ValueError:
            return None

    def _is_temporally_valid(self, source_id: str, target_id: str) -> bool:
        source_date, target_date = self.db.get_date_from_ids([source_id, target_id])
        source_dt = self._parse_date(source_date)
        target_dt = self._parse_date(target_date)
        if not source_dt or not target_dt:
            return True
        return target_dt > source_dt

    def retrieve(
        self,
        topic: str,
        initial_num: int = 20,
        max_depth: int = 2,
        branch_width: int = 3,
        ablation_mode: str = "none",
        seed_ids: Optional[List[str]] = None,
        temporal_stratified: bool = False,
        temporal_candidate_multiplier: int = 20,
        temporal_per_stratum: int = 4,
    ) -> Tuple[List[str], List[Dict[str, str]]]:
        if seed_ids is not None:
            anchor_ids = list(dict.fromkeys(seed_ids))
        elif ablation_mode == "no_researcher":
            anchor_ids = self.db.get_ids_from_query(topic, num=initial_num * 2)
        else:
            anchor_ids = self.phase1_anti_drift_expansion(
                topic,
                initial_num,
                temporal_stratified=temporal_stratified,
                temporal_candidate_multiplier=temporal_candidate_multiplier,
                temporal_per_stratum=temporal_per_stratum,
            )

        if ablation_mode == "no_recursive":
            return anchor_ids, []

        if ablation_mode == "no_iteration":
            max_depth = 1

        return self.phase2_limitation_driven_retrieval(
            topic=topic,
            anchor_ids=anchor_ids,
            max_depth=max_depth,
            branch_width=branch_width,
        )
