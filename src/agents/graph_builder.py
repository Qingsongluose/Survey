import json
import logging
import re
from typing import Dict, List, Optional

from src.database import database
from src.model import APIModel

logger = logging.getLogger("MESS")


class EvolutionaryGraphBuilder:
    """Phase 3 evolutionary graph construction."""

    def __init__(self, model: APIModel, db: database):
        self.model = model
        self.db = db

    def _clean_json_response(self, text: str) -> str:
        if not text:
            return "{}"
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(json)?", "", text)
        if text.endswith("```"):
            text = re.sub(r"```$", "", text)
        return text.strip()

    def build(
        self,
        topic: str,
        paper_ids: List[str],
        causal_edges: Optional[List[Dict[str, str]]] = None,
        ablation_mode: str = "none",
    ) -> Dict[str, List[str]]:
        infos = self.db.get_paper_info_from_ids(paper_ids)
        date_by_id = dict(zip(paper_ids, self.db.get_date_from_ids(paper_ids)))
        papers_data = [
            {
                "id": paper["id"],
                "title": paper["title"],
                "date": date_by_id.get(paper["id"], paper.get("date", "")),
            }
            for paper in infos
            if paper
        ]
        input_data = papers_data[:60]

        if ablation_mode == "no_graph":
            return {"Unstructured Flat Paper List": [paper["title"] for paper in input_data]}

        prompt = f"""
        You are an expert academic archivist. I have a list of papers on the topic: "{topic}".
        Papers List:
        {json.dumps(input_data, ensure_ascii=False)}

        Causal Edges:
        {json.dumps(causal_edges or [], ensure_ascii=False)}

        Task:
        1. Group these papers into 3-5 distinct evolutionary branches or research directions.
        2. Within each branch, order papers as an evolutionary trajectory using timestamps and causal edges when available.

        Output Format:
        Return a valid JSON object strictly following this structure:
        {{
            "Branch Name 1": ["Paper Title A", "Paper Title B"],
            "Branch Name 2": ["Paper Title C", "Paper Title D"]
        }}
        Do not include any explanation, only the JSON.
        """

        response = self.model.chat(prompt, temperature=0.4)
        try:
            graph_structure = json.loads(self._clean_json_response(response))
            if isinstance(graph_structure, dict):
                logger.info("[Phase 3] Built evolutionary graph with %d branches", len(graph_structure))
                return graph_structure
        except Exception as exc:
            logger.warning("[Phase 3] Failed to parse graph JSON: %s", exc)

        return {"General Overview": [paper["title"] for paper in input_data]}
