import argparse
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.local_env import configure_local_environment

LOCAL_PATHS = configure_local_environment()

from src.article_structure_tree import ArticleStructureTree
from src.article_structure_router import ArticleStructureRouter
from src.agents.graph_builder import EvolutionaryGraphBuilder
from src.agents.illustrator import IllustratorAgent
from src.agents.outline_writer import outlineWriter
from src.agents.researcher import EvolutionaryResearcher
from src.agents.tree_researcher import DepthFirstTreeResearcher
from src.agents.tree_builder import EvolutionaryTreeBuilder
from src.agents.writer import subsectionWriter
from src.database import database
from src.latex_converter import MD2LatexConverter
from src.model import APIModel
from src.new_research_tree import EXP4TreeResearcher, NewResearchTree
from src.provider_config import (
    resolve_image_provider,
    resolve_provider,
    resolve_vision_provider,
)
from src.research_tree import ResearchTree
from src.tree_evidence import TreeEvidenceRouter


@dataclass
class MESSConfig:
    topic: str
    saving_path: str
    model_name: str
    api_url: str
    api_key: str
    image_api_key: Optional[str]
    db_path: str
    embedding_model: str
    rag_num: int = 60
    initial_retrieval_num: int = 30
    outline_reference_num: int = 1500
    subsection_len: int = 700
    max_recursive_depth: int = 2
    branch_width: int = 3
    temporal_stratified_retrieval: bool = False
    temporal_candidate_multiplier: int = 20
    temporal_per_stratum: int = 4
    retrieval_mode: str = "mess_tree"
    tree_max_depth: int = 4
    tree_root_num: int = 3
    tree_branch_width: int = 2
    tree_node_budget: int = 24
    tree_candidate_multiplier: int = 3
    tree_min_relation_score: float = 0.45
    tree_allow_unverified_fallback: bool = False
    tree_context_papers: int = 12
    tree_path_count: int = 2
    tree_cross_links_per_node: int = 2
    tree_min_cross_link_score: float = 0.75
    tree_cross_link_context_papers: int = 2
    tree_root_min_followup_years: int = 2
    tree_root_similarity_threshold: float = 0.45
    tree_root_min_topic_relevance: float = 0.25
    tree_root_diversity_weight: float = 0.20
    exp4_gamma: float = 0.20
    exp4_eta: Optional[float] = None
    exp4_seed: int = 0
    frozen_tree_path: str = ""
    frozen_article_tree_path: str = ""
    article_update_node_ids: List[str] = field(default_factory=list)
    online_paper_ids: List[str] = field(default_factory=list)
    article_subsection_match_threshold: float = 0.42
    article_section_match_threshold: float = 0.35
    article_match_margin: float = 0.02
    provider_name: str = "legacy"
    image_model: str = "qwen-image-2.0-2026-03-03"
    image_api_url: str = ""
    image_backend: str = "auto"
    image_size: str = "1536x1024"
    image_quality: str = "high"
    image_timeout: int = 180
    image_max_images: int = 0
    max_supporting_evidence_per_subsection: int = 3
    max_supporting_evidence_owners: int = 4
    evidence_strategy: str = "phase_aware"
    image_provider_name: str = ""
    vision_model: str = ""
    vision_api_url: str = ""
    vision_api_key: str = field(default="", repr=False)
    vision_provider_name: str = ""


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("MESS")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - [%(levelname)s] - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


logger = setup_logger()


class MESSEngine:
    """Orchestrates the four MESS phases described in the paper."""

    def __init__(self, config: MESSConfig):
        self.config = config
        os.makedirs(self.config.saving_path, exist_ok=True)

        self.db = database(db_path=self.config.db_path, embedding_model=self.config.embedding_model)
        self.api_model = APIModel(
            model=self.config.model_name,
            api_key=self.config.api_key,
            api_url=self.config.api_url,
        )

        self.researcher = EvolutionaryResearcher(self.api_model, self.db)
        self.graph_builder = EvolutionaryGraphBuilder(self.api_model, self.db)
        self.tree_researcher = DepthFirstTreeResearcher(
            self.api_model, self.db, seed_researcher=self.researcher
        )
        self.exp4_tree_researcher = EXP4TreeResearcher(
            self.api_model,
            self.db,
            seed_researcher=self.researcher,
            gamma=self.config.exp4_gamma,
            eta=self.config.exp4_eta,
            seed=self.config.exp4_seed,
        )
        self.tree_builder = EvolutionaryTreeBuilder(self.api_model, self.db)
        self.outline_agent = outlineWriter(
            model=self.config.model_name,
            api_key=self.config.api_key,
            api_url=self.config.api_url,
            database=self.db,
        )
        self.writer_agent = subsectionWriter(
            model=self.config.model_name,
            api_key=self.config.api_key,
            api_url=self.config.api_url,
            database=self.db,
        )
        self.illustrator = (
            IllustratorAgent(
                self.api_model,
                image_api_key=self.config.image_api_key,
                image_model=self.config.image_model,
                image_api_url=self.config.image_api_url,
                image_provider=self.config.image_backend,
                image_size=self.config.image_size,
                image_quality=self.config.image_quality,
                image_timeout=self.config.image_timeout,
                max_images_per_topic=self.config.image_max_images,
                inspector_model=self.config.vision_model,
                inspector_api_url=self.config.vision_api_url,
                inspector_api_key=self.config.vision_api_key,
            )
            if self.config.image_api_key
            else None
        )

    def _format_graph_for_outline(self, graph: Dict[str, List[str]]) -> str:
        description = "The survey must be structured based on these identified evolutionary branches:\n"
        for branch, titles in graph.items():
            if isinstance(titles, list):
                description += f"- Section: {branch} (Key papers: {', '.join(titles[:3])}...)\n"
        return description

    def generate_survey(
        self,
        topic: str,
        ablation_mode: str = "none",
        recursive_depth: Optional[int] = None,
        retrieval_mode: Optional[str] = None,
        seed_ids: Optional[List[str]] = None,
        frozen_pool_ids: Optional[List[str]] = None,
        frozen_causal_edges: Optional[List[Dict[str, str]]] = None,
    ):
        logger.info("[Engine] Starting synthesis for topic: %s", topic)
        total_started = time.perf_counter()
        stage_timings: Dict[str, float] = {}
        mode = retrieval_mode or self.config.retrieval_mode
        if mode not in {"tree", "new_tree", "mess_tree", "graph"}:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        anchor_base_num = self.config.initial_retrieval_num
        safe_topic = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fa5]", "_", topic)
        evidence_selector = None
        tree_artifacts = {}

        if mode in {"tree", "new_tree"}:
            if self.config.frozen_tree_path:
                with open(
                    self.config.frozen_tree_path, "r", encoding="utf-8"
                ) as handle:
                    frozen_tree_payload = json.load(handle)
                if mode == "new_tree":
                    optimizer_name = str(
                        frozen_tree_payload.get("optimizer", {}).get("name", "")
                    )
                    if optimizer_name != "EXP4":
                        raise ValueError(
                            "new_tree requires a frozen NewResearchTree with "
                            "optimizer.name='EXP4'"
                        )
                    research_tree = NewResearchTree.from_dict(frozen_tree_payload)
                else:
                    research_tree = ResearchTree.from_dict(frozen_tree_payload)
                stage_timings["structure_generation"] = 0.0
                logger.info(
                    "[Engine] Reusing frozen %s research tree with %d papers",
                    "EXP4" if mode == "new_tree" else "old",
                    len(research_tree.nodes),
                )
            else:
                structure_started = time.perf_counter()
                depth = (
                    self.config.tree_max_depth
                    if recursive_depth is None
                    else recursive_depth
                )
                active_tree_researcher = (
                    self.exp4_tree_researcher
                    if mode == "new_tree"
                    else self.tree_researcher
                )
                if frozen_pool_ids is not None:
                    research_tree = active_tree_researcher.build(
                        topic=topic,
                        initial_num=anchor_base_num,
                        root_num=self.config.tree_root_num,
                        max_depth=depth,
                        branch_width=self.config.tree_branch_width,
                        node_budget=self.config.tree_node_budget,
                        candidate_multiplier=self.config.tree_candidate_multiplier,
                        min_relation_score=self.config.tree_min_relation_score,
                        allow_unverified_fallback=self.config.tree_allow_unverified_fallback,
                        root_min_followup_years=self.config.tree_root_min_followup_years,
                        root_similarity_threshold=self.config.tree_root_similarity_threshold,
                        root_min_topic_relevance=self.config.tree_root_min_topic_relevance,
                        root_diversity_weight=self.config.tree_root_diversity_weight,
                        ablation_mode=ablation_mode,
                        seed_ids=list(frozen_pool_ids),
                        temporal_stratified=False,
                        temporal_candidate_multiplier=self.config.temporal_candidate_multiplier,
                        temporal_per_stratum=self.config.temporal_per_stratum,
                    )
                else:
                    research_tree = active_tree_researcher.build(
                        topic=topic,
                        initial_num=anchor_base_num,
                        root_num=self.config.tree_root_num,
                        max_depth=depth,
                        branch_width=self.config.tree_branch_width,
                        node_budget=self.config.tree_node_budget,
                        candidate_multiplier=self.config.tree_candidate_multiplier,
                        min_relation_score=self.config.tree_min_relation_score,
                        allow_unverified_fallback=self.config.tree_allow_unverified_fallback,
                        root_min_followup_years=self.config.tree_root_min_followup_years,
                        root_similarity_threshold=self.config.tree_root_similarity_threshold,
                        root_min_topic_relevance=self.config.tree_root_min_topic_relevance,
                        root_diversity_weight=self.config.tree_root_diversity_weight,
                        ablation_mode=ablation_mode,
                        seed_ids=seed_ids,
                        temporal_stratified=self.config.temporal_stratified_retrieval,
                        temporal_candidate_multiplier=self.config.temporal_candidate_multiplier,
                        temporal_per_stratum=self.config.temporal_per_stratum,
                    )
                stage_timings["structure_generation"] = (
                    time.perf_counter() - structure_started
                )
            evolutionary_pool_ids = research_tree.paper_ids()
            graph_instruction = research_tree.to_outline_instruction()
            evidence_selector = TreeEvidenceRouter(
                research_tree,
                self.db,
                path_count=self.config.tree_path_count,
                max_papers=self.config.tree_context_papers,
            )
            tree_stem = (
                f"{safe_topic}_new_research_tree"
                if mode == "new_tree"
                else f"{safe_topic}_tree"
            )
            tree_artifacts = research_tree.write_artifacts(
                self.config.saving_path, tree_stem
            )
            writing_rag_num = min(self.config.rag_num, self.config.tree_context_papers)
        elif mode == "mess_tree":
            if self.config.frozen_tree_path:
                with open(self.config.frozen_tree_path, "r", encoding="utf-8") as handle:
                    research_tree = ResearchTree.from_dict(json.load(handle))
                mess_pool_ids = research_tree.anchor_ids or research_tree.paper_ids()
                logger.info(
                    "[Engine] Reusing frozen research tree with %d primary papers and %d evidence papers",
                    len(research_tree.nodes),
                    len(research_tree.evidence_paper_ids()),
                )
                stage_timings["structure_generation"] = 0.0
            else:
                depth = self.config.max_recursive_depth if recursive_depth is None else recursive_depth
                structure_started = time.perf_counter()
                if frozen_pool_ids is not None:
                    mess_pool_ids = list(dict.fromkeys(frozen_pool_ids))
                    causal_edges = list(frozen_causal_edges or [])
                else:
                    mess_pool_ids, causal_edges = self.researcher.retrieve(
                        topic=topic,
                        initial_num=anchor_base_num,
                        max_depth=depth,
                        branch_width=self.config.branch_width,
                        ablation_mode=ablation_mode,
                        seed_ids=seed_ids,
                        temporal_stratified=self.config.temporal_stratified_retrieval,
                        temporal_candidate_multiplier=self.config.temporal_candidate_multiplier,
                        temporal_per_stratum=self.config.temporal_per_stratum,
                    )
                research_tree = self.tree_builder.build(
                    topic=topic,
                    paper_ids=mess_pool_ids,
                    causal_edges=causal_edges,
                    branch_num=self.config.tree_root_num,
                    max_depth=self.config.tree_max_depth,
                    node_budget=self.config.tree_node_budget,
                    max_cross_links_per_node=self.config.tree_cross_links_per_node,
                    min_cross_link_score=self.config.tree_min_cross_link_score,
                )
                stage_timings["structure_generation"] = time.perf_counter() - structure_started
            evolutionary_pool_ids = research_tree.paper_ids()
            graph_instruction = research_tree.to_outline_instruction()
            evidence_selector = TreeEvidenceRouter(
                research_tree,
                self.db,
                path_count=self.config.tree_path_count,
                max_papers=self.config.tree_context_papers,
                cross_link_papers=self.config.tree_cross_link_context_papers,
            )
            tree_artifacts = research_tree.write_artifacts(
                self.config.saving_path, f"{safe_topic}_mess_tree"
            )
            writing_rag_num = min(self.config.rag_num, self.config.tree_context_papers)
        else:
            depth = self.config.max_recursive_depth if recursive_depth is None else recursive_depth
            structure_started = time.perf_counter()
            if frozen_pool_ids is not None:
                evolutionary_pool_ids = list(dict.fromkeys(frozen_pool_ids))
                causal_edges = list(frozen_causal_edges or [])
            else:
                evolutionary_pool_ids, causal_edges = self.researcher.retrieve(
                    topic=topic,
                    initial_num=anchor_base_num,
                    max_depth=depth,
                    branch_width=self.config.branch_width,
                    ablation_mode=ablation_mode,
                    seed_ids=seed_ids,
                    temporal_stratified=self.config.temporal_stratified_retrieval,
                    temporal_candidate_multiplier=self.config.temporal_candidate_multiplier,
                    temporal_per_stratum=self.config.temporal_per_stratum,
                )
            evolutionary_graph = self.graph_builder.build(
                topic=topic,
                paper_ids=evolutionary_pool_ids,
                causal_edges=causal_edges,
                ablation_mode=ablation_mode,
            )
            graph_path = os.path.join(
                self.config.saving_path, f"{safe_topic}_graph_structure.json"
            )
            with open(graph_path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "topic": topic,
                        "paper_ids": evolutionary_pool_ids,
                        "causal_edges": causal_edges,
                        "branches": evolutionary_graph,
                    },
                    handle,
                    indent=2,
                    ensure_ascii=False,
                )
            tree_artifacts = {"json": graph_path}
            graph_instruction = self._format_graph_for_outline(evolutionary_graph)
            writing_rag_num = self.config.rag_num
            stage_timings["structure_generation"] = time.perf_counter() - structure_started

        forced_article_evidence_ids: Dict[str, List[str]] = {}
        routed_online_papers: List[Dict[str, object]] = []
        if self.config.frozen_article_tree_path:
            with open(
                self.config.frozen_article_tree_path, "r", encoding="utf-8"
            ) as handle:
                article_tree = ArticleStructureTree.from_dict(json.load(handle))
            if self.config.online_paper_ids:
                article_tree.begin_revision(
                    reason="online_paper_routing",
                    targets=list(self.config.online_paper_ids),
                )
                router = ArticleStructureRouter(
                    self.db,
                    subsection_match_threshold=self.config.article_subsection_match_threshold,
                    section_match_threshold=self.config.article_section_match_threshold,
                    match_margin=self.config.article_match_margin,
                )
                routed_online_papers = router.route_papers(
                    article_tree, self.config.online_paper_ids
                )
                for route in routed_online_papers:
                    node_id = str(route["node_id"])
                    forced_article_evidence_ids.setdefault(node_id, []).append(
                        str(route["paper_id"])
                    )
                route_targets = [str(route["node_id"]) for route in routed_online_papers]
                update_targets = list(
                    dict.fromkeys(
                        list(self.config.article_update_node_ids) + route_targets
                    )
                )
                if article_tree.update_log:
                    article_tree.update_log[-1]["targets"] = update_targets
                article_tree.generation_metadata["last_online_routes"] = (
                    routed_online_papers
                )
                revision_reason = "online_paper_routing"
            else:
                update_targets = (
                    list(self.config.article_update_node_ids)
                    if self.config.article_update_node_ids
                    else article_tree.subsection_ids()
                )
                revision_reason = (
                    "online_partial_update"
                    if self.config.article_update_node_ids
                    else "frozen_structure_regeneration"
                )
                article_tree.begin_revision(
                    reason=revision_reason,
                    targets=update_targets,
                )
            if not update_targets:
                update_targets = article_tree.subsection_ids()
            article_tree.mark_dirty(update_targets)
            cleaned_outline = article_tree.to_outline()
            stage_timings["outline_generation"] = 0.0
            logger.info(
                "[Engine] Reusing article structure version %d; updating %d leaf nodes",
                article_tree.version,
                len(article_tree.expand_update_targets(update_targets)),
            )
        else:
            outline_started = time.perf_counter()
            raw_outline = self.outline_agent.draft_outline(
                topic=topic,
                instruction=graph_instruction,
                pre_retrieved_ids=evolutionary_pool_ids,
                reference_num=self.config.outline_reference_num,
                evidence_selector=evidence_selector,
                subsection_reference_num=writing_rag_num,
            )
            # Keep subsection descriptions: the writer and tree router use them as
            # the actual evidence query.  Removing them collapses retrieval to a
            # short heading and discards much of the outline planner's intent.
            cleaned_outline = raw_outline
            parsed_outline = self.writer_agent.parse_outline(cleaned_outline)
            article_tree = ArticleStructureTree.from_parsed_outline(
                topic=topic,
                outline=cleaned_outline,
                parsed_outline=parsed_outline,
            )
            stage_timings["outline_generation"] = time.perf_counter() - outline_started

        illustrator = self.illustrator if ablation_mode == "none" else None
        writing_started = time.perf_counter()
        _, _, _, _, refined_survey_ref, refined_refs = self.writer_agent.write(
            topic=topic,
            outline=cleaned_outline,
            rag_num=writing_rag_num,
            pre_retrieved_ids=evolutionary_pool_ids,
            evidence_selector=evidence_selector,
            subsection_len=self.config.subsection_len,
            refining=True,
            reflection=True,
            saving_path=self.config.saving_path,
            illustrator_agent=illustrator,
            article_tree=article_tree,
            target_article_node_ids=(
                (
                    list(
                        dict.fromkeys(
                            list(self.config.article_update_node_ids)
                            + [str(route["node_id"]) for route in routed_online_papers]
                        )
                    )
                    if self.config.frozen_article_tree_path
                    and (
                        self.config.article_update_node_ids
                        or routed_online_papers
                    )
                    else None
                )
            ),
            forced_article_evidence_ids=forced_article_evidence_ids,
            max_supporting_evidence_per_subsection=(
                self.config.max_supporting_evidence_per_subsection
            ),
            max_supporting_evidence_owners=(
                self.config.max_supporting_evidence_owners
            ),
            evidence_strategy=self.config.evidence_strategy,
        )
        stage_timings["survey_writing"] = time.perf_counter() - writing_started

        serialization_started = time.perf_counter()
        suffix = {
            "tree": "_tree",
            "new_tree": "_new_tree",
            "mess_tree": "_mess_tree",
            "graph": "_graph",
        }[mode]
        if mode == "new_tree":
            suffix += "_old_writing"
        if ablation_mode != "none":
            suffix += f"_{ablation_mode}"
        default_depth = (
            self.config.tree_max_depth
            if mode in {"tree", "new_tree"}
            else self.config.max_recursive_depth
        )
        if recursive_depth is not None and recursive_depth != default_depth:
            suffix += f"_depth{recursive_depth}"

        article_tree_artifacts = article_tree.write_artifacts(
            self.config.saving_path, f"{safe_topic}{suffix}_article_tree"
        )
        md_filepath = os.path.join(self.config.saving_path, f"{safe_topic}{suffix}.md")
        json_filepath = os.path.join(self.config.saving_path, f"{safe_topic}{suffix}.json")

        with open(md_filepath, "w", encoding="utf-8") as f:
            f.write(refined_survey_ref)

        save_payload = {"survey": refined_survey_ref, "reference": refined_refs or {}}
        if refined_refs and isinstance(refined_refs, dict):
            save_payload.update({str(k): v for k, v in refined_refs.items()})

        with open(json_filepath, "w", encoding="utf-8") as f:
            json.dump(save_payload, f, indent=4, ensure_ascii=False)

        if ablation_mode == "none":
            latex_converter = MD2LatexConverter(md_filepath)
            latex_converter.convert()
        stage_timings["serialization"] = time.perf_counter() - serialization_started
        stage_timings["total"] = time.perf_counter() - total_started

        logger.info("[Engine] Saved outputs to %s", self.config.saving_path)
        return {
            "mode": mode,
            "provider": self.config.provider_name,
            "model": self.config.model_name,
            "api_url": self.config.api_url,
            "survey_markdown": md_filepath,
            "survey_json": json_filepath,
            "tree_artifacts": tree_artifacts,
            "article_tree_artifacts": article_tree_artifacts,
            "paper_count": len(evolutionary_pool_ids),
            "timings_seconds": stage_timings,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MESS: Multimodal Evolutionary Survey Synthesis")
    parser.add_argument("--topic", type=str, default="", help="Target research topic")
    parser.add_argument("--topic_file", type=str, default="", help="Optional newline-delimited topic file")
    parser.add_argument(
        "--saving_path", default=str(LOCAL_PATHS.output_dir), type=str
    )
    parser.add_argument("--provider", default="", help="Profile name in providers.local.json")
    parser.add_argument("--provider_config", default="./configs/providers.local.json")
    parser.add_argument("--model", default="", type=str, help="Optional profile override")
    parser.add_argument("--api_url", default="", type=str, help="Optional profile override")
    parser.add_argument("--api_key", default="", type=str, help="Optional profile override")
    parser.add_argument(
        "--image_provider",
        default="",
        help="Profile in image_providers",
    )
    parser.add_argument(
        "--image_model",
        default="",
        type=str,
        help="Optional image-profile override",
    )
    parser.add_argument(
        "--image_api_url",
        default="",
        type=str,
        help="Optional image-profile override",
    )
    parser.add_argument(
        "--image_api_key",
        default="",
        type=str,
        help="Optional image-profile override",
    )
    parser.add_argument(
        "--image_max_images",
        default=0,
        type=int,
    )
    parser.add_argument(
        "--image_timeout",
        default=180,
        type=int,
    )
    parser.add_argument(
        "--max_supporting_evidence_per_subsection",
        default=3,
        type=int,
    )
    parser.add_argument(
        "--max_supporting_evidence_owners",
        default=4,
        type=int,
    )
    parser.add_argument(
        "--evidence_strategy",
        default="phase_aware",
        choices=["split_fields", "phase_aware", "hybrid"],
        help="Evidence bookkeeping policy for article generation and online updates.",
    )
    parser.add_argument(
        "--vision_provider",
        default="",
        help="Profile in vision_providers",
    )
    parser.add_argument(
        "--db_path",
        default=str(LOCAL_PATHS.database_dir),
        type=str,
    )
    parser.add_argument("--embedding_model", default="nomic-ai/nomic-embed-text-v1", type=str)
    parser.add_argument("--rag_num", default=60, type=int)
    parser.add_argument("--initial_retrieval_num", default=30, type=int)
    parser.add_argument("--outline_reference_num", default=1500, type=int)
    parser.add_argument("--subsection_len", default=700, type=int)
    parser.add_argument("--max_recursive_depth", default=2, type=int)
    parser.add_argument("--branch_width", default=3, type=int)
    parser.add_argument("--temporal_stratified_retrieval", action="store_true")
    parser.add_argument("--temporal_candidate_multiplier", default=20, type=int)
    parser.add_argument("--temporal_per_stratum", default=4, type=int)
    parser.add_argument(
        "--retrieval_mode",
        choices=["tree", "new_tree", "mess_tree", "graph"],
        default="mess_tree",
    )
    parser.add_argument("--tree_max_depth", default=4, type=int)
    parser.add_argument("--tree_root_num", default=3, type=int)
    parser.add_argument("--tree_branch_width", default=2, type=int)
    parser.add_argument("--tree_node_budget", default=24, type=int)
    parser.add_argument("--tree_candidate_multiplier", default=3, type=int)
    parser.add_argument("--tree_min_relation_score", default=0.45, type=float)
    parser.add_argument("--tree_allow_unverified_fallback", action="store_true")
    parser.add_argument("--tree_context_papers", default=12, type=int)
    parser.add_argument("--tree_path_count", default=2, type=int)
    parser.add_argument("--tree_cross_links_per_node", default=2, type=int)
    parser.add_argument("--tree_min_cross_link_score", default=0.75, type=float)
    parser.add_argument("--tree_cross_link_context_papers", default=2, type=int)
    parser.add_argument("--tree_root_min_followup_years", default=2, type=int)
    parser.add_argument("--tree_root_similarity_threshold", default=0.45, type=float)
    parser.add_argument("--tree_root_min_topic_relevance", default=0.25, type=float)
    parser.add_argument("--tree_root_diversity_weight", default=0.20, type=float)
    parser.add_argument(
        "--exp4_gamma",
        default=0.20,
        type=float,
        help="EXP4 uniform-exploration rate used only by --retrieval_mode new_tree.",
    )
    parser.add_argument(
        "--exp4_eta",
        default=None,
        type=float,
        help=(
            "Optional fixed EXP4 learning rate. By default each round uses "
            "gamma divided by the current frontier size."
        ),
    )
    parser.add_argument(
        "--exp4_seed",
        default=0,
        type=int,
        help="Random seed for reproducible EXP4 action sampling.",
    )
    parser.add_argument(
        "--frozen_tree_path",
        default="",
        type=str,
        help="Reuse an existing ResearchTree JSON and run only outline/writing stages.",
    )
    parser.add_argument(
        "--frozen_article_tree_path",
        default="",
        type=str,
        help="Reuse a persisted article structure and skip outline regeneration.",
    )
    parser.add_argument(
        "--article_update_node_id",
        action="append",
        default=[],
        help=(
            "Stable article-tree node ID to update. Repeat for multiple nodes. "
            "A section ID expands to its subsection leaves."
        ),
    )
    parser.add_argument(
        "--online_paper_id",
        action="append",
        default=[],
        help=(
            "New paper ID to route into a frozen ArticleStructureTree. "
            "Repeat for multiple papers."
        ),
    )
    parser.add_argument(
        "--article_subsection_match_threshold",
        default=0.42,
        type=float,
        help="Embedding similarity threshold for reusing an existing subsection.",
    )
    parser.add_argument(
        "--article_section_match_threshold",
        default=0.35,
        type=float,
        help="Embedding similarity threshold for creating a subsection under an existing section.",
    )
    parser.add_argument(
        "--article_match_margin",
        default=0.02,
        type=float,
        help="Required score margin over the second subsection candidate.",
    )
    parser.add_argument("--gpu", default="0", type=str)
    return parser.parse_args()


def build_engine(args: argparse.Namespace) -> MESSEngine:
    try:
        provider = resolve_provider(
            provider=args.provider,
            config_path=args.provider_config,
            model_override=args.model,
            api_url_override=args.api_url,
            api_key_override=args.api_key,
        )
        image_provider = resolve_image_provider(
            provider=args.image_provider,
            config_path=args.provider_config,
            model_override=args.image_model,
            api_url_override=args.image_api_url,
            api_key_override=args.image_api_key,
        )
        vision_provider = resolve_vision_provider(
            provider=args.vision_provider,
            config_path=args.provider_config,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    config = MESSConfig(
        topic=args.topic,
        saving_path=args.saving_path,
        model_name=provider.model,
        api_url=provider.api_url,
        api_key=provider.api_key,
        image_api_key=image_provider.api_key if image_provider else "",
        db_path=args.db_path,
        embedding_model=args.embedding_model,
        rag_num=args.rag_num,
        initial_retrieval_num=args.initial_retrieval_num,
        outline_reference_num=args.outline_reference_num,
        subsection_len=args.subsection_len,
        max_recursive_depth=args.max_recursive_depth,
        branch_width=args.branch_width,
        temporal_stratified_retrieval=args.temporal_stratified_retrieval,
        temporal_candidate_multiplier=args.temporal_candidate_multiplier,
        temporal_per_stratum=args.temporal_per_stratum,
        retrieval_mode=args.retrieval_mode,
        tree_max_depth=args.tree_max_depth,
        tree_root_num=args.tree_root_num,
        tree_branch_width=args.tree_branch_width,
        tree_node_budget=args.tree_node_budget,
        tree_candidate_multiplier=args.tree_candidate_multiplier,
        tree_min_relation_score=args.tree_min_relation_score,
        tree_allow_unverified_fallback=args.tree_allow_unverified_fallback,
        tree_context_papers=args.tree_context_papers,
        tree_path_count=args.tree_path_count,
        tree_cross_links_per_node=args.tree_cross_links_per_node,
        tree_min_cross_link_score=args.tree_min_cross_link_score,
        tree_cross_link_context_papers=args.tree_cross_link_context_papers,
        tree_root_min_followup_years=args.tree_root_min_followup_years,
        tree_root_similarity_threshold=args.tree_root_similarity_threshold,
        tree_root_min_topic_relevance=args.tree_root_min_topic_relevance,
        tree_root_diversity_weight=args.tree_root_diversity_weight,
        exp4_gamma=args.exp4_gamma,
        exp4_eta=args.exp4_eta,
        exp4_seed=args.exp4_seed,
        frozen_tree_path=args.frozen_tree_path,
        frozen_article_tree_path=args.frozen_article_tree_path,
        article_update_node_ids=list(args.article_update_node_id),
        online_paper_ids=list(args.online_paper_id),
        article_subsection_match_threshold=args.article_subsection_match_threshold,
        article_section_match_threshold=args.article_section_match_threshold,
        article_match_margin=args.article_match_margin,
        provider_name=provider.name,
        image_model=image_provider.model if image_provider else "",
        image_api_url=image_provider.api_url if image_provider else "",
        image_backend=image_provider.backend if image_provider else "auto",
        image_size=image_provider.size if image_provider else "1536x1024",
        image_quality=image_provider.quality if image_provider else "high",
        image_timeout=args.image_timeout,
        image_max_images=args.image_max_images,
        max_supporting_evidence_per_subsection=(
            args.max_supporting_evidence_per_subsection
        ),
        max_supporting_evidence_owners=args.max_supporting_evidence_owners,
        evidence_strategy=args.evidence_strategy,
        image_provider_name=image_provider.name if image_provider else "",
        vision_model=vision_provider.model if vision_provider else "",
        vision_api_url=vision_provider.api_url if vision_provider else "",
        vision_api_key=vision_provider.api_key if vision_provider else "",
        vision_provider_name=vision_provider.name if vision_provider else "",
    )
    return MESSEngine(config)


def load_topics(args: argparse.Namespace) -> List[str]:
    if args.topic:
        return [args.topic]
    if args.topic_file and os.path.exists(args.topic_file):
        with open(args.topic_file, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    raise SystemExit("Provide --topic or a valid --topic_file.")


if __name__ == "__main__":
    cli_args = parse_args()
    engine = build_engine(cli_args)
    for idx, current_topic in enumerate(load_topics(cli_args), start=1):
        logger.info("Processing topic %d: %s", idx, current_topic)
        try:
            engine.generate_survey(current_topic)
        except Exception as exc:
            logger.error("Failed to process topic '%s': %s", current_topic, exc, exc_info=True)
            time.sleep(2)
