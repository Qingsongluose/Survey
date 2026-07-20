"""main1: independent retree2 + wrtree1 six-expert survey workflow."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from src.local_env import configure_local_environment

LOCAL_PATHS = configure_local_environment()

from src.article_structure_tree import ArticleStructureTree
from src.research_tree import ResearchTree
from src.six_expert.global_experts import (
    CriticalSynthesisExpert,
    EvidenceAlignmentExpert,
)
from src.six_expert.research_controller import SixExpertResearchController
from src.six_expert.workflow import SixExpertWorkflow, SixExpertWorkflowConfig
from src.six_expert.writing_experts import (
    ObjectiveNarrativeGuard,
    TaxonomyComparisonGuard,
)


VARIANT_NAME = "main1_ret2_wrt1_six_expert"


def safe_topic(topic: str) -> str:
    import re

    return re.sub(r"[^a-zA-Z0-9\u4e00-\u9fa5]", "_", topic)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--retrieval_mode",
        choices=["six_expert"],
        default="six_expert",
        help="main1 exposes only the independent six_expert mode.",
    )
    parser.add_argument(
        "--saving_path",
        default=str(LOCAL_PATHS.output_dir / "six_expert"),
    )
    parser.add_argument("--provider", default="")
    parser.add_argument(
        "--provider_config", default="./configs/providers.local.json"
    )
    parser.add_argument("--model", default="")
    parser.add_argument("--api_url", default="")
    parser.add_argument("--api_key", default="")
    parser.add_argument(
        "--image_api_key", default=os.environ.get("MESS_IMAGE_API_KEY", "")
    )
    parser.add_argument("--db_path", default=str(LOCAL_PATHS.database_dir))
    parser.add_argument(
        "--embedding_model", default="nomic-ai/nomic-embed-text-v1"
    )
    parser.add_argument("--rag_num", type=int, default=12)
    parser.add_argument("--initial_retrieval_num", type=int, default=30)
    parser.add_argument(
        "--phase1_anchor_ids",
        default="",
        help=(
            "Optional JSON file containing the frozen Phase-1 paper IDs. "
            "When set, retree2 uses exactly these anchors instead of "
            "performing another Phase-1 retrieval."
        ),
    )
    parser.add_argument("--outline_reference_num", type=int, default=1500)
    parser.add_argument("--subsection_len", type=int, default=700)
    parser.add_argument("--tree_max_depth", type=int, default=4)
    parser.add_argument("--tree_root_num", type=int, default=3)
    parser.add_argument("--tree_branch_width", type=int, default=2)
    parser.add_argument("--tree_node_budget", type=int, default=24)
    parser.add_argument("--refinement_budget", type=int, default=None)
    parser.add_argument("--tree_candidate_multiplier", type=int, default=3)
    parser.add_argument("--tree_min_relation_score", type=float, default=0.45)
    parser.add_argument("--tree_allow_unverified_fallback", action="store_true")
    parser.add_argument("--tree_context_papers", type=int, default=12)
    parser.add_argument("--tree_path_count", type=int, default=2)
    parser.add_argument("--tree_root_min_followup_years", type=int, default=2)
    parser.add_argument(
        "--tree_root_similarity_threshold", type=float, default=0.45
    )
    parser.add_argument(
        "--tree_root_min_topic_relevance", type=float, default=0.25
    )
    parser.add_argument(
        "--tree_root_diversity_weight", type=float, default=0.20
    )
    parser.add_argument("--exp4_gamma", type=float, default=0.20)
    parser.add_argument("--exp4_eta", type=float, default=None)
    parser.add_argument("--exp4_seed", type=int, default=0)
    parser.add_argument("--demand_epsilon", type=float, default=0.10)
    parser.add_argument("--demand_lambda", type=float, default=0.25)
    parser.add_argument("--no_refinement", action="store_true")
    parser.add_argument(
        "--ablation_mode",
        default="none",
        help="Use no_image for a low-cost text-only smoke test.",
    )
    parser.add_argument("--gpu", default="0")
    return parser.parse_args(argv)


def dry_run_manifest(args: argparse.Namespace) -> Dict[str, object]:
    config = SixExpertWorkflowConfig(
        node_budget=args.tree_node_budget,
        refinement_budget=args.refinement_budget,
        max_depth=args.tree_max_depth,
        root_num=args.tree_root_num,
        branch_width=args.tree_branch_width,
        max_refinement_rounds=0 if args.no_refinement else 1,
        epsilon=args.demand_epsilon,
        demand_lambda=args.demand_lambda,
    )
    config.validate()
    reserve = (
        max(1, config.branch_width)
        if config.refinement_budget is None
        else max(0, config.refinement_budget)
    )
    reserve = min(reserve, max(0, config.node_budget - config.root_num))
    return {
        "dry_run": True,
        "variant": VARIANT_NAME,
        "control_flow": [
            "retree2 initial R1/R2 EXP4 build",
            "main0 reusable initial outline/writing pipeline",
            "one batched W1/W2/G1/G2 diagnosis",
            "at most one G-conditioned research expansion",
            "EvidencePacket acceptance gate",
            "at most one local and one evidence-backed writing action",
            "dirty-leaf-only regeneration",
        ],
        "budgets": {
            "total": config.node_budget,
            "initial": config.node_budget - reserve,
            "refinement": reserve,
            "round_limit": config.max_refinement_rounds,
        },
        "research_exp4_experts": ["R1", "R2"],
        "local_writing_experts": ["W1", "W2"],
        "standalone_global_experts": ["G1", "G2"],
        "will_access_database": False,
        "will_call_llm": False,
    }


def _load_article_tree(path: str) -> ArticleStructureTree:
    return ArticleStructureTree.from_dict(
        json.loads(Path(path).read_text(encoding="utf-8"))
    )


def generate(args: argparse.Namespace) -> Dict[str, object]:
    # Heavy database/model dependencies are intentionally imported only for a
    # real run so ``main1.py --dry-run`` remains a zero-dependency check.
    from main import MESSConfig, MESSEngine
    from src.provider_config import resolve_provider

    if not args.topic:
        raise SystemExit("main1 requires --topic unless --dry-run is used.")
    output_dir = Path(args.saving_path).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    provider = resolve_provider(
        provider=args.provider,
        config_path=args.provider_config,
        model_override=args.model,
        api_url_override=args.api_url,
        api_key_override=args.api_key,
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    mess_config = MESSConfig(
        topic=args.topic,
        saving_path=str(output_dir),
        model_name=provider.model,
        api_url=provider.api_url,
        api_key=provider.api_key,
        image_api_key=args.image_api_key,
        db_path=args.db_path,
        embedding_model=args.embedding_model,
        rag_num=args.rag_num,
        initial_retrieval_num=args.initial_retrieval_num,
        outline_reference_num=args.outline_reference_num,
        subsection_len=args.subsection_len,
        retrieval_mode="tree",
        tree_max_depth=args.tree_max_depth,
        tree_root_num=args.tree_root_num,
        tree_branch_width=args.tree_branch_width,
        tree_node_budget=args.tree_node_budget,
        tree_candidate_multiplier=args.tree_candidate_multiplier,
        tree_min_relation_score=args.tree_min_relation_score,
        tree_allow_unverified_fallback=args.tree_allow_unverified_fallback,
        tree_context_papers=args.tree_context_papers,
        tree_path_count=args.tree_path_count,
        tree_root_min_followup_years=args.tree_root_min_followup_years,
        tree_root_similarity_threshold=args.tree_root_similarity_threshold,
        tree_root_min_topic_relevance=args.tree_root_min_topic_relevance,
        tree_root_diversity_weight=args.tree_root_diversity_weight,
        exp4_gamma=args.exp4_gamma,
        exp4_eta=args.exp4_eta,
        exp4_seed=args.exp4_seed,
        provider_name=provider.name,
    )
    engine = MESSEngine(mess_config)
    controller = SixExpertResearchController(
        engine.api_model,
        engine.db,
        seed_researcher=engine.researcher,
        gamma=args.exp4_gamma,
        eta=args.exp4_eta,
        seed=args.exp4_seed,
    )
    workflow = SixExpertWorkflow(
        research_controller=controller,
        w1=ObjectiveNarrativeGuard(engine.api_model),
        w2=TaxonomyComparisonGuard(engine.api_model),
        g1=EvidenceAlignmentExpert(engine.api_model),
        g2=CriticalSynthesisExpert(engine.api_model),
        output_dir=str(output_dir),
    )
    stem = safe_topic(args.topic)
    frozen_anchor_ids = None
    if args.phase1_anchor_ids:
        anchor_path = Path(args.phase1_anchor_ids).expanduser().resolve()
        payload = json.loads(anchor_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("anchor_ids", payload.get("phase1_seeds"))
        if not isinstance(payload, list) or not payload:
            raise ValueError(
                "--phase1_anchor_ids must point to a non-empty JSON list "
                "or an object containing anchor_ids/phase1_seeds."
            )
        frozen_anchor_ids = list(dict.fromkeys(str(item) for item in payload))

    def initial_writer(
        research_tree: ResearchTree,
    ) -> Tuple[ArticleStructureTree, str, Dict[str, object]]:
        tree_artifacts = research_tree.write_artifacts(
            str(output_dir), f"{stem}_retree2_initial"
        )
        engine.config.frozen_tree_path = tree_artifacts["json"]
        engine.config.frozen_article_tree_path = ""
        engine.config.article_update_node_ids = []
        result = engine.generate_survey(
            args.topic,
            ablation_mode=args.ablation_mode,
            retrieval_mode="tree",
        )
        article_tree = _load_article_tree(result["article_tree_artifacts"]["json"])
        article_tree_artifacts = article_tree.write_artifacts(
            str(output_dir), f"{stem}_wrtree1_initial"
        )
        draft = Path(result["survey_markdown"]).read_text(encoding="utf-8")
        return article_tree, draft, {
            "initial_main0_result": result,
            "retree2_initial_artifacts": tree_artifacts,
            "wrtree1_initial_artifacts": article_tree_artifacts,
        }

    def selective_regenerator(
        research_tree: ResearchTree,
        article_tree: ArticleStructureTree,
        dirty_leaf_ids: Sequence[str],
    ) -> Tuple[ArticleStructureTree, str, Dict[str, object]]:
        tree_artifacts = research_tree.write_artifacts(
            str(output_dir), f"{stem}_retree2_refined"
        )
        pending_article_artifacts = article_tree.write_artifacts(
            str(output_dir), f"{stem}_wrtree1_pending"
        )
        engine.config.frozen_tree_path = tree_artifacts["json"]
        engine.config.frozen_article_tree_path = pending_article_artifacts["json"]
        engine.config.article_update_node_ids = list(dirty_leaf_ids)
        result = engine.generate_survey(
            args.topic,
            ablation_mode=args.ablation_mode,
            retrieval_mode="tree",
        )
        final_tree = _load_article_tree(result["article_tree_artifacts"]["json"])
        draft = Path(result["survey_markdown"]).read_text(encoding="utf-8")
        return final_tree, draft, {
            "selective_main0_result": result,
            "retree2_refined_artifacts": tree_artifacts,
            "wrtree1_pending_artifacts": pending_article_artifacts,
            "regenerated_leaf_ids": list(dirty_leaf_ids),
        }

    workflow_result = workflow.run(
        topic=args.topic,
        config=SixExpertWorkflowConfig(
            node_budget=args.tree_node_budget,
            refinement_budget=args.refinement_budget,
            max_depth=args.tree_max_depth,
            root_num=args.tree_root_num,
            branch_width=args.tree_branch_width,
            initial_num=args.initial_retrieval_num,
            candidate_multiplier=args.tree_candidate_multiplier,
            min_relation_score=args.tree_min_relation_score,
            allow_unverified_fallback=args.tree_allow_unverified_fallback,
            root_min_followup_years=args.tree_root_min_followup_years,
            root_similarity_threshold=args.tree_root_similarity_threshold,
            root_min_topic_relevance=args.tree_root_min_topic_relevance,
            root_diversity_weight=args.tree_root_diversity_weight,
            epsilon=args.demand_epsilon,
            demand_lambda=args.demand_lambda,
            max_refinement_rounds=0 if args.no_refinement else 1,
        ),
        initial_writer=initial_writer,
        selective_regenerator=selective_regenerator,
        seed_ids=frozen_anchor_ids,
    )

    final_research_tree = workflow_result.pop("research_tree")
    final_article_tree = workflow_result.pop("article_tree")
    final_draft = workflow_result.pop("draft")
    final_research_artifacts = final_research_tree.write_artifacts(
        str(output_dir), f"{stem}_retree2_final"
    )
    final_article_artifacts = final_article_tree.write_artifacts(
        str(output_dir), f"{stem}_wrtree1_final"
    )
    main1_markdown = output_dir / f"{stem}_main1.md"
    main1_json = output_dir / f"{stem}_main1.json"
    main1_markdown.write_text(final_draft, encoding="utf-8")
    final_metadata = workflow_result.get("final_metadata", {})
    source_result = (
        final_metadata.get("selective_regeneration", {}).get(
            "selective_main0_result", {}
        )
        or final_metadata.get("initial_main0_result", {})
    )
    source_json_path = str(source_result.get("survey_json", ""))
    if source_json_path and Path(source_json_path).is_file():
        main1_payload = json.loads(
            Path(source_json_path).read_text(encoding="utf-8")
        )
    else:
        main1_payload = {"survey": final_draft, "reference": {}}
    main1_payload.update(
        {
            "variant": VARIANT_NAME,
            "research_tree_artifacts": final_research_artifacts,
            "article_tree_artifacts": final_article_artifacts,
        }
    )
    main1_json.write_text(
        json.dumps(main1_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    workflow_result.update(
        {
            "variant": VARIANT_NAME,
            "provider": provider.public_dict(),
            "phase1_anchor_ids": list(frozen_anchor_ids or []),
            "phase1_anchor_source": (
                str(Path(args.phase1_anchor_ids).expanduser().resolve())
                if args.phase1_anchor_ids
                else "generated_by_retree2"
            ),
            "main1_markdown": str(main1_markdown),
            "main1_json": str(main1_json),
            "retree2_final_artifacts": final_research_artifacts,
            "wrtree1_final_artifacts": final_article_artifacts,
        }
    )
    summary_path = Path(workflow_result["artifacts"]["summary"])
    summary_path.write_text(
        json.dumps(workflow_result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return workflow_result


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.dry_run:
        print(json.dumps(dry_run_manifest(args), indent=2, ensure_ascii=False))
        return
    print(json.dumps(generate(args), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
