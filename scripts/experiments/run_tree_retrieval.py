"""Build and inspect the real research tree without paying for survey writing."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.researcher import EvolutionaryResearcher
from src.agents.tree_researcher import DepthFirstTreeResearcher
from src.database import database
from src.model import APIModel
from src.provider_config import resolve_provider


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--output", default="./new_output/tree_retrieval")
    parser.add_argument("--provider", default="")
    parser.add_argument("--provider_config", default="./configs/providers.local.json")
    parser.add_argument("--model", default="", help="Optional profile override")
    parser.add_argument("--api_url", default="", help="Optional profile override")
    parser.add_argument("--api_key", default="", help="Optional profile override")
    parser.add_argument("--db_path", default="./database")
    parser.add_argument("--embedding_model", default="nomic-ai/nomic-embed-text-v1")
    parser.add_argument("--initial_num", type=int, default=30)
    parser.add_argument("--root_num", type=int, default=3)
    parser.add_argument("--max_depth", type=int, default=4)
    parser.add_argument("--branch_width", type=int, default=2)
    parser.add_argument("--node_budget", type=int, default=24)
    parser.add_argument("--candidate_multiplier", type=int, default=3)
    parser.add_argument("--min_relation_score", type=float, default=0.45)
    parser.add_argument("--allow_unverified_fallback", action="store_true")
    parser.add_argument("--root_min_followup_years", type=int, default=2)
    parser.add_argument("--root_similarity_threshold", type=float, default=0.45)
    parser.add_argument("--root_min_topic_relevance", type=float, default=0.25)
    parser.add_argument("--root_diversity_weight", type=float, default=0.20)
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        provider = resolve_provider(
            provider=args.provider,
            config_path=args.provider_config,
            model_override=args.model,
            api_url_override=args.api_url,
            api_key_override=args.api_key,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    db = database(args.db_path, args.embedding_model)
    model = APIModel(provider.model, provider.api_key, provider.api_url)
    seed_researcher = EvolutionaryResearcher(model, db)
    researcher = DepthFirstTreeResearcher(model, db, seed_researcher)
    tree = researcher.build(
        topic=args.topic,
        initial_num=args.initial_num,
        root_num=args.root_num,
        max_depth=args.max_depth,
        branch_width=args.branch_width,
        node_budget=args.node_budget,
        candidate_multiplier=args.candidate_multiplier,
        min_relation_score=args.min_relation_score,
        allow_unverified_fallback=args.allow_unverified_fallback,
        root_min_followup_years=args.root_min_followup_years,
        root_similarity_threshold=args.root_similarity_threshold,
        root_min_topic_relevance=args.root_min_topic_relevance,
        root_diversity_weight=args.root_diversity_weight,
    )
    safe_topic = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fa5]", "_", args.topic)
    artifacts = tree.write_artifacts(args.output, safe_topic)
    manifest = {
        "provider": provider.public_dict(),
        "tree_config": {
            "root_num": args.root_num,
            "max_depth": args.max_depth,
            "branch_width": args.branch_width,
            "node_budget": args.node_budget,
            "candidate_multiplier": args.candidate_multiplier,
            "min_relation_score": args.min_relation_score,
            "root_min_followup_years": args.root_min_followup_years,
            "root_similarity_threshold": args.root_similarity_threshold,
            "root_min_topic_relevance": args.root_min_topic_relevance,
            "root_diversity_weight": args.root_diversity_weight,
        },
        "stats": tree.stats(),
        "artifacts": artifacts,
    }
    manifest_path = Path(args.output) / f"{safe_topic}_run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest["manifest"] = str(manifest_path)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
