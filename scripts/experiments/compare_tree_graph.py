"""Run MESS graph and depth-tree variants from one frozen Phase-1 seed pool."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import MESSConfig, MESSEngine
from src.provider_config import resolve_provider


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--output", default="./new_output/tree_graph_comparison")
    parser.add_argument("--provider", default="")
    parser.add_argument("--provider_config", default="./configs/providers.local.json")
    parser.add_argument("--model", default="", help="Optional profile override")
    parser.add_argument("--api_url", default="", help="Optional profile override")
    parser.add_argument("--api_key", default="", help="Optional profile override")
    parser.add_argument("--db_path", default="./database")
    parser.add_argument("--embedding_model", default="nomic-ai/nomic-embed-text-v1")
    parser.add_argument("--initial_num", type=int, default=30)
    parser.add_argument("--context_papers", type=int, default=12)
    parser.add_argument("--subsection_len", type=int, default=700)
    parser.add_argument("--tree_max_depth", type=int, default=4)
    parser.add_argument("--tree_node_budget", type=int, default=24)
    parser.add_argument("--tree_mode", choices=["tree", "mess_tree"], default="mess_tree")
    parser.add_argument("--temporal_stratified_retrieval", action="store_true")
    parser.add_argument("--temporal_candidate_multiplier", type=int, default=20)
    parser.add_argument("--temporal_per_stratum", type=int, default=4)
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
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = MESSConfig(
        topic=args.topic,
        saving_path=str(output),
        model_name=provider.model,
        api_url=provider.api_url,
        api_key=provider.api_key,
        image_api_key="",
        db_path=args.db_path,
        embedding_model=args.embedding_model,
        rag_num=args.context_papers,
        initial_retrieval_num=args.initial_num,
        subsection_len=args.subsection_len,
        retrieval_mode="tree",
        tree_max_depth=args.tree_max_depth,
        tree_node_budget=args.tree_node_budget,
        tree_context_papers=args.context_papers,
        temporal_stratified_retrieval=args.temporal_stratified_retrieval,
        temporal_candidate_multiplier=args.temporal_candidate_multiplier,
        temporal_per_stratum=args.temporal_per_stratum,
        provider_name=provider.name,
    )
    engine = MESSEngine(config)
    frozen_seeds = engine.researcher.phase1_anti_drift_expansion(
        args.topic,
        args.initial_num,
        temporal_stratified=args.temporal_stratified_retrieval,
        temporal_candidate_multiplier=args.temporal_candidate_multiplier,
        temporal_per_stratum=args.temporal_per_stratum,
    )
    retrieval_started = time.perf_counter()
    frozen_pool_ids, frozen_causal_edges = engine.researcher.retrieve(
        topic=args.topic,
        initial_num=args.initial_num,
        max_depth=2,
        branch_width=3,
        seed_ids=frozen_seeds,
    )
    retrieval_seconds = time.perf_counter() - retrieval_started
    (output / "temporal_retrieval_metadata.json").write_text(
        json.dumps(engine.researcher.last_temporal_metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output / "frozen_phase1_seeds.json").write_text(
        json.dumps(frozen_seeds, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / "frozen_phase2_pool.json").write_text(
        json.dumps(frozen_pool_ids, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / "frozen_causal_edges.json").write_text(
        json.dumps(frozen_causal_edges, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    results = {}
    for mode in ("graph", args.tree_mode):
        results[mode] = engine.generate_survey(
            args.topic,
            retrieval_mode=mode,
            seed_ids=frozen_seeds,
            frozen_pool_ids=frozen_pool_ids,
            frozen_causal_edges=frozen_causal_edges,
        )
    manifest = output / "comparison_manifest.json"
    comparison_payload = {
        "provider": provider.public_dict(),
        "topic": args.topic,
        "pool_count": len(frozen_pool_ids),
        "causal_edge_count": len(frozen_causal_edges),
        "retrieval_seconds": retrieval_seconds,
        "results": results,
    }
    manifest.write_text(json.dumps(comparison_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"seeds": len(frozen_seeds), "manifest": str(manifest)}, indent=2))


if __name__ == "__main__":
    main()
