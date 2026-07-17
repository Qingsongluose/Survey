"""Run original MESS retrieval, then organize its pool as a strict Phase-3 tree."""

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.researcher import EvolutionaryResearcher
from src.agents.tree_builder import EvolutionaryTreeBuilder
from src.database import database
from src.model import APIModel
from src.provider_config import resolve_provider


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--output", default="./new_output/mess_tree_retrieval")
    parser.add_argument("--provider", default="")
    parser.add_argument("--provider_config", default="./configs/providers.local.json")
    parser.add_argument("--model", default="", help="Optional profile override")
    parser.add_argument("--api_url", default="", help="Optional profile override")
    parser.add_argument("--api_key", default="", help="Optional profile override")
    parser.add_argument("--db_path", default="./database")
    parser.add_argument("--embedding_model", default="nomic-ai/nomic-embed-text-v1")
    parser.add_argument("--initial_num", type=int, default=30)
    parser.add_argument("--recursive_depth", type=int, default=2)
    parser.add_argument("--retrieval_branch_width", type=int, default=3)
    parser.add_argument("--temporal_stratified_retrieval", action="store_true")
    parser.add_argument("--temporal_candidate_multiplier", type=int, default=20)
    parser.add_argument("--temporal_per_stratum", type=int, default=4)
    parser.add_argument("--tree_branch_num", type=int, default=3)
    parser.add_argument("--tree_max_depth", type=int, default=4)
    parser.add_argument("--tree_node_budget", type=int, default=24)
    parser.add_argument("--tree_cross_links_per_node", type=int, default=2)
    parser.add_argument("--tree_min_cross_link_score", type=float, default=0.75)
    parser.add_argument(
        "--reuse_pool_json",
        default="",
        help="Reuse a prior tree JSON's anchor_ids (or a JSON list) and skip Phase 1/2.",
    )
    parser.add_argument(
        "--reuse_phase1_seeds_json",
        default="",
        help="Reuse a frozen Phase-1 seed list; temporal augmentation can still be applied.",
    )
    parser.add_argument(
        "--reuse_causal_edges_json",
        default="",
        help="Causal-edge JSON paired with --reuse_pool_json.",
    )
    parser.add_argument(
        "--reuse_phase3_response_json",
        default="",
        help="Reuse raw_response from a prior tree JSON instead of calling Phase 3 again.",
    )
    return parser.parse_args()


def load_reused_pool(path: str):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [str(item) for item in payload]
    if isinstance(payload, dict) and isinstance(payload.get("anchor_ids"), list):
        return [str(item) for item in payload["anchor_ids"]]
    if isinstance(payload, dict) and isinstance(payload.get("nodes"), list):
        return [
            str(item["paper_id"])
            for item in payload["nodes"]
            if isinstance(item, dict) and item.get("paper_id")
        ]
    raise ValueError(f"Cannot find paper IDs in reused pool JSON: {path}")


class FrozenResponseModel:
    def __init__(self, response: str):
        self.response = response

    def chat(self, prompt, temperature=0):
        return self.response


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
    db = database(args.db_path, args.embedding_model)
    model = APIModel(provider.model, provider.api_key, provider.api_url)
    researcher = EvolutionaryResearcher(model, db)
    phase3_model = model
    if args.reuse_phase3_response_json:
        prior_tree = json.loads(
            Path(args.reuse_phase3_response_json).read_text(encoding="utf-8")
        )
        raw_response = prior_tree.get("construction_metadata", {}).get("raw_response", "")
        if not raw_response:
            raise ValueError("Prior tree JSON does not contain construction_metadata.raw_response")
        phase3_model = FrozenResponseModel(str(raw_response))
    builder = EvolutionaryTreeBuilder(phase3_model, db)

    reused_retrieval = bool(args.reuse_pool_json)
    if reused_retrieval:
        pool_ids = load_reused_pool(args.reuse_pool_json)
        causal_edges = (
            json.loads(Path(args.reuse_causal_edges_json).read_text(encoding="utf-8"))
            if args.reuse_causal_edges_json
            else []
        )
        anchor_ids = []
    else:
        if args.reuse_phase1_seeds_json:
            base_anchor_ids = load_reused_pool(args.reuse_phase1_seeds_json)
            if args.temporal_stratified_retrieval:
                anchor_ids = researcher.augment_anchors_with_temporal_strata(
                    topic=args.topic,
                    anchor_ids=base_anchor_ids,
                    initial_num=args.initial_num,
                    temporal_candidate_multiplier=args.temporal_candidate_multiplier,
                    temporal_per_stratum=args.temporal_per_stratum,
                )
            else:
                anchor_ids = base_anchor_ids
                researcher.last_temporal_metadata = {"enabled": False}
        else:
            anchor_ids = researcher.phase1_anti_drift_expansion(
                args.topic,
                args.initial_num,
                temporal_stratified=args.temporal_stratified_retrieval,
                temporal_candidate_multiplier=args.temporal_candidate_multiplier,
                temporal_per_stratum=args.temporal_per_stratum,
            )
        pool_ids, causal_edges = researcher.retrieve(
            topic=args.topic,
            initial_num=args.initial_num,
            max_depth=args.recursive_depth,
            branch_width=args.retrieval_branch_width,
            seed_ids=anchor_ids,
        )
    tree = builder.build(
        topic=args.topic,
        paper_ids=pool_ids,
        causal_edges=causal_edges,
        branch_num=args.tree_branch_num,
        max_depth=args.tree_max_depth,
        node_budget=args.tree_node_budget,
        max_cross_links_per_node=args.tree_cross_links_per_node,
        min_cross_link_score=args.tree_min_cross_link_score,
    )

    safe_topic = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fa5]", "_", args.topic)
    artifacts = tree.write_artifacts(str(output), f"{safe_topic}_mess_tree")
    seed_path = output / f"{safe_topic}_phase1_seeds.json"
    edge_path = output / f"{safe_topic}_mess_causal_edges.json"
    temporal_path = output / f"{safe_topic}_temporal_retrieval.json"
    if not reused_retrieval:
        seed_path.write_text(json.dumps(anchor_ids, indent=2), encoding="utf-8")
        temporal_path.write_text(
            json.dumps(researcher.last_temporal_metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    edge_path.write_text(json.dumps(causal_edges, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "provider": provider.public_dict(),
        "topic": args.topic,
        "mess_retrieval": {
            "initial_num": args.initial_num,
            "recursive_depth": args.recursive_depth,
            "branch_width": args.retrieval_branch_width,
            "anchor_count": len(anchor_ids),
            "pool_count": len(pool_ids),
            "causal_edge_count": len(causal_edges),
            "reused": reused_retrieval,
            "reuse_pool_json": args.reuse_pool_json or None,
            "reuse_causal_edges_json": args.reuse_causal_edges_json or None,
            "reuse_phase1_seeds_json": args.reuse_phase1_seeds_json or None,
            "temporal_stratified": args.temporal_stratified_retrieval,
            "temporal_candidate_multiplier": args.temporal_candidate_multiplier,
            "temporal_per_stratum": args.temporal_per_stratum,
        },
        "tree_config": {
            "branch_num": args.tree_branch_num,
            "max_depth": args.tree_max_depth,
            "node_budget": args.tree_node_budget,
            "max_cross_links_per_node": args.tree_cross_links_per_node,
            "min_cross_link_score": args.tree_min_cross_link_score,
            "reused_phase3_response_json": args.reuse_phase3_response_json or None,
        },
        "stats": tree.stats(),
        "phase3": {
            "parse_status": tree.construction_metadata.get("parse_status"),
            "strategy": tree.construction_metadata.get("strategy"),
            "selected_paper_count": tree.construction_metadata.get("selected_paper_count"),
            "supporting_paper_count": tree.construction_metadata.get("supporting_paper_count", 0),
        },
        "artifacts": artifacts,
        "phase1_seeds": str(seed_path) if not reused_retrieval else None,
        "temporal_retrieval": str(temporal_path) if not reused_retrieval else None,
        "causal_edges": str(edge_path),
    }
    manifest_path = output / f"{safe_topic}_mess_tree_run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest["manifest"] = str(manifest_path)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
