import argparse
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import MESSConfig, MESSEngine
from src.provider_config import resolve_provider


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MESS textual ablation runner")
    parser.add_argument("--topic", type=str, default="")
    parser.add_argument("--topic_file", type=str, default="")
    parser.add_argument("--saving_path", default="./new_output/", type=str)
    parser.add_argument("--provider", default="")
    parser.add_argument("--provider_config", default="./configs/providers.local.json")
    parser.add_argument("--model", default="", type=str, help="Optional profile override")
    parser.add_argument("--api_url", default="", type=str, help="Optional profile override")
    parser.add_argument("--api_key", default="", type=str, help="Optional profile override")
    parser.add_argument("--db_path", default="./database", type=str)
    parser.add_argument("--embedding_model", default="nomic-ai/nomic-embed-text-v1", type=str)
    parser.add_argument("--rag_num", default=60, type=int)
    parser.add_argument("--outline_reference_num", default=1500, type=int)
    parser.add_argument("--subsection_len", default=700, type=int)
    parser.add_argument("--branch_width", default=3, type=int)
    parser.add_argument("--gpu", default="0", type=str)
    parser.add_argument(
        "--ablation_mode",
        default="no_researcher",
        choices=["no_researcher", "no_recursive", "no_iteration", "no_graph"],
        help="Ablation variant corresponding to the paper's textual robustness study.",
    )
    return parser.parse_args()


def load_topics(args: argparse.Namespace):
    if args.topic:
        return [args.topic]
    if args.topic_file and os.path.exists(args.topic_file):
        with open(args.topic_file, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    raise SystemExit("Provide --topic or a valid --topic_file.")


def build_engine(args: argparse.Namespace) -> MESSEngine:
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
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    config = MESSConfig(
        topic=args.topic,
        saving_path=args.saving_path,
        model_name=provider.model,
        api_url=provider.api_url,
        api_key=provider.api_key,
        image_api_key="",
        db_path=args.db_path,
        embedding_model=args.embedding_model,
        rag_num=args.rag_num,
        outline_reference_num=args.outline_reference_num,
        subsection_len=args.subsection_len,
        max_recursive_depth=2,
        branch_width=args.branch_width,
        retrieval_mode="graph",
        provider_name=provider.name,
    )
    return MESSEngine(config)


if __name__ == "__main__":
    cli_args = parse_args()
    engine = build_engine(cli_args)
    for topic in load_topics(cli_args):
        try:
            engine.generate_survey(topic, ablation_mode=cli_args.ablation_mode)
        except Exception as exc:
            print(f"[ERROR] Failed to process topic '{topic}': {exc}")
            time.sleep(2)
