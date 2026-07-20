"""Prepare or explicitly execute the three requested tree comparisons.

The default is a zero-cost command manifest.  Pass --execute deliberately to
run all three API-backed generations.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--provider", default="")
    parser.add_argument(
        "--provider_config", default="./configs/providers.local.json"
    )
    parser.add_argument("--tree_node_budget", type=int, default=24)
    parser.add_argument("--tree_max_depth", type=int, default=4)
    parser.add_argument("--tree_branch_width", type=int, default=2)
    parser.add_argument("--initial_retrieval_num", type=int, default=30)
    parser.add_argument("--rag_num", type=int, default=12)
    parser.add_argument("--outline_reference_num", type=int, default=1500)
    parser.add_argument("--subsection_len", type=int, default=700)
    parser.add_argument(
        "--ablation_mode",
        default="none",
        help="Applied to main1; use no_image for a low-cost smoke comparison.",
    )
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def commands(args: argparse.Namespace) -> List[dict]:
    output_root = Path(args.output_root).expanduser().resolve()
    shared = [
        "--topic",
        args.topic,
        "--provider_config",
        args.provider_config,
        "--tree_node_budget",
        str(args.tree_node_budget),
        "--tree_max_depth",
        str(args.tree_max_depth),
        "--tree_branch_width",
        str(args.tree_branch_width),
        "--initial_retrieval_num",
        str(args.initial_retrieval_num),
        "--rag_num",
        str(args.rag_num),
        "--outline_reference_num",
        str(args.outline_reference_num),
        "--subsection_len",
        str(args.subsection_len),
    ]
    if args.provider:
        shared.extend(["--provider", args.provider])
    return [
        {
            "group_id": "tree0_wrtree0_main0",
            "command": [
                sys.executable,
                str(REPO_ROOT / "main0.py"),
                *shared,
                "--retrieval_mode",
                "tree",
                "--saving_path",
                str(output_root / "tree0_wrtree0_main0"),
            ],
        },
        {
            "group_id": "retree1_wrtree0_main0",
            "command": [
                sys.executable,
                str(REPO_ROOT / "main0.py"),
                *shared,
                "--retrieval_mode",
                "new_tree",
                "--saving_path",
                str(output_root / "retree1_wrtree0_main0"),
            ],
        },
        {
            "group_id": "retree2_wrtree1_main1",
            "command": [
                sys.executable,
                str(REPO_ROOT / "main1.py"),
                *shared,
                "--retrieval_mode",
                "six_expert",
                "--saving_path",
                str(output_root / "retree2_wrtree1_main1"),
                "--ablation_mode",
                args.ablation_mode,
            ],
        },
    ]


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    items = commands(args)
    manifest = {
        "schema_version": "1.0",
        "topic": args.topic,
        "execute": bool(args.execute),
        "commands": items,
    }
    manifest_path = output_root / "three_group_command_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    if not args.execute:
        return
    for item in items:
        subprocess.run(
            item["command"],
            cwd=str(REPO_ROOT),
            check=True,
        )


if __name__ == "__main__":
    main()
