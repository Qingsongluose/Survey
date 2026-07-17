"""Offline demonstration of the depth-first tree without a database or API key."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.tree_researcher import DepthFirstTreeResearcher


class ToyDatabase:
    def __init__(self):
        rows = [
            ("p0", "Dense Retrieval Foundation", "A single-vector retriever loses fine-grained evidence.", "2020-01-01"),
            ("p1", "Late Interaction Retrieval", "Token-level late interaction preserves local evidence.", "2021-01-01"),
            ("p2", "Multi-vector Document Retrieval", "Multiple document vectors retain distinct aspects.", "2021-06-01"),
            ("p3", "Efficient Late Interaction", "Compression reduces the index cost of late interaction.", "2022-01-01"),
            ("p4", "Adaptive Multi-vector Pruning", "Adaptive pruning removes redundant document vectors.", "2022-06-01"),
        ]
        self.paper_index = {
            paper_id: {"id": paper_id, "title": title, "abs": abstract, "date": date}
            for paper_id, title, abstract, date in rows
        }
        self.results = {
            "fine-grained dense retrieval": [("p1", 0.9), ("p2", 0.8)],
            "efficient late interaction": [("p3", 0.9)],
            "efficient multi-vector retrieval": [("p4", 0.9)],
            "compressed late interaction": [],
            "adaptive vector pruning": [],
        }

    def get_paper_info_from_ids(self, ids):
        return [self.paper_index[item] for item in ids if item in self.paper_index]

    def get_title_from_ids(self, ids):
        return [self.paper_index[item]["title"] for item in ids]

    def get_date_from_ids(self, ids):
        return [self.paper_index[item]["date"] for item in ids]

    def get_ids_with_scores_from_queries(self, queries, num, shuffle=False):
        return [self.results.get(query, [])[:num] for query in queries]


class ToyModel:
    query_by_title = {
        "Dense Retrieval Foundation": "fine-grained dense retrieval",
        "Late Interaction Retrieval": "efficient late interaction",
        "Multi-vector Document Retrieval": "efficient multi-vector retrieval",
        "Efficient Late Interaction": "compressed late interaction",
        "Adaptive Multi-vector Pruning": "adaptive vector pruning",
    }

    def chat(self, prompt, temperature=0):
        if "Identify ONE" in prompt:
            title = prompt.split("Title: ", 1)[1].split("\n", 1)[0]
            return json.dumps(
                {
                    "limitation": f"The core unresolved mechanism after {title}",
                    "evidence": "Toy abstract states the bottleneck.",
                    "queries": [self.query_by_title[title]],
                }
            )
        candidate_text = prompt.split("Candidate later papers:\n", 1)[1].split("\n\nSelect at most", 1)[0]
        candidates = json.loads(candidate_text)
        return json.dumps(
            {
                "solutions": [
                    {"paper_id": item["paper_id"], "score": 0.9, "rationale": item["abstract"]}
                    for item in candidates
                ]
            }
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="./new_output/offline_demo")
    args = parser.parse_args()
    tree = DepthFirstTreeResearcher(ToyModel(), ToyDatabase()).build(
        topic="Evolution of neural information retrieval",
        seed_ids=["p0"],
        root_num=1,
        max_depth=2,
        branch_width=2,
        node_budget=5,
    )
    paths = tree.write_artifacts(args.output, "depth_tree_demo")
    print(json.dumps({"stats": tree.stats(), "expansion_trace": tree.expansion_trace, "artifacts": paths}, indent=2))


if __name__ == "__main__":
    main()

