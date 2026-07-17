import json
import tempfile
import unittest
from pathlib import Path

from scripts.experiments.score_tree_variants import (
    PRIMARY_COMPARISONS,
    VARIANT_SPECS,
    comparison_plan,
    summarize_scores,
)


class TreeVariantScoringTest(unittest.TestCase):
    def test_plan_uses_mess_baseline_and_old_tree_controls(self):
        plan = comparison_plan()
        self.assertEqual(
            "MESS graph", plan["variants"]["mess_baseline"]["research"]
        )
        self.assertIn(
            ("new_research_only", "all_old_trees"),
            PRIMARY_COMPARISONS,
        )
        self.assertEqual(
            set(plan["variants"]),
            {"mess_baseline", "all_old_trees", "new_research_only"},
        )
        self.assertEqual(
            PRIMARY_COMPARISONS,
            (
                ("all_old_trees", "mess_baseline"),
                ("new_research_only", "all_old_trees"),
            ),
        )

    def test_summary_keeps_metrics_separate_and_computes_required_deltas(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, variant in enumerate(VARIANT_SPECS):
                variant_dir = root / variant
                score_dir = variant_dir / "_scores"
                score_dir.mkdir(parents=True)
                deep_score = 3.0 + 0.25 * index
                (variant_dir / "demo_tree_compare_comprehensive_evaluation.json").write_text(
                    json.dumps(
                        {
                            "textual_evaluation": {
                                "Critical Analysis": {
                                    "score": deep_score,
                                    "reason": "toy",
                                },
                                "Research Gaps": {
                                    "score": deep_score,
                                    "reason": "toy",
                                },
                            },
                            "visual_evaluation": {},
                        }
                    ),
                    encoding="utf-8",
                )
                (score_dir / "lid_sdr.json").write_text(
                    json.dumps(
                        {
                            "logical_idea_density_percent": 50 + index,
                            "semantic_drift_rate_percent": 10 - index,
                        }
                    ),
                    encoding="utf-8",
                )
                (score_dir / "citation_prf_aggregate.json").write_text(
                    json.dumps(
                        {
                            "macro_citation_precision": 0.5,
                            "macro_citation_recall": 0.4,
                            "macro_citation_f1": 0.44 + 0.01 * index,
                            "micro_citation_precision": 0.5,
                            "micro_citation_recall": 0.4,
                            "micro_citation_f1": 0.44 + 0.01 * index,
                        }
                    ),
                    encoding="utf-8",
                )

            summary = summarize_scores(root)
            required = {
                (item["candidate"], item["reference"]): item
                for item in summary["primary_comparisons"]
            }
            research_delta = required[
                ("new_research_only", "all_old_trees")
            ]["deltas"]
            self.assertAlmostEqual(
                0.25,
                research_delta["deep_text_average_5"]["improvement"],
            )
            self.assertAlmostEqual(
                1.0,
                research_delta["semantic_drift_rate_percent"]["improvement"],
            )
            self.assertIsNone(
                summary["metric_policy"]["composite_cross_metric_score"]
            )
            self.assertTrue((root / "comparison_scores.json").exists())
            self.assertTrue((root / "comparison_scores.csv").exists())
            self.assertTrue((root / "comparison_report.md").exists())


if __name__ == "__main__":
    unittest.main()
