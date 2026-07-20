import json
import inspect
import tempfile
import unittest
from pathlib import Path

from scripts.experiments.score_tree_variants import (
    PRIMARY_COMPARISONS,
    VARIANT_SPECS,
    _deep_has_failures,
    _fresh_eval_input,
    comparison_plan,
    evaluate_variants,
    summarize_scores,
)


class TreeVariantScoringTest(unittest.TestCase):
    def test_evaluate_variants_contains_metric_execution_loop(self):
        source = inspect.getsource(evaluate_variants)
        self.assertIn("for variant in variants:", source)
        self.assertIn("_fresh_eval_input", source)
        self.assertIn("evaluation_manifest_path", source)

    def test_tree_named_survey_is_copied_with_neutral_eval_name(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "baseline_tree.json"
            source.write_text('{"survey": "demo"}', encoding="utf-8")
            eval_dir = _fresh_eval_input(root, "baseline", source)
            self.assertTrue((eval_dir / "survey.json").is_file())
            self.assertFalse((eval_dir / source.name).exists())

    def test_deep_parse_errors_are_not_accepted_as_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "deep.json"
            path.write_text(
                json.dumps(
                    {
                        "textual_evaluation": {
                            name: {"score": 5, "reason": "ok"}
                            for name in (
                                "Objective Clarity",
                                "Classification-Evolution Coherence",
                                "Dataset & Metric Coverage",
                                "In-depth Comparison",
                                "Critical Analysis",
                                "Research Gaps",
                                "Future Work",
                            )
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertFalse(_deep_has_failures(path))
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["textual_evaluation"]["Future Work"] = {
                "score": 0,
                "reason": "Parse/API Error",
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertTrue(_deep_has_failures(path))

    def test_plan_contains_exact_three_controlled_groups(self):
        plan = comparison_plan()
        self.assertEqual(
            "tree0", plan["variants"]["tree0_wrtree0_main0"]["research"]
        )
        self.assertIn(
            ("retree2_wrtree1_main1", "retree1_wrtree0_main0"),
            PRIMARY_COMPARISONS,
        )
        self.assertEqual(
            set(plan["variants"]),
            {
                "tree0_wrtree0_main0",
                "retree1_wrtree0_main0",
                "retree2_wrtree1_main1",
            },
        )
        self.assertEqual(
            PRIMARY_COMPARISONS,
            (
                ("retree1_wrtree0_main0", "tree0_wrtree0_main0"),
                ("retree2_wrtree1_main1", "tree0_wrtree0_main0"),
                ("retree2_wrtree1_main1", "retree1_wrtree0_main0"),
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
                ("retree2_wrtree1_main1", "retree1_wrtree0_main0")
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
