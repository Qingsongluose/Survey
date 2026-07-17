import json
import unittest

from src.agents.researcher import EvolutionaryResearcher


class TemporalModel:
    def chat(self, prompt, temperature=0):
        return json.dumps(["missing historical direction"])


class TemporalDatabase:
    def __init__(self):
        rows = [
            ("recent-top", "Recent Top Method", "2024-01-01"),
            ("recent-good", "Recent Relevant Method", "2023-01-01"),
            ("development-good", "Development Method", "2022-01-01"),
            ("development-noise", "Unrelated Development", "2021-01-01"),
            ("foundation-good", "Foundational Method", "2020-01-01"),
            ("foundation-survey", "A Survey of Foundations", "2019-01-01"),
            ("foundation-noise", "Old Unrelated Work", "2018-01-01"),
            ("critic-extra", "Critic Expansion", "2022-06-01"),
        ]
        self.titles = {paper_id: title for paper_id, title, _ in rows}
        self.dates = {paper_id: date for paper_id, _, date in rows}
        self.ranked = [
            "recent-top",
            "recent-good",
            "development-good",
            "development-noise",
            "foundation-good",
            "foundation-survey",
            "foundation-noise",
        ]

    def get_ids_from_query(self, query, num, shuffle=False):
        return self.ranked[:num]

    def get_ids_with_scores_from_query(self, query, num, shuffle=False):
        return [
            (paper_id, float(rank))
            for rank, paper_id in enumerate(self.ranked[:num], start=1)
        ]

    def get_ids_from_queries(self, queries, num, shuffle=False):
        return [["critic-extra"] for _ in queries]

    def get_title_from_ids(self, ids):
        return [self.titles[paper_id] for paper_id in ids]

    def get_date_from_ids(self, ids):
        return [self.dates[paper_id] for paper_id in ids]

    def get_root_candidate_signals(self, topic, candidate_ids, similarity_threshold=0.45):
        scores = {
            "recent-top": (0.7, 0.0),
            "recent-good": (1.0, 0.1),
            "development-good": (0.9, 1.0),
            "development-noise": (0.1, 0.1),
            "foundation-good": (0.9, 1.0),
            "foundation-survey": (1.0, 1.0),
            "foundation-noise": (0.1, 0.1),
        }
        return {
            paper_id: {
                "topic_relevance": scores[paper_id][0],
                "future_support": scores[paper_id][1],
                "similarities": {other_id: 0.0 for other_id in candidate_ids},
            }
            for paper_id in candidate_ids
        }


class TemporalRetrievalTest(unittest.TestCase):
    def test_temporal_strata_lead_anchor_order_and_filter_surveys(self):
        researcher = EvolutionaryResearcher(TemporalModel(), TemporalDatabase())
        anchors = researcher.phase1_anti_drift_expansion(
            "topic",
            initial_num=2,
            temporal_stratified=True,
            temporal_candidate_multiplier=4,
            temporal_per_stratum=1,
        )
        self.assertEqual(
            ["foundation-good", "development-good", "recent-good"],
            anchors[:3],
        )
        self.assertNotIn("foundation-survey", anchors)
        metadata = researcher.last_temporal_metadata
        self.assertTrue(metadata["enabled"])
        self.assertEqual(3, metadata["selected_count"])
        self.assertEqual(
            ["foundation", "development", "recent"],
            [item["stratum"] for item in metadata["selected"]],
        )

    def test_original_phase1_order_is_unchanged_when_disabled(self):
        researcher = EvolutionaryResearcher(TemporalModel(), TemporalDatabase())
        anchors = researcher.phase1_anti_drift_expansion(
            "topic", initial_num=2, temporal_stratified=False
        )
        self.assertEqual(["recent-top", "recent-good", "critic-extra"], anchors)
        self.assertEqual({"enabled": False}, researcher.last_temporal_metadata)


if __name__ == "__main__":
    unittest.main()
