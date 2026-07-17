import unittest

from src.agents.outline_writer import outlineWriter


class OutlineParserTest(unittest.TestCase):
    def setUp(self):
        self.writer = outlineWriter.__new__(outlineWriter)

    def test_missing_description_does_not_raise(self):
        sections = self.writer.extract_title_sections_descriptions(
            "Title: Vision Transformers\n"
            "Section 1: Foundations\n"
            "Description 1: Historical models\n"
            "Section 2: Efficient models\n"
        )
        self.assertEqual(
            ("Vision Transformers", ["Foundations", "Efficient models"], ["Historical models", ""]),
            sections,
        )

        subsections = self.writer.extract_subsections_subdescriptions(
            "Subsection 1: ViT\n"
            "Description 1: Patch tokenization\n"
            "Subsection 2: DeiT\n"
        )
        self.assertEqual(
            (["ViT", "DeiT"], ["Patch tokenization", ""]),
            subsections,
        )

    def test_malformed_outline_falls_back_to_empty_lists(self):
        self.assertEqual(
            ("Literature Survey", [], []),
            self.writer.extract_title_sections_descriptions("unstructured response"),
        )
        self.assertEqual(
            ([], []),
            self.writer.extract_subsections_subdescriptions("Subsection 1 without a colon"),
        )


if __name__ == "__main__":
    unittest.main()
