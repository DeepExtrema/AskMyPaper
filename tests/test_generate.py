import unittest

from src.generate import build_prompt, format_context


class PromptFormattingTests(unittest.TestCase):
    def test_format_context_includes_zero_padded_ids_and_pages(self):
        context = format_context(
            [{"id": 42, "source": "orbslam.pdf", "page": 4, "text": "Loop closure text."}]
        )

        self.assertIn("[ID: 0042 | orbslam.pdf p.4]", context)
        self.assertIn("Loop closure text.", context)

    def test_build_prompt_requires_context_bound_answer_with_inline_citations(self):
        prompt = build_prompt(
            "How does loop closure work?",
            [{"id": 42, "source": "orbslam.pdf", "page": 4, "text": "Loop closure text."}],
        )

        self.assertIn("using ONLY the provided context passages", prompt)
        self.assertIn("Cite sources by their [ID] inline", prompt)
        self.assertIn("Question: How does loop closure work?", prompt)


if __name__ == "__main__":
    unittest.main()
