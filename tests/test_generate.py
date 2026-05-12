import unittest

from src.generate import build_prompt, format_context


class PromptFormattingTests(unittest.TestCase):
    def test_format_context_includes_zero_padded_ids_and_pages(self):
        context = format_context(
            [{"id": 42, "source": "document.pdf", "page": 4, "text": "Evidence text."}]
        )

        self.assertIn("[ID: 0042 | document.pdf p.4]", context)
        self.assertIn("Evidence text.", context)

    def test_build_prompt_requires_context_bound_answer_with_inline_citations(self):
        prompt = build_prompt(
            "What evidence supports the main claim?",
            [{"id": 42, "source": "document.pdf", "page": 4, "text": "Evidence text."}],
        )

        self.assertIn("using ONLY the provided context passages", prompt)
        self.assertIn("Cite sources by their [ID] inline", prompt)
        self.assertIn("Question: What evidence supports the main claim?", prompt)


if __name__ == "__main__":
    unittest.main()
