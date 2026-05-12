import unittest
from unittest.mock import patch

from src.app import ask, format_sources


class AppTests(unittest.TestCase):
    def test_format_sources_shows_citation_header_and_preview(self):
        markdown = format_sources(
            [{"id": 7, "source": "paper.pdf", "page": 3, "text": "alpha beta gamma"}],
            preview_chars=20,
        )

        self.assertIn("**[0007] paper.pdf p.3**", markdown)
        self.assertIn("alpha beta gamma", markdown)

    def test_ask_casts_slider_value_to_integer_top_n(self):
        with (
            patch("src.app.hybrid_search", return_value=[]) as search,
            patch("src.app.generate", return_value="answer"),
        ):
            answer, _ = ask("What is the policy?", top_n=5.0)

        self.assertEqual(answer, "answer")
        search.assert_called_once_with("What is the policy?", top_n=5)
        self.assertIs(type(search.call_args.kwargs["top_n"]), int)


if __name__ == "__main__":
    unittest.main()
