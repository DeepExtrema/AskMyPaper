import unittest

from src.ingest import assign_chunk_ids, chunk_pages


class ChunkPagesTests(unittest.TestCase):
    def test_chunks_pages_with_word_overlap(self):
        pages = [{"page": 2, "text": "one two three four five six seven"}]

        chunks = chunk_pages(
            pages,
            source="paper.pdf",
            chunk_size=3,
            overlap=1,
            min_chars=0,
        )

        self.assertEqual(chunks[0]["text"], "one two three")
        self.assertEqual(chunks[1]["text"], "three four five")
        self.assertEqual(chunks[0]["source"], "paper.pdf")
        self.assertEqual(chunks[0]["page"], 2)

    def test_rejects_non_progressing_chunk_settings(self):
        with self.assertRaises(ValueError):
            chunk_pages([{"page": 1, "text": "words"}], "x.pdf", chunk_size=50, overlap=50)

    def test_assigns_sequential_integer_ids_without_mutating_input(self):
        original = [{"text": "alpha", "source": "a.pdf", "page": 1}]

        chunks = assign_chunk_ids(original)

        self.assertEqual(chunks[0]["id"], 0)
        self.assertNotIn("id", original[0])


if __name__ == "__main__":
    unittest.main()
