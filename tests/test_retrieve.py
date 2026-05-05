import unittest

from src.retrieve import rrf_fuse


class ReciprocalRankFusionTests(unittest.TestCase):
    def test_fuses_rankings_with_one_based_ranks(self):
        fused = rrf_fuse([[10, 20, 30], [30, 10]], k=60, top_n=3)

        self.assertEqual([doc_id for doc_id, _ in fused], [10, 30, 20])
        self.assertAlmostEqual(fused[0][1], (1 / 61) + (1 / 62))

    def test_keeps_best_unique_documents_only(self):
        fused = rrf_fuse([[3, 3, 4], [4]], k=10, top_n=2)

        self.assertEqual([doc_id for doc_id, _ in fused], [4, 3])


if __name__ == "__main__":
    unittest.main()
