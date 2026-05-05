import unittest

from src.eval import mrr, ndcg_at_k, recall_at_k


class MetricTests(unittest.TestCase):
    def test_recall_at_k_is_binary_per_question(self):
        self.assertEqual(recall_at_k([5, 7, 9], {9}, 2), 0.0)
        self.assertEqual(recall_at_k([5, 7, 9], {9}, 3), 1.0)

    def test_mrr_returns_reciprocal_rank_of_first_relevant_hit(self):
        self.assertEqual(mrr([5, 7, 9], {7, 9}), 0.5)
        self.assertEqual(mrr([5, 7, 9], {11}), 0.0)

    def test_ndcg_at_k_normalizes_against_ideal_ranking(self):
        score = ndcg_at_k([3, 1, 2], {1, 2}, 3)

        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)
        self.assertEqual(ndcg_at_k([1, 2, 3], {1, 2}, 3), 1.0)


if __name__ == "__main__":
    unittest.main()
