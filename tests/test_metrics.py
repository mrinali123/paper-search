import math
import unittest

from paper_search.metrics import (
    evaluate,
    evaluate_per_query,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


class NdcgTests(unittest.TestCase):
    def test_perfect_ranking_is_one(self):
        self.assertAlmostEqual(ndcg_at_k(["a", "b", "c"], {"a": 3, "b": 2, "c": 1}), 1.0)

    def test_single_relevant_at_rank_two(self):
        # DCG = 1 / log2(3); the ideal DCG = 1 / log2(2) = 1.
        self.assertAlmostEqual(ndcg_at_k(["x", "d1", "y"], {"d1": 1}), 1 / math.log2(3))

    def test_single_relevant_at_rank_three(self):
        # DCG = 1 / log2(4) = 0.5
        self.assertAlmostEqual(ndcg_at_k(["x", "y", "d1"], {"d1": 1}), 0.5)

    def test_graded_relevance_worked_by_hand(self):
        # Ranking [b, a, c] with grades a=3, b=2, c=1.
        # DCG   = 2/log2(2) + 3/log2(3) + 1/log2(4) = 2 + 3/log2(3) + 0.5
        # Ideal = 3/log2(2) + 2/log2(3) + 1/log2(4) = 3 + 2/log2(3) + 0.5
        expected = (2 + 3 / math.log2(3) + 0.5) / (3 + 2 / math.log2(3) + 0.5)
        self.assertAlmostEqual(ndcg_at_k(["b", "a", "c"], {"a": 3, "b": 2, "c": 1}), expected)
        self.assertAlmostEqual(expected, 0.92249, places=4)

    def test_nothing_relevant_retrieved_is_zero(self):
        self.assertEqual(ndcg_at_k(["x", "y", "z"], {"d1": 1}), 0.0)

    def test_relevant_document_below_the_cutoff_does_not_count(self):
        ranked = [f"x{i}" for i in range(10)] + ["d1"]  # d1 is at rank 11
        self.assertEqual(ndcg_at_k(ranked, {"d1": 1}, k=10), 0.0)
        self.assertGreater(ndcg_at_k(ranked, {"d1": 1}, k=11), 0.0)

    def test_ideal_is_cut_at_k_so_a_perfect_top_k_scores_one(self):
        judgments = {f"d{i}": 1 for i in range(12)}  # 12 relevant, k = 10
        ranked = [f"d{i}" for i in range(12)]
        self.assertAlmostEqual(ndcg_at_k(ranked, judgments, k=10), 1.0)

    def test_unjudged_documents_count_as_not_relevant(self):
        self.assertAlmostEqual(ndcg_at_k(["unjudged", "d1"], {"d1": 1}), 1 / math.log2(3))

    def test_grade_zero_is_not_relevant(self):
        # d0 was judged "not relevant" (grade 0): it adds nothing and is not in the ideal.
        self.assertAlmostEqual(ndcg_at_k(["d0", "d1"], {"d0": 0, "d1": 1}), 1 / math.log2(3))

    def test_extra_ranked_documents_beyond_k_are_ignored(self):
        short = ["d1", "x"]
        long = ["d1", "x"] + [f"y{i}" for i in range(50)]
        self.assertEqual(ndcg_at_k(short, {"d1": 1}), ndcg_at_k(long, {"d1": 1}))


class RecallTests(unittest.TestCase):
    def test_half_of_the_relevant_documents_found(self):
        judgments = {"a": 1, "b": 1, "c": 1, "d": 1}
        self.assertEqual(recall_at_k(["a", "x", "c", "y"], judgments, k=4), 0.5)

    def test_cutoff_matters(self):
        judgments = {"a": 1, "b": 1}
        ranked = ["a", "x", "b"]
        self.assertEqual(recall_at_k(ranked, judgments, k=1), 0.5)
        self.assertEqual(recall_at_k(ranked, judgments, k=3), 1.0)

    def test_nothing_found_is_zero(self):
        self.assertEqual(recall_at_k(["x", "y"], {"a": 1}, k=2), 0.0)

    def test_grade_zero_documents_are_not_counted_as_relevant(self):
        self.assertEqual(recall_at_k(["a", "z"], {"a": 1, "z": 0}, k=2), 1.0)

    def test_ranking_shorter_than_k_is_fine(self):
        self.assertEqual(recall_at_k(["a"], {"a": 1}, k=100), 1.0)


class ReciprocalRankTests(unittest.TestCase):
    def test_first_position(self):
        self.assertEqual(reciprocal_rank(["a", "x"], {"a": 1}), 1.0)

    def test_third_position(self):
        self.assertAlmostEqual(reciprocal_rank(["x", "y", "a"], {"a": 1}), 1 / 3)

    def test_only_the_first_relevant_document_counts(self):
        self.assertEqual(reciprocal_rank(["x", "a", "b"], {"a": 1, "b": 1}), 0.5)

    def test_none_found_is_zero(self):
        self.assertEqual(reciprocal_rank(["x", "y"], {"a": 1}), 0.0)

    def test_relevant_document_below_the_cutoff_is_zero(self):
        ranked = [f"x{i}" for i in range(10)] + ["a"]
        self.assertEqual(reciprocal_rank(ranked, {"a": 1}, k=10), 0.0)


class InputCheckTests(unittest.TestCase):
    def test_duplicate_documents_in_a_ranking_are_rejected(self):
        for metric in (
            lambda r, j: ndcg_at_k(r, j),
            lambda r, j: recall_at_k(r, j, 10),
            lambda r, j: reciprocal_rank(r, j),
        ):
            with self.assertRaisesRegex(ValueError, "more than once"):
                metric(["a", "a"], {"a": 1})

    def test_bad_k_is_rejected(self):
        for bad_k in (0, -1, 2.5, "10", True):
            with self.assertRaises(ValueError):
                ndcg_at_k(["a"], {"a": 1}, k=bad_k)
            with self.assertRaises(ValueError):
                recall_at_k(["a"], {"a": 1}, k=bad_k)
            with self.assertRaises(ValueError):
                reciprocal_rank(["a"], {"a": 1}, k=bad_k)

    def test_query_without_relevant_documents_is_rejected(self):
        for judgments in ({}, {"a": 0}):
            with self.assertRaisesRegex(ValueError, "no relevant document"):
                ndcg_at_k(["a"], judgments)
            with self.assertRaisesRegex(ValueError, "no relevant document"):
                recall_at_k(["a"], judgments, 10)
            with self.assertRaisesRegex(ValueError, "no relevant document"):
                reciprocal_rank(["a"], judgments)


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.qrels = {"q1": {"a": 1}, "q2": {"b": 1, "c": 1}}
        self.run = {"q1": ["a", "x"], "q2": ["x", "b", "y"]}

    def test_per_query_values_worked_by_hand(self):
        result = evaluate_per_query(self.run, self.qrels, recall_ks=(1, 10))
        self.assertAlmostEqual(result["q1"]["ndcg@10"], 1.0)
        self.assertAlmostEqual(result["q1"]["recall@1"], 1.0)
        self.assertAlmostEqual(result["q1"]["mrr@10"], 1.0)
        # q2: b at rank 2, c never found.
        # DCG = 1/log2(3); ideal = 1/log2(2) + 1/log2(3)
        self.assertAlmostEqual(
            result["q2"]["ndcg@10"], (1 / math.log2(3)) / (1 + 1 / math.log2(3))
        )
        self.assertAlmostEqual(result["q2"]["recall@1"], 0.0)
        self.assertAlmostEqual(result["q2"]["recall@10"], 0.5)
        self.assertAlmostEqual(result["q2"]["mrr@10"], 0.5)

    def test_average_is_the_mean_over_queries(self):
        result = evaluate(self.run, self.qrels, recall_ks=(10,))
        q2_ndcg = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
        self.assertAlmostEqual(result["ndcg@10"], (1.0 + q2_ndcg) / 2)
        self.assertAlmostEqual(result["recall@10"], (1.0 + 0.5) / 2)
        self.assertAlmostEqual(result["mrr@10"], (1.0 + 0.5) / 2)

    def test_default_metric_names(self):
        self.assertEqual(
            list(evaluate(self.run, self.qrels)), ["ndcg@10", "recall@10", "recall@100", "mrr@10"]
        )

    def test_missing_query_in_run_is_rejected(self):
        del self.run["q2"]
        with self.assertRaisesRegex(ValueError, "no results for 1 judged"):
            evaluate(self.run, self.qrels)

    def test_extra_query_in_run_is_rejected(self):
        self.run["q3"] = ["a"]
        with self.assertRaisesRegex(ValueError, "no judgments"):
            evaluate(self.run, self.qrels)

    def test_empty_evaluation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no queries"):
            evaluate({}, {})

    def test_a_perfect_run_scores_one_everywhere(self):
        run = {"q1": ["a"], "q2": ["b", "c"]}
        for value in evaluate(run, self.qrels).values():
            self.assertAlmostEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()