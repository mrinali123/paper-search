import unittest

import numpy as np

from paper_search.bm25 import BM25
from paper_search.data import Document
from paper_search.dense import DenseSearcher
from paper_search.hybrid import HybridSearcher, check_settings, fuse_runs, rrf_fuse
from paper_search.index import InvertedIndex
from tests.test_dense import StubEmbedder, unit


class RrfTests(unittest.TestCase):
    def test_hand_computed_example(self):
        a = ["d1", "d2", "d3"]
        b = ["d3", "d1", "d4"]
        result = rrf_fuse([a, b], k=60)
        expected = {
            "d1": 1 / 61 + 1 / 62,
            "d3": 1 / 63 + 1 / 61,
            "d2": 1 / 62,
            "d4": 1 / 63,
        }
        self.assertEqual([d for d, _ in result], ["d1", "d3", "d2", "d4"])
        for doc_id, score in result:
            self.assertAlmostEqual(score, expected[doc_id], places=12)

    def test_a_document_in_one_list_is_still_included(self):
        result = rrf_fuse([["x"], ["y"]], k=10)
        self.assertEqual({d for d, _ in result}, {"x", "y"})

    def test_agreement_beats_a_single_top_rank(self):
        # "both" is 2nd in each list; "solo" is 1st in only one list.
        result = rrf_fuse([["solo", "both"], ["other", "both"]], k=60)
        self.assertEqual(result[0][0], "both")

    def test_small_k_rewards_the_top_rank_more(self):
        # "both" is 3rd in each list, "solo" is 1st in only one: solo = 1/(k+1), both = 2/(k+3).
        lists = [["solo", "x", "both"], ["zzz", "y", "both"]]  # solo and zzz tie; solo wins by id
        self.assertEqual(rrf_fuse(lists, k=0.5)[0][0], "solo")
        self.assertEqual(rrf_fuse(lists, k=60)[0][0], "both")

    def test_weight_zero_gives_the_other_engines_order(self):
        a = ["a1", "a2", "a3"]
        b = ["b1", "b2", "b3"]
        self.assertEqual([d for d, _ in rrf_fuse([a, b], weights=[1, 0], k=60)][:3], a)
        self.assertEqual([d for d, _ in rrf_fuse([a, b], weights=[0, 1], k=60)][:3], b)

    def test_weights_shift_the_balance(self):
        a = ["a1", "b1"]
        b = ["b1", "a1"]
        self.assertEqual(rrf_fuse([a, b], weights=[2, 1])[0][0], "a1")
        self.assertEqual(rrf_fuse([a, b], weights=[1, 2])[0][0], "b1")

    def test_scaling_all_weights_does_not_change_the_order(self):
        a = ["d1", "d2", "d3", "d4"]
        b = ["d4", "d3", "d1", "d9"]
        base = [d for d, _ in rrf_fuse([a, b], weights=[1, 2])]
        scaled = [d for d, _ in rrf_fuse([a, b], weights=[10, 20])]
        self.assertEqual(base, scaled)

    def test_order_of_the_engines_does_not_matter_with_equal_weights(self):
        a = ["d1", "d2", "d3"]
        b = ["d3", "d1", "d4"]
        self.assertEqual(rrf_fuse([a, b]), rrf_fuse([b, a]))

    def test_ties_are_broken_by_doc_id(self):
        result = rrf_fuse([["b", "a"], ["a", "b"]], k=60)
        self.assertEqual([d for d, _ in result], ["a", "b"])

    def test_top_k_truncates(self):
        result = rrf_fuse([["a", "b", "c"], ["c", "b", "a"]], top_k=2)
        self.assertEqual(len(result), 2)

    def test_empty_rankings(self):
        self.assertEqual(rrf_fuse([[], []]), [])
        self.assertEqual([d for d, _ in rrf_fuse([[], ["x"]])], ["x"])

    def test_single_ranking_keeps_its_order(self):
        self.assertEqual([d for d, _ in rrf_fuse([["c", "a", "b"]])], ["c", "a", "b"])

    def test_duplicate_in_a_ranking_is_an_error(self):
        with self.assertRaises(ValueError):
            rrf_fuse([["a", "a"], ["b"]])


class SettingsTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(check_settings(2, None, 60), ([1.0, 1.0], 60))
        self.assertEqual(check_settings(2, [0, 3], 1.5), ([0, 3], 1.5))

    def test_bad_k(self):
        for bad in (0, -5, float("nan"), float("inf"), "60", None, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                check_settings(2, None, bad)

    def test_bad_weights(self):
        for bad in ([1], [1, 2, 3], [-1, 2], [0, 0], [1, float("nan")], [1, "2"], [True, 1]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                check_settings(2, bad, 60)

    def test_bad_top_k(self):
        for bad in (0, -1, 2.5, True, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                rrf_fuse([["a"]], top_k=bad)


class FuseRunsTests(unittest.TestCase):
    def test_fuses_every_query(self):
        run_a = {"q1": ["a", "b"], "q2": ["c"]}
        run_b = {"q1": ["b", "a"], "q2": ["d"]}
        result = fuse_runs([run_a, run_b])
        self.assertEqual(result["q1"], ["a", "b"])  # tie, broken by id
        self.assertEqual(set(result["q2"]), {"c", "d"})

    def test_runs_must_cover_the_same_queries(self):
        with self.assertRaises(ValueError):
            fuse_runs([{"q1": ["a"]}, {"q2": ["a"]}])

    def test_no_runs(self):
        with self.assertRaises(ValueError):
            fuse_runs([])

    def test_settings_are_checked_even_with_no_queries(self):
        with self.assertRaises(ValueError):
            fuse_runs([{}, {}], k=-1)
        self.assertEqual(fuse_runs([{}, {}]), {})

    def test_matches_rrf_fuse_per_query(self):
        run_a = {"q": ["a", "b", "c"]}
        run_b = {"q": ["c", "d", "a"]}
        self.assertEqual(fuse_runs([run_a, run_b], weights=[1, 2], k=10)["q"],
                         [d for d, _ in rrf_fuse([run_a["q"], run_b["q"]], weights=[1, 2], k=10)])


class HybridSearcherTests(unittest.TestCase):
    def setUp(self):
        corpus = {
            "k1": Document("k1", "", "statins lower cholesterol"),
            "k2": Document("k2", "", "bone health vitamin"),
            "k3": Document("k3", "", "football match result"),
        }
        self.bm25 = BM25(InvertedIndex.build(corpus))
        # dense: "k3" is the closest to the query vector, then "k2", then "k1"
        matrix = np.stack([unit(1, 0, 0), unit(0, 1, 0), unit(0, 0, 1)])
        embedder = StubEmbedder({"statins cholesterol": unit(0, 0.2, 1), "vitamin": unit(0, 1, 0.1), "bone statins": unit(0, 0.1, 1)}, 3)
        self.dense = DenseSearcher(embedder, ["k1", "k2", "k3"], matrix)

    def test_search_equals_fusing_the_two_engines(self):
        hybrid = HybridSearcher(self.bm25, self.dense)
        bm25_ids = [d for d, _ in self.bm25.search("statins cholesterol", 100)]
        dense_ids = [d for d, _ in self.dense.search("statins cholesterol", 100)]
        self.assertEqual(hybrid.search("statins cholesterol", 3), rrf_fuse([bm25_ids, dense_ids], top_k=3))

    def test_run_equals_search_per_query(self):
        hybrid = HybridSearcher(self.bm25, self.dense)
        queries = {"q1": "statins cholesterol", "q2": "vitamin"}
        run = hybrid.run(queries, top_k=3)
        for query_id, text in queries.items():
            self.assertEqual(run[query_id], [d for d, _ in hybrid.search(text, 3)])

    def test_both_engines_contribute(self):
        run = HybridSearcher(self.bm25, self.dense).run({"q": "statins cholesterol"}, top_k=3)
        # BM25 puts k1 first (shared words); dense puts k3 first. Both must be near the top.
        self.assertEqual(set(run["q"][:2]), {"k1", "k3"})

    def test_weights_choose_the_engine(self):
        only_bm25 = HybridSearcher(self.bm25, self.dense, bm25_weight=1, dense_weight=0)
        only_dense = HybridSearcher(self.bm25, self.dense, bm25_weight=0, dense_weight=1)
        self.assertEqual(only_bm25.run({"q": "statins cholesterol"}, 1)["q"], ["k1"])
        self.assertEqual(only_dense.run({"q": "statins cholesterol"}, 1)["q"], ["k3"])

    def test_depth_limits_what_each_engine_contributes(self):
        shallow = HybridSearcher(self.bm25, self.dense, depth=1)
        self.assertEqual(set(shallow.run({"q": "statins cholesterol"}, 3)["q"]), {"k1", "k3"})

    def test_search_uses_depth_for_both_engines(self):
        # "bone statins": BM25 returns k1 and k2 (k1 first), dense puts k3 first.
        self.assertEqual([d for d, _ in self.bm25.search("bone statins", 100)], ["k1", "k2"])
        shallow = HybridSearcher(self.bm25, self.dense, depth=1)
        self.assertEqual({d for d, _ in shallow.search("bone statins", 3)}, {"k1", "k3"})
        deep = HybridSearcher(self.bm25, self.dense, depth=100)
        self.assertEqual({d for d, _ in deep.search("bone statins", 3)}, {"k1", "k2", "k3"})

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            HybridSearcher(self.bm25, self.dense, k=0)
        with self.assertRaises(ValueError):
            HybridSearcher(self.bm25, self.dense, bm25_weight=0, dense_weight=0)
        with self.assertRaises(ValueError):
            HybridSearcher(self.bm25, self.dense, depth=0)
        with self.assertRaises(ValueError):
            HybridSearcher(self.bm25, self.dense).search("vitamin", 0)


if __name__ == "__main__":
    unittest.main()