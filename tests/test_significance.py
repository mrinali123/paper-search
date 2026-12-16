import unittest
from unittest import mock

import numpy as np

from paper_search import significance
from paper_search.significance import (
    bootstrap_ci,
    compare,
    holm,
    paired_differences,
    sign_flip_p,
)


class PairedDifferenceTests(unittest.TestCase):
    def test_positive_means_b_is_better(self):
        diffs = paired_differences({"q1": 0.2, "q2": 0.5}, {"q1": 0.6, "q2": 0.4})
        self.assertAlmostEqual(diffs[0], 0.4)
        self.assertAlmostEqual(diffs[1], -0.1)

    def test_queries_are_matched_by_id_not_by_order(self):
        diffs = paired_differences({"q2": 0.5, "q1": 0.2}, {"q1": 0.6, "q2": 0.4})
        self.assertAlmostEqual(diffs[0], 0.4)  # q1 first, in sorted order
        self.assertAlmostEqual(diffs[1], -0.1)

    def test_different_query_sets_are_an_error(self):
        with self.assertRaises(ValueError):
            paired_differences({"q1": 1.0}, {"q2": 1.0})

    def test_empty_is_an_error(self):
        with self.assertRaises(ValueError):
            paired_differences({}, {})


class BootstrapTests(unittest.TestCase):
    def test_identical_values_give_a_point_interval(self):
        low, high = bootstrap_ci([0.1] * 50)
        self.assertAlmostEqual(low, 0.1)
        self.assertAlmostEqual(high, 0.1)

    def test_interval_matches_the_known_width_for_coin_flips(self):
        # 50 ones and 50 zeros: mean 0.5, standard error 0.05, 95% interval about 0.5 +- 0.098
        low, high = bootstrap_ci([1.0] * 50 + [0.0] * 50)
        self.assertTrue(0.38 < low < 0.43, low)
        self.assertTrue(0.57 < high < 0.62, high)

    def test_default_interval_is_95_percent_not_90(self):
        # standard error 0.05: a 95% interval is about 0.196 wide, a 90% one only about 0.164
        low, high = bootstrap_ci([1.0] * 50 + [0.0] * 50, resamples=20_000)
        self.assertTrue(0.18 < high - low < 0.21, high - low)

    def test_more_data_gives_a_narrower_interval(self):
        small = bootstrap_ci([1.0, 0.0] * 25)
        large = bootstrap_ci([1.0, 0.0] * 200)
        self.assertLess(large[1] - large[0], small[1] - small[0])

    def test_lower_confidence_gives_a_narrower_interval(self):
        values = [1.0, 0.0] * 50
        wide = bootstrap_ci(values, confidence=0.95)
        narrow = bootstrap_ci(values, confidence=0.5)
        self.assertLess(narrow[1] - narrow[0], wide[1] - wide[0])

    def test_same_seed_same_answer_other_seed_other_answer(self):
        values = [i / 97 for i in range(97)]  # many distinct values, so different seeds really differ
        self.assertEqual(bootstrap_ci(values, seed=1), bootstrap_ci(values, seed=1))
        self.assertNotEqual(bootstrap_ci(values, seed=1), bootstrap_ci(values, seed=2))

    def test_bad_arguments_are_errors(self):
        with self.assertRaises(ValueError):
            bootstrap_ci([])
        with self.assertRaises(ValueError):
            bootstrap_ci([1.0], resamples=5)
        with self.assertRaises(ValueError):
            bootstrap_ci([1.0], confidence=1.0)


class SignFlipTests(unittest.TestCase):
    def test_matches_the_exact_answer_for_three_equal_differences(self):
        # 3 differences of +1: 8 sign patterns, only all-plus and all-minus are as extreme -> p = 2/8
        p = sign_flip_p([1.0, 1.0, 1.0], resamples=40_000)
        self.assertAlmostEqual(p, 0.25, delta=0.02)

    def test_no_difference_at_all_is_p_one(self):
        self.assertEqual(sign_flip_p([0.0] * 20), 1.0)

    def test_consistent_gain_is_very_significant(self):
        self.assertLess(sign_flip_p([0.1] * 60), 0.001)

    def test_balanced_noise_is_not_significant(self):
        self.assertGreater(sign_flip_p([0.1, -0.1] * 30), 0.5)

    def test_two_sided_gain_and_loss_give_the_same_p(self):
        diffs = np.array([0.3, 0.1, -0.05, 0.2, 0.0, 0.15] * 5)
        self.assertEqual(sign_flip_p(diffs), sign_flip_p(-diffs))

    def test_a_few_big_wins_do_not_beat_many_small_losses_automatically(self):
        # one huge win and 29 tiny losses: the mean is positive but a flip often matches it
        diffs = [3.0] + [-0.05] * 29
        self.assertGreater(sign_flip_p(diffs), 0.05)

    def test_p_is_never_zero(self):
        self.assertGreater(sign_flip_p([1.0] * 100, resamples=1000), 0)

    def test_bad_arguments_are_errors(self):
        with self.assertRaises(ValueError):
            sign_flip_p([])
        with self.assertRaises(ValueError):
            sign_flip_p([1.0], resamples=10)


class HolmTests(unittest.TestCase):
    def test_hand_worked_example(self):
        # sorted: 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04 -> raised to 0.06 (never decreases)
        self.assertEqual(
            [round(p, 6) for p in holm([0.01, 0.04, 0.03])], [0.03, 0.06, 0.06]
        )

    def test_values_are_capped_at_one(self):
        self.assertEqual(holm([0.6, 0.7]), [1.0, 1.0])

    def test_single_test_is_unchanged(self):
        self.assertEqual(holm([0.04]), [0.04])

    def test_empty(self):
        self.assertEqual(holm([]), [])

    def test_adjusted_is_never_below_raw(self):
        raw = [0.2, 0.001, 0.04, 0.5, 0.03]
        for before, after in zip(raw, holm(raw)):
            self.assertGreaterEqual(after, before)


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.a = {f"q{i}": 0.5 for i in range(40)}
        # b is better on 30 queries by 0.2, worse on 4 by 0.1, equal on 6
        self.b = dict(self.a)
        for i in range(30):
            self.b[f"q{i}"] = 0.7
        for i in range(30, 34):
            self.b[f"q{i}"] = 0.4

    def test_counts_and_means(self):
        result = compare(self.a, self.b)
        self.assertEqual((result.better, result.worse, result.equal), (30, 4, 6))
        self.assertAlmostEqual(result.mean_a, 0.5)
        self.assertAlmostEqual(result.mean_b, (30 * 0.7 + 4 * 0.4 + 6 * 0.5) / 40)
        self.assertAlmostEqual(result.difference, result.mean_b - result.mean_a)

    def test_direction_swaps_with_the_arguments(self):
        forward = compare(self.a, self.b)
        backward = compare(self.b, self.a)
        self.assertAlmostEqual(backward.difference, -forward.difference)
        self.assertEqual((backward.better, backward.worse), (forward.worse, forward.better))

    def test_clear_gain_has_an_interval_above_zero_and_a_small_p(self):
        result = compare(self.a, self.b)
        self.assertGreater(result.ci_low, 0)
        self.assertLess(result.p_value, 0.001)
        self.assertLessEqual(result.ci_low, result.difference)
        self.assertGreaterEqual(result.ci_high, result.difference)

    def test_no_real_difference_has_an_interval_around_zero(self):
        b = {q: 0.5 + (0.1 if i % 2 else -0.1) for i, q in enumerate(sorted(self.a))}
        result = compare(self.a, b)
        self.assertLess(result.ci_low, 0)
        self.assertGreater(result.ci_high, 0)
        self.assertGreater(result.p_value, 0.5)

    def test_tiny_float_noise_counts_as_equal_in_both_directions(self):
        for noise in (1e-12, -1e-12):
            b = {q: v + noise for q, v in self.a.items()}
            result = compare(self.a, b)
            self.assertEqual((result.better, result.worse, result.equal), (0, 0, 40), noise)

    def test_same_seed_gives_the_same_result_twice(self):
        self.assertEqual(compare(self.a, self.b, seed=7), compare(self.a, self.b, seed=7))

    def test_the_interval_and_the_test_use_different_random_streams(self):
        seeds = {}
        real_ci, real_p = significance.bootstrap_ci, significance.sign_flip_p

        def spy_ci(values, resamples=0, seed=None, **kw):
            seeds["ci"] = seed
            return real_ci(values, resamples, seed, **kw)

        def spy_p(differences, resamples=0, seed=None):
            seeds["p"] = seed
            return real_p(differences, resamples, seed)

        with mock.patch.object(significance, "bootstrap_ci", spy_ci), \
                mock.patch.object(significance, "sign_flip_p", spy_p):
            compare(self.a, self.b, resamples=200, seed=7)
        self.assertEqual(seeds["ci"], 7)
        self.assertNotEqual(seeds["p"], seeds["ci"])

    def test_resamples_and_seed_reach_both_computations(self):
        calls = []
        real_ci = significance.bootstrap_ci

        def spy_ci(values, resamples=0, seed=None, **kw):
            calls.append(resamples)
            return real_ci(values, resamples, seed, **kw)

        with mock.patch.object(significance, "bootstrap_ci", spy_ci):
            compare(self.a, self.b, resamples=321)
        self.assertEqual(calls, [321])


if __name__ == "__main__":
    unittest.main()