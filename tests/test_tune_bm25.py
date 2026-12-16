import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from paper_search.bm25 import BM25
from paper_search.data import Document
from paper_search.index import InvertedIndex
from paper_search.tune_bm25 import (
    FOLDS,
    MIN_GAIN,
    best_setting,
    cross_validate,
    decide,
    format_table,
    grid_search,
    main,
    mean_score,
    per_query_ndcg,
)

DEFAULT = (1.2, 0.75)


def make_table(per_setting):
    """{(k1, b): [score of query 0, query 1, ...]} -> {(k1, b): {"q00": ..., "q01": ...}}"""
    return {
        setting: {f"q{i:02d}": value for i, value in enumerate(values)}
        for setting, values in per_setting.items()
    }


class SmallSearchTests(unittest.TestCase):
    def setUp(self):
        corpus = {
            "a": Document("a", "", "cell tissue"),
            "b": Document("b", "", "cell " + "filler " * 20),
        }
        self.index = InvertedIndex.build(corpus)
        self.queries = {"q1": "cell"}

    def test_per_query_ndcg_hand_check(self):
        # Document "a" is shorter, so it ranks first. If "a" is the relevant one, nDCG = 1.
        # If "b" is the relevant one it is at rank 2, so nDCG = 1 / log2(3).
        import math

        engine = BM25(self.index)
        self.assertAlmostEqual(per_query_ndcg(engine, self.queries, {"q1": {"a": 1}})["q1"], 1.0)
        self.assertAlmostEqual(
            per_query_ndcg(engine, self.queries, {"q1": {"b": 1}})["q1"], 1 / math.log2(3)
        )

    def test_grid_search_scores_every_pair(self):
        table = grid_search(self.index, self.queries, {"q1": {"a": 1}}, k1_values=(1.0, 2.0), b_values=(0.0, 0.5, 1.0))
        self.assertEqual(set(table), {(k, b) for k in (1.0, 2.0) for b in (0.0, 0.5, 1.0)})
        for scores in table.values():
            self.assertEqual(set(scores), {"q1"})

    def test_progress_is_reported_once_per_setting(self):
        calls = []
        grid_search(
            self.index, self.queries, {"q1": {"a": 1}},
            k1_values=(1.0, 2.0), b_values=(0.0, 0.5, 1.0),
            progress=lambda done, total: calls.append((done, total)),
        )
        self.assertEqual(calls, [(i, 6) for i in range(1, 7)])

    def test_the_length_penalty_changes_the_score_in_the_expected_direction(self):
        # "a" is LONG and relevant, "b" is SHORT. With b = 0 length is ignored, the two tie, and the
        # tie goes to "a" (smaller id): nDCG = 1. With b = 1 the short document wins, so "a" drops to
        # rank 2: nDCG = 1 / log2(3).
        import math

        corpus = {
            "a": Document("a", "", "cell " + "filler " * 20),
            "b": Document("b", "", "cell tissue"),
        }
        index = InvertedIndex.build(corpus)
        table = grid_search(index, {"q1": "cell"}, {"q1": {"a": 1}}, k1_values=(1.2,), b_values=(0.0, 1.0))
        self.assertAlmostEqual(table[(1.2, 0.0)]["q1"], 1.0)
        self.assertAlmostEqual(table[(1.2, 1.0)]["q1"], 1 / math.log2(3))


class SelectionTests(unittest.TestCase):
    def test_mean_score(self):
        self.assertAlmostEqual(mean_score({"a": 1.0, "b": 0.0, "c": 0.5}, ["a", "b"]), 0.5)

    def test_mean_over_nothing_is_an_error(self):
        with self.assertRaises(ValueError):
            mean_score({"a": 1.0}, [])

    def test_best_setting_has_the_highest_mean(self):
        table = make_table({(1.0, 0.5): [0.2, 0.2], (2.0, 0.5): [0.9, 0.5], (3.0, 0.5): [0.1, 0.1]})
        self.assertEqual(best_setting(table, ["q00", "q01"]), (2.0, 0.5))

    def test_best_setting_depends_on_which_queries_are_used(self):
        table = make_table({(1.0, 0.5): [1.0, 0.0], (2.0, 0.5): [0.0, 1.0]})
        self.assertEqual(best_setting(table, ["q00"]), (1.0, 0.5))
        self.assertEqual(best_setting(table, ["q01"]), (2.0, 0.5))

    def test_ties_go_to_the_smaller_settings(self):
        table = make_table({(2.0, 0.5): [0.5], (1.0, 0.9): [0.5], (1.0, 0.3): [0.5]})
        self.assertEqual(best_setting(table, ["q00"]), (1.0, 0.3))


class CrossValidationTests(unittest.TestCase):
    def test_a_setting_that_is_better_everywhere_is_found_and_scored(self):
        n = 20
        table = make_table({DEFAULT: [0.5] * n, (2.0, 0.5): [0.8] * n, (0.6, 0.3): [0.1] * n})
        tuned, default, chosen = cross_validate(table)
        self.assertAlmostEqual(tuned, 0.8)
        self.assertAlmostEqual(default, 0.5)
        self.assertEqual(chosen, [(2.0, 0.5)] * FOLDS)

    def test_every_query_is_held_out_exactly_once(self):
        # Give each query its own score and make one setting score exactly that value.
        n = 17
        values = [i / n for i in range(n)]
        table = make_table({DEFAULT: [0.0] * n, (2.0, 0.5): values})
        tuned, _, chosen = cross_validate(table)
        self.assertEqual(chosen, [(2.0, 0.5)] * FOLDS)
        self.assertAlmostEqual(tuned, sum(values) / n)

    def test_luck_on_the_training_queries_does_not_survive_cross_validation(self):
        # Setting X is brilliant on exactly one query and useless on the rest; the default is steady.
        # On all queries X's mean is lower, so it never gets picked, and the honest gain is zero.
        n = 20
        table = make_table({DEFAULT: [0.5] * n, (2.0, 0.5): [1.0] + [0.0] * (n - 1)})
        tuned, default, chosen = cross_validate(table)
        self.assertEqual(chosen, [DEFAULT] * FOLDS)
        self.assertAlmostEqual(tuned - default, 0.0)

    def test_cross_validation_exposes_a_setting_that_only_looks_good_on_the_training_queries(self):
        # n = 10 queries, 5 folds, so each fold holds out 2 queries (those with i % 5 == fold).
        # Setting X scores 1.0 on the two queries with i % 5 == 0 and 0.45 on the other eight;
        # the default scores 0.5 everywhere.
        #   * On ALL queries X averages (2*1.0 + 8*0.45) / 10 = 0.56, so it looks 0.06 better.
        #   * Fold 0 holds out X's two good queries, so it picks the default there (score 0.5 each).
        #   * Folds 1-4 still see the two good queries while choosing, so they pick X, and then it
        #     scores only 0.45 on the queries it has not seen.
        #   * Honest total: (2*0.5 + 8*0.45) / 10 = 0.46, which is WORSE than the default's 0.5.
        n = 10
        x = (2.0, 0.5)
        table = make_table({DEFAULT: [0.5] * n, x: [1.0 if i % FOLDS == 0 else 0.45 for i in range(n)]})
        everyone = sorted(table[DEFAULT])
        self.assertEqual(best_setting(table, everyone), x)
        self.assertAlmostEqual(mean_score(table[x], everyone), 0.56)
        tuned, default, chosen = cross_validate(table)
        self.assertEqual(chosen, [DEFAULT, x, x, x, x])
        self.assertAlmostEqual(tuned, 0.46)
        self.assertAlmostEqual(default, 0.5)
        self.assertEqual(decide(tuned - default, x), DEFAULT)

    def test_too_few_queries_is_an_error(self):
        table = make_table({DEFAULT: [0.5] * (FOLDS - 1)})
        with self.assertRaisesRegex(ValueError, "at least"):
            cross_validate(table)

    def test_default_must_be_in_the_grid(self):
        table = make_table({(2.0, 0.5): [0.5] * 10})
        with self.assertRaisesRegex(ValueError, "not in the grid"):
            cross_validate(table)


class DecisionTests(unittest.TestCase):
    def test_small_gain_keeps_the_defaults(self):
        self.assertEqual(decide(MIN_GAIN - 0.001, (2.0, 0.5)), DEFAULT)
        self.assertEqual(decide(0.0, (2.0, 0.5)), DEFAULT)
        self.assertEqual(decide(-0.02, (2.0, 0.5)), DEFAULT)

    def test_big_enough_gain_changes_them(self):
        self.assertEqual(decide(MIN_GAIN, (2.0, 0.5)), (2.0, 0.5))
        self.assertEqual(decide(0.03, (2.0, 0.5)), (2.0, 0.5))


class FormatTests(unittest.TestCase):
    def test_table_marks_the_best_cell(self):
        table = make_table({(1.0, 0.5): [0.4], (1.0, 0.9): [0.7], (2.0, 0.5): [0.5], (2.0, 0.9): [0.6]})
        lines = format_table(table, ["q00"], k1_values=(1.0, 2.0), b_values=(0.5, 0.9))
        text = "\n".join(lines)
        self.assertEqual(text.count("*"), 1)
        self.assertIn("0.700*", text)
        self.assertIn("b=0.5", lines[0])
        self.assertTrue(lines[1].startswith("k1=1.0"))


class CommandTests(unittest.TestCase):
    def make_dataset(self, folder, splits=("train",), count=10):
        folder = Path(folder)
        (folder / "qrels").mkdir()
        with open(folder / "corpus.jsonl", "w", encoding="utf-8") as f:
            for i in range(count):
                f.write(f'{{"_id": "d{i}", "title": "t{i}", "text": "marker{i} common words"}}\n')
        with open(folder / "queries.jsonl", "w", encoding="utf-8") as f:
            for i in range(count):
                f.write(f'{{"_id": "q{i}", "text": "marker{i}"}}\n')
        for name in splits:
            with open(folder / "qrels" / f"{name}.tsv", "w", encoding="utf-8") as f:
                f.write("query-id\tcorpus-id\tscore\n")
                for i in range(count):
                    f.write(f"q{i}\td{i}\t1\n")

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_full_run_keeps_defaults_when_nothing_helps(self):
        with tempfile.TemporaryDirectory() as folder:
            self.make_dataset(folder)
            code, out, _ = self.run_cli(["--dir", folder])
        self.assertEqual(code, 0)
        self.assertIn("Tuning BM25 on the TRAIN split (10 queries), Porter stemming", out)
        self.assertIn("Scoring 36 settings on 10 queries", out)
        self.assertIn("36 of 36 settings scored", out)
        self.assertIn("5-fold cross-validation", out)
        self.assertIn("RESULT: keep the defaults (k1=1.2, b=0.75).", out)

    def test_no_stem_option(self):
        with tempfile.TemporaryDirectory() as folder:
            self.make_dataset(folder)
            code, out, _ = self.run_cli(["--dir", folder, "--no-stem"])
        self.assertEqual(code, 0)
        self.assertIn("no stemming", out)

    def test_the_test_split_is_never_read(self):
        with tempfile.TemporaryDirectory() as folder:
            self.make_dataset(folder, splits=("test",))
            code, _, err = self.run_cli(["--dir", folder])
        self.assertEqual(code, 1)
        self.assertIn("train.tsv", err)

    def test_too_few_queries_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as folder:
            self.make_dataset(folder, count=3)
            code, _, err = self.run_cli(["--dir", folder])
        self.assertEqual(code, 1)
        self.assertIn("at least 5 queries", err)


if __name__ == "__main__":
    unittest.main()