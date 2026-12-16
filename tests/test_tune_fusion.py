import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path

from paper_search.tune_fusion import (
    FOLDS,
    GRID_DENSE_WEIGHT,
    GRID_K,
    MIN_GAIN,
    cross_validate,
    decide,
    format_table,
    grid_search,
    main,
    ndcg_by_query,
    report,
)
from tests.world_helpers import make_world


def make_table(per_setting):
    """{(k, w): [score of query 0, query 1, ...]} -> {(k, w): {"q00": ..., "q01": ...}}"""
    return {
        setting: {f"q{i:02d}": value for i, value in enumerate(values)}
        for setting, values in per_setting.items()
    }


def make_baseline(values):
    return {f"q{i:02d}": value for i, value in enumerate(values)}


class NdcgTests(unittest.TestCase):
    def test_hand_check(self):
        qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
        run = {"q1": ["a", "x"], "q2": ["x", "b"]}
        result = ndcg_by_query(run, qrels)
        self.assertAlmostEqual(result["q1"], 1.0)
        self.assertAlmostEqual(result["q2"], 1 / math.log2(3))


class GridSearchTests(unittest.TestCase):
    def setUp(self):
        # One query. BM25 puts the relevant paper "r" first; dense puts the distractor "d" first and "r" second.
        self.bm25 = {"q": ["r", "x", "d"]}
        self.dense = {"q": ["d", "r", "x"]}
        self.qrels = {"q": {"r": 1}}

    def test_every_pair_is_scored(self):
        table = grid_search(self.bm25, self.dense, self.qrels, k_values=(10, 60), weight_values=(1, 2, 3))
        self.assertEqual(set(table), {(k, w) for k in (10, 60) for w in (1, 2, 3)})
        for scores in table.values():
            self.assertEqual(set(scores), {"q"})

    def test_weights_move_the_score_in_the_expected_direction(self):
        # Equal weights: "r" gets 1/(k+1) + 1/(k+2), "d" gets 1/(k+3) + 1/(k+1)... r wins (rank 1 and 2 beat 3 and 1).
        # Heavy dense weight: "d" (dense rank 1) overtakes "r" and nDCG drops to 1/log2(3).
        table = grid_search(self.bm25, self.dense, self.qrels, k_values=(60,), weight_values=(1, 10))
        self.assertAlmostEqual(table[(60, 1)]["q"], 1.0)
        self.assertAlmostEqual(table[(60, 10)]["q"], 1 / math.log2(3))

    def test_k_changes_the_score(self):
        # "both" is 3rd in each list, "solo" and "zzz" are 1st in one list each.
        # Small k: solo = 1/(k+1) beats both = 2/(k+3), so "both" ends 3rd: nDCG = 1/log2(4) = 0.5.
        # k = 60: both = 2/63 beats 1/61, so "both" is 1st: nDCG = 1.
        bm25 = {"q": ["solo", "x", "both"]}
        dense = {"q": ["zzz", "y", "both"]}
        table = grid_search(bm25, dense, {"q": {"both": 1}}, k_values=(0.5, 60), weight_values=(1,))
        self.assertAlmostEqual(table[(0.5, 1)]["q"], 0.5)
        self.assertAlmostEqual(table[(60, 1)]["q"], 1.0)

    def test_progress_is_reported_once_per_pair(self):
        calls = []
        grid_search(self.bm25, self.dense, self.qrels, k_values=(10, 60), weight_values=(1, 2, 3),
                    progress=lambda done, total: calls.append((done, total)))
        self.assertEqual(calls, [(i, 6) for i in range(1, 7)])

    def test_the_default_grid_contains_the_textbook_setting(self):
        self.assertIn(60, GRID_K)
        self.assertIn(1, GRID_DENSE_WEIGHT)


class CrossValidationTests(unittest.TestCase):
    def test_honest_score_hand_computed(self):
        # 10 queries. Setting A is perfect everywhere; setting B is bad everywhere. The baseline gets 0.5.
        table = make_table({(10, 1): [1.0] * 10, (10, 2): [0.2] * 10})
        tuned, baseline, chosen = cross_validate(table, make_baseline([0.5] * 10))
        self.assertAlmostEqual(tuned, 1.0)
        self.assertAlmostEqual(baseline, 0.5)
        self.assertEqual(chosen, [(10, 1)] * FOLDS)

    def test_a_setting_that_only_wins_on_the_held_out_queries_is_not_credited(self):
        # Fold assignment is position % 5. Setting B scores 1.0 on queries 0 and 5 (the queries of fold 0) and 0 elsewhere.
        # Setting A is a steady 0.15.
        #  * Fold 0 held out: on the other 8 queries B averages 0, A 0.15, so A is chosen and scores 0.15 on queries 0 and 5.
        #  * Folds 1-4 held out: the training queries include 0 and 5, B averages 2/8 = 0.25 > 0.15, so B is chosen
        #    and scores 0 on the held-out queries.
        # Honest total = 2 * 0.15 / 10 = 0.03. If the held-out queries leaked into the choice, fold 0 would pick B
        # (its mean over all 10 queries is 0.2 > 0.15) and the total would be 0.2.
        b = [0.0] * 10
        b[0] = b[5] = 1.0
        table = make_table({(10, 1): [0.15] * 10, (10, 2): b})
        tuned, baseline, chosen = cross_validate(table, make_baseline([0.0] * 10))
        self.assertEqual(chosen, [(10, 1), (10, 2), (10, 2), (10, 2), (10, 2)])
        self.assertAlmostEqual(tuned, 0.03)
        self.assertAlmostEqual(baseline, 0.0)

    def test_different_folds_can_choose_different_settings(self):
        # Setting B is great on queries 0..4 and awful on 5..9, A the opposite.
        a = [0.0] * 5 + [1.0] * 5
        b = [1.0] * 5 + [0.0] * 5
        table = make_table({(10, 1): a, (10, 2): b})
        tuned, _, chosen = cross_validate(table, make_baseline([0.0] * 10))
        self.assertEqual(len(chosen), FOLDS)
        # Each fold holds out 2 queries (positions p, p+5 mod 5 ...): one from each half. Training halves are balanced
        # enough that the choice follows the training majority; the honest score is a plain average of held-out scores.
        self.assertTrue(0.0 <= tuned <= 1.0)
        held_out_sum = 0.0
        ids = sorted(table[(10, 1)])
        for fold in range(FOLDS):
            held = [q for pos, q in enumerate(ids) if pos % FOLDS == fold]
            train = [q for pos, q in enumerate(ids) if pos % FOLDS != fold]
            best = max(table, key=lambda s: (sum(table[s][q] for q in train), [-x for x in s]))
            held_out_sum += sum(table[best][q] for q in held)
        self.assertAlmostEqual(tuned, held_out_sum / 10)

    def test_baseline_must_cover_the_same_queries(self):
        table = make_table({(10, 1): [0.5] * 10})
        with self.assertRaises(ValueError):
            cross_validate(table, make_baseline([0.5] * 9))

    def test_too_few_queries(self):
        table = make_table({(10, 1): [0.5] * 4})
        with self.assertRaises(ValueError):
            cross_validate(table, make_baseline([0.5] * 4))


class DecideTests(unittest.TestCase):
    def test_gain_must_reach_the_minimum(self):
        best = (20, 2)
        self.assertEqual(decide(MIN_GAIN, best), best)
        self.assertEqual(decide(0.05, best), best)
        self.assertIsNone(decide(MIN_GAIN - 1e-4, best))
        self.assertIsNone(decide(0.0, best))
        self.assertIsNone(decide(-0.03, best))


class FormatTests(unittest.TestCase):
    def test_table_marks_the_best_cell_once(self):
        table = make_table({(10, 1): [0.5] * 5, (10, 2): [0.9] * 5, (60, 1): [0.4] * 5, (60, 2): [0.6] * 5})
        lines = format_table(table, sorted(table[(10, 1)]), k_values=(10, 60), weight_values=(1, 2))
        text = "\n".join(lines)
        self.assertEqual(text.count("*"), 1)
        self.assertIn("0.900*", text)
        self.assertIn("w=1", lines[0])
        self.assertTrue(lines[1].startswith("k=10"))


class ReportTests(unittest.TestCase):
    def table_where_hybrid_wins(self):
        return make_table({(60, 1): [0.8] * 10, (60, 2): [0.9] * 10})

    def test_hybrid_chosen_when_it_clearly_wins(self):
        text = "\n".join(report(self.table_where_hybrid_wins(), make_baseline([0.7] * 10), make_baseline([0.6] * 10), "train", 10))
        self.assertIn("RESULT: use the hybrid with k=60, dense weight=2.", text)
        self.assertIn("honest gain +0.200", text)
        self.assertIn("dense alone                  0.700", text)
        self.assertIn("BM25 alone (stemmed)         0.600", text)
        self.assertIn("on the TRAIN split (10 queries)", text)

    def test_dense_alone_chosen_when_the_hybrid_does_not_win(self):
        text = "\n".join(report(self.table_where_hybrid_wins(), make_baseline([0.95] * 10), make_baseline([0.6] * 10), "train", 10))
        self.assertIn("RESULT: the hybrid does not clearly beat dense alone. Use dense alone.", text)
        self.assertIn("honest gain -0.050", text)

    def test_a_small_gain_is_not_enough(self):
        table = make_table({(60, 1): [0.803] * 10})
        text = "\n".join(report(table, make_baseline([0.8] * 10), make_baseline([0.6] * 10), "train", 10))
        self.assertIn("Use dense alone", text)

    def test_best_setting_for_the_final_run_is_always_printed(self):
        text = "\n".join(report(self.table_where_hybrid_wins(), make_baseline([0.95] * 10), make_baseline([0.6] * 10), "train", 10))
        self.assertIn("k=60, dense weight=2", text)

    def test_textbook_line_when_present(self):
        text = "\n".join(report(self.table_where_hybrid_wins(), make_baseline([0.7] * 10), make_baseline([0.6] * 10), "train", 10))
        self.assertIn("textbook RRF (k=60, w=1)     0.800", text)

    def test_textbook_line_when_absent(self):
        table = make_table({(10, 3): [0.8] * 10})
        text = "\n".join(report(table, make_baseline([0.7] * 10), make_baseline([0.6] * 10), "train", 10))
        self.assertIn("(not in this grid)", text)


class CommandTests(unittest.TestCase):
    """Plumbing only: the tiny test model cannot really search."""

    def make_big_world(self, folder, test_qrels=True):
        data, model = make_world(folder)
        with open(data / "corpus.jsonl", "w", encoding="utf-8") as f:
            for i in range(10):
                f.write(f'{{"_id": "d{i}", "title": "T{i}", "text": "alpha{i} beta{i} statins"}}\n')
        with open(data / "queries.jsonl", "w", encoding="utf-8") as f:
            for i in range(10):
                f.write(f'{{"_id": "q{i}", "text": "alpha{i} statins"}}\n')
        with open(data / "qrels" / "train.tsv", "w", encoding="utf-8") as f:
            f.write("query-id\tcorpus-id\tscore\n")
            for i in range(10):
                f.write(f"q{i}\td{i}\t1\n")
        if test_qrels:
            with open(data / "qrels" / "test.tsv", "w", encoding="utf-8") as f:
                f.write("query-id\tcorpus-id\tscore\n")
                f.write("q0\td0\t1\n")
        else:
            (data / "qrels" / "test.tsv").unlink()
        return data, model

    def run_cli(self, folder, data, model):
        out, err = io.StringIO(), io.StringIO()
        argv = ["--dir", str(data), "--model-dir", str(model), "--cache-dir", str(Path(folder) / "cache")]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_full_run(self):
        with tempfile.TemporaryDirectory() as folder:
            data, model = self.make_big_world(folder)
            code, out, err = self.run_cli(folder, data, model)
        self.assertEqual(code, 0, err)
        self.assertIn("Tuning the hybrid on the TRAIN split (10 queries)", out)
        self.assertIn("RESULT:", out)
        self.assertIn("5-fold cross-validation", out)
        self.assertIn(f"fusing with {len(GRID_K) * len(GRID_DENSE_WEIGHT)} settings", out)

    def test_the_right_scores_are_compared(self):
        """dense alone and BM25 alone must not be swapped on their way into the report."""
        import paper_search.tune_fusion as module

        captured = {}
        real_runs = module.engine_runs
        real_report = module.report

        def spy_runs(split, embedder, cache_dir):
            captured["runs"] = real_runs(split, embedder, cache_dir)
            captured["qrels"] = split.qrels
            return captured["runs"]

        def spy_report(table, dense_scores, bm25_scores, split_name, query_count):
            captured["dense"], captured["bm25"] = dense_scores, bm25_scores
            return real_report(table, dense_scores, bm25_scores, split_name, query_count)

        with tempfile.TemporaryDirectory() as folder:
            data, model = self.make_big_world(folder)
            from unittest import mock

            with mock.patch.object(module, "engine_runs", spy_runs), mock.patch.object(module, "report", spy_report):
                code, _, err = self.run_cli(folder, data, model)
        self.assertEqual(code, 0, err)
        bm25_run, dense_run = captured["runs"]
        self.assertEqual(captured["dense"], ndcg_by_query(dense_run, captured["qrels"]))
        self.assertEqual(captured["bm25"], ndcg_by_query(bm25_run, captured["qrels"]))
        self.assertNotEqual(captured["dense"], captured["bm25"])

    def test_the_test_split_is_never_read(self):
        with tempfile.TemporaryDirectory() as folder:
            data, model = self.make_big_world(folder, test_qrels=False)
            code, out, err = self.run_cli(folder, data, model)
        self.assertEqual(code, 0, err)
        self.assertIn("RESULT:", out)

    def test_too_few_queries_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as folder:
            data, model = make_world(folder)  # only 3 queries
            code, _, err = self.run_cli(folder, data, model)
        self.assertEqual(code, 1)
        self.assertIn("5-fold", err)

    def test_missing_model_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as folder:
            data, _ = self.make_big_world(folder)
            code, _, err = self.run_cli(folder, data, Path(folder) / "nowhere")
        self.assertEqual(code, 1)
        self.assertIn("download_model", err)

    def test_missing_data_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as folder:
            code, _, err = self.run_cli(folder, Path(folder) / "nowhere", Path(folder) / "nowhere")
        self.assertEqual(code, 1)
        self.assertIn("ERROR", err)


if __name__ == "__main__":
    unittest.main()