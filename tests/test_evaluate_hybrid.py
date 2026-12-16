import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from paper_search import evaluate_hybrid as module
from paper_search.evaluate_hybrid import main, report_lines
from tests.world_helpers import make_split, make_world

BM25_RUN = {"q1": ["a", "b", "c"], "q2": ["a", "b", "c"], "q3": ["x"]}      # misses q2 at rank 1, q3 entirely
DENSE_RUN = {"q1": ["a", "b", "c"], "q2": ["b", "a", "c"], "q3": ["a", "c", "b"]}
HYBRID_RUN = {"q1": ["a", "b", "c"], "q2": ["b", "a", "c"], "q3": ["c", "a", "b"]}  # perfect


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.text = "\n".join(report_lines(make_split("train"), BM25_RUN, DENSE_RUN, HYBRID_RUN, 60, [1.0, 1.0]))

    def test_header_and_settings(self):
        self.assertIn("(train split, 3 queries)", self.text)
        self.assertIn("k=60, weight BM25=1, weight dense=1", self.text)

    def test_table_values(self):
        # hybrid is perfect on every metric; dense nDCG@10 is (1 + 1 + 1/log2(3)) / 3 = 0.877
        self.assertRegex(self.text, r"ndcg@10\s+0\.544\s+0\.877\s+1\.000\s+\+0\.123")
        self.assertRegex(self.text, r"recall@10\s+0\.667\s+1\.000\s+1\.000\s+\+0\.000")

    def test_miss_counts(self):
        self.assertIn("BM25 1, dense 0, hybrid 0 (of 3)", self.text)

    def test_paired_lines(self):
        self.assertIn("hybrid vs dense: better on 1, worse on 0, equal on 2", self.text)
        self.assertIn("hybrid vs BM25: better on 2, worse on 0, equal on 1", self.text)


class CommandTests(unittest.TestCase):
    """Plumbing only: the tiny test model cannot really search."""

    def run_cli(self, extra, split_args=()):
        with tempfile.TemporaryDirectory() as folder:
            data, model = make_world(folder)
            argv = ["--dir", str(data), "--model-dir", str(model), "--cache-dir", str(Path(folder) / "cache"), *split_args, *extra]
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_default_run_on_train(self):
        code, out, err = self.run_cli([])
        self.assertEqual(code, 0, err)
        self.assertIn("(train split, 3 queries)", out)
        self.assertIn("k=60, weight BM25=1, weight dense=1", out)

    def test_settings_are_passed_through(self):
        code, out, err = self.run_cli(["--k", "10", "--dense-weight", "2"])
        self.assertEqual(code, 0, err)
        self.assertIn("k=10, weight BM25=1, weight dense=2", out)

    def test_test_split_is_locked_without_final(self):
        code, out, err = self.run_cli([], ["--split", "test"])
        self.assertEqual(code, 1)
        self.assertIn("--final", err)
        self.assertEqual(out, "")

    def test_final_unlocks_the_test_split(self):
        code, out, err = self.run_cli(["--final"], ["--split", "test"])
        self.assertEqual(code, 0, err)
        self.assertIn("(test split, 3 queries)", out)

    def test_bad_settings_are_a_clean_error(self):
        for extra in (["--k", "0"], ["--dense-weight", "-1"], ["--bm25-weight", "0", "--dense-weight", "0"]):
            code, _, err = self.run_cli(extra)
            self.assertEqual(code, 1, extra)
            self.assertIn("ERROR", err)

    def test_the_chosen_setups_are_used(self):
        """BM25 must be the stemmed one and dense must run without the query instruction."""
        seen = {}
        real = module.engine_runs

        def spy(split, embedder, cache_dir):
            result = real(split, embedder, cache_dir)
            seen["prefix"] = embedder.query_prefix
            return result

        with mock.patch.object(module, "engine_runs", spy):
            code, _, err = self.run_cli([])
        self.assertEqual(code, 0, err)
        self.assertEqual(seen["prefix"], "")

    def test_bm25_part_is_stemmed(self):
        from paper_search.tokenizer import tokenize_stemmed

        seen = {}
        real = module.InvertedIndex.build

        def spy(corpus, tokenizer=None):
            seen["tokenizer"] = tokenizer
            return real(corpus, tokenizer=tokenizer) if tokenizer else real(corpus)

        with mock.patch.object(module.InvertedIndex, "build", staticmethod(spy)):
            code, _, err = self.run_cli([])
        self.assertEqual(code, 0, err)
        self.assertIs(seen["tokenizer"], tokenize_stemmed)

    def test_missing_model_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as folder:
            data, _ = make_world(folder)
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                code = main(["--dir", str(data), "--model-dir", str(Path(folder) / "nowhere"), "--cache-dir", str(Path(folder) / "c")])
        self.assertEqual(code, 1)
        self.assertIn("download_model", err.getvalue())


if __name__ == "__main__":
    unittest.main()